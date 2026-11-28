"""Fine-tuning FINAL (post-validacion cruzada): backbone descongelado + RIDIRP +
PMA + sigma_i activo - IDENTICO en arquitectura a Fase 3
(system/training/phase3_finetune/), pero UNA SOLA CORRIDA sobre la particion
`final_split` (88/12, ver system/dataset_build/partition/split_final.py) en
vez de repetirse una vez por cada uno de los 5 folds, y continuando DESDE
el checkpoint final de Fase 2 (`phase2_final_warmup/checkpoints/final_best.pt`)
en vez de un checkpoint por fold.

Ver phase2_final_warmup/README.md para el razonamiento completo de por que
existe un "final" aparte de los 5 folds, y por que 88/12 en vez de 80/20 o
"sin validacion" (README principal S2, paso 3, ya actualizado para reflejar
este diseno).

NO duplica dataset.py/model.py/losses.py de Fase 3 - los reutiliza tal cual
via sys.path (identicos, el unico cambio real es QUE FILAS se usan como
train/val). Mismos hiperparametros que cada fold de Fase 3 (LR
diferenciado backbone/resto, EPOCHS=20, perdida con incertidumbre) - no hay
motivo para cambiarlos, solo cambia que pacientes caen en train/val.

Resumible igual que phase2_final_warmup: checkpoint de la ultima epoca
completada (`final_last.pt`, con estado de optimizador/scheduler/scaler) -
si la corrida se interrumpe (ej. desconexion de Colab), correr este script
de nuevo retoma desde la siguiente epoca.
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader

PHASE3_FINETUNE_DIR = Path(__file__).resolve().parent.parent / "phase3_finetune"
sys.path.insert(0, str(PHASE3_FINETUNE_DIR))
from dataset import FinetuneBagDataset, compute_class_weights, compute_clinical_norm_stats, load_phase3_rows  # noqa: E402
from losses import Phase3Loss  # noqa: E402
from model import FinetuneModel  # noqa: E402

PHASE1_CHECKPOINT = Path(__file__).resolve().parent.parent / "phase1_segmentation" / "checkpoints" / "backbone_best.pt"
PHASE2_FINAL_CHECKPOINT = Path(__file__).resolve().parent.parent / "phase2_final_warmup" / "checkpoints" / "final_best.pt"
CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"
BEST_PATH = CHECKPOINT_DIR / "final_best.pt"
LAST_PATH = CHECKPOINT_DIR / "final_last.pt"

SEED = 42
BATCH_SIZE = 8  # igual que cada fold - en 8GB locales con backbone descongelado, correr en Colab (ver carpeta _colab)
NUM_WORKERS = min(max((os.cpu_count() or 1) - 1, 0), 4)  # mismo techo que Fase 3 por fold (WinError 1114)
EPOCHS = 20  # mismo presupuesto que cada fold de Fase 3 - el early stopping real decide cual queda
LR_BACKBONE = 1e-5
LR_REST = 5e-5
WEIGHT_DECAY = 1e-4


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch_train(model, loader, loss_fn, optimizer, scaler, device) -> dict:
    model.train()
    totals = {"total": 0.0, "stage": 0.0, "plus": 0.0, "ap_rop": 0.0}
    n_batches = 0
    for clinical, images, bag_mask, targets, valid in loader:
        clinical, images, bag_mask = clinical.to(device), images.to(device), bag_mask.to(device)
        targets = {k: v.to(device) for k, v in targets.items()}
        valid = {k: v.to(device) for k, v in valid.items()}

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            outputs = model(clinical, images, bag_mask)
            total_loss, parts = loss_fn(outputs, targets, valid)

        scaler.scale(total_loss).backward()
        scaler.step(optimizer)
        scaler.update()

        totals["total"] += total_loss.item()
        for k in ("stage", "plus", "ap_rop"):
            totals[k] += parts[k]
        n_batches += 1
    return {k: v / max(n_batches, 1) for k, v in totals.items()}


@torch.no_grad()
def run_epoch_val(model, loader, loss_fn, device) -> tuple[dict, dict, dict]:
    model.eval()
    totals = {"total": 0.0, "stage": 0.0, "plus": 0.0, "ap_rop": 0.0}
    n_batches = 0
    preds = {"stage": [], "plus": [], "ap_rop": []}
    trues = {"stage": [], "plus": [], "ap_rop": []}
    last_sigma = {}

    for clinical, images, bag_mask, targets, valid in loader:
        clinical, images, bag_mask = clinical.to(device), images.to(device), bag_mask.to(device)
        targets = {k: v.to(device) for k, v in targets.items()}
        valid = {k: v.to(device) for k, v in valid.items()}

        with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            outputs = model(clinical, images, bag_mask)
            total_loss, parts = loss_fn(outputs, targets, valid)
        totals["total"] += total_loss.item()
        for k in ("stage", "plus", "ap_rop"):
            totals[k] += parts[k]
        last_sigma = parts["sigma"]
        n_batches += 1

        stage_pred = outputs["stage_logits"].argmax(dim=1)
        plus_pred = outputs["plus_logits"].argmax(dim=1)
        ap_rop_pred = (torch.sigmoid(outputs["ap_rop_logits"]) >= 0.5).long()

        for name, pred, true, m in [
            ("stage", stage_pred, targets["stage"], valid["stage"]),
            ("plus", plus_pred, targets["plus"], valid["plus"]),
            ("ap_rop", ap_rop_pred, targets["ap_rop"].long(), valid["ap_rop"]),
        ]:
            if m.any():
                preds[name].extend(pred[m].cpu().tolist())
                trues[name].extend(true[m].cpu().tolist())

    bal_acc = {}
    for name in ["stage", "plus", "ap_rop"]:
        if len(trues[name]) > 0 and len(set(trues[name])) > 1:
            bal_acc[name] = balanced_accuracy_score(trues[name], preds[name])
        else:
            bal_acc[name] = float("nan")

    avg_loss = {k: v / max(n_batches, 1) for k, v in totals.items()}
    return avg_loss, bal_acc, last_sigma


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")
    set_seed(SEED)

    df = load_phase3_rows()
    pool = df[df["split"] == "train"]
    train_df = pool[pool["final_split"] == "train"]
    val_df = pool[pool["final_split"] == "val"]

    norm_stats = compute_clinical_norm_stats(train_df)
    class_weights = compute_class_weights(train_df)

    phase1_ckpt = torch.load(PHASE1_CHECKPOINT, map_location=device, weights_only=False)
    phase2_ckpt = torch.load(PHASE2_FINAL_CHECKPOINT, map_location=device, weights_only=False)
    data_cfg_mean, data_cfg_std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)  # mismo checkpoint que Fase 1/2, mean=std=0.5

    train_ds = FinetuneBagDataset(train_df, norm_stats, data_cfg_mean, data_cfg_std, train=True, seed=SEED)
    val_ds = FinetuneBagDataset(val_df, norm_stats, data_cfg_mean, data_cfg_std, train=False, seed=SEED)
    print(f"[final] train bags: {len(train_ds)} | val bags: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                               num_workers=NUM_WORKERS, pin_memory=True, drop_last=True,
                               persistent_workers=(NUM_WORKERS > 0), prefetch_factor=4 if NUM_WORKERS > 0 else None)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=True,
                             persistent_workers=(NUM_WORKERS > 0), prefetch_factor=4 if NUM_WORKERS > 0 else None)

    model = FinetuneModel(
        backbone_name=phase1_ckpt["backbone_name"],
        pretrained_backbone_state_dict=phase1_ckpt["backbone_state_dict"],
    ).to(device)
    model.load_warmup_weights(phase2_ckpt["model_state_dict"])

    loss_fn = Phase3Loss(
        stage_alpha=class_weights["stage_alpha"],
        plus_weights=class_weights["plus_weights"],
        ap_rop_pos_weight=class_weights["ap_rop_pos_weight"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.backbone.parameters(), "lr": LR_BACKBONE},
            {"params": [p for n, p in model.named_parameters() if not n.startswith("backbone")], "lr": LR_REST},
            {"params": loss_fn.log_var, "lr": LR_REST},
        ],
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    best_mean_bal_acc = -1.0
    start_epoch = 1

    if LAST_PATH.exists():
        ckpt = torch.load(LAST_PATH, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        loss_fn.load_state_dict(ckpt["loss_fn_state_dict"])  # incluye log_var (sigma_i aprendidos)
        start_epoch = ckpt["epoch"] + 1
        best_mean_bal_acc = ckpt["best_mean_bal_acc"]
        print(f"[resume] retomando desde epoca {start_epoch} (best_mean_bal_acc={best_mean_bal_acc:.4f})")

    if start_epoch > EPOCHS:
        print(f"[final] ya se completaron las {EPOCHS} epocas (best_mean_bal_acc={best_mean_bal_acc:.4f}), nada que hacer.")
        return

    for epoch in range(start_epoch, EPOCHS + 1):
        train_losses = run_epoch_train(model, train_loader, loss_fn, optimizer, scaler, device)
        val_losses, bal_acc, sigma = run_epoch_val(model, val_loader, loss_fn, device)
        scheduler.step()

        valid_scores = [v for v in bal_acc.values() if not np.isnan(v)]
        mean_bal_acc = float(np.mean(valid_scores)) if valid_scores else 0.0

        acc_str = ", ".join(f"{k}={v:.3f}" if not np.isnan(v) else f"{k}=n/a" for k, v in bal_acc.items())
        sigma_str = ", ".join(f"{k}={v:.3f}" for k, v in sigma.items())
        print(f"[final][epoca {epoch:02d}/{EPOCHS}] train_loss={train_losses['total']:.4f} "
              f"val_loss={val_losses['total']:.4f} bal_acc: {acc_str} | mean={mean_bal_acc:.4f} | sigma: {sigma_str}")

        if mean_bal_acc > best_mean_bal_acc:
            best_mean_bal_acc = mean_bal_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "backbone_name": phase1_ckpt["backbone_name"],
                    "norm_stats": norm_stats,
                    "class_weights": class_weights,
                    "epoch": epoch,
                    "mean_bal_acc": mean_bal_acc,
                    "bal_acc_per_task": bal_acc,
                    "sigma_per_task": sigma,
                },
                BEST_PATH,
            )

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "loss_fn_state_dict": loss_fn.state_dict(),
                "epoch": epoch,
                "best_mean_bal_acc": best_mean_bal_acc,
            },
            LAST_PATH,
        )

    print(f"[final] mejor mean_bal_acc: {best_mean_bal_acc:.4f} -> {BEST_PATH}")


if __name__ == "__main__":
    main()
