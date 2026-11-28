"""Calentamiento FINAL (post-validacion cruzada): MLP clinico + Cross-Attention
+ Attention Pooling (MIL) + 3 cabezales, backbone visual congelado - IDENTICO
en arquitectura a Fase 2 (system/training/phase2_warmup/), pero UNA SOLA
CORRIDA sobre la particion `final_split` (88/12, ver
system/dataset_build/partition/split_final.py) en vez de repetirse una vez
por cada uno de los 5 folds del Group K-Fold clinico.

Por que existe esto, aparte de Fase 2: los 5 folds de Fase 2/3 sirvieron para
VALIDAR la arquitectura (mean_bal_acc 0.8043 +- 0.0227 en Fase 3, ver README
principal S2 paso 2) - no para producir el modelo que se despliega. Una vez
fijada la arquitectura, se entrena UN modelo final con MAS datos de
entrenamiento de los que tuvo cualquier fold individual (87.4% del pool
no-test, vs ~64% de cada fold), conservando una validacion real (12.6%,
chica pero real) para poder hacer early stopping genuino - en vez de
adivinar un numero fijo de epocas o copiar ciegamente el de los folds (ver
discusion de diseno en el chat de planeacion).

NO duplica dataset.py/model.py/losses.py de Fase 2 - los reutiliza tal cual
via sys.path (son identicos, el unico cambio real es QUE FILAS se usan como
train/val, no la arquitectura ni el pipeline de datos). Esto tambien
significa que reutiliza el cache de tokens ya generado por
phase2_warmup/precompute_tokens.py (cachea por imagen, no por fold/split -
ya cubre el 100% de ROP-VL+FARFUM, incluido el pool de esta corrida).

Resumible: ademas del checkpoint de mejor mean_bal_acc (`final_best.pt`,
usado como warm-start de Fase 3 final), se guarda un checkpoint de la
ULTIMA epoca completada (`final_last.pt`, con estado de optimizador/
scheduler/scaler) - si la corrida se interrumpe, correr este script de
nuevo retoma desde la siguiente epoca en vez de reentrenar desde cero.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader

PHASE2_WARMUP_DIR = Path(__file__).resolve().parent.parent / "phase2_warmup"
sys.path.insert(0, str(PHASE2_WARMUP_DIR))
from dataset import WarmupBagDataset, compute_class_weights, compute_clinical_norm_stats, load_phase2_rows  # noqa: E402
from losses import Phase2Loss  # noqa: E402
from model import WarmupModel  # noqa: E402

CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"
BEST_PATH = CHECKPOINT_DIR / "final_best.pt"
LAST_PATH = CHECKPOINT_DIR / "final_last.pt"

SEED = 42
BATCH_SIZE = 16
NUM_WORKERS = 2
EPOCHS = 30  # mismo presupuesto que cada fold de Fase 2 - el early stopping real decide cual queda
LR = 1e-4
WEIGHT_DECAY = 1e-4


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch_train(model, loader, loss_fn, optimizer, scaler, device) -> dict:
    model.train()
    totals = {"total": 0.0, "stage": 0.0, "plus": 0.0, "ap_rop": 0.0}
    n_batches = 0
    for clinical, visual, bag_mask, targets, valid in loader:
        clinical, visual, bag_mask = clinical.to(device), visual.to(device), bag_mask.to(device)
        targets = {k: v.to(device) for k, v in targets.items()}
        valid = {k: v.to(device) for k, v in valid.items()}

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            outputs = model(clinical, visual, bag_mask)
            total_loss, parts = loss_fn(outputs, targets, valid)

        scaler.scale(total_loss).backward()
        scaler.step(optimizer)
        scaler.update()

        totals["total"] += total_loss.item()
        for k, v in parts.items():
            totals[k] += v
        n_batches += 1
    return {k: v / max(n_batches, 1) for k, v in totals.items()}


@torch.no_grad()
def run_epoch_val(model, loader, loss_fn, device) -> tuple[dict, dict]:
    model.eval()
    totals = {"total": 0.0, "stage": 0.0, "plus": 0.0, "ap_rop": 0.0}
    n_batches = 0
    preds = {"stage": [], "plus": [], "ap_rop": []}
    trues = {"stage": [], "plus": [], "ap_rop": []}

    for clinical, visual, bag_mask, targets, valid in loader:
        clinical, visual, bag_mask = clinical.to(device), visual.to(device), bag_mask.to(device)
        targets = {k: v.to(device) for k, v in targets.items()}
        valid = {k: v.to(device) for k, v in valid.items()}

        with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            outputs = model(clinical, visual, bag_mask)
            total_loss, parts = loss_fn(outputs, targets, valid)
        totals["total"] += total_loss.item()
        for k, v in parts.items():
            totals[k] += v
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
    return avg_loss, bal_acc


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")
    set_seed(SEED)

    df = load_phase2_rows()
    pool = df[df["split"] == "train"]
    train_df = pool[pool["final_split"] == "train"]
    val_df = pool[pool["final_split"] == "val"]

    norm_stats = compute_clinical_norm_stats(train_df)
    class_weights = compute_class_weights(train_df)

    train_ds = WarmupBagDataset(train_df, norm_stats, train=True, seed=SEED)
    val_ds = WarmupBagDataset(val_df, norm_stats, train=False, seed=SEED)
    print(f"[final] train bags: {len(train_ds)} | val bags: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                               num_workers=NUM_WORKERS, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=NUM_WORKERS, pin_memory=True)

    model = WarmupModel().to(device)
    loss_fn = Phase2Loss(
        stage_alpha=class_weights["stage_alpha"],
        plus_weights=class_weights["plus_weights"],
        ap_rop_pos_weight=class_weights["ap_rop_pos_weight"],
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    best_mean_bal_acc = -1.0
    start_epoch = 1

    if LAST_PATH.exists():
        # Reanuda una corrida interrumpida - norm_stats/class_weights se
        # recalculan arriba (deterministico, mismo train_df), no hace falta
        # restaurarlos.
        ckpt = torch.load(LAST_PATH, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_mean_bal_acc = ckpt["best_mean_bal_acc"]
        print(f"[resume] retomando desde epoca {start_epoch} (best_mean_bal_acc={best_mean_bal_acc:.4f})")

    if start_epoch > EPOCHS:
        print(f"[final] ya se completaron las {EPOCHS} epocas (best_mean_bal_acc={best_mean_bal_acc:.4f}), nada que hacer.")
        return

    for epoch in range(start_epoch, EPOCHS + 1):
        train_losses = run_epoch_train(model, train_loader, loss_fn, optimizer, scaler, device)
        val_losses, bal_acc = run_epoch_val(model, val_loader, loss_fn, device)
        scheduler.step()

        valid_scores = [v for v in bal_acc.values() if not np.isnan(v)]
        mean_bal_acc = float(np.mean(valid_scores)) if valid_scores else 0.0

        acc_str = ", ".join(f"{k}={v:.3f}" if not np.isnan(v) else f"{k}=n/a" for k, v in bal_acc.items())
        print(f"[final][epoca {epoch:02d}/{EPOCHS}] train_loss={train_losses['total']:.4f} "
              f"val_loss={val_losses['total']:.4f} bal_acc: {acc_str} | mean={mean_bal_acc:.4f}")

        if mean_bal_acc > best_mean_bal_acc:
            best_mean_bal_acc = mean_bal_acc
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "norm_stats": norm_stats,
                    "class_weights": class_weights,
                    "epoch": epoch,
                    "mean_bal_acc": mean_bal_acc,
                    "bal_acc_per_task": bal_acc,
                },
                BEST_PATH,
            )

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "scaler_state_dict": scaler.state_dict(),
                "epoch": epoch,
                "best_mean_bal_acc": best_mean_bal_acc,
            },
            LAST_PATH,
        )

    print(f"[final] mejor mean_bal_acc: {best_mean_bal_acc:.4f} -> {BEST_PATH}")


if __name__ == "__main__":
    main()
