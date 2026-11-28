"""Evaluacion UNICA del modelo final contra el test set fijo (README
principal S2, paso 4) - nunca antes tocado por ningun entrenamiento, ajuste
de hiperparametros, ni por la particion `final_split` usada en
phase2_final_warmup/phase3_final_finetune (esta solo opera sobre
`split=="train"`, ver split_final.py).

Corre UNA SOLA VEZ, despues de que `train.py` de esta misma carpeta termino
y `checkpoints/final_best.pt` existe. No vuelve a entrenar nada - es
deliberadamente un script aparte para que quede claro, en el repo y en la
tesis, que esta es la evaluacion que se reporta como resultado principal
(no una validacion mas).

Reporta, por cada una de las 3 tareas (Estadio, Plus, AP-ROP):
- Balanced accuracy (la metrica ya usada en todo el proyecto).
- Reporte de clasificacion completo (precision/recall/F1 por clase).
- Matriz de confusion.
- Para AP-ROP (binaria), ademas: sensibilidad, especificidad y AUROC.

Guarda el resultado en `checkpoints/test_results.json` (ademas de imprimirlo
por consola) - para pegarlo tal cual en las tablas de la tesis.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, classification_report, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader

PHASE3_FINETUNE_DIR = Path(__file__).resolve().parent.parent / "phase3_finetune"
sys.path.insert(0, str(PHASE3_FINETUNE_DIR))
from dataset import FinetuneBagDataset, load_phase3_rows  # noqa: E402
from model import FinetuneModel  # noqa: E402

BEST_PATH = Path(__file__).resolve().parent / "checkpoints" / "final_best.pt"
PHASE1_CHECKPOINT = Path(__file__).resolve().parent.parent / "phase1_segmentation" / "checkpoints" / "backbone_best.pt"
RESULTS_PATH = Path(__file__).resolve().parent / "checkpoints" / "test_results.json"

BATCH_SIZE = 8
NUM_WORKERS = min(max((os.cpu_count() or 1) - 1, 0), 4)

STAGE_NAMES = [str(i) for i in range(6)]
PLUS_NAMES = ["Normal", "Pre-Plus", "Plus"]
AP_ROP_NAMES = ["Negativo", "Positivo"]


@torch.no_grad()
def run_inference(model, loader, device) -> dict:
    preds = {"stage": [], "plus": [], "ap_rop": []}
    trues = {"stage": [], "plus": [], "ap_rop": []}
    probs_ap_rop = []

    model.eval()
    for clinical, images, bag_mask, targets, valid in loader:
        clinical, images, bag_mask = clinical.to(device), images.to(device), bag_mask.to(device)

        with torch.autocast(device_type=device.type, enabled=(device.type == "cuda")):
            outputs = model(clinical, images, bag_mask)

        # targets/valid nunca se mueven a device (solo se usan para indexar en CPU) -
        # las predicciones si vienen del modelo en GPU, se bajan a CPU antes de indexar
        # con una mascara boolean de CPU (pytorch exige mismo device entre tensor e indice).
        stage_pred = outputs["stage_logits"].argmax(dim=1).cpu()
        plus_pred = outputs["plus_logits"].argmax(dim=1).cpu()
        ap_rop_prob = torch.sigmoid(outputs["ap_rop_logits"]).cpu()
        ap_rop_pred = (ap_rop_prob >= 0.5).long()

        for name, pred, true, m in [
            ("stage", stage_pred, targets["stage"], valid["stage"]),
            ("plus", plus_pred, targets["plus"], valid["plus"]),
            ("ap_rop", ap_rop_pred, targets["ap_rop"].long(), valid["ap_rop"]),
        ]:
            if m.any():
                preds[name].extend(pred[m].tolist())
                trues[name].extend(true[m].tolist())
                if name == "ap_rop":
                    probs_ap_rop.extend(ap_rop_prob[m].tolist())

    return {"preds": preds, "trues": trues, "probs_ap_rop": probs_ap_rop}


def report_multiclass(name: str, trues: list, preds: list, class_names: list) -> dict:
    bal_acc = balanced_accuracy_score(trues, preds)
    report = classification_report(trues, preds, labels=list(range(len(class_names))),
                                    target_names=class_names, output_dict=True, zero_division=0)
    cm = confusion_matrix(trues, preds, labels=list(range(len(class_names))))

    print(f"\n=== {name} (n={len(trues)}) ===")
    print(f"Balanced accuracy: {bal_acc:.4f}")
    print(classification_report(trues, preds, labels=list(range(len(class_names))),
                                 target_names=class_names, zero_division=0))
    print("Matriz de confusion (filas=real, columnas=prediccion):")
    print(cm)

    return {
        "n": len(trues), "balanced_accuracy": bal_acc,
        "classification_report": report, "confusion_matrix": cm.tolist(),
    }


def report_binary(name: str, trues: list, preds: list, probs: list, class_names: list) -> dict:
    base = report_multiclass(name, trues, preds, class_names)
    cm = np.array(base["confusion_matrix"])
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else float("nan")  # recall de la clase positiva
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")  # recall de la clase negativa
    auroc = roc_auc_score(trues, probs) if len(set(trues)) > 1 else float("nan")

    print(f"Sensibilidad (recall positivo): {sensitivity:.4f}")
    print(f"Especificidad (recall negativo): {specificity:.4f}")
    print(f"AUROC: {auroc:.4f}" if not np.isnan(auroc) else "AUROC: n/a (una sola clase presente)")

    base.update({"sensitivity": sensitivity, "specificity": specificity, "auroc": auroc})
    return base


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}")

    assert BEST_PATH.exists(), f"No existe {BEST_PATH} - correr train.py de esta carpeta primero."
    ckpt = torch.load(BEST_PATH, map_location=device, weights_only=False)
    phase1_ckpt = torch.load(PHASE1_CHECKPOINT, map_location=device, weights_only=False)
    print(f"[checkpoint] final_best.pt - epoca {ckpt['epoch']}, mean_bal_acc(val)={ckpt['mean_bal_acc']:.4f}")

    df = load_phase3_rows()
    test_df = df[df["split"] == "test"]
    print(f"[test] {test_df['bag_id'].nunique()} bags, {test_df['patient_id_global'].nunique()} pacientes "
          f"- NUNCA antes usado en entrenamiento ni validacion")

    test_ds = FinetuneBagDataset(
        test_df, ckpt["norm_stats"], (0.5, 0.5, 0.5), (0.5, 0.5, 0.5), train=False, seed=42,
    )
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS, pin_memory=True)

    model = FinetuneModel(backbone_name=phase1_ckpt["backbone_name"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])

    out = run_inference(model, test_loader, device)

    results = {
        "checkpoint_epoch": ckpt["epoch"],
        "val_mean_bal_acc": ckpt["mean_bal_acc"],
        "stage": report_multiclass("Estadio", out["trues"]["stage"], out["preds"]["stage"], STAGE_NAMES),
        "plus": report_multiclass("Plus", out["trues"]["plus"], out["preds"]["plus"], PLUS_NAMES),
        "ap_rop": report_binary("AP-ROP", out["trues"]["ap_rop"], out["preds"]["ap_rop"],
                                 out["probs_ap_rop"], AP_ROP_NAMES),
    }

    mean_bal_acc_test = float(np.mean([results["stage"]["balanced_accuracy"],
                                        results["plus"]["balanced_accuracy"],
                                        results["ap_rop"]["balanced_accuracy"]]))
    print(f"\n=== RESUMEN (test set fijo, evaluacion unica) ===")
    print(f"mean_bal_acc (test) = {mean_bal_acc_test:.4f}")
    results["mean_bal_acc_test"] = mean_bal_acc_test

    RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n-> {RESULTS_PATH}")


if __name__ == "__main__":
    main()
