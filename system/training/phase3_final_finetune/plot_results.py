"""Genera las figuras de matrices de confusion (una por tarea: Estadio, Plus,
AP-ROP) a partir de `checkpoints/test_results.json` (salida de
`evaluate_test.py`), para usar directamente en la tesis.

Estilo: mapa de color secuencial de un solo tono (azul, claro->oscuro) para
codificar magnitud (cantidad de casos por celda) - nunca un colormap tipo
arcoiris/jet, que no tiene un orden perceptual consistente y dificulta leer
"mas" vs "menos" de un vistazo. Cada celda se anota con el conteo crudo y el
porcentaje normalizado por fila (quien es el valor REAL), para poder
comparar clases con un numero de casos muy distinto (ej. Pre-Plus con 3
casos reales vs Normal con 69) sin que el conteo crudo enmascare la
proporcion de aciertos.

Salida: system/training/phase3_final_finetune/figures/confusion_<tarea>.png
(300 DPI, fondo blanco - listas para insertar en Word/LaTeX).
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

RESULTS_PATH = Path(__file__).resolve().parent / "checkpoints" / "test_results.json"
FIGURES_DIR = Path(__file__).resolve().parent / "figures"

# Rampa secuencial azul (un solo tono, claro->oscuro) de la paleta de referencia del proyecto.
BLUE_SEQ = LinearSegmentedColormap.from_list(
    "rop_blue_seq",
    ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
)

PRIMARY_INK = "#191919"
WHITE_INK = "#ffffff"
SECONDARY_INK = "#666666"

TASKS = {
    "stage": {"title": "Estadio", "class_names": [str(i) for i in range(6)]},
    "plus": {"title": "Plus", "class_names": ["Normal", "Pre-Plus", "Plus"]},
    "ap_rop": {"title": "AP-ROP", "class_names": ["Negativo", "Positivo"]},
}


def plot_confusion_matrix(cm: np.ndarray, class_names: list, title: str, n: int, bal_acc: float, out_path: Path) -> None:
    cm = np.array(cm, dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)
    row_pct = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0) * 100

    fig, ax = plt.subplots(figsize=(1.1 * len(class_names) + 2.5, 1.1 * len(class_names) + 2))
    im = ax.imshow(cm, cmap=BLUE_SEQ, aspect="equal")

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names)
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicción", color=PRIMARY_INK, fontsize=11)
    ax.set_ylabel("Real", color=PRIMARY_INK, fontsize=11)
    ax.tick_params(colors=SECONDARY_INK)
    for spine in ax.spines.values():
        spine.set_visible(False)

    vmax = cm.max() if cm.max() > 0 else 1.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = cm[i, j]
            text_color = WHITE_INK if value / vmax > 0.6 else PRIMARY_INK
            ax.text(j, i, f"{int(value)}\n({row_pct[i, j]:.0f}%)", ha="center", va="center",
                     color=text_color, fontsize=10)

    ax.set_title(f"{title} (test set, n={n}, balanced accuracy={bal_acc:.3f})",
                 color=PRIMARY_INK, fontsize=12, pad=14)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("N° de casos", color=SECONDARY_INK, fontsize=10)
    cbar.ax.tick_params(colors=SECONDARY_INK)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"-> {out_path}")


def main() -> None:
    assert RESULTS_PATH.exists(), f"No existe {RESULTS_PATH} - correr evaluate_test.py primero."
    results = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for key, cfg in TASKS.items():
        task_result = results[key]
        plot_confusion_matrix(
            cm=task_result["confusion_matrix"],
            class_names=cfg["class_names"],
            title=cfg["title"],
            n=task_result["n"],
            bal_acc=task_result["balanced_accuracy"],
            out_path=FIGURES_DIR / f"confusion_{key}.png",
        )


if __name__ == "__main__":
    main()
