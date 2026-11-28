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


def draw_confusion_matrix(ax, cm: np.ndarray, class_names: list, title: str, n: int, bal_acc: float,
                           panel_label: str | None = None):
    """Dibuja una matriz de confusion sobre un Axes ya existente - reutilizado
    tanto por la figura individual por tarea como por la figura combinada."""
    cm = np.array(cm, dtype=float)
    row_sums = cm.sum(axis=1, keepdims=True)
    row_pct = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums != 0) * 100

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
    font_size = 10 if len(class_names) <= 3 else 9
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            value = cm[i, j]
            text_color = WHITE_INK if value / vmax > 0.6 else PRIMARY_INK
            ax.text(j, i, f"{int(value)}\n({row_pct[i, j]:.0f}%)", ha="center", va="center",
                     color=text_color, fontsize=font_size)

    title_text = f"{title} (n={n}, BA={bal_acc:.3f})"
    if panel_label:
        title_text = f"{panel_label} {title_text}"
    ax.set_title(title_text, color=PRIMARY_INK, fontsize=12, pad=12)

    return im


def plot_confusion_matrix(cm: np.ndarray, class_names: list, title: str, n: int, bal_acc: float, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(1.1 * len(class_names) + 2.5, 1.1 * len(class_names) + 2))
    im = draw_confusion_matrix(ax, cm, class_names, title, n, bal_acc)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("N° de casos", color=SECONDARY_INK, fontsize=10)
    cbar.ax.tick_params(colors=SECONDARY_INK)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"-> {out_path}")


def plot_combined_figure(results: dict, out_path: Path) -> None:
    """Las 3 matrices de confusion en una sola figura (a, b, c). Cada panel se
    posiciona con ejes en pulgadas (no GridSpec de alto compartido) para que
    el tamano de celda sea el mismo en los 3 paneles y los titulos queden
    alineados arriba - un GridSpec de 1 fila fuerza la misma altura de slot
    a los 3, dejando huecos verticales enormes en Plus/AP-ROP (3x3 y 2x2)
    frente a Estadio (6x6)."""
    panel_labels = ["a)", "b)", "c)"]
    keys = list(TASKS.keys())
    n_classes = [len(TASKS[k]["class_names"]) for k in keys]

    cell_in = 0.75          # tamano de cada celda de la matriz (cuadrada), en pulgadas
    left_margin_in = 0.95   # espacio para el eje "Real" (ticks + label)
    cbar_gap_in = 0.12
    cbar_w_in = 0.28
    panel_gap_in = 0.95     # espacio entre el colorbar de un panel y el siguiente panel
    top_margin_in = 1.1     # espacio para el titulo del panel + suptitle
    bottom_margin_in = 1.05  # espacio para "Predicción" + xticks
    right_margin_in = 0.25

    panel_widths_in = [left_margin_in + nc * cell_in + cbar_gap_in + cbar_w_in for nc in n_classes]
    fig_w_in = sum(panel_widths_in) + panel_gap_in * (len(keys) - 1) + right_margin_in
    max_matrix_h_in = max(n_classes) * cell_in
    fig_h_in = top_margin_in + max_matrix_h_in + bottom_margin_in

    fig = plt.figure(figsize=(fig_w_in, fig_h_in))

    x_cursor_in = 0.0
    for idx, key in enumerate(keys):
        cfg = TASKS[key]
        task_result = results[key]
        nc = n_classes[idx]
        matrix_h_in = nc * cell_in
        matrix_w_in = nc * cell_in

        ax_left_in = x_cursor_in + left_margin_in
        ax_bottom_in = fig_h_in - top_margin_in - matrix_h_in  # alineado arriba: mismo top para los 3
        ax = fig.add_axes([
            ax_left_in / fig_w_in, ax_bottom_in / fig_h_in,
            matrix_w_in / fig_w_in, matrix_h_in / fig_h_in,
        ])

        im = draw_confusion_matrix(
            ax, task_result["confusion_matrix"], cfg["class_names"], cfg["title"],
            task_result["n"], task_result["balanced_accuracy"], panel_label=panel_labels[idx],
        )

        cax = fig.add_axes([
            (ax_left_in + matrix_w_in + cbar_gap_in) / fig_w_in, ax_bottom_in / fig_h_in,
            cbar_w_in / fig_w_in, matrix_h_in / fig_h_in,
        ])
        cbar = fig.colorbar(im, cax=cax)
        cbar.set_label("N° de casos", color=SECONDARY_INK, fontsize=9)
        cbar.ax.tick_params(colors=SECONDARY_INK, labelsize=8)

        x_cursor_in += panel_widths_in[idx] + panel_gap_in

    fig.suptitle("Matrices de confusión en el conjunto de prueba, por tarea",
                 color=PRIMARY_INK, fontsize=14, y=1.0)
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

    plot_combined_figure(results, FIGURES_DIR / "confusion_combined.png")


if __name__ == "__main__":
    main()
