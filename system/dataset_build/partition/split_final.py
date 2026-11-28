"""Asigna `final_split` a datasets/manifest/rop_unified_manifest.parquet -
partición train/val dedicada al entrenamiento FINAL (post-validación cruzada).

Cuarta etapa del pipeline (ver README.md de esta carpeta y README.md
principal §2), después de partition/group_kfold.py:
    clean/clean_<dataset>.py -> partition/build_manifest.py
        -> partition/group_kfold.py (split/fold, para los 5 folds de CV)
        -> partition/split_final.py (este archivo, final_split)

Por qué existe esto (decisión tomada en el chat de planeación, ver
conversación sobre el reentrenamiento final):

1. Los 5 folds de `group_kfold.py` sirvieron para VALIDAR la arquitectura
   (comparar desempeño entre folds, resultado: mean_bal_acc 0.8043 ± 0.0227
   en Fase 3) - no para producir el modelo que se despliega. Una vez que la
   arquitectura/hiperparámetros ya están decididos, el proyecto entrena UN
   modelo final.
2. La idea original (README principal §2, paso 3) era entrenar ese modelo
   final sobre el 100% de train+val combinado, sin ninguna validación
   interna ("ya no se compara nada"). Se descartó: sin validación, no hay
   forma de hacer early stopping real, solo se puede adivinar un número fijo
   de épocas (o copiar el que mejor rindió en los folds, lo cual no es lo
   mismo que una señal de parada medida en esta corrida en particular).
3. Tampoco se usa la misma proporción 80/20 que los folds de `group_kfold.py`
   (sería estadísticamente indistinguible de "un fold más" - no tendría
   sentido entrenarlo aparte, bastaría con quedarse con el mejor de los 5
   checkpoints ya existentes). El punto de un entrenamiento final es usar
   MÁS datos de entrenamiento que cualquier fold individual.
4. Se eligió 88/12 (en la práctica ~87.4/12.6, la aproximación más cercana
   que da StratifiedGroupKFold con n_splits=8) como balance entre "maximizar
   datos de entrenamiento" (87.4% > el ~64% que tuvo cualquier fold
   individual sobre el total) y "mantener una validación real, aunque
   pequeña, para las clases raras" (verificado con datos reales del pool:
   30 pacientes con Plus/Pre-Plus y 80 con AP-ROP en las 945 pacientes no-test
   - con 88/12 quedan ~3 y ~10 respectivamente en validación).

Limitación conocida (verificada, no oculta): la llave de estratificación
compuesta (fuente + cubeta de estadio + has_plus + has_ap_rop) tiene 19
categorías distintas sobre 945 pacientes; de esas, 3 categorías tienen
exactamente 1 paciente y 2 tienen exactamente 2. Con n_splits=8,
StratifiedGroupKFold no puede repartir esas categorías de forma
perfectamente proporcional (scikit-learn emite un UserWarning y hace lo
mejor posible) - afecta a una fracción mínima del pool (~7 pacientes).

NO toca `split`/`fold` (se preservan intactos, siguen siendo la fuente de
verdad para reproducir los 5 folds de validación cruzada) ni las filas
`split=="test"` (quedan con `final_split=None` - el test set fijo nunca
participa de esta partición ni de ninguna otra).

Requiere: pandas, pyarrow, scikit-learn. Ejecutar después de group_kfold.py.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parent.parent.parent.parent  # system/dataset_build/partition/ -> ROP_paper/
MANIFEST_PATH = ROOT / "datasets" / "manifest" / "rop_unified_manifest.parquet"

SEED = 42
N_SPLITS = 8  # 1/8 = 12.5% val - la aproximacion mas cercana a "88/12" que admite StratifiedGroupKFold


def bucket_stage(s: pd.Series) -> str:
    """Identica a group_kfold.py - mismo criterio de agrupacion para no introducir una llave distinta."""
    if s.isna().all():
        return "sin_dato"
    m = s.max()
    if m == 0:
        return "0"
    if m in (1, 2):
        return "1-2"
    if m == 3:
        return "3"
    return "4-5"


def build_patient_table(pool: pd.DataFrame) -> pd.DataFrame:
    patients = pool.groupby("patient_id_global").agg(
        dataset_origen=("dataset_origen", "first"),
        stage_bucket=("stage", bucket_stage),
        has_plus=("plus", lambda s: s.isin(["Plus", "Pre-Plus"]).any()),
        has_ap_rop=("ap_rop", lambda s: (s == True).any()),  # noqa: E712
    )
    patients["llave"] = (
        patients["dataset_origen"] + "_" + patients["stage_bucket"] + "_"
        + patients["has_plus"].astype(str) + "_" + patients["has_ap_rop"].astype(str)
    )
    return patients


def main() -> None:
    df = pd.read_parquet(MANIFEST_PATH)
    pool = df[df["split"] == "train"]  # el 80% no-test (NO distingue train/val de los folds - eso es "fold")
    patients = build_patient_table(pool)

    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    X = np.zeros(len(patients))
    val_fold = pd.Series(index=patients.index, dtype="int64")
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(X, patients["llave"], groups=patients.index)):
        val_fold.iloc[val_idx] = fold_idx

    is_val = val_fold == 0
    final_split_map = pd.Series("train", index=patients.index)
    final_split_map.loc[patients.index[is_val]] = "val"

    df["final_split"] = df["patient_id_global"].map(final_split_map)  # None para split=="test"

    df.to_parquet(MANIFEST_PATH, index=False)

    # --- validacion ---
    bad_groups = df.groupby("patient_id_global")["final_split"].nunique()
    inconsistent = (bad_groups > 1).sum()
    print(f"[validacion] pacientes con final_split inconsistente entre sus filas: {inconsistent}")

    test_leak = df.loc[df["split"] == "test", "final_split"].notna().sum()
    print(f"[validacion] filas de test con final_split asignado (debe ser 0): {test_leak}")

    train_p = patients.loc[~is_val]
    val_p = patients.loc[is_val]
    print(f"\n[final_split] pacientes train: {len(train_p)} | val: {len(val_p)} "
          f"({100*len(val_p)/len(patients):.1f}%)")
    print(f"[final_split] has_plus   -> train={train_p['has_plus'].sum()} | val={val_p['has_plus'].sum()}")
    print(f"[final_split] has_ap_rop -> train={train_p['has_ap_rop'].sum()} | val={val_p['has_ap_rop'].sum()}")
    print(f"\n[final_split] filas por valor:\n{df['final_split'].value_counts(dropna=False)}")

    print(f"\n-> {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
