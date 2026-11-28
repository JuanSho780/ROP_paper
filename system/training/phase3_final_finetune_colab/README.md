# Fase 3 Final en Colab — misma lógica que `phase3_finetune_colab/`, para la corrida final

`system/training/phase3_final_finetune/` corre localmente, tal cual — **no se tocó**. Esta carpeta, igual que `phase3_finetune_colab/`, solo contiene lo necesario para correr ese mismo código (clonado del repo) en una GPU de Colab con más VRAM, por la misma razón: backbone descongelado + `batch_size=8`/`MAX_BAG_SIZE=8` no entra de forma confiable en los 8GB locales.

## Diferencia con `phase3_finetune_colab/`

Ese notebook corre los **5 folds** del Group K-Fold clínico (usados para validar la arquitectura). Este notebook corre **una sola vez** `phase3_final_finetune/train.py`, sobre la partición `final_split` (88/12), warm-started desde `phase2_final_warmup/` (un solo checkpoint) en vez de desde uno de los 5 checkpoints de `phase2_warmup/` por fold. Es el modelo que se reporta como resultado principal de la tesis.

## Qué hay acá

- `ROP_paper_phase3_final_colab.ipynb` — notebook de Colab, 9 celdas (una menos de pasos repetidos que el de los folds, al ser una sola corrida).

## Qué subir a Google Drive antes de correrlo

A la misma carpeta `MyDrive/ROP_paper_colab_data/` que ya usas para `phase3_finetune_colab/`, con **dos cambios**:

```
ROP_paper_colab_data/
├── RIDIRP.zip                (sin cambios)
├── FARFUM.zip                 (sin cambios)
├── ROP-VL.zip                  (sin cambios)
├── manifest/
│   └── rop_unified_manifest.parquet   ← RE-SUBIR: ahora incluye la columna final_split
├── checkpoints_phase1/
│   └── backbone_best.pt       (sin cambios)
├── checkpoints_phase2/         (de los 5 folds - ya no hace falta para este notebook, pero no molesta si sigue ahí)
└── checkpoints_phase2_final/   ← NUEVO: un solo archivo
    └── final_best.pt           (sale de correr system/training/phase2_final_warmup/train.py localmente)
```

El manifiesto local ya quedó actualizado en `datasets/colab_upload/manifest/rop_unified_manifest.parquet` (con `final_split`) — solo falta volver a subir ese archivo a Drive, reemplazando el anterior. El checkpoint `final_best.pt` de `phase2_final_warmup/` sale de correr ese entrenamiento localmente primero (es liviano, backbone congelado, corre bien en 8GB) y subirlo a una carpeta nueva `checkpoints_phase2_final/`.

## Qué hace el notebook, en orden

1. Verifica GPU asignada.
2. Monta Drive.
3. Clona/actualiza el repo (con respaldo de checkpoints en progreso).
4. Instala dependencias faltantes.
5. Descomprime datasets + copia manifiesto (verificando que tenga `final_split`) + copia los 2 checkpoints de warm-start (Fase 1, Fase 2 Final).
6. Verifica que todo esté en su lugar antes de entrenar.
7. Corre `train.py` sin modificar — una sola corrida, hasta 20 épocas.
8. Copia los checkpoints resultantes (`final_best.pt`, `final_last.pt`) de vuelta a Drive, en `checkpoints_phase3_final/`.

## Resiliencia a desconexión

A diferencia del notebook de los 5 folds (que salta folds ya completados), acá hay una sola corrida larga — `train.py` de `phase3_final_finetune/` reanuda a nivel de **época** (`checkpoints/final_last.pt`, con estado de optimizador/scheduler/scaler/σᵢ), no a nivel de fold. Si Colab se desconecta, basta con volver a correr el notebook desde el paso 1; el paso 7 retoma desde la siguiente época en vez de reentrenar desde cero.

## Después de esto

`evaluate_test.py` (la evaluación única contra el test set fijo) **no necesita Colab** — es solo inferencia, corre localmente. Bajar `checkpoints_phase3_final/final_best.pt` de Drive a `system/training/phase3_final_finetune/checkpoints/final_best.pt` en tu PC, y correr `evaluate_test.py` ahí.
