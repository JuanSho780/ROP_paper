# Fase 3 Final — Fine-tuning sobre la partición final (88/12) + evaluación contra el test set

Misma arquitectura y pipeline de datos que [`phase3_finetune/`](../phase3_finetune/) (backbone ViT descongelado + RIDIRP + PMA + σᵢ activo) — **una sola corrida**, sobre la partición `final_split` en vez de repetirse una vez por cada uno de los 5 folds. Ver [`phase2_final_warmup/README.md`](../phase2_final_warmup/README.md) para el razonamiento completo de por qué existe un "final" aparte de los 5 folds.

## Qué hay acá

- `train.py` — entrena el modelo final, warm-started desde el backbone de Fase 1 (`phase1_segmentation/checkpoints/backbone_best.pt`) y desde `phase2_final_warmup/checkpoints/final_best.pt` (no desde ninguno de los 5 checkpoints por fold). Guarda `checkpoints/final_best.pt` (mejor `mean_bal_acc` sobre el 12.6% de validación) y `checkpoints/final_last.pt` (última época, para resumir si se interrumpe).
- `evaluate_test.py` — carga `checkpoints/final_best.pt` y evalúa **una sola vez** contra el test set fijo (`split=="test"`, nunca tocado por ningún entrenamiento ni por la partición `final_split`). Reporta balanced accuracy, reporte de clasificación completo y matriz de confusión por tarea, más sensibilidad/especificidad/AUROC para AP-ROP. Guarda todo en `checkpoints/test_results.json`.

## Por qué corre en Colab

Igual que `phase3_finetune/` (ver [`phase3_finetune_colab/README.md`](../phase3_finetune_colab/README.md)): con el backbone descongelado y bolsas de hasta 8 imágenes, la GPU local (8GB VRAM) no sostiene `batch_size=8` de forma confiable. `train.py` de esta carpeta corre sin modificar en `phase3_final_finetune_colab/` (ver esa carpeta). `evaluate_test.py`, en cambio, es solo inferencia (sin backward), y corre localmente sin problema.

## Hiperparámetros

Idénticos a cada fold de Fase 3 (`BATCH_SIZE=8`, `EPOCHS=20`, AdamW con LR diferenciado backbone/resto, weight decay 1e-4, `CosineAnnealingLR`, pérdida con incertidumbre homocedástica σᵢ) — no hay motivo para cambiarlos, solo cambia qué pacientes caen en train/val.

## Resumibilidad

Igual que `phase2_final_warmup/`: `checkpoints/final_last.pt` guarda el estado completo (modelo, optimizador, scheduler, scaler, y el estado de la función de pérdida — incluye `log_var`, los σᵢ aprendidos) de la última época terminada. Si la corrida se interrumpe (ej. desconexión de Colab), volver a correr `train.py` retoma desde la siguiente época.

## Orden de ejecución

1. `phase2_final_warmup/train.py` (local, liviano — backbone congelado, tokens cacheados).
2. `phase3_final_finetune/train.py` (Colab — ver `phase3_final_finetune_colab/`).
3. `phase3_final_finetune/evaluate_test.py` (local, una sola vez, con el checkpoint ya copiado de vuelta desde Drive).
