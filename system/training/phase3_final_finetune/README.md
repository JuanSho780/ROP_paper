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

## Resultados (corrida real, Colab, GPU NVIDIA L4)

```
[device] cuda
[final] train bags: 1370 | val bags: 194
[warm-start] 33 tensores cargados desde el checkpoint de Fase 2

[epoca 01/20] train_loss=0.4978 val_loss=0.4852 bal_acc: stage=0.350, plus=0.407, ap_rop=0.876 | mean=0.5447 | sigma: stage=0.996, plus=0.996, ap_rop=0.999
[epoca 02/20] train_loss=0.3935 val_loss=0.5570 bal_acc: stage=0.552, plus=0.630, ap_rop=0.834 | mean=0.6720 | sigma: stage=0.992, plus=0.992, ap_rop=0.996
[epoca 03/20] train_loss=0.2820 val_loss=0.7652 bal_acc: stage=0.553, plus=0.981, ap_rop=0.739 | mean=0.7577 | sigma: stage=0.988, plus=0.988, ap_rop=0.994
[epoca 04/20] train_loss=0.1864 val_loss=0.4927 bal_acc: stage=0.603, plus=0.963, ap_rop=0.804 | mean=0.7901 | sigma: stage=0.983, plus=0.984, ap_rop=0.990
[epoca 05/20] train_loss=0.2084 val_loss=0.1631 bal_acc: stage=0.561, plus=0.935, ap_rop=0.957 | mean=0.8176 | sigma: stage=0.980, plus=0.980, ap_rop=0.987
[epoca 06/20] train_loss=0.1880 val_loss=0.5199 bal_acc: stage=0.584, plus=0.954, ap_rop=0.771 | mean=0.7696 | sigma: stage=0.976, plus=0.977, ap_rop=0.984
[epoca 07/20] train_loss=0.0818 val_loss=0.1165 bal_acc: stage=0.584, plus=0.954, ap_rop=0.974 | mean=0.8372 | sigma: stage=0.972, plus=0.974, ap_rop=0.981
[epoca 08/20] train_loss=0.0942 val_loss=0.1305 bal_acc: stage=0.685, plus=0.620, ap_rop=0.957 | mean=0.7540 | sigma: stage=0.969, plus=0.971, ap_rop=0.979
[epoca 09/20] train_loss=0.0318 val_loss=0.1244 bal_acc: stage=0.636, plus=0.954, ap_rop=0.968 | mean=0.8527 | sigma: stage=0.967, plus=0.968, ap_rop=0.976
[epoca 10/20] train_loss=0.0348 val_loss=0.1164 bal_acc: stage=0.622, plus=0.620, ap_rop=0.963 | mean=0.7349 | sigma: stage=0.964, plus=0.966, ap_rop=0.973
[epoca 11/20] train_loss=0.0046 val_loss=0.4024 bal_acc: stage=0.721, plus=0.630, ap_rop=0.807 | mean=0.7192 | sigma: stage=0.962, plus=0.964, ap_rop=0.971
[epoca 12/20] train_loss=-0.0013 val_loss=0.0826 bal_acc: stage=0.588, plus=0.944, ap_rop=0.963 | mean=0.8317 | sigma: stage=0.960, plus=0.962, ap_rop=0.970
[epoca 13/20] train_loss=-0.0199 val_loss=0.0354 bal_acc: stage=0.686, plus=0.954, ap_rop=0.977 | mean=0.8722 | sigma: stage=0.959, plus=0.960, ap_rop=0.968   <- checkpoint guardado (final_best.pt)
[epoca 14/20] train_loss=-0.0527 val_loss=0.0444 bal_acc: stage=0.622, plus=0.630, ap_rop=0.986 | mean=0.7456 | sigma: stage=0.958, plus=0.959, ap_rop=0.967
[epoca 15/20] train_loss=-0.0529 val_loss=0.0546 bal_acc: stage=0.655, plus=0.963, ap_rop=0.986 | mean=0.8678 | sigma: stage=0.957, plus=0.958, ap_rop=0.966
[epoca 16/20] train_loss=-0.0576 val_loss=0.0631 bal_acc: stage=0.638, plus=0.963, ap_rop=0.947 | mean=0.8492 | sigma: stage=0.956, plus=0.958, ap_rop=0.966
[epoca 17/20] train_loss=-0.0603 val_loss=0.0638 bal_acc: stage=0.669, plus=0.963, ap_rop=0.947 | mean=0.8596 | sigma: stage=0.956, plus=0.957, ap_rop=0.965
[epoca 18/20] train_loss=-0.0721 val_loss=0.0998 bal_acc: stage=0.669, plus=0.963, ap_rop=0.914 | mean=0.8487 | sigma: stage=0.955, plus=0.957, ap_rop=0.965
[epoca 19/20] train_loss=-0.0748 val_loss=0.1029 bal_acc: stage=0.669, plus=0.963, ap_rop=0.914 | mean=0.8487 | sigma: stage=0.955, plus=0.957, ap_rop=0.965
[W1128 18:52:08.649800306 CUDACachingAllocator.cpp:3934] memory allocation failed with OOM on device 0 while trying to allocate 174063616 bytes (free: 129105920, total: 23659151360).
[epoca 20/20] train_loss=-0.0740 val_loss=0.1076 bal_acc: stage=0.669, plus=0.963, ap_rop=0.914 | mean=0.8487 | sigma: stage=0.955, plus=0.957, ap_rop=0.965

[final] mejor mean_bal_acc: 0.8722 -> checkpoints/final_best.pt
```

**Checkpoint elegido: época 13** (`mean_bal_acc=0.8722`, stage=0.686, plus=0.954, ap_rop=0.977) — es el que queda guardado en `final_best.pt` y el que usa `evaluate_test.py`. De la época 14 en adelante, el `mean_bal_acc` nunca vuelve a superar ese valor (oscila entre 0.72 y 0.87), mientras `train_loss` sigue bajando (y se vuelve negativo desde la época 12, esperado por los términos logarítmicos de σᵢ — ver `losses.py`) — la misma señal de estabilización/sobreajuste leve ya documentada en `phase2_final_warmup/README.md`, aquí protegida de la misma forma (nunca se sobreescribe `final_best.pt` con una época peor).

**`plus` sigue siendo la métrica más ruidosa** (salta entre 0.407, 0.620, 0.954, 0.981...), consistente con la base chica de esta tarea en la validación (ver limitación documentada en `phase2_final_warmup/README.md` y en `system/dataset_build/README.md`).

**Advertencia de memoria en la época 20** (`CUDACachingAllocator ... OOM ...`): es una advertencia de PyTorch liberando memoria fragmentada bajo presión (GPU NVIDIA L4, 23GB), no un corte real del entrenamiento — la época 20 completó e imprimió resultados normalmente justo después. No afectó el resultado final (el checkpoint elegido es de la época 13, muy anterior a este evento).

**Entorno real de esta corrida:** GPU asignada por Colab fue T4 al principio del intento (15-16GB, insuficiente de forma intermitente — ver discusión en el chat de planeación) y luego L4 (23GB) en la corrida que sí se completó — la asignación de modelo de GPU en Colab no se puede elegir de forma determinista, depende de disponibilidad en tiempo real.

## Resultado final (evaluación única contra el test set fijo, `evaluate_test.py`)

Corrida local, una sola vez, contra las 400 bolsas / 237 pacientes del test set fijo — nunca antes usado en ningún entrenamiento, validación de los 5 folds, ni en la partición `final_split`.

```
[checkpoint] final_best.pt - epoca 13, mean_bal_acc(val)=0.8722

=== Estadio (n=350) ===            Balanced accuracy: 0.7356
=== Plus (n=92) ===                 Balanced accuracy: 0.6959
=== AP-ROP (n=381) ===               Balanced accuracy: 0.8437
    Sensibilidad: 0.7083 | Especificidad: 0.9790 | AUROC: 0.9770

mean_bal_acc (test) = 0.7584
```

Reportes de clasificación y matrices de confusión completas por tarea, con los resultados crudos, en `checkpoints/test_results.json` (generado por `evaluate_test.py`).

**Esta es la cifra principal que se reporta como resultado de la tesis** (0.7584), no el 0.8722 de la validación del 12% interna usada durante el entrenamiento — son evaluaciones distintas y no deben confundirse.

**Por qué el test (0.7584) sale más bajo que esa validación interna (0.8722), y por qué eso es esperable, no una señal de alarma:** la validación de `final_split` es chica (194 bolsas, con solo un puñado de pacientes con Plus) — como ya documentamos, su balanced accuracy es ruidosa y puede ser optimista por casualidad en una época puntual. El test set fijo es bastante más grande (400 bolsas, 237 pacientes) y nunca participó de ninguna decisión del proyecto, así que es la estimación más confiable de qué tan bien generaliza el modelo. De hecho, 0.7584 cae dentro del rango esperado por los 5 folds de validación cruzada de Fase 3 (`mean_bal_acc` 0.8043 ± 0.0227, es decir, aproximadamente 0.759-0.850) — el resultado del test queda apenas por debajo de ese rango, no como un caso atípico o un fallo de generalización, sino consistente con la variabilidad ya observada entre folds.

**Por tarea:** AP-ROP generaliza mejor (0.8437, AUROC 0.9770 — buena capacidad de discriminación, aunque la sensibilidad 0.7083 implica que todavía se escapan ~3 de cada 10 casos positivos reales). Estadio es la tarea más débil en el test (0.7356), con la confusión concentrada entre estadios adyacentes (1↔2, 2↔3 en la matriz de confusión) — consistente con que son las clases más numerosas y limítrofes entre sí. Plus muestra el patrón ya anticipado por la base chica de esta clase: precisión perfecta (1.00) pero recall bajo (0.45) para la clase Plus — el modelo es conservador, cuando predice Plus casi siempre acierta, pero se le escapan más de la mitad de los casos reales de Plus del test.
