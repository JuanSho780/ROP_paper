# Fase 2 Final — Calentamiento sobre la partición final (88/12)

Misma arquitectura y pipeline de datos que [`phase2_warmup/`](../phase2_warmup/) (MLP clínico + Cross-Attention por imagen + Attention Pooling + 3 cabezales, backbone visual congelado) — **una sola corrida**, sobre la partición `final_split` en vez de repetirse una vez por cada uno de los 5 folds del Group K-Fold clínico.

## Por qué existe esto, aparte de Fase 2

Los 5 folds de Fase 2/3 (`phase2_warmup/`, `phase3_finetune/`) sirvieron para **validar la arquitectura** — comparar su desempeño entre particiones distintas y confirmar que generaliza de forma estable (resultado: `mean_bal_acc` 0.8043 ± 0.0227 en Fase 3). No producen el modelo que se despliega.

Una vez fijada la arquitectura, se entrena **un único modelo final**. La idea original (README principal §2, paso 3) era entrenar ese modelo sobre el 100% de train+val combinado, sin ninguna validación interna. Se descartó en el chat de planeación por un motivo concreto: sin validación, no hay forma de hacer *early stopping* real, solo se puede adivinar un número fijo de épocas.

Tampoco se usa la misma proporción 80/20 que los folds de `group_kfold.py` — con esa proporción, el modelo final sería estadísticamente indistinguible de "un fold más", y no tendría sentido entrenarlo aparte (bastaría con quedarse con el mejor de los 5 checkpoints ya existentes). El punto de un entrenamiento final es usar **más datos de entrenamiento que cualquier fold individual**.

## La partición `final_split` (88/12)

Ver [`system/dataset_build/partition/split_final.py`](../../dataset_build/partition/split_final.py) para la implementación completa y su docstring de diseño. En resumen:

- Se agrupa por `patient_id_global` y se estratifica por la misma llave compuesta que `group_kfold.py` (fuente + cubeta de estadio + has_plus + has_ap_rop), con `StratifiedGroupKFold(n_splits=8)` — 1 de 8 ≈ 12.5% como validación, la aproximación más cercana a "88/12" que admite esa herramienta.
- Solo opera sobre `split=="train"` (el 80% no-test) — el test set fijo queda con `final_split=None`, nunca participa.
- Resultado real verificado sobre los datos del proyecto: 826 pacientes train / 119 val (12.6%). De las clases raras: `has_plus` queda en 27 train / **3** val; `has_ap_rop` en 70 train / 10 val.
- **Limitación conocida:** de las 19 categorías de estratificación sobre 945 pacientes, 3 tienen exactamente 1 paciente y 2 tienen exactamente 2 — `StratifiedGroupKFold` no puede repartirlas de forma perfectamente proporcional con `n_splits=8` (emite `UserWarning`, hace lo mejor posible). Afecta a una fracción mínima del pool (~7 pacientes), no invalida la partición.
- La validación de `plus` en este split queda con una base muy chica (3 pacientes) — es una limitación real del dataset (solo 30 pacientes con Plus/Pre-Plus en todo el pool no-test), no algo que la proporción pueda resolver del todo. La señal de `mean_bal_acc` combinada entre las 3 tareas sigue siendo razonable para decidir cuándo parar, aunque la de `plus` en particular puede ser ruidosa.

## Qué reutiliza, qué no

- **Reutiliza tal cual** (import directo, sin duplicar código): `dataset.py`, `model.py` y `losses.py` de `phase2_warmup/` — son idénticos, el único cambio real es *qué filas* se usan como train/val, no la arquitectura ni el pipeline de datos.
- **Reutiliza el caché de tokens** ya generado por `phase2_warmup/precompute_tokens.py` — ese script cachea por imagen (`dataset_origen.isin(["ROP-VL","FARFUM"])`), sin filtrar por fold ni por split, así que ya cubre el 100% de las imágenes que esta corrida necesita. No hace falta un `precompute_tokens.py` propio.
- **No reutiliza**: los checkpoints de los 5 folds (`phase2_warmup/checkpoints/fold{0-4}_best.pt`) — esos son el punto de partida de `phase3_finetune/` (por fold), no de esta corrida final.

## Checkpoints y resumibilidad

- `checkpoints/final_best.pt` — el de mejor `mean_bal_acc` sobre la validación (12.6%), con `norm_stats`/`class_weights` incluidos. Es el que consume `phase3_final_finetune/` como warm-start.
- `checkpoints/final_last.pt` — estado completo de la última época completada (modelo, optimizador, scheduler, scaler, `best_mean_bal_acc` hasta ese punto). Si la corrida se interrumpe, volver a correr `train.py` retoma desde la siguiente época en vez de reentrenar desde cero — distinto al mecanismo de los folds (que se saltan folds completos ya terminados; acá, al ser una sola corrida larga, se retoma a nivel de época).

## Hiperparámetros

Idénticos a cada fold de Fase 2 (`BATCH_SIZE=16`, `EPOCHS=30`, AdamW con un único LR=1e-4, weight decay 1e-4, `CosineAnnealingLR`) — no hay motivo para cambiarlos, la arquitectura y el pipeline de datos son los mismos, solo cambia qué pacientes caen en train/val.

## Resultados (corrida real)

```
[final] train bags: 1108 | val bags: 161
...
[epoca 05/30] bal_acc: stage=0.596, plus=1.000, ap_rop=0.864 | mean=0.8200   <- checkpoint guardado
[epoca 08/30] bal_acc: stage=0.650, plus=0.889, ap_rop=0.836 | mean=0.7915
[epoca 15/30] bal_acc: stage=0.642, plus=0.889, ap_rop=0.839 | mean=0.7901
...
[final] mejor mean_bal_acc: 0.8200
```

A partir de la época ~15, el `train_loss` sigue bajando (0.30 → 0.17 hacia la época 30) mientras el `val_loss` sube (1.16 → 1.49) y `mean_bal_acc` se estabiliza más bajo (~0.76-0.77) — la señal de sobreajuste que el diseño de este módulo buscaba poder detectar (ver "Por qué existe esto"). El checkpoint de mejor validación (época 5, no la 30) protege contra quedarse con un modelo sobreajustado.

**Limitación real detectada en esta corrida (no solo teórica, como en el README de `split_final.py`):** la época elegida (5) gana principalmente por `plus=1.000` — acertar los 3 pacientes con Plus/Pre-Plus que hay en esta validación. Con una base tan chica, esa métrica es ruidosa de una época a otra (salta entre 1.000, 0.889, 0.667, 0.556, 0.444 en el mismo entrenamiento) — "1.000" no significa necesariamente que esa época sea la mejor en un sentido profundo, sino que tuvo un resultado favorable en una métrica con muy pocos casos. No invalida la selección (es el mismo criterio ya usado en los 5 folds de validación cruzada), pero se documenta honestamente como una limitación real del tamaño de esta partición, consistente con lo ya anticipado antes de correrla.
