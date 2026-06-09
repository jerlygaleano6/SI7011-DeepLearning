# Taller 3 – RNNs para Series de Tiempo
## Bike Sharing Demand Forecasting

---

## Objetivo

Construir un pipeline completo de deep learning para predecir la demanda horaria de bicicletas en Washington D.C. usando redes neuronales recurrentes (GRU). El problema se formula como regresión univariada: dado un historial de 24 horas, predecir la demanda en la hora siguiente.

**Dataset:** [Bike Sharing Demand](https://openml.org/search?type=data&status=active&id=44063) — 17,379 registros horarios (2011–2012)  
**Métrica:** Mean Absolute Error (MAE) en bikes/hora

---

## Parte 1 – Procesamiento de Datos (`part-1-data.ipynb`)

### 1.1 Exploración

El dataset contiene 11 features originales y el target `count` (demanda horaria). No hay valores nulos. La serie muestra:

- **Periodicidad diaria**: picos en horas de commute (7–9am, 5–7pm)
- **Periodicidad semanal**: perfiles distintos entre días laborales y fines de semana
- **No estacionariedad**: 2012 presenta mayor demanda que 2011

### 1.2 Feature Engineering

Se aplicaron tres tipos de transformaciones:

| Transformación | Features | Razón |
|---|---|---|
| **Encoding cíclico** | `hour_sin/cos`, `month_sin/cos` | Hora y mes son variables circulares — hora 23 y hora 0 son adyacentes |
| **One-hot encoding** | `season`, `year`, `holiday`, `workingday`, `weather` | Evita imponer relaciones ordinales artificiales |
| **Rolling statistics** | `mean/max/min` últimas 24h y 7 días | Proveen contexto de largo plazo más allá de la ventana de 24h de la RNN |

Los lags simples (`lagged_count_1h`, etc.) se excluyeron del feature set de la RNN porque son redundantes: la red ya ve esos valores directamente en la secuencia de entrada.

**Feature set final para RNN:** 28 features

### 1.3 Split Cronológico

| Split | Tamaño | Proporción |
|---|---|---|
| Train | 12,047 | 70% |
| Validation | 2,581 | 15% |
| Test | 2,582 | 15% |

> **Importante:** no se usa shuffle. En series de tiempo, el modelo debe entrenarse en el pasado y evaluarse en el futuro.

### 1.4 Normalización

Se aplica `StandardScaler` selectivamente:
- **Columnas numéricas** (temp, humidity, rolling stats): StandardScaler → media 0, varianza 1
- **Cíclicas** (sin/cos): ya están en [-1, 1], se dejan igual
- **One-hot**: ya están en {0, 1}, se dejan igual

### 1.5 Baselines

| Modelo | Val MAE | Test MAE |
|---|---|---|
| Naive (predict t = t-1) | 93.26 | 80.78 |
| HistGradientBoosting (sklearn) | 35.02 | 33.94 |

---

## Parte 2 – Modelado (`part-2-model.ipynb`)

### 2.1 Dataset Secuencial

Se implementó `TimeseriesDataset` (PyTorch `Dataset`) que construye ventanas deslizantes:

- `sequence_length = 24` → el modelo ve las últimas 24 horas
- `delay = 1` → predice la hora siguiente
- `sampling_rate = 1` → resolución horaria

Cada muestra tiene forma `(24, 28)` — 24 timesteps, 28 features — y un target escalar normalizado.

### 2.2 Arquitectura GRU

```
Input: (batch, 24, 28)
  → GRU(input=28, hidden=64, num_layers=2, dropout=0.2)
  → Último timestep: (batch, 64)
  → Linear(64, 1)
Output: (batch,) — demanda normalizada
```

**Parámetros totales:** 43,073

**¿Por qué GRU y no LSTM?**  
GRU usa 2 gates (reset y update) vs 3 en LSTM, lo que reduce parámetros y tiempo de entrenamiento manteniendo capacidad comparable para dependencias de mediano plazo.

### 2.3 Entrenamiento

| Hiperparámetro | Valor |
|---|---|
| Loss | MSELoss (gradientes suaves para backprop) |
| Optimizer | Adam (lr = 1e-3) |
| Scheduler | ReduceLROnPlateau (patience=5, factor=0.5) |
| Epochs | 100 |
| Batch size | 256 |

El target se normaliza antes del entrenamiento con la media y desviación del set de train (`mean=161.75`, `std=153.40`). Las predicciones se desnormalizan para calcular el MAE en unidades reales (bikes/hora).

Se guarda el checkpoint del mejor modelo según Val MAE (`best_model.pt`).

### 2.4 Curva de Entrenamiento

| Época | Train Loss | Val MAE |
|---|---|---|
| 10 | 0.0613 | 43.99 |
| 30 | 0.0395 | 33.96 |
| 50 | 0.0348 | 32.37 |
| 72 | — | **31.96** ← mejor |
| 100 | 0.0343 | 32.09 |

---

## Resultados Finales

| Modelo | Val MAE | Test MAE | Mejora vs Naive |
|---|---|---|---|
| Naive baseline | 93.26 | 80.78 | — |
| HistGradientBoosting | 35.02 | 33.94 | 58% |
| **GRU (nuestro modelo)** | **31.96** | **32.06** | **60%** |

El modelo GRU supera al baseline de sklearn en ambos splits, logrando un **Test MAE de 32.06 bikes/hora** — una reducción del 60% respecto al baseline naive y un 6% por encima del modelo de gradiente boosting con features manuales.

Esto demuestra que la GRU aprendió las dependencias temporales directamente desde las secuencias crudas, sin necesitar ingeniería de features explícita de lags.

---

## Conclusiones

1. **El encoding cíclico es esencial** para variables como hora y mes — tratarlas como enteros introduce discontinuidades artificiales.
2. **El split cronológico es obligatorio** en series de tiempo — el shuffle contaminaría el modelo con información del futuro.
3. **Las RNNs aprenden dependencias temporales automáticamente** — superaron al modelo sklearn que necesitaba lags manuales.
4. **MSE para entrenar, MAE para evaluar** — MSE tiene gradientes más estables para backpropagation; MAE es más interpretable como métrica de negocio.
