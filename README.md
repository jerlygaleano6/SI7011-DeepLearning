# SI7011-DeepLearning

# Deep Learning — Talleres Prácticos

Implementaciones desde cero de los principales paradigmas de deep learning, desarrolladas como parte del curso SI7011. Cada taller construye un pipeline completo de datos, modelo, entrenamiento y evaluación sobre un dataset real.

## Talleres

### Taller 1 — MLP en PyTorch
**Tarea:** Clasificación de imágenes (6 clases) | **Dataset:** [Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) | **Entorno:** Kaggle

Implementación de una red neuronal densa (MLP) desde cero en PyTorch. Cubre la construcción del pipeline de datos con `ImageFolder`, la definición del modelo con `nn.Sequential`, el bucle de entrenamiento manual con `CrossEntropyLoss` y `SGD`, y la evaluación sobre test.

**Resultado:** 53% accuracy en test (10 épocas, imagen 150×150 en escala de grises → 22.500 features)

---

### Taller 2 — CNN
**Tarea:** Clasificación de imágenes (200 clases) | **Dataset:** [Tiny ImageNet](https://www.kaggle.com/datasets/akash2sharma/tiny-imagenet) | **Entorno:** Jupyter local

Implementación de una red convolucional con `nn.Module`. Arquitectura de 3 bloques convolucionales (Conv2d → BatchNorm → ReLU → MaxPool) seguidos de un clasificador denso con Dropout. Introducción a BatchNorm, MaxPooling y feature maps.

**Resultado:** 0.4% accuracy en CPU (3 épocas) — tarea de 200 clases requiere GPU para resultados competitivos.

---

### Taller 3 — RNN para Series de Tiempo
**Tarea:** Regresión de demanda de bicicletas | **Dataset:** [Bike Sharing Demand](https://www.kaggle.com/competitions/bike-sharing-demand) | **Entorno:** Google Colab

Pipeline completo de series temporales con ventanas deslizantes. Ingeniería de features con codificación cíclica (hora, día, mes), normalización y creación de secuencias. Modelo GRU de 2 capas con dropout, entrenado con `ReduceLROnPlateau` y guardado del mejor checkpoint.

| Modelo | MAE test |
|---|---|
| Baseline naive | 80.78 |
| Baseline sklearn | 33.94 |
| **GRU (este taller)** | **32.06** |

---

### Taller 4 — Transformers para NLP
**Tarea:** Clasificación de emociones en tweets (4 clases) | **Dataset:** [TweetEval Emotion](https://huggingface.co/datasets/cardiffnlp/tweet_eval) | **Entorno:** Google Colab

Comparación de tres estrategias de fine-tuning sobre modelos transformer preentrenados. Incluye análisis comparativo de tokenización, pipeline centralizado con HuggingFace Trainer, y deployment con FastAPI.

| Modelo | F1 macro | Params entrenables |
|---|---|---|
| DistilBERT | 0.762 | 66.9M (100%) |
| BERTweet | 0.796 | 134.9M (100%) |
| **BERTweet-LoRA** | **0.792** | **888K (0.65%)** |

---

## Stack tecnológico

- **Framework:** PyTorch, HuggingFace Transformers, PEFT
- **Datos:** torchvision, HuggingFace Datasets, kagglehub
- **Entrenamiento:** HuggingFace Trainer, ReduceLROnPlateau
- **Evaluación:** scikit-learn, evaluate (F1, accuracy, MAE)
- **Deployment:** FastAPI, uvicorn

## Requisitos

```bash
pip install torch torchvision transformers[torch] accelerate>=1.1.0 peft \
            datasets evaluate scikit-learn matplotlib seaborn fastapi uvicorn kagglehub
```

Talleres 3 y 4 requieren **GPU** para tiempos de entrenamiento razonables. Se recomienda Google Colab con runtime T4.
