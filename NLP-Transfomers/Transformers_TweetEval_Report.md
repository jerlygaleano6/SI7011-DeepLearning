# Taller 4 — Transformers para NLP: Clasificación de Emociones en Twitter

**Dataset:** TweetEval Emotion (`cardiffnlp/tweet_eval`, subconjunto `emotion`)  
**Tarea:** Clasificación multiclase de tweets en 4 emociones: *anger*, *joy*, *optimism*, *sadness*  
**Métrica principal:** F1 macro (por desbalance de clases)  
**Entorno:** Google Colab (GPU T4)

---

## 1. Datos y Tokenización (`part-1-data.ipynb`)

El dataset TweetEval Emotion contiene 3.257 tweets de entrenamiento, 374 de validación y 1.421 de test, etiquetados en cuatro clases emocionales. El primer paso fue un análisis exploratorio que reveló un desbalance de clases significativo: *anger* domina con 1.400 ejemplos mientras que *optimism* solo cuenta con 294, lo que hace que la accuracy sea una métrica engañosa y justifica el uso de F1 macro como métrica principal. En cuanto a longitud, la mayoría de los tweets tienen entre 10 y 25 palabras, con una mediana de aproximadamente 15-18, por lo que `MAX_LENGTH=128` cubre prácticamente la totalidad del dataset sin truncar información.

El análisis comparativo de tokenización mostró diferencias fundamentales entre los dos modelos considerados. DistilBERT, preentrenado en Wikipedia y BookCorpus, produce en promedio 25.5 tokens por tweet fragmentando hashtags (`#wtf` → `['#', 'w', '##tf']`), convirtiendo emojis en `[UNK]` y descomponiendo menciones en tokens separados. BERTweet, preentrenado en 850M tweets, produce 22.9 tokens promedio y reconoce estas estructuras como unidades semánticas: `#wtf` → `['#wtf']`, `@user` → `['@USER']`, y los emojis son parte nativa de su vocabulario.

---

## 2. Pipeline Compartido (`part-2-pipeline.ipynb`)

Para evitar repetición de código entre experimentos, se centralizaron todas las funciones utilitarias en un módulo reutilizable invocado mediante `%run part-2-pipeline.ipynb` al inicio de cada notebook de experimento.

Las funciones definidas son:

- **`compute_metrics`**: calcula F1 macro y accuracy a partir de los logits del modelo usando la librería `evaluate` de HuggingFace.
- **`make_tokenized_dataset`**: aplica un tokenizador dado sobre los tres splits del dataset con truncación a `MAX_LENGTH=128`.
- **`full_evaluation`**: genera el classification report completo y matrices de confusión (absoluta y normalizada) sobre el split de test.
- **`plot_training_curves`**: visualiza la training loss, las métricas de validación por época y el learning rate schedule.
- **`make_trainer`**: construye un `Trainer` de HuggingFace con configuración estándar: 5 épocas, batch size 32, weight decay 0.01, warmup del 10%, early stopping con paciencia 2, y fp16 activado automáticamente si hay GPU disponible.

---

## 3. Experimento A — DistilBERT Baseline (`part-3-distilbert.ipynb`)

**Modelo:** `distilbert-base-uncased` | **Parámetros:** 66.9M | **Learning rate:** 2e-5

DistilBERT es una versión destilada de BERT que conserva el 97% de su rendimiento usando solo el 40% de sus parámetros (6 capas en lugar de 12). Al cargarlo con `AutoModelForSequenceClassification`, se descarta la cabeza de *masked language modeling* y se inicializa aleatoriamente una nueva cabeza de clasificación de 4 clases, que aprende durante el fine-tuning.

El entrenamiento convergió en 5 épocas con early stopping activado en la época 4 (mejor F1 de validación: 0.740). Los resultados en test fueron:

| Clase | Precisión | Recall | F1 |
|---|---|---|---|
| anger | 0.862 | 0.837 | 0.849 |
| joy | 0.808 | 0.824 | 0.816 |
| optimism | 0.598 | 0.569 | 0.583 |
| sadness | 0.786 | 0.817 | 0.801 |
| **F1 macro** | | | **0.762** |

La clase *optimism* resultó la más difícil, con solo 0.583 de F1. La matriz de confusión muestra que el 19% de los tweets de *optimism* se clasifican erróneamente como *anger*, lo que refleja la dificultad del modelo para distinguir entre estas emociones en texto informal sin conocimiento del dominio Twitter.

---

## 4. Experimento B — BERTweet (`part-4-bertweet.ipynb`)

**Modelo:** `vinai/bertweet-base` | **Parámetros:** 134.9M | **Learning rate:** 2e-5

BERTweet tiene la misma arquitectura que BERT-base (12 capas, 768 dimensiones) pero fue preentrenado desde cero sobre 850M tweets en inglés, lo que le otorga un vocabulario nativo del lenguaje de Twitter. El tokenizador se carga con `normalization=True`, que normaliza URLs a `HTTPURL` y menciones a `@USER` replicando el preprocesamiento del preentrenamiento.

El entrenamiento convergió de forma más suave que DistilBERT, con el mejor modelo en la época 4 (F1 validación: 0.774). Los resultados en test:

| Clase | Precisión | Recall | F1 |
|---|---|---|---|
| anger | 0.875 | 0.878 | 0.877 |
| joy | 0.864 | 0.818 | 0.841 |
| optimism | 0.678 | 0.667 | 0.672 |
| sadness | 0.776 | 0.814 | 0.794 |
| **F1 macro** | | | **0.796** |

BERTweet supera a DistilBERT en todas las clases, con la mejora más pronunciada en *optimism* (+8.9 puntos F1). Esto confirma que el conocimiento del dominio adquirido durante el preentrenamiento en Twitter es especialmente valioso para las clases lingüísticamente más ambiguas.

El learning rate no requirió ajuste respecto a DistilBERT: ambos modelos son transformers de fine-tuning estándar y el rango 1e-5 a 5e-5 es apropiado en los dos casos. La diferencia de rendimiento proviene del conocimiento previo, no de la configuración de entrenamiento.

---

## 5. Experimento C — BERTweet + LoRA (`part-5-lora.ipynb`)

**Modelo:** `vinai/bertweet-base` + LoRA | **Parámetros entrenables:** 888.580 (0.65%) | **Learning rate:** 2e-4

LoRA (Low-Rank Adaptation) es una técnica de fine-tuning eficiente que congela los pesos originales del modelo e inyecta matrices de bajo rango en las proyecciones de atención. En lugar de actualizar la matriz de pesos completa $W \in \mathbb{R}^{d \times d}$, LoRA aprende dos matrices $A \in \mathbb{R}^{d \times r}$ y $B \in \mathbb{R}^{r \times d}$ con rango $r \ll d$, de forma que la actualización efectiva es $\Delta W = BA$.

La configuración utilizada fue `r=8`, `lora_alpha=16`, `lora_dropout=0.1`, aplicando los adaptadores sobre las proyecciones `query` y `value` de las 12 capas de BERTweet. La cabeza clasificadora se descongeló manualmente para entrenamiento completo. Dado que la gran mayoría de parámetros están congelados, se utilizó un learning rate 10 veces mayor (`2e-4`) y se desactivó fp16 para evitar conflictos con el grad scaler de PyTorch.

Los resultados en test:

| Clase | Precisión | Recall | F1 |
|---|---|---|---|
| anger | 0.858 | 0.898 | 0.877 |
| joy | 0.850 | 0.838 | 0.844 |
| optimism | 0.727 | 0.585 | 0.649 |
| sadness | 0.795 | 0.801 | 0.798 |
| **F1 macro** | | | **0.792** |

---

## 6. Comparación Final

| Modelo | F1 macro | Accuracy | Params entrenables | % del total |
|---|---|---|---|---|
| DistilBERT | 0.762 | 80.5% | 66.9M | 100% |
| BERTweet | 0.796 | 82.8% | 134.9M | 100% |
| BERTweet-LoRA | **0.792** | **83.0%** | **888K** | **0.65%** |

El resultado más relevante del taller es que BERTweet-LoRA alcanza prácticamente el mismo F1 que el fine-tuning completo de BERTweet (0.792 vs 0.796, diferencia de 0.4 puntos) entrenando únicamente el 0.65% de los parámetros. Esto demuestra que las matrices de bajo rango en las proyecciones de atención son suficientes para adaptar el conocimiento preentrenado a la tarea downstream, sin necesidad de actualizar todos los pesos del modelo.

Dos conclusiones generales emergen de la comparación: primero, el dominio del preentrenamiento importa más que el tamaño del modelo — BERTweet supera a DistilBERT a pesar de tener el doble de parámetros, pero la clave es que conoce el lenguaje de Twitter; segundo, LoRA ofrece una alternativa práctica al fine-tuning completo cuando los recursos computacionales o de memoria son limitados, con una pérdida de rendimiento mínima.

En los tres modelos, *optimism* fue consistentemente la clase más difícil (F1 entre 0.58 y 0.67), reflejo directo de su subrepresentación en el dataset (294 ejemplos de entrenamiento frente a 1.400 de *anger*) y de la mayor ambigüedad lingüística de esta emoción en el contexto de Twitter.

---

## 7. Deployment (`part-6-deployment.ipynb`)

El notebook de deployment implementa una API REST con FastAPI que expone cualquier modelo subido al HuggingFace Hub. La clase `Predictor` encapsula la lógica de inferencia: carga el modelo y el tokenizador desde el Hub, realiza la inferencia con `torch.inference_mode()` y devuelve las probabilidades de cada clase ordenadas por score.

Los endpoints disponibles son:

- `GET /health` — estado del servidor
- `GET /model` — información del modelo activo
- `POST /predict` — clasifica un tweet individual
- `POST /predict/batch` — clasifica hasta 64 tweets en un forward pass

El servidor se levanta con `uvicorn` y expone documentación interactiva automática en `/docs`. Para cambiar de modelo basta con reinstanciar el `Predictor` con un `HF_REPO` diferente sin reiniciar el servidor.

---

## Referencias

- Barbieri et al. (2020). *TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification*. EMNLP Findings.
- Nguyen et al. (2020). *BERTweet: A pre-trained language model for English Tweets*. EMNLP.
- Hu et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models*. ICLR.
- Sanh et al. (2019). *DistilBERT, a distilled version of BERT*. NeurIPS Workshop.
