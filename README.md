# IMDB Sentiment Analysis (NLP) - Jupyter Notebook Pipeline

This Jupyter notebook implements a complete **Natural Language Processing (NLP)** pipeline for **binary sentiment classification** using the **IMDB 50K Movie Reviews** dataset. The goal is to classify each review as **positive** or **negative**, and demonstrate an end-to-end workflow including **data loading, EDA, preprocessing, model training, evaluation, unit tests, and a simple application-style inference demo**.

**Student:** Rion Recica  
**Course:** Natural Language Processing (NLP)  
**Dataset:** IMDB Dataset of 50K Movie Reviews (Kaggle: `lakshmi25npathi`)

## Notebook checklist (mapped to course requirements)

### 1) Data
- Dataset is downloaded directly from Kaggle via the Kaggle API (`kaggle.json` upload).
- CSV file loaded into a Pandas DataFrame.

### 2) Exploratory Data Analysis (EDA) + Visualizations
The notebook includes multiple EDA steps and plots, such as:
- **Class distribution** (positive vs negative)
- **Review length distribution** (token counts)
- **Word clouds** for each class
- **Most common words** per class
- **Bigrams** per class
- **Polarity distribution** (TextBlob)

These visualizations help explain dataset characteristics and guide preprocessing choices.

### 3) Preprocessing
The notebook includes:
- **Text cleaning** (HTML `<br />` removal, normalization)
- **Tokenization** (word-level regex tokenization)
- **Feature engineering** via **stopword filtering**
  - Uses NLTK stopwords + custom stopwords
  - Preserves negations (`not`, `no`, `nor`, `n't`) to avoid removing sentiment-critical signals
- **Train / validation / test split**
  - Stratified splitting to preserve class balance
  - Integrity checks ensure no overlap between splits
- **Vectorization**
  - Keras `Tokenizer` fit **only on TRAIN** to prevent **data leakage**
- **Padding**
  - Sequence length (`max_len`) computed from TRAIN only (95th percentile)

### 4) Unit Tests / Sanity Checks
The notebook includes assert-based unit tests for:
- preprocessing correctness (HTML removal, non-empty cleaned text)
- stopword logic (negations not removed)
- split integrity (no overlap + class ratio stability)
- vectorization/padding shape correctness
- evaluation output structure (confusion matrix and classification report keys)

### 5) Model
A deep learning sentiment classifier is trained:
- **Embedding layer**
- **Bidirectional LSTM (BiLSTM)**
- **Dropout** regularization
- **Dense layers** + **sigmoid** output for binary classification
- Training uses:
  - **EarlyStopping** (prevents overfitting)
  - **ModelCheckpoint** (saves best model by validation loss)

### 6) Evaluation
The notebook evaluates on the **TEST** split:
- Test loss / accuracy
- **Confusion matrix**
- **Classification report** (precision / recall / F1-score)

### 7) Application (Notebook-friendly)
- reloads saved artifacts (**model**, **tokenizer**, **metadata**, **stopwords**)
- exposes a `predict_sentiment(text)` function
- demonstrates predictions on example inputs


## Outputs / Artifacts saved by the notebook
After training, the notebook saves:
- `artifacts/model.keras`
- `artifacts/tokenizer.json`
- `artifacts/meta.json`
- `artifacts/stopwords.txt`

These enable reproducible inference without retraining.


## Notes

- **Negation preservation** is enforced so stopword filtering does not harm sentiment cues.
- EarlyStopping may stop training before all epochs if validation loss stops improving (expected behavior).
