<div align="center">

# 🎭 Emotion Detection from Text

**An end-to-end NLP project that classifies English sentences into six emotions, with a live Streamlit web app.**

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)
![Accuracy](https://img.shields.io/badge/Test%20Accuracy-88.6%25-brightgreen)
![License](https://img.shields.io/badge/License-MIT-green)

[Overview](#-overview) · [Results](#-results) · [Quick Start](#-quick-start) · [Web App](#-streamlit-web-app) · [Roadmap](#-roadmap)

</div>

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Pipeline Architecture](#-pipeline-architecture)
- [Preprocessing](#-preprocessing)
- [Model Training & Comparison](#-model-training--comparison)
- [Results](#-results)
- [Saved Artifacts](#-saved-artifacts)
- [Streamlit Web App](#-streamlit-web-app)
- [Quick Start](#-quick-start)
- [Repository Structure](#-repository-structure)
- [Key Learnings](#-key-learnings)
- [Limitations](#-limitations)
- [Roadmap](#-roadmap)
- [Troubleshooting](#-troubleshooting)
- [Contributing](#-contributing)
- [License](#-license)
- [Acknowledgements](#-acknowledgements)
- [Author](#-author)

---

## 📌 Overview

Understanding the emotion behind a piece of text is useful for customer-feedback analysis, mental-health tools, chatbots, and social-media monitoring. This project builds a complete classical-NLP pipeline that reads a sentence and predicts one of six emotions: **sadness, anger, love, surprise, fear, joy**.

**What this repository covers:**

- Text cleaning and label encoding
- Bag-of-Words and TF-IDF feature extraction
- Comparison of 7 modelling approaches (Naive Bayes, Logistic Regression, Random Forest, tuned and stacked models)
- 5-fold stratified cross-validation and `GridSearchCV` hyperparameter tuning
- Automatic selection of the best model (a **stacking ensemble**, 88.6% test accuracy)
- Model persistence with `pickle`
- A Streamlit frontend for real-time predictions

---

## 🗂️ Dataset

| Property | Value |
|---|---|
| File | `train.txt` (format: `text;emotion`, one sample per line) |
| Samples | 16,000 labelled English sentences |
| Classes | 6 (sadness, anger, love, surprise, fear, joy) |
| Missing values | None |
| Split used | 80% train (12,800) / 20% test (3,200), **stratified** |

### Class Distribution

The data is imbalanced: *joy* and *sadness* make up about 63% of samples, while *surprise* has only 572. This is why a stratified split and per-class metrics (not accuracy alone) matter.

![Class Distribution](./screenshots/class_distribution.png)

---

## 🧱 Pipeline Architecture

```mermaid
flowchart LR
    A[Raw text] --> B[Cleaning<br/>lowercase · punctuation · non-ASCII · whitespace]
    B --> C[CountVectorizer<br/>Bag-of-Words]
    C --> D1[Logistic Regression]
    C --> D2[Multinomial Naive Bayes]
    D1 --> E[Meta-learner<br/>Logistic Regression]
    D2 --> E
    E --> F[Predicted emotion]
    F --> G[Streamlit UI]
```

The vectorizer lives **inside** the model pipelines, so one pickle file contains everything needed to go from raw text to a prediction.

---

## ⚙️ Preprocessing

1. **Lowercasing** all text
2. **Punctuation removal** using `str.translate`
3. **Non-ASCII / emoji removal**
4. **Whitespace normalisation** (collapse repeated spaces, strip ends)
5. **Label encoding**: `{sadness: 0, anger: 1, love: 2, surprise: 3, fear: 4, joy: 5}`
6. **Stratified 80/20 split** with `random_state=42`

> **Why no stop-word removal?** In emotion detection, small words carry meaning: *"i am not happy"* and *"i am happy"* are opposites. Removing words like *not*, *no*, *very* or *i* removes real signal, so they are deliberately kept.

---

## 🤖 Model Training & Comparison

Every approach was trained on the same split. Cross-validation uses 5-fold `StratifiedKFold`.

| Model | Features | Test Accuracy |
|---|---|---|
| Multinomial Naive Bayes | TF-IDF | 62.56% |
| Multinomial Naive Bayes | Bag-of-Words | 73.25% |
| Logistic Regression | TF-IDF | 83.13% |
| Random Forest (100 trees) | Bag-of-Words | 86.56% |
| Logistic Regression | Bag-of-Words | 88.25% |
| Logistic Regression (`GridSearchCV`) | Bag-of-Words | 88.28% |
| **Stacking (LR + NB → LR meta-learner)** | **Bag-of-Words** | **88.63%** |

![Model Comparison](./screenshots/model_comparison.png)

**Cross-validation (training data):**

| Model | Mean CV Accuracy |
|---|---|
| Logistic Regression | 87.82% |
| Multinomial Naive Bayes | 72.59% |
| Logistic Regression (tuned) | 88.02% |

**Best `GridSearchCV` parameters:** `max_features=5000`, `ngram_range=(1, 1)`, `C=1`, `solver='lbfgs'` (18 candidates × 5 folds = 90 fits).

---

## 🏆 Results

### Final model: Stacking Classifier

| Base learners | Meta-learner | Internal CV |
|---|---|---|
| Logistic Regression + Multinomial Naive Bayes (both on Bag-of-Words) | Logistic Regression | 5-fold |

**Test accuracy: 88.63%** (3,200 held-out samples)

```
              precision    recall  f1-score   support

     sadness       0.92      0.93      0.92       933
       anger       0.88      0.84      0.86       432
        love       0.83      0.72      0.77       261
    surprise       0.85      0.72      0.78       115
        fear       0.87      0.86      0.87       387
         joy       0.88      0.94      0.91      1072

    accuracy                           0.89      3200
   macro avg       0.87      0.83      0.85      3200
weighted avg       0.89      0.89      0.88      3200
```

### Confusion Matrix

![Confusion Matrix](./screenshots/confusion_matrix.png)

### Error Analysis

- **Love → Joy (26% of *love* samples).** The two emotions share positive vocabulary, so *love* is often absorbed by the much larger *joy* class.
- **Surprise → Fear (15% of *surprise* samples).** Both are high-arousal emotions that use similar words ("shocked", "overwhelmed").
- **Weakest classes:** *love* (F1 0.77) and *surprise* (F1 0.78), which are also the smallest classes. This is a data-size issue, not a bug.
- **Strongest classes:** *sadness* (F1 0.92) and *joy* (F1 0.91), the two largest classes.

---

## 💾 Saved Artifacts

Both files are produced by the last cell of the notebook and loaded directly by the Streamlit app.

| File | Purpose |
|---|---|
| `emotion_model.pkl` | Trained stacking pipeline (vectorizers + classifiers together) |
| `label_map.pkl` | Dictionary mapping class numbers back to emotion names, e.g. `{0: 'sadness', ...}` |

**Save**

```python
import pickle

num_emo = {v: k for k, v in emo_num.items()}

with open("emotion_model.pkl", "wb") as f:
    pickle.dump(stack_model, f)

with open("label_map.pkl", "wb") as f:
    pickle.dump(num_emo, f)
```

**Load and predict**

```python
import pickle

with open("emotion_model.pkl", "rb") as f:
    model = pickle.load(f)
with open("label_map.pkl", "rb") as f:
    label_map = pickle.load(f)

pred = model.predict(["i feel so happy and grateful today"])[0]
print(label_map[int(pred)])   # -> joy
```

> ⚠️ **Security & compatibility:** only load `.pkl` files you created yourself (pickle can execute code when loaded). Load them with the same scikit-learn version used for training; if you see a version warning, re-run the notebook's final cell to regenerate both files.

---

## 🖥️ Streamlit Web App

`app.py` provides a simple UI for real-time predictions.

![App Demo](./screenshots/app_demo.png)

**Features**

- Free-text input box
- One-click **Predict emotion** button
- Predicted emotion with an emoji
- Approximate confidence bars for all six emotions
- Model files cached with `st.cache_resource` so they load only once

**On submit:** raw text → lowercased → `emotion_model.pkl` → class number → `label_map.pkl` → emotion name.

---

## 🚀 Quick Start

### Prerequisites

- Python 3.9 or newer
- `git`

### 1. Clone the repository

```bash
git clone https://github.com/VISHALGUPTA2507/emotion-detection-nlp.git
cd emotion-detection-nlp
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

To run the notebook as well:

```bash
pip install pandas matplotlib seaborn jupyter
```

### 4. Run the app

```bash
python -m streamlit run app.py
```

The app opens at **http://localhost:8501**. Press `Ctrl + C` in the terminal to stop it.

### 5. Re-train the model (optional)

Open `emotion_prediction_nlp.ipynb` in Jupyter and run all cells. The last cell regenerates `emotion_model.pkl` and `label_map.pkl`.

---

## 📁 Repository Structure

```
emotion-detection-nlp/
├── app.py                          # Streamlit prediction app
├── emotion_prediction_nlp.ipynb    # Preprocessing, training, tuning, comparison, export
├── train.txt                       # Dataset (text;emotion)
├── emotion_model.pkl               # Saved stacking pipeline
├── label_map.pkl                   # Saved class-number → emotion mapping
├── requirements.txt                # Python dependencies
├── screenshots/                    # Images used in this README
│   ├── class_distribution.png
│   ├── model_comparison.png
│   ├── confusion_matrix.png
│   └── app_demo.png
├── .gitignore
├── LICENSE
└── README.md
```

---

## 🧠 Key Learnings

- **Preprocessing can make or break a model.** A single inverted stop-word condition once dropped accuracy from ~88% to ~36%. Always inspect data *after* each cleaning step.
- **More preprocessing is not always better.** Stop-word removal hurts emotion detection because negations and intensifiers carry meaning.
- **TF-IDF is not automatically better than Bag-of-Words.** On this dataset Bag-of-Words won for both Naive Bayes and Logistic Regression.
- **Accuracy alone hides problems.** Naive Bayes scored 73% accuracy but only 4% recall on *surprise*; per-class metrics exposed it.
- **Put the vectorizer inside the pipeline.** It prevents train/serve mismatch and reduces deployment to two files.
- **Ensembles give small, real gains.** Stacking beat the best single model by about 0.3 percentage points.

---

## ⚠️ Limitations

- Trained on short, English, social-media-style sentences; long or formal text may be predicted less reliably.
- Each sentence receives exactly one emotion, although real text can express several.
- *Love* and *surprise* are the weakest classes because of limited samples.
- Bag-of-Words ignores word order and deeper context (e.g. sarcasm).
- Model comparison and selection used the same 20% test split. For a fully unbiased estimate, evaluate the final model on a separate untouched test set.
- The confidence bars are approximate and are not calibrated probabilities.

---

## 🛣️ Roadmap

- [ ] Deploy the app on **Streamlit Community Cloud** and add a live-demo badge
- [ ] Fine-tune a transformer (e.g. `distilbert-base-uncased`) on a GPU, with an expected accuracy in the low 90s
- [ ] Evaluate on a separate validation/test set for an unbiased final score
- [ ] Handle class imbalance (`class_weight`, oversampling, or more *love* / *surprise* data)
- [ ] Add model explainability with **LIME** or **SHAP** (show which words drove a prediction)
- [ ] Add calibrated probabilities (`CalibratedClassifierCV`)
- [ ] Support multi-label emotions
- [ ] Expose the model through a **FastAPI** endpoint
- [ ] Add unit tests and a **GitHub Actions** CI workflow
- [ ] Containerise with **Docker**

---

## 🛠️ Troubleshooting

| Problem | Fix |
|---|---|
| `File does not exist: app.py` | Run the command from the folder that contains `app.py` |
| `FileNotFoundError: emotion_model.pkl` | Run the notebook's final cell, or place both `.pkl` files next to `app.py` |
| `ModuleNotFoundError` | Activate the virtual environment, then `pip install -r requirements.txt` |
| Yellow import warnings in VS Code | `Ctrl+Shift+P` → **Python: Select Interpreter** → choose the `venv` interpreter |
| scikit-learn version warning on load | Regenerate the pickle files in your own environment |
| `streamlit is not recognized` | Use `python -m streamlit run app.py` |
| Port already in use | `python -m streamlit run app.py --server.port 8502` |

---

## 🤝 Contributing

Contributions, issues and feature requests are welcome.

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m "Add your feature"`
4. Push the branch: `git push origin feature/your-feature`
5. Open a Pull Request

---

## 📄 License

This project is licensed under the **MIT License**. See the [LICENSE](./LICENSE) file for details.

---

## 🙏 Acknowledgements

- Dataset: the *Emotions dataset for NLP* (16,000 labelled training sentences), which derives from the CARER emotion dataset: Saravia et al., *"CARER: Contextualized Affect Representations for Emotion Recognition"*, EMNLP 2018.
- Built with [scikit-learn](https://scikit-learn.org/), [pandas](https://pandas.pydata.org/), [Streamlit](https://streamlit.io/), [Matplotlib](https://matplotlib.org/) and [Seaborn](https://seaborn.pydata.org/).

---

## 👤 Author

**Potta Vishalgupta**

[GitHub](https://github.com/VISHALGUPTA2507) · [LinkedIn](https://linkedin.com/in/vishalgupta-potta-414723329)

---

<div align="center">

⭐ If you found this project useful, please consider giving it a star.

</div>
