# 🐱 Arabic Sentiment Analysis — LABR Dataset

> Done with Love by Razan 💖

Sentiment analysis on Arabic book reviews using two approaches: Static NLP and Neural NLP.

---

## 📌 Overview

Sentiment classification on the **LABR** dataset — the largest Arabic book reviews dataset from Goodreads.

| | |
|---|---|
| **Dataset** | [mohamedadaly/labr](https://huggingface.co/datasets/mohamedadaly/labr) |
| **Task** | Multi-class Sentiment Classification (1★ → 5★) |
| **Language** | Arabic (MSA + Dialectal) |
| **Train** | 11,760 reviews |
| **Test** | 2,935 reviews |

---

## 🗂️ Repository Structure

```
arabic-sentiment-labr/
│
└── arabic_sentiment_labr_pytorch.ipynb   # Main notebook
```

---

## 🔬 Approaches

### Part 1 — Static NLP (TF-IDF)

| Model | Description |
|---|---|
| Naive Bayes | Fast baseline with Laplace smoothing |
| Logistic Regression | Multinomial with saga solver |
| Linear SVM | Best performer for text classification |

**Pipeline:**
```
Text → Arabic Preprocessing → TF-IDF (50K features, bigrams) → Classifier
```

### Part 2 — Neural NLP (PyTorch BiLSTM)

```
Text → encode() → Embedding(128d) → BiLSTM(128) → BiLSTM(64) → Dense → Softmax(5)
```

**Trainable parameters:** 4,277,637

---

## 🌐 Arabic Preprocessing

```python
strip_diacritics()   # Remove tashkeel
normalize_alef()     # أ إ آ → ا
normalize_hamza()    # Unify hamza variants
normalize_teh()      # ة → ه
strip_tatweel()      # كتاааب → كتاب
remove_non_arabic()  # Keep Arabic characters only
```

---

## ⚙️ Hyperparameters

```python
VOCAB_SIZE    = 30_000
MAX_LEN       = 200
EMBEDDING_DIM = 128
BATCH_SIZE    = 64
NUM_EPOCHS    = 15
LR            = 1e-3
NUM_CLASSES   = 5
```

---

## 🚀 Installation

```bash
git clone https://github.com/razangit5-pixel/arabic-sentiment-labr.git
cd arabic-sentiment-labr
pip install torch datasets pyarabic scikit-learn matplotlib seaborn
```

---

## 📊 Quick Start

```bash
jupyter notebook arabic_sentiment_labr_pytorch.ipynb
```

---

## 🔍 Inference

```python
predict("كتاب رائع جداً، أنصح بقراءته", use_nn=True)
# [BiLSTM] ⭐⭐⭐⭐⭐ (5/5) — confidence: 89%

predict("كتاب ممل ولم يعجبني أبداً", use_nn=False)
# [SVM] ⭐ (1/5)
```

---

## 📚 References

- [LABR: Large-scale Arabic Book Reviews Dataset (ACL 2013)](https://aclanthology.org/P13-2088/)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [pyarabic](https://pypi.org/project/pyarabic/)

---

## 👩‍💻 Author

**Razan** ([@razangit5-pixel](https://github.com/razangit5-pixel))  
NLP & AI Developer | Arabic-speaking tech community

---

## 📄 License

MIT License
