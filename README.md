# Turkish NLP Text Classification

End-to-end machine learning pipeline for Turkish text classification, with Turkish-specific preprocessing, TF-IDF feature extraction, and side-by-side comparison of multiple classifiers (Logistic Regression, SVM, Naive Bayes, Random Forest).

## Why Turkish-specific?

Generic NLP preprocessing breaks on Turkish. This pipeline handles the language's quirks explicitly:

- **Turkish-aware lowercasing** — `İ → i` and `I → ı` (Python's default `.lower()` gets this wrong)
- **Character normalization** — circumflex variants (`â`, `î`, `û`) mapped to base forms
- **Extended Turkish stopword list** — 80+ curated stopwords including question particles (`mi`, `mı`, `mu`, `mü`)
- **Social media noise removal** — URLs, mentions, hashtags stripped before tokenization

## Project structure

```
├── preprocessing.py    # TurkishTextPreprocessor: configurable cleaning pipeline
├── train.py            # Model training with TF-IDF features
├── evaluate.py         # Multi-model comparison and metrics
├── requirements.txt
```

## Quick start

```bash
pip install -r requirements.txt
```

```python
from preprocessing import TurkishTextPreprocessor

preprocessor = TurkishTextPreprocessor()
clean = preprocessor.transform("Merhaba dünya! Bu bir test cümlesidir.")
# → 'merhaba dünya test cümlesidir'
```

The preprocessor is fully configurable — stopword removal, number/punctuation stripping, character normalization, and minimum word length can each be toggled independently, and custom stopwords can be injected:

```python
preprocessor = TurkishTextPreprocessor(
    remove_stopwords=True,
    remove_numbers=False,
    min_word_length=3,
    custom_stopwords={"örnek", "misal"},
)
```

## Training and evaluation

```bash
python train.py      # trains all models on TF-IDF features
python evaluate.py   # prints per-model accuracy, precision, recall, F1
```

Models compared:

| Model | Notes |
|---|---|
| Logistic Regression | Strong baseline for sparse TF-IDF features |
| Linear SVM | Typically best performer on short-text classification |
| Multinomial Naive Bayes | Fast, competitive on well-separated classes |
| Random Forest | Included for comparison; weaker on high-dimensional sparse input |

<!-- TODO: Buraya kendi eval sonuçlarını ekle - evaluate.py çıktısından gerçek skorlarla küçük bir tablo çok iyi durur -->

## Requirements

Python 3.9+, scikit-learn, pandas, numpy (see `requirements.txt`).
