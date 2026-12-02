# LinguaDetect | Short Text Language Detection

LinguaDetect is an academic NLP team project that identifies the language of short texts containing 1–15 words. It combines machine learning and dictionary-based methods, with an interactive Streamlit interface.

## Supported Languages

Turkish, Azerbaijani, English, German, Spanish and Portuguese.

## Methods

- Character and word n-grams with TF-IDF and Logistic Regression
- Calibrated Linear SVM for language prediction
- Dictionary-based analysis of short and shared expressions

## Results

**Character vs. word n-gram accuracy** (16,871 test samples):

| Text group | Character | Word |
|---|---:|---:|
| Overall | 96.55% | 91.41% |
| One word | 88.24% | 55.60% |
| Two words | 89.80% | 78.42% |

**SVM vs. hybrid accuracy** (16,886 test samples):

| Text group | SVM | Hybrid |
|---|---:|---:|
| Overall | 96.94% | 97.18% |
| 1–2 words | 90.44% | 91.25% |
| 3–15 words | 99.72% | 99.72% |

The final hybrid model achieved **97.06% Macro F1** overall. The experiments use separately filtered test sets; overlapping training and validation texts were excluded from test evaluation. Very short or shared expressions may remain ambiguous. Detailed results are in `results/`.

## Technologies

Python, scikit-learn, Streamlit, pandas, NumPy, joblib and wordfreq.

## Running the Application

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

Before launching, obtain or generate these local files (not included in this source-only repository):

- `models/kalibre_svm_modeli.pkl`
- `data/alti_dil_sozlugu.csv`
- `data/gelismis_kelime_sozlugu.csv`

Use the model's original scikit-learn version (1.9.1) and load only trusted model files.

## Data Sources

- [Mozilla Common Voice Text Language Identification](https://mozilladatacollective.com/datasets/cmj8ddapc02c8mb07l6wyr882) — text dataset (CC0-1.0); the raw dataset is not included.
- [wordfreq](https://github.com/rspeer/wordfreq) by Robyn Speer ([DOI](https://doi.org/10.5281/zenodo.7199437)) — word frequency data, subject to upstream [attribution and license terms](https://github.com/rspeer/wordfreq/blob/master/NOTICE.md). Azerbaijani frequencies are derived from Common Voice training texts.
