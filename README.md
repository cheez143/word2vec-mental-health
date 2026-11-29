# Word2Vec on the Mental Health Corpus

Analysis of semantic relationships between mental-health-related terms (e.g. *depression*, *schizophrenia*, *ADHD*) using Word2Vec embeddings trained on a text corpus of online forum posts. Created as part of the proseminar "Machine Learning" at RWTH Aachen University (2025).

## What it does

1. **Preprocessing** (spaCy): lowercasing, removal of non-letter characters, lemmatization, stopword removal, deduplication.
2. **Phrase detection** (gensim `Phrases`): frequent word pairs are merged into bigrams, e.g. `mental_illness`.
3. **Training** (gensim `Word2Vec`): 300-dimensional skip-gram-style embeddings (see `src/train_model.py` for all hyperparameters).
4. **Analysis**: nearest neighbours, cosine similarities, odd-one-out queries.
5. **Visualization**: PCA + t-SNE plots of a target word, its nearest neighbours and reference words.

## Project structure

```
word2vec-mental-health/
├── src/
│   ├── train_model.py      # preprocessing + training, saves the model
│   ├── analyze_model.py    # similarity queries + t-SNE plots
│   └── visualization.py    # t-SNE plotting helper
├── models/                 # trained model (not tracked by git)
├── results/figures/        # generated plots
├── requirements.txt
├── LICENSE
└── README.md
```

## Setup

```bash
git clone https://github.com/cheez143/word2vec-mental-health.git
cd word2vec-mental-health

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

The dataset is downloaded automatically via [kagglehub](https://github.com/Kaggle/kagglehub). Depending on your setup you may need to [configure Kaggle credentials](https://github.com/Kaggle/kagglehub#authenticate) first.

## Usage

```bash
python src/train_model.py      # cleans the data and trains the model -> models/word2vec_mh.model
python src/analyze_model.py    # prints similarity results, saves plots -> results/figures/
```

## Data

This project uses the [Mental Health Corpus](https://www.kaggle.com/datasets/reihanenamdari/mental-health-corpus) by Reihan Enamdari on Kaggle (user-generated texts about anxiety, depression and other mental health topics). The dataset is licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). It was modified in this project by cleaning and preprocessing (see `src/train_model.py`): missing values and duplicates removed, lowercasing, lemmatization, stopword removal. **The dataset is not included in this repository**; it is downloaded from Kaggle when you run the training script.

## Limitations and ethical note

- The corpus consists of texts written by people discussing mental health online. Embeddings reflect the language and biases of this data and of the forum communities it comes from.
- This project is for educational and research purposes only. It is **not** a diagnostic tool and must not be used to assess the mental health of individuals.

## Acknowledgements

- Dataset: Reihan Enamdari, [*Mental Health Corpus*](https://www.kaggle.com/datasets/reihanenamdari/mental-health-corpus), Kaggle, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Method: the preprocessing, phrase detection and Word2Vec training pipeline, as well as the t-SNE visualization, are adapted from Pierre Megret's Kaggle notebook [*Gensim Word2Vec Tutorial*](https://www.kaggle.com/pierremegret/gensim-word2vec-tutorial). It was adapted here to a different dataset, with changed parameters, and with additional analysis.
- Libraries: [gensim](https://radimrehurek.com/gensim/), [spaCy](https://spacy.io/), [scikit-learn](https://scikit-learn.org/), pandas, matplotlib, seaborn

## License

Code released under the [MIT License](LICENSE). The dataset is not covered by this license; it remains under CC BY 4.0 (see above).
