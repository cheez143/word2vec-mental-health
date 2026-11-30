# Word2Vec on the Mental Health Corpus

Exploring how mental-health-related terms (e.g. *depression*, *schizophrenia*, *ADHD*) relate to each other in language, using Word2Vec embeddings trained on ~28,000 online forum texts. The project covers the full pipeline: text preprocessing with spaCy, phrase detection and model training with gensim, similarity analysis, and t-SNE visualizations.

## Example output

t-SNE plots of the embedding space. The target word is shown in red, its nearest neighbours in blue and reference words in green. For *depression* the reference words are unrelated everyday words (cat, banana, ...); for *schizophrenia* and *ADHD* they are the neighbours ranked 11–20.

| Depression | Schizophrenia | ADHD |
|:---:|:---:|:---:|
| ![depression](results/figures/tsne_plot_depression.png) | ![schizophrenia](results/figures/tsne_plot_schizophrenia.png) | ![adhd](results/figures/tsne_plot_adhd.png) |

## Pipeline

1. **Cleaning** (spaCy, `en_core_web_sm`): remove missing values, keep only letters and apostrophes, lowercase, lemmatize, remove stopwords and the leftover contraction fragments `m`, `ve`, `s` and `ll` (from contractions like "I'm" or "I've"), drop very short texts (2 or fewer tokens) and duplicates.
2. **Phrase detection** (gensim `Phrases`): frequent word pairs are merged into one token, e.g. `mental_illness`.
3. **Training** (gensim `Word2Vec`): 300-dimensional vectors, trained for 30 epochs.
4. **Analysis**: nearest neighbours, cosine similarities and odd-one-out queries.
5. **Visualization**: PCA followed by t-SNE for selected words.

| Parameter | Value |
|---|---|
| Vector size | 300 |
| Context window | 5 |
| Minimum word count | 3 |
| Negative samples | 15 |
| Epochs | 30 |
| Worker threads | 1 (for reproducibility) |
| Random seed | 123 |
| Learning rate | 0.03 → 0.0007 |
| Frequent-word downsampling | off (`sample=0`) |
| Architecture | CBOW (gensim default) |
| Phrase min. count | 20 |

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

Tested with **Python 3.12** and **gensim 4.4.0**. Newer Python versions may fail to install gensim or spaCy because no prebuilt packages exist for them yet.

```bash
git clone https://github.com/cheez143/word2vec-mental-health.git
cd word2vec-mental-health

# Option A: uv (downloads Python 3.12 automatically)
uv venv --seed --python 3.12
source .venv/bin/activate

# Option B: standard venv (requires Python 3.12 to be installed)
# python3.12 -m venv .venv
# source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

The dataset is downloaded automatically via [kagglehub](https://github.com/Kaggle/kagglehub). Depending on your setup you may need to [configure Kaggle credentials](https://github.com/Kaggle/kagglehub#authenticate) first.

## Usage

```bash
PYTHONHASHSEED=0 python src/train_model.py   # cleans the data and trains the model -> models/word2vec_mh.model
python src/analyze_model.py    # prints similarity results and saves plots -> results/figures/
```

Everything runs on the CPU. On a typical laptop, cleaning takes about 1–2 minutes and training a few minutes (a single worker thread is used for reproducibility). spaCy also runs in a single process to keep memory use low.

Training is seeded (`seed=123`, one worker). Setting `PYTHONHASHSEED=0` additionally fixes Python's hash randomization, which gensim's documentation requires for identical results between runs. Results can still differ across gensim versions. The t-SNE plots use a fixed `random_state=0`.

## Data

This project uses the [Mental Health Corpus](https://www.kaggle.com/datasets/reihanenamdari/mental-health-corpus) by Reihan Enamdari on Kaggle (user-generated texts about anxiety, depression and other mental health topics). The dataset is licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). It was modified in this project by cleaning and preprocessing (see `src/train_model.py`). **The dataset is not included in this repository**; it is downloaded from Kaggle when you run the training script.

## Limitations and ethical note

- The corpus consists of texts written by people discussing mental health online. The embeddings reflect the language and biases of this data and of the communities it comes from.
- Cleaning is simple: it does not handle all contraction fragments or typos, which remain in the vocabulary.
- Word similarity in the model shows how words are used together, not medical relationships between conditions.
- t-SNE plots only preserve local neighbourhoods; distances and positions between far-apart points are not meaningful, and the layout depends on the chosen words and parameters.
- This project is for educational and research purposes only. It is **not** a diagnostic tool and must not be used to assess the mental health of individuals.

## Acknowledgements

- Dataset: Reihan Enamdari, [*Mental Health Corpus*](https://www.kaggle.com/datasets/reihanenamdari/mental-health-corpus), Kaggle, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- Method: the preprocessing, phrase detection and Word2Vec training pipeline, as well as the t-SNE visualization, are adapted from Pierre Megret's Kaggle notebook [*Gensim Word2Vec Tutorial*](https://www.kaggle.com/pierremegret/gensim-word2vec-tutorial). It was adapted here to a different dataset, with changed parameters, and with additional analysis.
- Libraries: [gensim](https://radimrehurek.com/gensim/), [spaCy](https://spacy.io/), [scikit-learn](https://scikit-learn.org/), [pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/), [matplotlib](https://matplotlib.org/), [seaborn](https://seaborn.pydata.org/), [kagglehub](https://github.com/Kaggle/kagglehub)

## License

Code released under the [MIT License](LICENSE). The dataset is not covered by this license; it remains under CC BY 4.0 (see above).
