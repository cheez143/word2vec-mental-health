"""Preprocess the Mental Health Corpus and train a Word2Vec model.

The pipeline (spaCy cleaning, Phrases/Phraser, Word2Vec training) is adapted from
Pierre Megret, "Gensim Word2Vec Tutorial":
https://www.kaggle.com/pierremegret/gensim-word2vec-tutorial

Usage (from the repository root):
    python src/train_model.py

Output:
    models/word2vec_mh.model
"""
import logging
import re
from collections import defaultdict
from pathlib import Path
from time import time

import kagglehub as kh
import pandas as pd
import spacy
from gensim.models import Word2Vec
from gensim.models.phrases import Phrases, Phraser

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "word2vec_mh.model"

# For status-checking:
logging.basicConfig(format="%(levelname)s - %(asctime)s: %(message)s",
                    datefmt="%H:%M:%S:", level=logging.INFO)


def cleaning(doc):
    """Lemmatize and remove stopwords; drop texts with 2 or fewer tokens.

    The leftover tokens "m", "ve", "s" and "ll" (from contractions like "I'm") are removed as well.
    """
    txt = [token.lemma_ for token in doc if not token.is_stop and token.lemma_ not in {"m", "ve", "s", "ll"}]
    if len(txt) > 2:
        return " ".join(txt)


def main():
    # Download dataset and create Pandas Data Frame
    mh_path = kh.dataset_download("reihanenamdari/mental-health-corpus")
    mh_df = pd.read_csv(mh_path + "/mental_health.csv")

    print(mh_df.shape)
    print(mh_df.head())
    print(mh_df.isnull().sum())

    # 1. Preprocessing
    # 1.1 Clean missing values (NaNs) and assign indices correctly
    mh_df = mh_df.dropna().reset_index(drop=True)
    print(mh_df.isnull().sum())

    # 1.2 Load pre-trained English model, disable NER and dependency parsing
    nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])

    # 1.3 Pre-cleaning generator (keep only letters and apostrophes)
    pre_cleaning = (re.sub("[^A-Za-z']+", " ", str(row)).lower()
                    for row in mh_df["text"])

    # 1.4 Clean and store cleaned data
    # Run spaCy in one process. n_process=-1 starts a worker per CPU and
    # can exhaust RAM before training begins on small/local machines.
    t = time()
    txt = [cleaning(doc) for doc in nlp.pipe(pre_cleaning, batch_size=5000, n_process=1)]
    print("Time to clean up everything: {} mins".format(round((time() - t) / 60, 2)))

    mh_clean = pd.DataFrame({"clean": txt})
    mh_clean = mh_clean.dropna().drop_duplicates()
    print(mh_clean.shape)
    print(mh_clean.sample(5))

    # 1.5 Tokenize cleaned data
    tokenized = [row.split() for row in mh_clean["clean"]]

    # 1.6 Detect common two-word phrases
    phrases = Phrases(tokenized, min_count=20, progress_per=10000)
    bigram = Phraser(phrases)
    sentences = bigram[tokenized]
    del phrases, bigram, tokenized

    # Check word frequency
    word_freq = defaultdict(int)
    for tokens in sentences:
        for word in tokens:
            word_freq[word] += 1
    print("Vocabulary size (before min_count):", len(word_freq))
    print("Most frequent words:", sorted(word_freq, key=word_freq.get, reverse=True)[:10])

    # 2. Training
    # 2.1 Initialize Word2Vec model
    # seed + a single worker thread make training reproducible. For identical results
    # between runs, also start the script with PYTHONHASHSEED=0 (see README).
    w2v_model = Word2Vec(min_count=3, window=5, vector_size=300, sample=0,
                         alpha=0.03, min_alpha=0.0007, negative=15, workers=1, seed=123)

    # 2.2 Build vocabulary
    t = time()
    w2v_model.build_vocab(sentences, progress_per=10000)
    print("Time to build vocab: {} mins".format(round((time() - t) / 60, 2)))

    # 2.3 Training
    t = time()
    w2v_model.train(sentences, total_examples=w2v_model.corpus_count,
                    epochs=30, report_delay=1)
    print("Time to train the model: {} mins".format(round((time() - t) / 60, 2)))

    # 2.4 Save trained model
    MODEL_PATH.parent.mkdir(exist_ok=True)
    w2v_model.save(str(MODEL_PATH))
    print("Model saved to", MODEL_PATH)


if __name__ == "__main__":  # Script entry point
    main()
