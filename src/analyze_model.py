"""Explore the trained Word2Vec model and create t-SNE plots.

Usage (from the repository root, after running train_model.py):
    python src/analyze_model.py

Output:
    results/figures/tsne_plot_<word>.png
"""
from pathlib import Path

from gensim.models import Word2Vec

from visualization import tsnescatterplot

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "word2vec_mh.model"
FIGURES_DIR = ROOT / "results" / "figures"


def main():
    # Load trained model
    w2v_model = Word2Vec.load(str(MODEL_PATH))

    # Most similar words
    print(w2v_model.wv.most_similar(positive=["depression"]))
    print(w2v_model.wv.most_similar(positive=["schizophrenia"]))
    print(w2v_model.wv.most_similar(positive=["adhd"]))

    # Similarity check
    print(w2v_model.wv.similarity("mental_illness", "depression"))
    print(w2v_model.wv.similarity("anorexia", "bulimia"))
    print(w2v_model.wv.similarity("adhd", "schizophrenia"))

    # Choose most unrelated word
    print(w2v_model.wv.doesnt_match(["anorexia", "bulimia", "adhd"]))
    print(w2v_model.wv.doesnt_match(["depression", "mental_illness", "schizophrenia"]))
    print(w2v_model.wv.doesnt_match(["dissociative_disorder", "psychopathy", "bipolar_disorder"]))

    # Visualization of the results
    # Depression: unrelated everyday words as reference (green)
    tsnescatterplot(w2v_model, "depression",
                    ["cat", "banana", "apple", "dog", "see", "grass", "tree", "party"],
                    FIGURES_DIR)
    # Schizophrenia and ADHD: neighbours ranked 11-20 as reference (green)
    for target in ("schizophrenia", "adhd"):
        farther_neighbours = [w for w, _ in w2v_model.wv.most_similar(positive=[target], topn=20)][10:]
        tsnescatterplot(w2v_model, target, farther_neighbours, FIGURES_DIR)


if __name__ == "__main__":
    main()
