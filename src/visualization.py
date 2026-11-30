"""t-SNE visualization helper for Word2Vec models.

Adapted from the t-SNE plotting approach in Pierre Megret, "Gensim Word2Vec Tutorial":
https://www.kaggle.com/pierremegret/gensim-word2vec-tutorial
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

sns.set_style("darkgrid")


def tsnescatterplot(model, word, list_names, output_dir="."):
    """Plot a word (red), its most similar words (blue) and extra words (green).

    The figure is saved as <output_dir>/tsne_plot_<word>.png
    """
    # Collect words, colours and vectors
    word_labels = [word]
    color_list = ["red"]

    # Most similar words (blue)
    for wrd, _score in model.wv.most_similar([word]):
        word_labels.append(wrd)
        color_list.append("blue")

    # Extra words from the list (green)
    for wrd in list_names:
        word_labels.append(wrd)
        color_list.append("green")

    arrays = np.array([model.wv[w] for w in word_labels], dtype="f")
    n_points = len(word_labels)

    # Dimension reduction. The PCA size and t-SNE perplexity are capped by the
    # number of points so that the function also works for small word lists.
    n_components = min(19, n_points - 1, model.vector_size)
    perplexity = min(15, n_points - 1)
    reduc = PCA(n_components=n_components).fit_transform(arrays)
    Y = TSNE(n_components=2, random_state=0, perplexity=perplexity).fit_transform(reduc)

    # Data Frame for plotting
    df = pd.DataFrame({"x": Y[:, 0],
                       "y": Y[:, 1],
                       "words": word_labels,
                       "color": color_list})

    # Plotting
    fig, _ = plt.subplots()
    fig.set_size_inches(9, 9)

    p1 = sns.regplot(data=df, x="x", y="y", fit_reg=False, marker="o",
                     scatter_kws={"s": 40, "facecolors": df["color"]})

    for line in range(df.shape[0]):
        p1.text(df["x"][line], df["y"][line],
                "  " + df["words"][line].title(),
                horizontalalignment="left", verticalalignment="bottom",
                size="medium", color=df["color"][line], weight="normal"
                ).set_size(15)

    # Axis margins proportional to the spread of the points, so that tightly
    # clustered plots are not squeezed into a tiny corner of the figure.
    x_margin = 0.25 * (Y[:, 0].max() - Y[:, 0].min())
    y_margin = 0.25 * (Y[:, 1].max() - Y[:, 1].min())
    plt.xlim(Y[:, 0].min() - x_margin, Y[:, 0].max() + x_margin)
    plt.ylim(Y[:, 1].min() - y_margin, Y[:, 1].max() + y_margin)

    plt.title("t-SNE visualization for {}".format(word.title()))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / f"tsne_plot_{word}.png", dpi=300, bbox_inches="tight")
    plt.close()
