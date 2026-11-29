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
    # Initialize arrays and main word(s)
    arrays = np.empty((0, 300), dtype="f")
    word_labels = [word]
    color_list = ["red"]
    arrays = np.append(arrays, model.wv.__getitem__([word]), axis=0)

    # Add most similar words (blue)
    close_words = model.wv.most_similar([word])

    for wrd_score in close_words:
        wrd_vector = model.wv.__getitem__([wrd_score[0]])
        word_labels.append(wrd_score[0])
        color_list.append("blue")
        arrays = np.append(arrays, wrd_vector, axis=0)

    # Add other words from the list (green)
    for wrd in list_names:
        wrd_vector = model.wv.__getitem__([wrd])
        word_labels.append(wrd)
        color_list.append("green")
        arrays = np.append(arrays, wrd_vector, axis=0)

    # Dimension reduction
    reduc = PCA(n_components=19).fit_transform(arrays)
    np.set_printoptions(suppress=True)
    Y = TSNE(n_components=2, random_state=0, perplexity=15).fit_transform(reduc)

    # Data Frame for plotting
    df = pd.DataFrame({"x": [x for x in Y[:, 0]],
                       "y": [y for y in Y[:, 1]],
                       "words": word_labels,
                       "color": color_list})
    # Plotting
    fig, _ = plt.subplots()
    fig.set_size_inches(9, 9)

    p1 = sns.regplot(data=df, x="x", y="y", fit_reg=False, marker="o",
                     scatter_kws={"s": 40, "facecolors": df["color"]})

    for line in range(0, df.shape[0]):
        p1.text(df["x"][line], df["y"][line],
                "  " + df["words"][line].title(),
                horizontalalignment="left", verticalalignment="bottom",
                size="medium", color=df["color"][line], weight="normal"
                ).set_size(15)

    plt.xlim(Y[:, 0].min() - 50, Y[:, 0].max() + 50)
    plt.ylim(Y[:, 1].min() - 50, Y[:, 1].max() + 50)

    plt.title("t-SNE visualization for {}".format(word.title()))

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / f"tsne_plot_{word}.png", dpi=300, bbox_inches="tight")
    plt.close()
