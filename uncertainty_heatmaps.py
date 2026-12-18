"""
draws MC dropout uncertainty over whole test slides.

Each patch is placed at its position on the slide (xini, yini in its file name).
For every chosen slide it saves two figures:
    heatmap_<slide>.pdf : true grade, predicted grade, entropy and MI as coloured squares
    tissue_<slide>.pdf  : the real patch images stitched together, plain and with an
                          entropy overlay (red outline = wrong prediction)

    python uncertainty_heatmaps.py results/mc_dropout.csv --n-slides 3
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Rectangle
from PIL import Image

from dataset import get_data_root
from results_io import CLASS_NAMES, load_results

GRADE_COLORS = ListedColormap(["tab:green", "gold", "tab:orange", "tab:red"])


def add_positions(df):
    df = df.copy()
    df["slide"] = df["patch_id"].str.split("_").str[0]
    df["x"] = df["patch_id"].str.extract(r"xini_(\d+)")[0].astype(int)
    df["y"] = df["patch_id"].str.extract(r"yini_(\d+)")[0].astype(int)
    return df


def pick_slides(df, n):
    stats = df.groupby("slide").agg(n=("label", "size"), grades=("label", "nunique"))
    stats = stats[stats["grades"] >= 2].sort_values("n", ascending=False)
    return list(stats.index[:n])


def plot_slide(df, slide, mi_max, path):
    part = df[df["slide"] == slide]
    acc = (part["label"] == part["pred"]).mean()
    panels = [
        ("True grade", part["label"], GRADE_COLORS, -0.5, 3.5),
        ("Predicted grade", part["pred"], GRADE_COLORS, -0.5, 3.5),
        ("Entropy", part["entropy"], "viridis", 0, np.log(4)),
        ("Mutual information", part["mi"], "viridis", 0, mi_max),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, (title, values, cmap, vmin, vmax) in zip(axes, panels):
        dots = ax.scatter(part["x"], part["y"], c=values, cmap=cmap,
                          vmin=vmin, vmax=vmax, marker="s", s=30)
        ax.set_title(title, fontsize=10)
        ax.set_aspect("equal")
        ax.invert_yaxis()
        ax.set_xticks([])
        ax.set_yticks([])
        cbar = fig.colorbar(dots, ax=ax, fraction=0.046)
        if cmap is GRADE_COLORS:
            cbar.set_ticks(range(4))
            cbar.set_ticklabels(CLASS_NAMES)
    fig.suptitle(f"Slide {slide}: {len(part)} patches, accuracy {acc:.2f}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_tissue(df, slide, path, thumb=64):
    part = df[df["slide"] == slide]
    image_dir = get_data_root() / "images"
    xs = np.sort(part["x"].unique())
    size = np.diff(xs).min()
    thumbs = [Image.open(image_dir / name).resize((thumb, thumb)) for name in part["patch_id"]]
    cmap = plt.get_cmap("viridis")

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    for ax, overlay in zip(axes, [False, True]):
        for img, (_, row) in zip(thumbs, part.iterrows()):
            x, y = row["x"], row["y"]
            ax.imshow(img, extent=[x, x + size, y + size, y])
            if overlay:
                wrong = row["label"] != row["pred"]
                ax.add_patch(Rectangle((x, y), size, size,
                                       facecolor=cmap(row["entropy"] / np.log(4)), alpha=0.5,
                                       edgecolor="red" if wrong else "none", linewidth=1.5))
        ax.set_xlim(part["x"].min(), part["x"].max() + size)
        ax.set_ylim(part["y"].max() + size, part["y"].min())
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0].set_title("Tissue", fontsize=10)
    axes[1].set_title("Entropy overlay (red outline = wrong prediction)", fontsize=10)
    colors = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, np.log(4)))
    fig.colorbar(colors, ax=axes[1], fraction=0.046, label="Entropy")
    fig.suptitle(f"Slide {slide}", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Uncertainty heatmaps over test slides")
    parser.add_argument("file")
    parser.add_argument("--n-slides", type=int, default=3)
    parser.add_argument("--out", default="results/heatmaps")
    args = parser.parse_args()

    df = add_positions(load_results(args.file))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mi_max = df["mi"].quantile(0.99)

    for slide in pick_slides(df, args.n_slides):
        plot_slide(df, slide, mi_max, out / f"heatmap_{slide}.pdf")
        plot_tissue(df, slide, out / f"tissue_{slide}.pdf")
        print("Saved figures for slide", slide)


if __name__ == "__main__":
    main()