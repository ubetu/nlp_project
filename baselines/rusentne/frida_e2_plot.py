"""Построить heatmap F1-PN для подбора весов FRIDA на train."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
TITLES = {
    "e2": "FRIDA",
    "e3b_fixed": "E3b fixed",
    "e3b_dynamic": "E3b dynamic",
    "e3c_hybrid_weighted": "E3c · E5 + BM25 (λ = 8)",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=TITLES, default="e2")
    experiment = parser.parse_args().experiment
    folder = HERE / f"frida_{experiment}"
    with np.load(folder / "grid.npz") as data:
        grid = data["grid"]
        scores = data["scores"]
    weights = json.loads((folder / "weights.json").read_text())
    title = TITLES[experiment]
    if scores.shape != (len(grid), len(grid)):
        raise ValueError(
            f"Ожидалась матрица {len(grid)}×{len(grid)}, получено {scores.shape}"
        )

    fig, ax = plt.subplots(figsize=(8.4, 6.6), layout="constrained")
    cmap = LinearSegmentedColormap.from_list("frida", ["#f4f7fb", "#77b6c8", "#174a70"])
    mesh = ax.pcolormesh(grid, grid, 100 * scores.T, shading="nearest", cmap=cmap)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ticks = [0.125, 0.25, 0.5, 1, 2, 4, 8]
    labels = [str(x).replace(".", ",") for x in ticks]
    ax.set_xticks(ticks, labels=labels)
    ax.set_yticks(ticks, labels=labels)
    ax.grid(which="major", color="white", linewidth=0.7, alpha=0.4)
    ax.set_xlabel("Вес отрицательного класса (α)")
    ax.set_ylabel("Вес положительного класса (β)")
    ax.set_title(
        f"{title} · F1-PN на обучающей выборке", loc="left", weight="bold", pad=12
    )
    baseline = weights["train_before"]["f1_pn"] * 100
    ax.scatter(
        [1],
        [1],
        marker="o",
        s=60,
        linewidth=1.5,
        edgecolor="white",
        color="#242b33",
        label=f"Без весов  (1, 1)    {baseline:.2f}%",
        zorder=4,
    )
    best_x, best_y = weights["negative"], weights["positive"]
    ax.scatter(
        [best_x],
        [best_y],
        marker="*",
        s=220,
        color="#e4572e",
        edgecolor="white",
        linewidth=1,
        label=f"С весами  ({best_x:.2f}, {best_y:.2f})    {scores.max():.2%}",
        zorder=5,
    )
    ax.legend(loc="lower left", frameon=True, framealpha=0.95, fontsize=9)
    colorbar = fig.colorbar(mesh, ax=ax, pad=0.025)
    colorbar.set_label("F1-PN, %")
    fig.savefig(folder / "heatmap.png", dpi=220, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
