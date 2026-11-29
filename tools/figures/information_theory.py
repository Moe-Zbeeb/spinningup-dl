import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from style import BLUE, INK, plt, save, setup, tidy

OUT = pathlib.Path(__file__).resolve().parents[2] / "docs" / "_static" / "img" / "information_theory"


def log_plot():
    x = np.linspace(0.01, 3, 600)
    fig, ax = plt.subplots(figsize=(2.6, 2.0))
    ax.axhline(0, color=INK, lw=0.8)
    ax.axvline(0, color=INK, lw=0.8)
    ax.plot(x, np.log(x), color=BLUE, lw=2.4, solid_capstyle="round")
    ax.scatter([1], [0], s=30, color=BLUE, zorder=3)
    ax.annotate("$(1,\\ 0)$", (1, 0), xytext=(1.15, -1.0), fontsize=10)
    ax.set_xlim(-0.2, 3)
    ax.set_ylim(-4, 1.5)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_yticks([-4, -2, 0])
    ax.set_xlabel("$x$", fontsize=11)
    ax.set_ylabel("$\\log x$", fontsize=11)
    tidy(ax)
    ax.tick_params(labelsize=9)
    save(fig, OUT / "log.svg")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    setup()
    log_plot()


if __name__ == "__main__":
    main()
