"""Task #4 extension: replay the saved softmax classifier states.

Run ``python extension.py`` after ``python main.py --completed``. It writes

- ``outputs/learning_replay.png`` - epochs 0, 15 and 300 plus the accuracy
  history, so the report can show how the regions and the scores agree;
- ``outputs/learning_replay.gif`` - an animation of the same probe grid
  through every fifth saved state.

The saved weights are (2, 3): two standardized petal measurements in,
three species scores out. No model is retrained here; only saved states
are replayed.
"""

from pathlib import Path
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import POINT_COLORS, draw_frame

ROOT = Path(__file__).resolve().parent
KEY_EPOCHS = (0, 15, 300)


def load_data():
    """Recreate main.py's split and scaler for the petal-only probe grid."""
    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target
    train, _ = train_test_split(
        np.arange(len(y)), test_size=0.3, stratify=y, random_state=42,
    )
    scaler = StandardScaler().fit(X[train])
    return X, y, scaler


def load_states():
    states = np.load(ROOT / "data" / "learning_states.npz")
    history = np.genfromtxt(
        ROOT / "data" / "learning_history.csv", delimiter=",", names=True,
    )
    return states["weights"], states["biases"], history


def make_state(weights, biases, scaler):
    """A saved (W, b) plus the scaler needed to accept raw centimetres."""
    return {
        "weights": weights,
        "biases": biases,
        "mean": scaler.mean_,
        "scale": scaler.scale_,
    }


def probe_grid():
    """The same petal grid as main.py, in raw centimetres."""
    xx, yy = np.meshgrid(
        np.linspace(0.6, 7.3, 160), np.linspace(-0.1, 2.8, 120),
    )
    return xx, yy


def plot_accuracy(ax, history):
    """Training and validation accuracy at every saved state."""
    epoch = history["epoch"]
    ax.plot(epoch, history["train_accuracy"], color=POINT_COLORS[0],
            lw=1.5, label="Training")
    ax.plot(epoch, history["val_accuracy"], color=POINT_COLORS[1],
            lw=1.5, ls="--", label="Validation")
    for e in KEY_EPOCHS:
        ax.axvline(e, color="#9A9A9A", lw=0.8, zorder=0)
        ax.scatter(
            [e], [history["val_accuracy"][e]], s=22, zorder=3,
            color=POINT_COLORS[1], edgecolors="white", linewidths=0.5,
        )
    ax.set_ylim(0.0, 1.02)
    ax.set_xlim(0, epoch[-1])
    ax.set_xlabel("Epoch (one pass through the training flowers)")
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy across saved states")
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)


def save_static(out, weights, biases, history, scaler, X, y, xx, yy):
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), layout="constrained")
    flat = axes.ravel()

    for ax, epoch in zip(flat[:3], KEY_EPOCHS):
        draw_frame(
            ax, make_state(weights[epoch], biases[epoch], scaler),
            (xx, yy), xx.shape, X, y,
        )
        ax.set_title(
            f"Epoch {epoch} - validation {history['val_accuracy'][epoch]:.1%}",
        )

    plot_accuracy(flat[3], history)
    fig.savefig(out / "learning_replay.png", dpi=160)
    plt.close(fig)


def save_gif(out, weights, biases, history, scaler, X, y, xx, yy, step):
    epochs = list(range(0, len(weights), max(step, 1)))
    if epochs[-1] != len(weights) - 1:
        epochs.append(len(weights) - 1)

    fig, ax = plt.subplots(figsize=(6.4, 5.0), layout="constrained")
    rgb_frames = []
    for epoch in epochs:
        ax.clear()
        draw_frame(
            ax, make_state(weights[epoch], biases[epoch], scaler),
            (xx, yy), xx.shape, X, y,
        )
        ax.set_title(
            f"Epoch {epoch} - validation {history['val_accuracy'][epoch]:.1%}",
        )
        fig.canvas.draw()
        rgb_frames.append(
            Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[..., :3]),
        )
    plt.close(fig)

    # One shared palette keeps the animation from flickering between frames.
    palette = rgb_frames[0].quantize(
        colors=128, method=Image.Quantize.MEDIANCUT,
    )
    frames = [
        frame.quantize(palette=palette, dither=Image.Dither.NONE)
        for frame in rgb_frames
    ]
    frames[0].save(
        out / "learning_replay.gif", save_all=True,
        append_images=frames[1:], duration=90, loop=0, optimize=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    parser.add_argument("--step", type=int, default=5,
                        help="Save every Nth epoch in the GIF (default 5).")
    parser.add_argument("--no-gif", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    X, y, scaler = load_data()
    weights, biases, history = load_states()
    xx, yy = probe_grid()

    save_static(args.out, weights, biases, history, scaler, X, y, xx, yy)
    print("SAVED", args.out / "learning_replay.png")
    if not args.no_gif:
        save_gif(args.out, weights, biases, history, scaler, X, y, xx, yy,
                 args.step)
        print("SAVED", args.out / "learning_replay.gif")


if __name__ == "__main__":
    main()
