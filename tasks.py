"""Visualization tasks for Project 2.

main.py fits the models and passes arrays here; this module only draws.
Task #1 works in raw petal centimetres, Task #2/#3 in raw sepal/petal
centimetres, and the Task #4 hook in standardized petal features.
"""

import numpy as np
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# Shared species palette: saturated point colours and pale region fills.
SPECIES = ["setosa", "versicolor", "virginica"]
POINT_COLORS = ["#4C72B0", "#DD8452", "#55A868"]
REGION_COLORS = ["#DCE6F2", "#F7DFC9", "#D9EFD9"]


def _observed_legend(ax, names, extra_handles=None, title=None):
    """Add a legend that matches the observed-flower point colours."""
    handles = [
        Line2D(
            [], [], marker="o", linestyle="none", markersize=5,
            markerfacecolor=POINT_COLORS[SPECIES.index(name)],
            markeredgecolor="white", markeredgewidth=0.3, label=name,
        )
        for name in names
    ]
    if extra_handles:
        handles.extend(extra_handles)
    legend = ax.legend(
        handles=handles, loc="upper left", fontsize=7,
        framealpha=0.85, title=title,
    )
    if title:
        legend.get_title().set_fontsize(7)


def _clip_halfplane(polygon, signed_distance):
    """Clip a convex (x, y) polygon to the half-plane f(x, y) >= 0.

    Uses Sutherland-Hodgman clipping so the 3D decision plane keeps a clean
    boundary where it meets the axes box instead of a jagged masked edge.
    """
    clipped = []
    for i, start in enumerate(polygon):
        end = polygon[(i + 1) % len(polygon)]
        f_start = signed_distance(*start)
        f_end = signed_distance(*end)
        start_inside = f_start >= 0
        end_inside = f_end >= 0
        if start_inside:
            clipped.append(start)
        if start_inside != end_inside:
            t = f_start / (f_start - f_end)
            clipped.append((
                start[0] + t * (end[0] - start[0]),
                start[1] + t * (end[1] - start[1]),
            ))
    return clipped


# Task #1, slides 43-46 - 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    """Draw predicted class regions and the observed flowers on petal axes."""
    # Half-integer levels put each integer class label in its own colour band.
    levels = np.arange(len(SPECIES) + 1) - 0.5
    cf = ax.contourf(
        xx, yy, region, levels=levels, colors=REGION_COLORS,
        antialiased=False,
    )
    ax.scatter(
        X[:, 0], X[:, 1], c=[POINT_COLORS[int(v)] for v in y],
        s=24, edgecolors="white", linewidths=0.4, zorder=3,
    )

    ax.set_xlabel("Petal length $x_3$ (cm)")
    ax.set_ylabel("Petal width $x_4$ (cm)")
    ax.set_title("Predicted class regions")

    cbar = ax.figure.colorbar(cf, ax=ax, ticks=np.arange(len(SPECIES)))
    cbar.ax.set_yticklabels(SPECIES)
    cbar.set_label("Predicted species")
    _observed_legend(ax, names=SPECIES, title="Observed")


# Task #1, slides 47-49 - probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """Draw one probability panel per species on a common 0-1 scale."""
    levels = np.linspace(0, 1, 11)
    for i, ax in enumerate(axes):
        # Column i follows model.classes_; main.py passes class_names in that order.
        cf = ax.contourf(
            xx, yy, probabilities[:, :, i], levels=levels,
            cmap="viridis", vmin=0, vmax=1,
        )
        ax.figure.colorbar(
            cf, ax=ax, ticks=[0, 0.5, 1],
            label=f"P({class_names[i]})",
        )
        ax.set_title(f"P({class_names[i]})")
        ax.set_xlabel("Petal length $x_3$ (cm)")
        ax.set_ylabel("Petal width $x_4$ (cm)")


# Task #2, slides 50-52 - binary decision plane
def plot_boundary_3d(ax, model, X, y):
    """Draw observed flowers and the linear plane where P(virginica) = 0.5."""
    w = model.coef_[0]
    b = float(model.intercept_[0])
    # w0*x2 + w1*x3 + w2*x4 + b = 0  =>  x4 = a*x2 + c*x3 + d.
    a = -w[0] / w[2]
    c = -w[1] / w[2]
    d = -b / w[2]

    x_lo, x_hi = np.min(X[:, 0]), np.max(X[:, 0])
    y_lo, y_hi = np.min(X[:, 1]), np.max(X[:, 1])
    z_lo, z_hi = np.min(X[:, 2]), np.max(X[:, 2])
    x_pad = 0.05 * (x_hi - x_lo)
    y_pad = 0.05 * (y_hi - y_lo)
    z_pad = 0.05 * (z_hi - z_lo)
    x_lo, x_hi = x_lo - x_pad, x_hi + x_pad
    y_lo, y_hi = y_lo - y_pad, y_hi + y_pad
    z_lo, z_hi = z_lo - z_pad, z_hi + z_pad

    # Clip the plane polygon to the axes box; a raw surface extends far
    # outside the petal-width data range and squashes the scatter.
    polygon = [(x_lo, y_lo), (x_hi, y_lo), (x_hi, y_hi), (x_lo, y_hi)]
    polygon = _clip_halfplane(
        polygon, lambda x, y: a * x + c * y + d - z_lo,
    )
    polygon = _clip_halfplane(
        polygon, lambda x, y: z_hi - (a * x + c * y + d),
    )
    if len(polygon) >= 3:
        plane = [(x, y, a * x + c * y + d) for x, y in polygon]
        ax.add_collection3d(Poly3DCollection(
            [plane], facecolors="#888888", alpha=0.35,
            edgecolors="none",
        ))

    ax.scatter(
        X[:, 0], X[:, 1], X[:, 2],
        c=[POINT_COLORS[int(v)] for v in y],
        s=30, edgecolors="white", linewidths=0.4, zorder=3,
    )

    ax.set_xlim(x_lo, x_hi)
    ax.set_ylim(y_lo, y_hi)
    ax.set_zlim(z_lo, z_hi)
    ax.set_xlabel("Sepal width $x_2$ (cm)")
    ax.set_ylabel("Petal length $x_3$ (cm)")
    ax.set_zlabel("Petal width $x_4$ (cm)")
    ax.set_title("Binary decision plane: P(virginica) = 0.5")

    plane_handle = Line2D(
        [], [], color="#888888", lw=6, alpha=0.5,
        label="P(virginica) = 0.5",
    )
    _observed_legend(
        ax, names=SPECIES[1:3], extra_handles=[plane_handle],
        title="Flowers and boundary",
    )


# Task #3, slide 53 - probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    """Show P(virginica) over a 3D probe grid with a fixed 0-1 colour scale."""
    n = 14
    axes = []
    for j in range(3):
        lo, hi = np.min(X[:, j]), np.max(X[:, j])
        pad = 0.05 * (hi - lo)
        axes.append(np.linspace(lo - pad, hi + pad, n))
    gx, gy, gz = np.meshgrid(*axes, indexing="ij")
    probes = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    # Look the column up from classes_ instead of assuming [:, 1].
    virginica_col = int(np.where(model.classes_ == 2)[0][0])
    probability = model.predict_proba(probes)[:, virginica_col]

    # Fixed vmin/vmax keeps the 0-1 probability scale comparable across views.
    sc = ax.scatter(
        probes[:, 0], probes[:, 1], probes[:, 2],
        c=probability, cmap="viridis", vmin=0, vmax=1,
        s=14, alpha=0.6, linewidths=0,
    )
    ax.scatter(
        X[:, 0], X[:, 1], X[:, 2],
        c=[POINT_COLORS[int(v)] for v in y],
        s=30, edgecolors="white", linewidths=0.4, zorder=3,
    )

    ax.set_xlabel("Sepal width $x_2$ (cm)")
    ax.set_ylabel("Petal length $x_3$ (cm)")
    ax.set_zlabel("Petal width $x_4$ (cm)")
    ax.set_title("P(virginica) across the 3-feature space")

    cbar = ax.figure.colorbar(
        sc, ax=ax, shrink=0.65, pad=0.1, ticks=[0, 0.5, 1],
    )
    cbar.set_label("P(virginica)")
    _observed_legend(ax, names=SPECIES[1:3], title="Observed")


def _softmax(logits):
    """Row-wise softmax with the usual max-shift for numerical stability."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


# Task #4, slides 54-57 - saved-state replay hook
def draw_frame(ax, state, grid, shape, X, y):
    """Render one saved (W, b) classifier state without retraining.

    ``state`` is a dict with ``weights`` (2, 3) and ``biases`` (3,), plus
    optionally the training ``mean``/``scale``. When the scaler is present,
    ``grid`` and ``X`` are raw petal centimetres and are standardized here;
    otherwise they are already standardized. ``grid`` may be ``(xx, yy)`` or
    an (N, 2) array that reshapes to ``shape``.
    """
    if isinstance(state, dict):
        W = np.asarray(state["weights"], dtype=float)
        b = np.asarray(state["biases"], dtype=float).ravel()
        mean = state.get("mean")
        scale = state.get("scale")
    else:
        W, b = state
        W = np.asarray(W, dtype=float)
        b = np.asarray(b, dtype=float).ravel()
        mean = scale = None

    if isinstance(grid, (tuple, list)) and len(grid) == 2:
        xx, yy = np.asarray(grid[0]), np.asarray(grid[1])
        pts = np.column_stack([xx.ravel(), yy.ravel()])
    else:
        pts = np.asarray(grid, dtype=float)
        xx = pts[:, 0].reshape(shape)
        yy = pts[:, 1].reshape(shape)

    model_pts = pts
    if mean is not None and scale is not None:
        model_pts = (pts - np.asarray(mean)) / np.asarray(scale)

    # README shape is (2, 3): two features -> three class scores.
    if W.shape[0] != model_pts.shape[1] and W.shape[1] == model_pts.shape[1]:
        W = W.T
    region = _softmax(model_pts @ W + b).argmax(axis=1).reshape(xx.shape)

    n_classes = W.shape[1]
    levels = np.arange(n_classes + 1) - 0.5
    ax.contourf(
        xx, yy, region, levels=levels,
        colors=REGION_COLORS[:n_classes], antialiased=False,
    )
    ax.contour(
        xx, yy, region, levels=levels[1:-1], colors="#4A4A4A",
        linewidths=0.8, alpha=0.55,
    )
    ax.scatter(
        X[:, 0], X[:, 1], c=[POINT_COLORS[int(v)] for v in y],
        s=14, edgecolors="white", linewidths=0.3, zorder=3,
    )

    _observed_legend(ax, names=SPECIES[:n_classes], title="Observed")
    if mean is not None and scale is not None:
        ax.set_xlabel("Petal length $x_3$ (cm)")
        ax.set_ylabel("Petal width $x_4$ (cm)")
    else:
        ax.set_xlabel("Petal length $x_3$ (standardized)")
        ax.set_ylabel("Petal width $x_4$ (standardized)")
    ax.set_title("Saved classifier state")
    return region
