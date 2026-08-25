from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .stability import decrease
from .validation import evaluate_fixed_level_set


def _status_text(validation):
    audit = validation.audit
    if audit.validation_status == "search_box_limited":
        return (
            f"search-box limited · frozen audit {audit.sample_count:,} points\n"
            "no conclusion outside sampled box"
        )
    if audit.validation_status == "sampled_enclosed":
        return (
            f"sampled-enclosed · frozen audit {audit.sample_count:,} points · "
            "outside: no conclusion"
        )
    return (
        f"{audit.validation_status} · frozen audit bad union={audit.bad_union_inside} · "
        "outside: no conclusion"
    )


def plot_region(validation, title, path, note=None):
    r = validation.reported_grid.resolution
    axes = validation.final_axes
    mask = validation.final_mask.reshape(r, r)
    fig, ax = plt.subplots(figsize=(7.2, 5.8))
    ax.imshow(
        mask.T.astype(int),
        origin="lower",
        extent=[axes[0], axes[-1], axes[0], axes[-1]],
        interpolation="nearest",
        aspect="equal",
        cmap="Greens",
        vmin=0,
        vmax=1,
    )
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    fraction = 100 * validation.reported_grid.retained_fraction
    ax.set_title(
        f"{title}\n{fraction:.1f}% of {r}×{r} reported grid · {_status_text(validation)}",
        fontsize=11,
    )
    if note:
        fig.text(0.5, 0.012, note, ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.045 if note else 0, 1, 1))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_method_comparison(v1, v2, path, note=None):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 5.05), constrained_layout=True)
    for ax, val, title in zip(
        axes,
        [v1, v2],
        ["Method 1 — pointwise objective", "Method 2 — direct level-set objective"],
    ):
        r = val.reported_grid.resolution
        a = val.final_axes
        m = val.final_mask.reshape(r, r)
        ax.imshow(
            m.T.astype(int),
            origin="lower",
            extent=[a[0], a[-1], a[0], a[-1]],
            interpolation="nearest",
            aspect="equal",
            cmap="Greens",
            vmin=0,
            vmax=1,
        )
        status = val.audit.validation_status.replace("_", "-")
        ax.set_title(
            f"{title}\nreported grid fraction: "
            f"{100 * val.reported_grid.retained_fraction:.1f}% · {status}"
        )
        ax.set_xlabel(r"$x_1$")
        ax.set_ylabel(r"$x_2$")
        ax.text(
            0.02,
            0.02,
            "Outside: no conclusion",
            transform=ax.transAxes,
            fontsize=9,
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="0.8"),
        )
    if note:
        fig.suptitle(note, fontsize=9)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_coarse_to_fine(candidate, system, validation, path):
    n_panels = len(validation.levels) + 1
    fig, axes = plt.subplots(
        1, n_panels, figsize=(4.15 * n_panels, 4.7), constrained_layout=True
    )
    axes = np.atleast_1d(axes)
    limit = float(max(abs(validation.final_axes[0]), abs(validation.final_axes[-1])))

    for ax, level in zip(axes[:-1], validation.levels):
        ev = evaluate_fixed_level_set(
            candidate,
            system,
            c_star=level.c_star,
            limit=limit,
            resolution=level.resolution,
            value_tol=level.value_tolerance,
            decrease_tol=level.decrease_tolerance,
        )
        r = level.resolution
        a = ev["axes"]
        m = ev["mask"].reshape(r, r)
        ax.imshow(
            m.T.astype(int),
            origin="lower",
            extent=[a[0], a[-1], a[0], a[-1]],
            interpolation="nearest",
            aspect="equal",
            cmap="Greens",
            vmin=0,
            vmax=1,
        )
        ax.set_title(
            f"{r}×{r} adaptive c\nbefore 2% holdback\n"
            f"{100 * ev['retained_fraction']:.1f}% sampled sublevel"
        )
        ax.set_xlabel(r"$x_1$")
        ax.set_ylabel(r"$x_2$")
        outside = "Outside green region: no conclusion"
        ax.text(
            0.02,
            0.02,
            outside,
            transform=ax.transAxes,
            fontsize=8,
            bbox=dict(facecolor="white", alpha=0.8, edgecolor="0.8"),
        )

    # The last panel is not another adaptive step. It uses the exact frozen
    # threshold that is reported after the 2% holdback and subsequently audited.
    ax = axes[-1]
    r = validation.reported_grid.resolution
    a = validation.final_axes
    m = validation.final_mask.reshape(r, r)
    ax.imshow(
        m.T.astype(int),
        origin="lower",
        extent=[a[0], a[-1], a[0], a[-1]],
        interpolation="nearest",
        aspect="equal",
        cmap="Greens",
        vmin=0,
        vmax=1,
    )
    holdback = 100.0 * (1.0 - validation.level_set_safety_factor)
    ax.set_title(
        f"{r}×{r} reported frozen c\nafter {holdback:.0f}% holdback\n"
        f"{100 * validation.reported_grid.retained_fraction:.1f}% sampled sublevel"
    )
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    outside = "Outside green region: no conclusion"
    ax.text(
        0.02,
        0.02,
        outside,
        transform=ax.transAxes,
        fontsize=8,
        bbox=dict(facecolor="white", alpha=0.8, edgecolor="0.8"),
    )

    fig.suptitle(
        "Adaptive refinement vs. reported frozen threshold · "
        f"frozen audit: {validation.audit.validation_status}",
        fontsize=10,
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_surfaces(candidate, system, limit, path, resolution=121, validation_status=None):
    a = np.linspace(-limit, limit, resolution)
    X1, X2 = np.meshgrid(a, a, indexing="ij")
    pts = np.column_stack([X1.ravel(), X2.ravel()])
    V = np.asarray(candidate.value(pts)).reshape(resolution, resolution)
    G = np.asarray(decrease(candidate, system, pts)).reshape(resolution, resolution)
    fig = plt.figure(figsize=(12, 5))
    ax1 = fig.add_subplot(121, projection="3d")
    ax2 = fig.add_subplot(122, projection="3d")
    ax1.plot_surface(X1, X2, V, linewidth=0, antialiased=True)
    ax1.set_title(r"$V(x)$")
    ax1.set_xlabel(r"$x_1$")
    ax1.set_ylabel(r"$x_2$")
    label = r"$\dot V(x)$" if system.kind == "continuous" else r"$\Delta V(x)$"
    ax2.plot_surface(X1, X2, G, linewidth=0, antialiased=True)
    ax2.set_title(label)
    ax2.set_xlabel(r"$x_1$")
    ax2.set_ylabel(r"$x_2$")
    status = f" · status: {validation_status.replace('_', '-')}" if validation_status else ""
    fig.suptitle(
        f"Sampled visualization on [-{limit:g}, {limit:g}]² · {resolution}×{resolution}{status}\n"
        "Descriptive surface only — not a formal certificate",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    fig.savefig(path, dpi=170)
    plt.close(fig)
