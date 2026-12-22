"""Plot code spectra without a :class:`~apeQuake.Record`."""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from ..core.units import AccelUnit, conversion_factor, normalize_unit

if TYPE_CHECKING:
    from .base import CodeSpectrumModel

__all__ = ["plot_spectra"]


def plot_spectra(
    *models: CodeSpectrumModel,
    labels: Sequence[str] | None = None,
    t_max: float = 4.0,
    n: int = 400,
    units: AccelUnit = "g",
    knees: bool = False,
    title: str | None = None,
    ax=None,
    figsize: tuple[float, float] = (7.5, 5.0),
    show: bool = True,
):
    """Overlay ``models``, each on its own grid with its corners; returns ``(fig, ax)``.

    ``labels`` replaces the legend names (default: each model's ``code``).
    ``knees=True`` marks the corner periods with vertical lines.  To compare with
    a record, use ``rec.code_spectrum.plot()``.
    """
    import matplotlib.pyplot as plt

    if not models:
        raise ValueError("give at least one spectrum")
    names = [m.code for m in models] if labels is None else list(labels)
    if len(names) != len(models):
        raise ValueError(f"{len(names)} labels for {len(models)} spectra")
    units = normalize_unit(units)
    factor = conversion_factor("g", units)
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    else:
        fig = ax.figure
    for model, name in zip(models, names):
        T = model.default_periods(t_max, n)
        (line,) = ax.plot(T, factor * model.sa(T), lw=1.8, label=name)
        if knees:
            for k in model.knee_periods():
                if 0.0 < k <= t_max:
                    ax.axvline(k, color=line.get_color(), lw=0.8, ls=":", zorder=0)
    ax.set_xlabel("Period T [s]")
    ax.set_ylabel(f"Sa [{units}]")
    ax.set_xlim(left=0.0)
    ax.set_ylim(bottom=0.0)
    ax.grid(True, alpha=0.3)
    ax.legend()
    if title:
        ax.set_title(title)
    fig.tight_layout()
    if show:
        plt.show()
    return fig, ax
