"""A spectrum given by its ordinates, e.g. from a site-specific study."""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any, ClassVar

import numpy as np

from ..core.units import AccelUnit, conversion_factor, normalize_unit
from .base import CodeSpectrumModel

__all__ = ["TabulatedSpectrum"]


class TabulatedSpectrum(CodeSpectrumModel):
    """Ordinates ``sa`` at ``periods``, linear in between.

    It works with every operation and export, e.g. the ASCE 7 Section 21.3 floor
    ``TabulatedSpectrum(T, sa).floored_by(code, 0.8)``.

    Parameters
    ----------
    periods, sa : sequence of float
        Periods [s], ``>= 0`` and strictly increasing, and their ordinates.
    label : str
        Name used in plots and exports (the model's ``code``).
    units : str
        Unit of ``sa``: ``"g"`` (default), ``"m/s2"`` or ``"cm/s2"``.
    tl : float, optional
        Long-period transition [s], used only beyond the last period.

    Outside the table: the first ordinate is held below the first period.  Beyond
    the last one (``Tn``) ``Sa`` decays as ``Tn / T``, and as ``Tn TL / T^2`` for
    ``T > TL`` if ``tl`` is given (the rule of ASCE 7-22 11.4.5.1 item 3).
    """

    code = "tabulated"
    clauses: ClassVar[dict[str, tuple[str, str, str]]] = {
        "n_ordinates": ("", "Number of tabulated ordinates", "given"),
        "T_first": ("s", "First tabulated period", "given"),
        "T_last": ("s", "Last tabulated period", "given"),
        "TL": ("s", "Long-period transition", "given"),
    }

    def __init__(self, periods: Iterable[float], sa: Iterable[float], *,
                 label: str = "tabulated", units: AccelUnit = "g",
                 tl: float | None = None) -> None:
        T = self._periods(np.asarray(periods, dtype=float))
        y = np.asarray(sa, dtype=float)
        if y.shape != T.shape:
            raise ValueError(f"periods and sa differ in length: {T.size} vs {y.size}")
        if T.size < 2 or np.any(np.diff(T) <= 0.0):
            raise ValueError("periods must be at least two strictly increasing values")
        if not np.all(np.isfinite(y)) or np.any(y < 0.0):
            raise ValueError("sa must be finite and >= 0")
        if tl is not None and not (np.isfinite(tl) and tl > 0.0):
            raise ValueError(f"tl must be a finite value > 0, got {tl}")
        self.code = str(label)  # type: ignore[misc]  (instance label overrides the ClassVar)
        self.periods = T.copy()
        self.ordinates = y * conversion_factor(normalize_unit(units), "g")
        self.tl = None if tl is None else float(tl)

    def sa(self, T: float | Iterable[float]) -> np.ndarray:
        T = self._periods(T)
        out = np.interp(T, self.periods, self.ordinates)
        t_last, beyond = self.periods[-1], T > self.periods[-1]
        tail = self.ordinates[-1] * t_last / T[beyond]
        if self.tl is not None:
            tail = tail * np.minimum(1.0, self.tl / T[beyond])
        out[beyond] = tail
        return out

    def parameters(self) -> dict[str, Any]:
        out: dict[str, Any] = {"n_ordinates": int(self.periods.size),
                               "T_first": float(self.periods[0]),
                               "T_last": float(self.periods[-1])}
        if self.tl is not None:
            out["TL"] = self.tl
        return out

    def knee_periods(self) -> tuple[float, ...]:
        extra = () if self.tl is None else (self.tl,)
        return (*(float(t) for t in self.periods), *extra)
