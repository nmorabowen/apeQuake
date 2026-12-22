"""NCh433.Of1996 Mod.2009 with DS 61 (2011), Chile: modal design spectrum.

Clause, table and equation numbers are the printed ones; Tablas 6.1 to 6.4 and
Eqs. 6-8 to 6-10 were checked against the PDF (pp. 29-35):

* Eq. 6-9: ``alpha(Tn) = (1 + 4.5 (Tn/To)^p) / (1 + (Tn/To)^3)``.
* Eq. 6-8: ``Sa = S Ao alpha / (R* / I)``.
* Eq. 6-10: ``R* = 1 + T* / (0.10 To + T* / Ro)``, with ``T*`` the period of the
  mode with the largest translational mass in the direction of analysis: one
  number per direction, not a function of the mode's period.
* 6.2.3.1.1, 6.2.3.1.2, Tabla 6.4 and 6.3.7: limits of the seismic coefficient.

Not implemented: Eq. 6-11 (alternative ``R*`` for wall buildings), Eq. 6-3 (the
``f`` reduction of ``Cmax``), Eq. 6-2 (static ``C``) and the 6.3.5.5
displacement spectrum (``Cd*``), so :meth:`sd` is the generic ``Sa g (T/2 pi)^2``.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any, ClassVar

import numpy as np

from ..base import CodeSpectrumModel, DerivedSpectrum, _positive_factor, register_code

#: Tabla 6.2: effective acceleration Ao / g by seismic zone.
AO_TABLE = {"1": 0.20, "2": 0.30, "3": 0.40}
#: Tabla 6.1: importance coefficient I by building category.
IMPORTANCE_TABLE = {"I": 0.6, "II": 1.0, "III": 1.2, "IV": 1.2}
#: Tabla 6.3: ``(S, To, T', n, p)`` by soil type (To, T' in s).
SOIL_TABLE = {
    "A": (0.90, 0.15, 0.20, 1.00, 2.0),
    "B": (1.00, 0.30, 0.35, 1.33, 1.5),
    "C": (1.05, 0.40, 0.45, 1.40, 1.6),
    "D": (1.20, 0.75, 0.85, 1.80, 1.0),
    "E": (1.30, 1.20, 1.35, 1.80, 1.0),
}
#: Tabla 6.4: ``Cmax / (S Ao / g)`` by R.
CMAX_R = (2.0, 3.0, 4.0, 5.5, 6.0, 7.0)
CMAX_VALUES = (0.90, 0.60, 0.55, 0.40, 0.35, 0.35)


@register_code("NCh 433", "NCh433.Of1996")
class NCh433Spectrum(CodeSpectrumModel):
    """NCh433 (Chile) spectrum before ``R*``: ``Sa = I S Ao alpha(T)``, in g.

    Unlike the ASCE 7 and NEC models, ``Sa`` **includes the importance
    coefficient** ``I`` of ``category``; keep the default ``"II"`` (``I = 1``)
    to compare codes.

    Parameters
    ----------
    zone : {1, 2, 3}
        Seismic zone (Tabla 6.2), as a number or a string.
    site_class : {"A", "B", "C", "D", "E"}
        Soil type (Tabla 4.2).  ``"F"`` raises: it needs a special study.
    category : {"I", "II", "III", "IV"}
        Building category (4.3), which sets ``I`` (Tabla 6.1).

    Example
    -------
    >>> m = NCh433Spectrum(zone=2, site_class="B")
    >>> round(float(m.sa(0.0)[0]), 4)
    0.3
    >>> round(m.reduction_factor(1.0, 7.0), 4)
    6.7851
    """

    code = "NCh433"
    clauses: ClassVar[dict[str, tuple[str, str, str]]] = {
        "zone": ("", "Seismic zone", "4.1"),
        "site_class": ("", "Soil type", "4.2, Tabla 4.2"),
        "category": ("", "Building category", "4.3"),
        "Ao": ("g", "Effective acceleration", "6.2.3.2, Tabla 6.2"),
        "I": ("", "Importance coefficient", "6.2.3, Tabla 6.1"),
        "S": ("", "Soil factor", "6.2.3.1, Tabla 6.3"),
        "To": ("s", "Soil period", "6.3.5.2, Tabla 6.3"),
        "Tprime": ("s", "Soil period T' (static analysis)", "6.2.3.1, Tabla 6.3"),
        "n": ("", "Soil exponent (static analysis)", "6.2.3.1, Tabla 6.3"),
        "p": ("", "Soil exponent", "6.3.5.2, Tabla 6.3"),
    }

    def __init__(self, zone: int | str, site_class: str, category: str = "II") -> None:
        z = str(zone).strip()
        if z not in AO_TABLE:
            raise ValueError(f"zone must be 1, 2 or 3; got {zone!r}")
        sc = str(site_class).strip().upper()
        if sc == "F":
            raise ValueError("Soil type F has no values in NCh433 Tabla 6.3: it needs a "
                             "special study")
        if sc not in SOIL_TABLE:
            raise ValueError(f"site_class must be one of 'A'..'E', got {site_class!r}")
        cat = str(category).strip().upper()
        if cat not in IMPORTANCE_TABLE:
            raise ValueError(f"category must be 'I', 'II', 'III' or 'IV'; got {category!r}")
        self.zone, self.site_class, self.category = z, sc, cat
        self.ao = AO_TABLE[z]
        self.importance = IMPORTANCE_TABLE[cat]
        self.s, self.to, self.t_prime, self.n, self.p = SOIL_TABLE[sc]

    def alpha(self, T: float | Iterable[float]) -> np.ndarray:
        """Amplification factor ``alpha(T)`` (Eq. 6-9)."""
        x = self._periods(T) / self.to
        return (1.0 + 4.5 * x**self.p) / (1.0 + x**3)

    def sa(self, T: float | Iterable[float]) -> np.ndarray:
        """``I S Ao alpha(T)`` in g: Eq. 6-8 with ``R* = 1``."""
        return self.importance * self.s * self.ao * self.alpha(T)

    # ------------------------------------------------------------------ #
    def reduction_factor(self, t_star: float, ro: float) -> float:
        """``R*`` (Eq. 6-10) for ``T*`` [s] and the ``Ro`` of Tabla 5.1."""
        t, r = _positive_factor("t_star", t_star), _positive_factor("ro", ro)
        return 1.0 + t / (0.10 * self.to + t / r)

    def design(self, t_star: float, ro: float, *, label: str | None = None) -> DerivedSpectrum:
        """Design spectrum of Eq. 6-8: this one divided by ``R*(T*)``."""
        r = self.reduction_factor(t_star, ro)
        return self.reduced(r, label=label or f"{self.code} / R*={r:.3f}")

    def reduced(
        self,
        R: float,
        *,
        Ie: float = 1.0,
        phi_p: float = 1.0,
        phi_e: float = 1.0,
        label: str | None = None,
    ) -> DerivedSpectrum:
        """``Sa / R``.  ``Ie`` must stay 1: ``Sa`` already includes ``I`` (``category``)."""
        if Ie != 1.0:
            raise ValueError("NCh433 Sa already includes the importance coefficient: set it "
                             "with category=, not Ie=")
        return super().reduced(R, phi_p=phi_p, phi_e=phi_e, label=label)

    # ------------------------------------------------------------------ #
    @property
    def c_min(self) -> float:
        """Minimum seismic coefficient ``S Ao / 6g`` (6.2.3.1.1); base shear ``>= I Cmin P``."""
        return self.s * self.ao / 6.0

    def c_max(self, r: float) -> float:
        """Maximum seismic coefficient for ``R`` (Tabla 6.4); base shear need not exceed ``I Cmax P``.

        Linear between the printed ``R`` values and constant outside them, which
        is an interpretation: the standard prints only the values.
        """
        return float(np.interp(_positive_factor("r", r), CMAX_R, CMAX_VALUES)) * self.s * self.ao

    def parameters(self) -> dict[str, Any]:
        return {
            "zone": self.zone,
            "site_class": self.site_class,
            "category": self.category,
            "Ao": self.ao,
            "I": self.importance,
            "S": self.s,
            "To": self.to,
            "Tprime": self.t_prime,
            "n": self.n,
            "p": self.p,
        }

    def knee_periods(self) -> tuple[float, ...]:
        return (self.to,)

    def notes(self) -> tuple[str, ...]:
        if self.importance == 1.0:
            return ()
        return (f"Sa includes the importance coefficient I = {self.importance:g}",)
