"""Amplitude scaling of a set of horizontal record pairs to a target spectrum.

========================  ==================================  =========================
Rule                      ASCE 7-22, 16.2                     NEC-SE-DS, 6.2.2
========================  ==================================  =========================
Pairs                     at least 11                         at least 3 events
Spectrum of a pair        maximum direction                   SRSS of the components
Average over the pairs    >= 90 % of the target, and          >= the target
                          generally matches or exceeds it
Periods                   0.2 Tmin (or the 90 % mass          0.2 T to 1.5 T
                          period, if shorter) to 2 Tmax
========================  ==================================  =========================

Both components of a pair always get the same factor.

How the factors are found
-------------------------
The codes state what the average must satisfy, not how to choose the factors.
Here each pair is first fitted to the *shape* of the target: its factor is the one
that makes the mean of ``ln(Sa / target)`` over the period range zero.  One common
factor then brings the average up to the requirement of the code.  Any other
choice can be checked against the same rules with ``factors=``.

Not covered: selecting the records (magnitude, distance, mechanism, soil),
spectral matching (16.2.3.3), the vertical component, and the orientation of the
pairs in the model (16.2.4).
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..core.record import Record
from ..core.units import conversion_factor

if TYPE_CHECKING:
    from ..code_spectrum.base import CodeSpectrumModel

__all__ = ["RecordSet", "ScaledSet"]

_N_PERIODS = 100
_DAMPING = 0.05          # both codes: 5 %-damped spectra
_TOL = 1e-9              # round-off allowance when a limit is met exactly


@dataclass(frozen=True)
class ScaledSet:
    """A record set, its scale factors and the checks of one code.

    Spectra are in g on ``periods``; ``spectra`` has one row per pair and is
    *unscaled*.  Built by the methods of :class:`RecordSet`.
    """

    code: str
    records: tuple[Record, ...] = field(repr=False)
    names: tuple[str, ...]
    factors: np.ndarray
    periods: np.ndarray = field(repr=False)
    target: np.ndarray = field(repr=False)
    spectra: np.ndarray = field(repr=False)
    notes: tuple[str, ...]
    _rules: tuple[tuple[str, str, str, str, bool | None], ...] = field(repr=False)

    @property
    def period_range(self) -> tuple[float, float]:
        return float(self.periods[0]), float(self.periods[-1])

    @property
    def mean(self) -> np.ndarray:
        """Average of the scaled spectra [g]."""
        return self.factors @ self.spectra / len(self.factors)

    @property
    def ratio(self) -> np.ndarray:
        """``mean / target`` at each period."""
        return self.mean / self.target

    @property
    def ok(self) -> bool:
        """No check fails.  Checks left to the engineer (``ok`` is ``None``) do not count."""
        return all(r[4] is not False for r in self._rules)

    def checks(self) -> pd.DataFrame:
        """One row per code condition: ``check``, ``clause``, ``required``, ``value``, ``ok``.

        ``ok`` is ``None`` where the library cannot tell and the engineer must confirm.
        """
        return pd.DataFrame(self._rules, columns=["check", "clause", "required", "value", "ok"],
                            dtype=object)

    def table(self) -> pd.DataFrame:
        """One row per pair: ``record``, ``factor`` and ``misfit``.

        ``misfit`` is the standard deviation of ``ln(Sa / target)`` over the period
        range.  It measures shape only: scaling does not change it.
        """
        misfit = np.std(np.log(self.spectra / self.target), axis=1)
        return pd.DataFrame({"record": self.names, "factor": self.factors, "misfit": misfit})

    def scaled_records(self) -> list[Record]:
        """New records with the scaled horizontal pair, in the units of each original.

        The filter pipeline of ``record.response_spectra`` is applied, as it was for
        the spectra.  Any other component is left out: its factor is a separate
        decision.
        """
        out = []
        for rec, name, f in zip(self.records, self.names, self.factors):
            c1, c2 = _pair(rec)
            df = rec.response_spectra._select_df(None, None)
            out.append(Record(**{c1.lower(): f * df[c1].to_numpy(dtype=float),
                                 c2.lower(): f * df[c2].to_numpy(dtype=float)},
                              dt=rec.dt, name=name, units=rec.units))
        return out


class RecordSet:
    """Horizontal record pairs to be scaled together.

    Parameters
    ----------
    records
        :class:`~apeQuake.Record` objects with components ``X`` and ``Y`` and with
        ``units`` set.  Records of different units and time steps can be mixed.

    Example
    -------
    >>> fit = RecordSet(records).scale_nec(target, t=1.2)      # doctest: +SKIP
    >>> fit.ok, fit.factors                                    # doctest: +SKIP
    """

    def __init__(self, records: Iterable[Record]) -> None:
        self.records = tuple(records)
        if not self.records:
            raise ValueError("a record set needs at least one record")
        names = []
        for i, r in enumerate(self.records, 1):
            name = r.name or f"record {i}"
            _pair(r)
            if r.units is None:
                raise ValueError(f"{name}: Record.units is not set; the target is in g, so the "
                                 "unit of the record must be stated")
            names.append(name)
        if len({id(r) for r in self.records}) != len(self.records):
            raise ValueError("the same record appears twice in the set")
        self.names = tuple(names)

    def __len__(self) -> int:
        return len(self.records)

    def spectra(self, periods: Sequence[float], *, kind: str = "maximum") -> np.ndarray:
        """Unscaled 5 %-damped pseudo-acceleration spectra [g], one row per pair.

        ``kind`` is ``"maximum"`` (maximum direction, RotD100) or ``"srss"``.
        """
        rows = []
        for rec in self.records:
            sa = rec.response_spectra.pair_spectrum(periods, kind=kind, components=_pair(rec),
                                                    damping=_DAMPING)
            rows.append(sa * conversion_factor(rec.units, "g"))    # type: ignore[arg-type]
        return np.array(rows)

    # ------------------------------------------------------------------ #
    def scale_asce7_22(
        self,
        target: CodeSpectrumModel,
        *,
        t1: float | Sequence[float],
        t_90: float | None = None,
        upper_ratio: float = 2.0,
        factors: Sequence[float] | None = None,
    ) -> ScaledSet:
        """Amplitude scaling of ASCE 7-22, 16.2.3.2.

        Parameters
        ----------
        target
            MCE_R spectrum (16.2.1), e.g. ``ASCE7_22Spectrum(..., level="mcer")`` or a
            :class:`~apeQuake.code_spectrum.TabulatedSpectrum` of a site study.  A code
            spectrum at design level raises.
        t1
            First-mode period [s], or one per principal horizontal direction.
        t_90
            Period [s] of the highest mode needed for 90 % mass participation in each
            direction.  It extends the range below ``0.2 min(t1)`` if shorter.
        upper_ratio
            Upper end of the range over ``max(t1)``: 2, or down to 1.5 if justified by
            dynamic analysis under MCE_R motions (16.2.3.1).
        factors
            Check these factors instead of computing them.
        """
        if target.parameters().get("level") == "design":
            raise ValueError("ASCE 7-22 16.2.1 scales to the MCE_R spectrum; this target is at "
                             "design level (build it with level='mcer')")
        t = _positive("t1", t1)
        if not 1.5 <= float(upper_ratio) < np.inf:
            raise ValueError(f"upper_ratio must be >= 1.5 (16.2.3.1), got {upper_ratio}")
        lo, hi = 0.2 * t.min(), float(upper_ratio) * t.max()
        if t_90 is not None:
            lo = min(lo, float(_positive("t_90", t_90).min()))

        def lift(ratio: np.ndarray) -> float:
            # "generally matches or exceeds" is read as an average ratio of at least 1
            return max(0.90 / ratio.min(), 1.0 / ratio.mean())

        T, tgt, sa, f, ratio = self._fit(target, lo, hi, "maximum", factors, lift)
        n = len(self)
        i = int(ratio.argmin())
        rules = (
            ("Number of pairs", "16.2.2", ">= 11", str(n), n >= 11),
            ("Lower period covers 90 % mass", "16.2.3.1", "t_90 in the range",
             "t_90 not given" if t_90 is None else f"range starts at {lo:.3g} s",
             None if t_90 is None else True),
            ("Upper period", "16.2.3.1", ">= 2 max(t1), or >= 1.5 if justified",
             f"{upper_ratio:g} max(t1)", True if upper_ratio >= 2.0 else None),
            ("Minimum of average / target", "16.2.3.2", ">= 0.90",
             f"{ratio.min():.3f} at T = {T[i]:.3g} s", bool(ratio.min() >= 0.90 - _TOL)),
            ("Average generally matches or exceeds the target", "16.2.3.2",
             "mean ratio >= 1 (interpretation)", f"{ratio.mean():.3f}",
             bool(ratio.mean() >= 1.0 - _TOL)),
        )
        return self._result("ASCE 7-22", target, T, tgt, sa, f, rules)

    def scale_nec(
        self,
        target: CodeSpectrumModel,
        *,
        t: float | Sequence[float],
        factors: Sequence[float] | None = None,
    ) -> ScaledSet:
        """Scaling of NEC-SE-DS 6.2.2 f, "Registros de aceleracion".

        Parameters
        ----------
        target
            Elastic design spectrum, e.g. ``NECSpectrum(z=, site_class=, region=)``;
            never one reduced by R.
        t
            Fundamental period [s].  If two are given, one per direction, the range runs
            from ``0.2 min(t)`` to ``1.5 max(t)``; NEC speaks of a single ``T``.
        factors
            Check these factors instead of computing them.
        """
        per = _positive("t", t)
        T, tgt, sa, f, ratio = self._fit(target, 0.2 * per.min(), 1.5 * per.max(), "srss",
                                         factors, lambda r: 1.0 / r.min())
        n = len(self)
        i = int(ratio.argmin())
        use = ("average response" if n >= 7 else "maximum response") if n >= 3 else "too few"
        rules = (
            ("Number of pairs", "6.2.2 f", ">= 3", str(n), n >= 3),
            ("Pairs come from at least 3 events", "6.2.2 f", ">= 3 events",
             "confirm the events", None if n >= 3 else False),
            ("Response used for design", "6.2.2 f", "maximum; average with 7 or more", use,
             None if n >= 3 else False),
            ("Minimum of average / target", "6.2.2 f", ">= 1.00",
             f"{ratio.min():.3f} at T = {T[i]:.3g} s", bool(ratio.min() >= 1.0 - _TOL)),
        )
        return self._result("NEC-SE-DS", target, T, tgt, sa, f, rules)

    # ------------------------------------------------------------------ #
    def _fit(self, target: CodeSpectrumModel, lo: float, hi: float, kind: str,
             factors: Sequence[float] | None, lift: Any,
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # Log-spaced: each octave weighs the same in the fit.  The corners of the
        # target are added because the ratio can be lowest there.
        knees = [k for k in target.knee_periods() if lo < k < hi]
        T = np.unique(np.concatenate([np.geomspace(lo, hi, _N_PERIODS), knees]))
        tgt = np.asarray(target.sa(T), dtype=float)
        if not np.all(np.isfinite(tgt)) or np.any(tgt <= 0.0):
            raise ValueError(f"the target has no positive value over the whole range "
                             f"{lo:.3g} - {hi:.3g} s")
        sa = self.spectra(T, kind=kind)
        for name, row in zip(self.names, sa):
            if np.any(row <= 0.0):
                raise ValueError(f"{name}: the record has no motion")
        if factors is None:
            f = np.exp(-np.mean(np.log(sa / tgt), axis=1))
            f = f * lift(f @ sa / len(f) / tgt)
        else:
            f = _positive("factors", factors)
            if f.size != len(self):
                raise ValueError(f"{f.size} factors for {len(self)} records")
        return T, tgt, sa, f, f @ sa / len(f) / tgt

    def _result(self, code: str, target: CodeSpectrumModel, T: np.ndarray, tgt: np.ndarray,
                sa: np.ndarray, f: np.ndarray, rules: tuple) -> ScaledSet:
        notes = list(target.notes())
        coarse = [n for n, r in zip(self.names, self.records) if r.dt > T[0] / 10.0]  # type: ignore[operator]
        if coarse:
            notes.append(f"Time step above a tenth of the shortest period ({T[0]:.3g} s), so the "
                         "spectrum is less accurate there: " + ", ".join(coarse))
        return ScaledSet(code, self.records, self.names, f, T, tgt, sa, tuple(notes), rules)


def _pair(rec: Record) -> tuple[str, str]:
    if not {"X", "Y"} <= set(rec.components):
        raise ValueError(f"{rec.name or 'record'}: needs the two horizontal components X and Y, "
                         f"has {', '.join(rec.components)}")
    return "X", "Y"


def _positive(name: str, v: float | Sequence[float]) -> np.ndarray:
    a = np.atleast_1d(np.asarray(v, dtype=float))
    if a.ndim != 1 or a.size == 0 or not np.all(np.isfinite(a)) or np.any(a <= 0.0):
        raise ValueError(f"{name} must be finite and > 0, got {v!r}")
    return a
