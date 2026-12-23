"""Write the scaled records of a :class:`~apeQuake.scaling.ScaledSet` as time histories.

Each call fills a folder with one file per horizontal component, holding the values
**already scaled**, and ``factors.csv`` with the factor, time step and files of every
pair.  In the analysis the only factor left is the one that converts ``units`` to the
units of the model.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd

from ..core.units import AccelUnit, conversion_factor, normalize_unit

if TYPE_CHECKING:
    import os

    from .record_set import ScaledSet

__all__ = ["to_etabs", "to_opensees"]


def to_etabs(fit: ScaledSet, folder: str | os.PathLike[str], *,
             units: AccelUnit = "g") -> pd.DataFrame:
    """Write ETABS / SAP2000 time-history function files; returns the ``factors.csv`` table.

    Import each one with *Define > Functions > Time History > From File*: *Values at
    Equal Intervals of* the ``dt [s]`` of the table (also in the file header), one point
    per line, and *Header Lines to Skip* as stated on the first line.  The load case
    takes the acceleration of gravity in model units as scale factor if ``units="g"``.
    """
    units = normalize_unit(units)

    def header(name: str, comp: str, factor: float, dt: float, npts: int) -> list[str]:
        info = [f"{name}, component {comp}, scaled to {fit.code}",
                f"Values already multiplied by {factor:.6g}",
                f"Units: acceleration [{units}], {npts} values at equal intervals of {dt:.10g} s",
                "Written by apeQuake"]
        return [f"Header lines to skip: {len(info) + 1}", *info]

    return _write_set(fit, folder, units, header)


def to_opensees(fit: ScaledSet, folder: str | os.PathLike[str], *, units: AccelUnit = "g",
                style: Literal["tcl", "python"] = "tcl", tag: int = 1) -> pd.DataFrame:
    """Write value files and a script that defines them as ``Path`` time series.

    The script is ``records.tcl`` or ``records.py``.  The pairs take the tags ``tag``,
    ``tag + 1`` (X and Y of the first), ``tag + 2``, ``tag + 3`` and so on, and the
    script lists them in ``pairs`` as ``(name, tag X, tag Y, dt, npts)``.  It finds the
    value files next to itself.  Returns the ``factors.csv`` table.

    The value files have no header: OpenSees reads numbers only.
    """
    if int(tag) != tag or tag < 1:
        raise ValueError(f"tag must be a positive integer, got {tag!r}")
    if style not in ("tcl", "python"):
        raise ValueError(f"style must be 'tcl' or 'python'; got {style!r}")
    units = normalize_unit(units)
    table = _write_set(fit, folder, units, lambda *_: [])

    failed = [r.check for r in fit.checks().itertuples() if r.ok is False]
    head = [f"# {len(table)} record pairs scaled to {fit.code}; written by apeQuake",
            f"# Acceleration in {units}, already scaled: only convert to the model units."]
    if failed:
        head.append("# WARNING, conditions not met: " + "; ".join(failed))
    rows = [(_ascii(r.record), int(tag) + 2 * i, int(tag) + 2 * i + 1, dt, r.npts,
             r.file_X, r.file_Y) for i, (r, dt) in enumerate(zip(table.itertuples(index=False), table["dt [s]"]))]
    if style == "tcl":
        body = ["set here [file dirname [file normalize [info script]]]", "set pairs {}"]
        for name, tx, ty, dt, npts, fx, fy in rows:
            body += [f"timeSeries Path {t} -dt {dt:.10g} -filePath [file join $here {f}]"
                     for t, f in ((tx, fx), (ty, fy))]
            body.append(f"lappend pairs [list {{{name}}} {tx} {ty} {dt:.10g} {npts}]")
    else:
        body = ["from pathlib import Path", "", "import openseespy.opensees as ops", "",
                "here = Path(__file__).resolve().parent", "pairs = []"]
        for name, tx, ty, dt, npts, fx, fy in rows:
            body += [f"ops.timeSeries('Path', {t}, '-dt', {dt:.10g}, '-filePath', "
                     f"str(here / '{f}'))" for t, f in ((tx, fx), (ty, fy))]
            body.append(f"pairs.append(({name!r}, {tx}, {ty}, {dt:.10g}, {npts}))")
    out = Path(folder) / ("records.tcl" if style == "tcl" else "records.py")
    out.write_text("\n".join(head + body) + "\n", encoding="utf-8")
    return table


def _write_set(fit: ScaledSet, folder: str | os.PathLike[str], units: AccelUnit,
               header) -> pd.DataFrame:
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (rec, factor) in enumerate(zip(fit.scaled_records(), fit.factors), 1):
        k = conversion_factor(rec.units, units)                  # type: ignore[arg-type]
        stem = f"{i:02d}_{re.sub(r'[^A-Za-z0-9-]+', '_', _ascii(rec.name)).strip('_')[:60]}"
        row = {"record": rec.name, "factor": factor, "units": units, "npts": len(rec.df),
               "dt [s]": rec.dt}
        for comp in rec.components:
            a = k * rec.df[comp].to_numpy(dtype=float)
            row[f"file_{comp}"] = f"{stem}_{comp}.txt"
            row[f"peak_{comp}"] = float(np.max(np.abs(a)))
            lines = header(rec.name, comp, factor, rec.dt, a.size) + [f"{v:.8e}" for v in a]
            (out / row[f"file_{comp}"]).write_text("\n".join(lines) + "\n", encoding="utf-8")
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(out / "factors.csv", index=False, encoding="utf-8")
    return table


def _ascii(name: str | None) -> str:
    """Name without accents or characters that would need quoting in Tcl."""
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return re.sub(r"[\s{}\\\"'$\[\];#]+", " ", s).strip()
