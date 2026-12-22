"""Look up a town of NEC-SE-DS Tabla 19 by name.

Section 3.1.1 gives Z for the listed towns in Tabla 19.  By position, use
:func:`~apeQuake.nec.zoning.zone_at`: its ``nearest_listed`` is the closest listed
town.

Names repeat across provinces, sometimes with a different Z, so :func:`town` raises
instead of picking one.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .zoning import _REGION_BY_PROVINCE, ZONE_NAMES, Region, table19

__all__ = ["AmbiguousTownError", "Town", "TownNotFoundError", "find_towns", "town"]

#: Provinces section 3.3.1 does not clearly place in Costa, Sierra or Oriente.
_UNPLACED = ("SANTO DOMINGO DE LOS TSACHILAS", "ZONA NO DELIMITADA")


class TownNotFoundError(LookupError):
    """No Tabla 19 row matches."""


class AmbiguousTownError(LookupError):
    """Several Tabla 19 rows match; they are in ``candidates``."""

    def __init__(self, name: str, candidates: tuple[Town, ...]) -> None:
        self.candidates = candidates
        zs = sorted({t.z for t in candidates})
        what = (f"all with Z = {zs[0]:g}" if len(zs) == 1
                else "with different Z: " + ", ".join(f"{z:g}" for z in zs))
        super().__init__(
            f"{len(candidates)} rows of Tabla 19 match {name!r}, {what}. "
            + "; ".join(str(t) for t in candidates)
            + ". Pass province=, canton= or parish=, or choose from find_towns().")


@dataclass(frozen=True)
class Town:
    """One row of Tabla 19.  ``lat`` / ``lon`` are its parish point (``None`` if unknown)."""

    name: str
    parish: str
    canton: str
    province: str
    z: float
    lat: float | None
    lon: float | None

    @property
    def zone(self) -> str:
        """Zone name ``"I"`` to ``"VI"`` (Tabla 1)."""
        return ZONE_NAMES[round(self.z, 2)]

    @property
    def region(self) -> Region:
        """Region that sets eta (3.3.1), from the province.

        Raises ``ValueError`` for Santo Domingo de los Tsachilas and the "zona no
        delimitada": 3.3.1 speaks of the provinces of the Costa, Sierra and
        Oriente and does not say which group they belong to.
        """
        key = _key(self.province)
        if key in _UNPLACED:
            raise ValueError(f"NEC-SE-DS 3.3.1 does not place {self.province} in a region: "
                             "choose 'costa' (eta 1.80) or 'sierra' (eta 2.48) yourself")
        return _REGION_BY_PROVINCE[key]

    def __str__(self) -> str:
        return f"{self.name} ({self.parish}, {self.canton}, {self.province}) Z = {self.z:g}"


def _key(text: str) -> str:
    """Upper case without accents, punctuation, ``(aliases)`` or ``STO.`` / ``STA.``."""
    t = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().upper()
    words = re.sub(r"\(.*?\)|[^A-Z0-9 ]", " ", t).split()
    return " ".join({"STO": "SANTO", "STA": "SANTA"}.get(w, w) for w in words)


@lru_cache(maxsize=1)
def _towns() -> tuple[Town, ...]:
    def point(v: float) -> float | None:
        return None if np.isnan(v) else float(v)

    return tuple(Town(r.poblacion, r.parroquia, r.canton, r.provincia, float(r.z),
                      point(r.lat), point(r.lon)) for r in table19().itertuples())


def find_towns(name: str = "", *, province: str | None = None, canton: str | None = None,
               parish: str | None = None, contains: bool = False) -> tuple[Town, ...]:
    """Tabla 19 rows with this name, ignoring case and accents; ``()`` if none.

    ``contains=True`` matches part of the name.  An empty ``name`` matches all rows,
    so ``find_towns(province="Loja")`` lists a province.
    """
    key = _key(name)
    if name.strip() and not key:
        return ()
    filters = [(f, _key(v)) for f, v in
               (("province", province), ("canton", canton), ("parish", parish)) if v is not None]

    def match(t: Town) -> bool:
        k = _key(t.name)
        named = not key or (key in k if contains else key == k)
        return named and all(_key(getattr(t, f)) == v for f, v in filters)

    return tuple(t for t in _towns() if match(t))


def town(name: str, *, province: str | None = None, canton: str | None = None,
         parish: str | None = None) -> Town:
    """The one Tabla 19 row with this name.

    >>> t = town("Guayaquil")
    >>> t.z, t.zone, t.region
    (0.4, 'V', 'costa')

    Raises :class:`TownNotFoundError` (with similar names) or
    :class:`AmbiguousTownError`.
    """
    if not _key(name):
        raise TownNotFoundError("give a town name")
    found = tuple(dict.fromkeys(     # the table prints a few rows twice
        find_towns(name, province=province, canton=canton, parish=parish)))
    if len(found) > 1:
        raise AmbiguousTownError(name, found)
    if not found:
        same = find_towns(name)
        near = same or find_towns(name.split()[0], contains=True)
        hint = "; ".join(str(t) for t in near[:6])
        raise TownNotFoundError(
            f"{name!r} is not in Tabla 19" + (" with those filters" if same else "")
            + (f". Similar: {hint}" if hint else "")
            + ". For a point that is not listed, use zone_at(lat, lon).")
    return found[0]
