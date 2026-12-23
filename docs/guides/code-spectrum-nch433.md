# NCh433 (Chile) design spectrum

`NCh433Spectrum` is the modal spectrum of **NCh433.Of1996 Mod.2009 with DS 61
(2011)**, section 6.3.5. Its tables and equations were checked against the PDF.

```python
from apeQuake.code_spectrum.codes import NCh433Spectrum

m = NCh433Spectrum(zone=2, site_class="B", category="II")
m.sa([0.0, 0.3, 1.0])                 # I S Ao alpha(T), in g

m.reduction_factor(t_star=1.0, ro=7)  # R* = 6.785 (Eq. 6-10)
m.design(t_star=1.0, ro=7)            # the spectrum divided by R* (Eq. 6-8)

m.c_min, m.c_max(7)                   # limits of the seismic coefficient
```

| Quantity | Source |
|---|---|
| `Ao` by zone, `I` by category | Tablas 6.2 and 6.1 |
| `S`, `To`, `p` (and `T'`, `n`, for static analysis) by soil type | Tabla 6.3 |
| `α(T) = (1 + 4.5 (T/To)^p) / (1 + (T/To)³)` | Eq. 6-9 |
| `R* = 1 + T* / (0.10 To + T*/Ro)` | Eq. 6-10 |
| `c_min = S Ao / 6g` | 6.2.3.1.1 |
| `c_max(R)` | Tabla 6.4 |

!!! warning "`Sa` includes the importance coefficient"
    Unlike the ASCE 7 and NEC models, `sa()` already contains `I`, as in Eq. 6-8.
    Keep `category="II"` (`I = 1`) to compare codes. `reduced(..., Ie=)` raises,
    because `I` would count twice.

- `T*` is the period of the mode with the largest translational mass in the
  direction of analysis, so `R*` is one number per direction.
- Base shear limits (6.3.7) are `I c_min P` and `I c_max P`.
- `c_max` is linear between the values of `R` in Tabla 6.4. The standard prints
  only those values, so the interpolation is an interpretation.
- Soil type F raises: it needs a special study.

**Not implemented:** Eq. 6-11 (alternative `R*` for wall buildings), the static
coefficient of Eq. 6-2, the `f` reduction of Eq. 6-3 and the displacement spectrum
of 6.3.5.5 (`Cd*`).
