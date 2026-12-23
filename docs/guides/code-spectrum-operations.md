# Spectrum operations

Every code spectrum model has operations that return a new model, a
`DerivedSpectrum`. The result plots, compares, exports and combines like any
code spectrum, and keeps every corner period of the spectra it came from.

```python
from apeQuake.code_spectrum.codes import ASCE7_16Spectrum, NECSpectrum

a = ASCE7_16Spectrum(ss=1.5, s1=0.6, site_class="C", tl=8.0)
n = NECSpectrum(z=0.4, site_class="D", region="costa")

a.scaled(1.5)                                   # every ordinate x 1.5
a.reduced(8.0, Ie=1.25)                         # Sa Ie / R
n.reduced(6.0, Ie=1.3, phi_p=0.9, phi_e=0.9)    # NEC: I Sa / (R phiP phiE)
a.envelope(n)                                   # point-wise maximum
site.floored_by(a, 0.80)                        # ASCE 7 21.3: >= 80 % of 11.4
n.capped_by(a)                                  # point-wise minimum
a.peak()                                        # (T, Sa) of the maximum

rec.code_spectrum.add(a.envelope(n, label="NEC / ASCE envelope"))
```

| Method | Result |
|---|---|
| `scaled(f)` | `f · Sa` |
| `reduced(R, Ie=1, phi_p=1, phi_e=1)` | `Sa · Ie / (R φP φE)` |
| `envelope(*others)` | `max(Sa, other.Sa, …)` |
| `floored_by(other, ratio=1)` | `max(Sa, ratio · other.Sa)` |
| `capped_by(other, ratio=1)` | `min(Sa, ratio · other.Sa)` |
| `peak(t_max=4)` | `(T, Sa)` at the maximum ordinate |

`parameters()` of the result lists the factors and the codes it was built
from. `sd()` is the generic `Sa g (T/2π)²`. `NECSpectrum.reduced` always takes
the plateau down to `T = 0`, like `reduced_sa`: NEC does not allow the ascending
branch for the fundamental mode. Other operations keep it, so build the spectrum
with `ascending_branch=False` before scaling or enveloping it for design.

## A spectrum from its ordinates

`TabulatedSpectrum` turns the result of a site-specific study into a model, so it
can use the operations above and the exports:

```python
from apeQuake.code_spectrum import TabulatedSpectrum

site = TabulatedSpectrum(T, sa, label="Site study", units="g")
site.floored_by(a, 0.80)
```

It is linear between ordinates and holds the first one below the first period.
Beyond the last period `Tn` it decays as `Tn / T`, and as `Tn TL / T²` past `tl` if
given.

## Clause citations

Every model cites the clause, table or equation behind each parameter:

```python
print(a.clause_report())            # text
a.clause_report(markdown=True)      # for a calculation package
a.clause_table()                    # DataFrame
```

```text
ASCE7-16
--------
ss    1.5 g  Mapped MCE_R acceleration, short period  11.4.2
Fa    1.2    Short-period site coefficient            11.4.4, Table 11.4-1
SDS   1.2 g  2/3 SMS                                  11.4.5, Eq. 11.4-3
...
```

Values you enter directly (`from_sds_sd1`, or `fa=` in `NECSpectrum`) read `given`
instead of a clause. The report of a derived spectrum includes those it came from.

## Plotting without a record

```python
from apeQuake.code_spectrum import plot_spectra

plot_spectra(a, n, labels=["ASCE 7-16", "NEC"], knees=True)
```

To compare with a record, use `rec.code_spectrum.plot()`.
