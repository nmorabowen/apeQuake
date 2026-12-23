# Scaling a set of records

`RecordSet` finds the scale factors that bring a set of horizontal pairs up to a
target spectrum, and checks every condition of **ASCE 7-22 §16.2** or
**NEC-SE-DS §6.2.2 f**.

```python
from apeQuake import Record
from apeQuake.code_spectrum.codes import ASCE7_22Spectrum, NECSpectrum
from apeQuake.scaling import RecordSet

records = [
    Record.from_files(x="r1_E.AT2", y="r1_N.AT2", name="r1"),
    # ...
]
rs = RecordSet(records)          # every record needs X, Y and units

fit = rs.scale_nec(NECSpectrum(z=0.4, site_class="D", region="sierra"), t=1.2)

fit.ok                           # no check fails
fit.checks()                     # one row per condition, with its clause
fit.table()                      # factor and shape misfit of each pair
fit.periods, fit.mean, fit.target
fit.scaled_records()             # new records, ready to use
```

For ASCE 7-22 the target is the **MCE_R** spectrum. A code spectrum at design level
raises.

```python
target = ASCE7_22Spectrum(sms, sm1, tl, "D", level="mcer")
fit = rs.scale_asce7_22(target, t1=(1.1, 1.4), t_90=0.15)
```

## What each code asks

| | ASCE 7-22 | NEC-SE-DS |
|---|---|---|
| Pairs | at least 11 | from at least 3 events |
| Spectrum of a pair | maximum direction (RotD100) | SRSS of the components |
| Average of the set | at least 90 % of the target at every period, and generally matches or exceeds it | at least the target at every period |
| Range of periods | `0.2 min(t1)`, or `t_90` if shorter, to `2 max(t1)` | `0.2 T` to `1.5 T` |
| Response for design | see §16.4 | maximum; average with 7 or more analyses |

Both components of a pair get the same factor.

- `t_90` is the period of the highest mode needed for 90 % of the mass. Without it,
  that check is left for you to confirm.
- `upper_ratio` can go down to 1.5 if dynamic analysis justifies it (§16.2.3.1). The
  check is then left for you to confirm.
- In `checks()`, `ok` is `None` for whatever the library cannot tell, such as whether
  the records come from different events. `fit.ok` ignores those rows: read them.

!!! note "Two interpretations"
    - ASCE 7-22 says the average "generally matches or exceeds" the target without a
      number. It is read here as an average ratio of at least 1.0 over the range, with
      periods spaced logarithmically.
    - NEC speaks of a single `T`. With two periods, the range covers both.

## How the factors are chosen

The codes limit the average and leave the individual factors to you. Here, each pair
is first fitted to the shape of the target, so that its mean `ln(Sa / target)` is zero
over the range. One common factor then raises the average just enough to comply.

To check factors that you already have:

```python
rs.scale_nec(target, t=1.2, factors=[1.8, 2.1, 0.9])
```

## Plot

```python
fit.plot()                       # units=, t_max=, log=, ax=
```

It draws the scaled pairs, their average, the target and, for ASCE 7-22, the 90 %
limit. The period range of the code is shaded, and a marker shows where the average is
lowest relative to the target.

## Export to OpenSees and ETABS

```python
from apeQuake.scaling import to_etabs, to_opensees

to_opensees(fit, "records", units="m/s2")                  # value files + records.tcl
to_opensees(fit, "records", units="m/s2", style="python")  # value files + records.py
to_etabs(fit, "records_etabs", units="g")
```

Each call writes one file per component and `factors.csv`, with the factor, time step,
number of points, peaks and files of each pair.

!!! warning "The values are already scaled"
    Do not apply the factors again in the program. Only convert the units, e.g. 9.81
    in a model in metres if you export in g.

**OpenSees.** The script defines two `Path` series per pair and a list `pairs` with the
name, both tags, the time step and the number of points:

```tcl
source records/records.tcl
foreach p $pairs {
    lassign $p name tagX tagY dt npts
    # build the model, then:
    pattern UniformExcitation 1 1 -accel $tagX
    pattern UniformExcitation 2 2 -accel $tagY
}
```

If the set does not meet the code, the script says so in its header.

**ETABS and SAP2000.** Import each file with *Define > Functions > Time History > From
File*: *Values at Equal Intervals of* the `dt [s]` in `factors.csv`, one point per line,
and *Header Lines to Skip* as stated on the first line of the file.

Use a new folder for each set. Exporting to a used one overwrites files of the same name
and leaves the others.

## Before using the records

- **The filters count.** The spectra and `scaled_records()` both use the pipeline of
  `record.response_spectra`.
- **The vertical component is left out** of `scaled_records()`. ASCE 7-22 scales it
  separately, to a vertical target.
- **Selection is up to you:** magnitude, distance, mechanism and soil. Large factors or
  a large `misfit` suggest that a record does not suit the target.
- **Orientation in the model** (§16.2.4), near-fault rotation and spectral matching
  (§16.2.3.3) are not covered.
