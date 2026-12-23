# Moving from codeSpectra

apeQuake replaces codeSpectra. This page maps the old names to the new ones and
lists what differs.

| codeSpectra | apeQuake |
|---|---|
| `ASCE7_10(Ss=, S1=, site_class=, TL=)` | `ASCE7_10Spectrum(ss, s1, site_class, tl)` |
| `ASCE7_16(..., allow_site_specific_exception=True)` | `ASCE7_16Spectrum(ss, s1, site_class, tl, allow_exception=True)` |
| `ASCE7_22.from_site_adjusted(SMS, SM1, ...)` | `ASCE7_22Spectrum(sms, sm1, tl, site_class)` |
| `ASCE7_22.from_mprs(periods, sa, ...)` | `ASCE7_22MultiPeriodSpectrum(periods, sa, tl, site_class)` |
| `NECSEDS2015(Z=, soil=, region=)` | `NECSpectrum(z=, site_class=, region=)` |
| `NCh433(zone=, soil=, category=)` | [`NCh433Spectrum(zone, site_class, category)`](code-spectrum-nch433.md) |
| `site.design_spectrum()` / `.elastic_spectrum()` | the model itself |
| `spectrum.at(T)` | `model.sa(T)` (always an array) |
| `spectrum.displacement(T)` | `model.sd(T)` |
| `spectrum.control_periods` | `model.knee_periods()`, or attributes such as `model.ts` |
| `TabulatedSpectrum(T, Sa)` | `TabulatedSpectrum(T, sa, label=, units=, tl=)` |
| `scaled`, `reduced`, `envelope`, `floored_by`, `capped_by`, `peak` | [same names](code-spectrum-operations.md) |
| `site.report().to_text()` / `.to_markdown()` | `model.clause_report()` / `clause_report(markdown=True)` |
| `compare([a, b])` | `plot_spectra(a, b)` |
| `to_etabs`, `to_sap2000`, `to_opensees`, `to_csv`, `to_json` | same names, `units=` instead of `unit=` |
| `codes.asce7.elf`, `site.seismic_design_category` | [`apeQuake.design.asce7`](design.md) |
| `codes.nec.elf` | [`apeQuake.design.nec`](design.md) |
| `Tabla19.load().by_name("Quito")` | [`town("Quito")`](nec-hazard.md#look-up-a-town-by-name) |
| `Tabla19.load().nearest(lat, lon, gazetteer)` | `zone_at(lat, lon).nearest_listed` |
| `nec_site_from_poblacion(p, soil=)` | `NECSpectrum(z=t.z, site_class=, region=t.region)` |

## Results that change

- **ASCE 7-16 base shear, Site Class D with `S1 ≥ 0.2`.** codeSpectra omits the 1.5
  factor of §11.4.8 exception 2, so `Cs` is up to 33 % low for `T > Ts`. In
  apeQuake, pass `site_class=` to apply it.
- **NEC spectrum below `T0`.** codeSpectra leaves out the ascending branch by default
  and `NECSpectrum` includes it. For design, use `reduced()` or build the model with
  `ascending_branch=False`.
- **ASCE 7-16 vertical spectrum.** apeQuake applies the §11.9.2 floor of one-half of
  the horizontal spectrum.
- **ASCE 7-22 multi-period, Site Class C.** `SM1` inferred from the ordinates uses the
  1–2 s window of §21.4.

## What was not moved

- `ContourHazardMap` (Palacios et al. 2023 PGA contours). Use the
  [IG-EPN hazard](seismic-hazard.md), which gives values at a point instead of 0.1 g
  bands and ships with the library.
- `Gazetteer` and the GeoNames coordinates. Each Tabla 19 row carries the coordinates
  of its parish.
