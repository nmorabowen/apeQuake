"""Scaling of record sets: ASCE 7-22 16.2 and NEC-SE-DS 6.2.2 f."""
import numpy as np
import pytest

from apeQuake import Record
from apeQuake.code_spectrum import TabulatedSpectrum
from apeQuake.code_spectrum.codes import ASCE7_22Spectrum, NECSpectrum
from apeQuake.scaling import RecordSet

DT = 0.01
MCER = ASCE7_22Spectrum(1.5, 0.9, 8.0, "D", level="mcer")
NEC = NECSpectrum(z=0.4, site_class="D", region="sierra")


def motion(seed, n=2000, dt=DT):
    rng = np.random.default_rng(seed)
    t = np.arange(n) * dt
    env = (t / 4.0) * np.exp(1.0 - t / 4.0)
    f = np.geomspace(0.15, 20.0, 60)
    ph = rng.uniform(0, 2 * np.pi, f.size)
    return 0.03 * env * np.sin(2 * np.pi * np.outer(t, f) + ph).sum(axis=1)


def record(seed, k=1.0, units="g", **kw):
    return Record(x=k * motion(2 * seed), y=k * motion(2 * seed + 1), dt=DT, units=units,
                  name=f"r{seed}", **kw)


@pytest.fixture(scope="module")
def eleven():
    return RecordSet([record(i, k) for i, k in enumerate(np.linspace(0.3, 3.0, 11))])


# ------------------------------------------------------- spectrum of a pair
def test_pair_spectrum_against_rotd_and_components():
    rec = record(1)
    rs, T = rec.response_spectra, np.geomspace(0.1, 4.0, 40)
    mx = rs.pair_spectrum(T)
    srss = rs.pair_spectrum(T, kind="srss")
    assert rs.periods is None                                  # does not touch the cache
    r100 = rs.rotd(T)["RotD100"]                               # 1 deg steps: slightly low
    assert np.all(mx >= r100 * (1 - 1e-12))
    np.testing.assert_allclose(mx, r100, rtol=5e-5)
    rs.compute(T)
    np.testing.assert_allclose(srss, np.hypot(rs.Sa["X"], rs.Sa["Y"]), rtol=1e-12)
    assert np.all(srss >= mx * (1 - 1e-12))
    with pytest.raises(ValueError, match="kind"):
        rs.pair_spectrum(T, kind="geomean")


# ------------------------------------------------------------- known answers
@pytest.mark.parametrize("kind", ["maximum", "srss"])
def test_recovers_known_factors(kind):
    """Copies of one motion, scaled by known amounts, to 2.5 times its own spectrum."""
    k = np.array([0.5, 1.0, 2.0, 4.0])
    rs = RecordSet([record(3, ki) for ki in k])
    T = np.geomspace(0.05, 5.0, 3000)
    own = record(3).response_spectra.pair_spectrum(T, kind=kind)
    target = TabulatedSpectrum(T, 2.5 * own)
    fit = rs.scale_nec(target, t=1.0) if kind == "srss" else rs.scale_asce7_22(target, t1=1.0)
    np.testing.assert_allclose(fit.factors, 2.5 / k, rtol=2e-3)
    np.testing.assert_allclose(fit.ratio, 1.0, atol=3e-3)
    np.testing.assert_allclose(fit.table().misfit, 0.0, atol=2e-3)


def test_units_do_not_change_the_result():
    fit = RecordSet([record(1), record(2, 980.665, "cm/s2"), record(3, 9.80665, "m/s2")]
                    ).scale_nec(NEC, t=0.8)
    ref = RecordSet([record(1), record(2), record(3)]).scale_nec(NEC, t=0.8)
    np.testing.assert_allclose(fit.factors, ref.factors, rtol=1e-12)


# --------------------------------------------------------------------- rules
def test_asce_7_22(eleven):
    fit = eleven.scale_asce7_22(MCER, t1=(1.0, 1.4), t_90=0.15)
    assert fit.period_range == pytest.approx((0.15, 2.8))
    assert fit.ratio.min() >= 0.90 - 1e-9 and fit.ratio.mean() >= 1.0 - 1e-9
    # one of the two conditions governs: no more scaling than needed
    assert min(fit.ratio.min() - 0.90, fit.ratio.mean() - 1.0) == pytest.approx(0.0, abs=1e-9)
    assert fit.ok and list(fit.checks().ok) == [True] * 5
    # independent check of the average
    sa = [f * r.response_spectra.rotd(fit.periods)["RotD100"]
          for f, r in zip(fit.factors, eleven.records)]
    np.testing.assert_allclose(np.mean(sa, axis=0), fit.mean, rtol=5e-5)


def test_asce_7_22_conditions_reported(eleven):
    fit = RecordSet(eleven.records[:7]).scale_asce7_22(MCER, t1=1.0, upper_ratio=1.5)
    assert fit.period_range == pytest.approx((0.2, 1.5))
    assert list(fit.checks().ok) == [False, None, None, True, True] and not fit.ok
    with pytest.raises(ValueError, match="MCE_R"):
        eleven.scale_asce7_22(ASCE7_22Spectrum(1.5, 0.9, 8.0, "D"), t1=1.0)
    with pytest.raises(ValueError, match="upper_ratio"):
        eleven.scale_asce7_22(MCER, t1=1.0, upper_ratio=1.2)


def test_nec(eleven):
    fit = eleven.scale_nec(NEC, t=1.2)
    assert fit.period_range == pytest.approx((0.24, 1.8))
    assert fit.ratio.min() == pytest.approx(1.0)
    assert fit.ok and "average" in fit.checks().value[2]
    assert "maximum" in RecordSet(eleven.records[:3]).scale_nec(NEC, t=1.2).checks().value[2]
    assert not RecordSet(eleven.records[:2]).scale_nec(NEC, t=1.2).ok
    assert set(NEC.notes()) <= set(fit.notes)


def test_target_corners_are_in_the_grid(eleven):
    fit = eleven.scale_nec(NEC, t=1.0)
    assert NEC.tc in fit.periods


def test_given_factors_are_checked_not_changed(eleven):
    f = eleven.scale_nec(NEC, t=1.2).factors
    assert eleven.scale_nec(NEC, t=1.2, factors=f).ok
    low = eleven.scale_nec(NEC, t=1.2, factors=0.95 * f)
    np.testing.assert_array_equal(low.factors, 0.95 * f)
    assert not low.ok and low.ratio.min() == pytest.approx(0.95)
    with pytest.raises(ValueError, match="2 factors for 11"):
        eleven.scale_nec(NEC, t=1.2, factors=[1.0, 2.0])


# ------------------------------------------------------------ scaled records
def test_scaled_records_reproduce_the_average():
    recs = [record(i, 981.0, "cm/s2") for i in range(3)]
    recs[0].response_spectra.add_filter(recs[0].filter.band_pass, Tc_low=0.05, Tc_high=5.0)
    before = [r.df.copy() for r in recs]
    fit = RecordSet(recs).scale_nec(NEC, t=1.0)
    out = fit.scaled_records()
    assert [r.units for r in out] == ["cm/s2"] * 3 and out[0].components == ("X", "Y")
    ones = RecordSet(out).scale_nec(NEC, t=1.0, factors=[1.0, 1.0, 1.0])
    np.testing.assert_allclose(ones.mean, fit.mean, rtol=1e-10)      # filters included once
    for r, b in zip(recs, before):
        assert r.df.equals(b)


def test_coarse_time_step_is_noted():
    recs = [record(i) for i in range(3)]
    assert not any("Time step" in n for n in RecordSet(recs).scale_nec(NEC, t=1.0).notes)
    assert any("Time step" in n for n in RecordSet(recs).scale_nec(NEC, t=0.3).notes)


def test_validation():
    r = record(1)
    with pytest.raises(ValueError, match="at least one"):
        RecordSet([])
    with pytest.raises(ValueError, match="units"):
        RecordSet([record(1, units=None)])
    with pytest.raises(ValueError, match="X and Y"):
        RecordSet([Record(x=motion(1), dt=DT, units="g")])
    with pytest.raises(ValueError, match="twice"):
        RecordSet([r, r])
    with pytest.raises(ValueError, match="no motion"):
        RecordSet([Record(x=np.zeros(99), y=np.zeros(99), dt=DT, units="g")]).scale_nec(NEC, t=1.0)
    with pytest.raises(ValueError, match="t must be"):
        RecordSet([r]).scale_nec(NEC, t=0.0)
