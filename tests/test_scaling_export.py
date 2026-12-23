"""Plot of a scaled set and its time-history files for OpenSees and ETABS."""
import sys
import types

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from apeQuake import Record
from apeQuake.code_spectrum import TabulatedSpectrum
from apeQuake.scaling import RecordSet, to_etabs, to_opensees

TARGET = TabulatedSpectrum([0.0, 0.2, 0.6, 3.0], [0.4, 1.0, 1.0, 0.2], label="Site study")


def pair(seed, dt=0.01, units="g", k=1.0, name=None):
    rng = np.random.default_rng(seed)
    t = np.arange(int(12.0 / dt)) * dt
    env = (t / 3.0) * np.exp(1.0 - t / 3.0)
    f = np.geomspace(0.2, 15.0, 40)
    xy = [k * 0.03 * env * np.sin(2 * np.pi * np.outer(t, f) + rng.uniform(0, 6.28, 40)).sum(axis=1)
          for _ in range(2)]
    return Record(x=xy[0], y=xy[1], dt=dt, units=units, name=name)


@pytest.fixture(scope="module")
def fit():
    return RecordSet([
        pair(1, name="Pedernales 2016 / Estación {APED} $1"),
        pair(2, dt=0.005, units="cm/s2", k=981.0),
        pair(3, name="Chi-Chi"),
    ]).scale_nec(TARGET, t=1.0)


# -------------------------------------------------------------------- plot
def test_plot_shows_what_was_checked(fit):
    fig, ax = fit.plot(units="m/s2", show=False)
    lines = {ln.get_label(): ln for ln in ax.lines}
    T, avg = lines["Average of the pairs"].get_data()
    at = np.isin(T, fit.periods)
    np.testing.assert_allclose(avg[at], 9.80665 * fit.mean, rtol=1e-10)
    np.testing.assert_allclose(lines["Target, Site study"].get_ydata(), 9.80665 * TARGET.sa(T))
    assert "Lowest average / target: 1.00" in lines
    assert not any("of the target" in str(k) for k in lines)      # NEC: the limit is the target
    assert "SRSS [m/s2]" in ax.get_ylabel()
    plt.close(fig)


def test_plot_asce_limit_log_and_given_axes(fit):
    _, ax0 = plt.subplots()
    r = RecordSet(fit.records).scale_asce7_22(TARGET, t1=1.0)
    fig, ax = r.plot(ax=ax0, log=True, t_max=1.0, show=False)
    assert ax is ax0 and ax.get_xscale() == "log" and ax.get_xlim()[1] == pytest.approx(1.0)
    assert any(ln.get_label() == "90% of the target" for ln in ax.lines)
    plt.close(fig)
    with pytest.raises(ValueError, match="t_max"):
        r.plot(t_max=0.1, show=False)


# ------------------------------------------------------------------ export
def expected(fit, i, comp, k=1.0):
    return k * fit.scaled_records()[i].df[comp].to_numpy()


def test_etabs_files(fit, tmp_path):
    t = to_etabs(fit, tmp_path / "new" / "folder", units="m/s2")
    out = tmp_path / "new" / "folder"
    assert list(t["dt [s]"]) == [0.01, 0.005, 0.01] and len(list(out.glob("*.txt"))) == 6
    f = out / t.file_Y[1]
    head = f.read_text(encoding="utf-8").splitlines()
    skip = int(head[0].split(":")[1])
    assert "equal intervals of 0.005 s" in "".join(head[:skip])
    v = np.loadtxt(f, skiprows=skip, encoding="utf-8")
    np.testing.assert_allclose(v, expected(fit, 1, "Y", 0.01), rtol=1e-7, atol=1e-12)
    assert v.size == t.npts[1] and np.abs(v).max() == pytest.approx(t.peak_Y[1])
    csv = pd.read_csv(out / "factors.csv")
    np.testing.assert_allclose(csv.factor, fit.factors)
    assert list(csv.record) == list(fit.names)


def test_file_names_are_plain_and_unique(tmp_path):
    same = RecordSet([pair(1, name="a/b"), pair(2, name="a:b"), pair(3, name="ñ" * 300)])
    t = to_etabs(same.scale_nec(TARGET, t=1.0), tmp_path)
    names = [*t.file_X, *t.file_Y]
    assert len(set(names)) == 6 and all(n.isascii() and len(n) < 80 for n in names)


def test_opensees_python_script(fit, tmp_path, monkeypatch):
    calls = []
    ops = types.ModuleType("openseespy.opensees")
    ops.timeSeries = lambda *a: calls.append(a)
    pkg = types.ModuleType("openseespy")
    pkg.opensees = ops
    monkeypatch.setitem(sys.modules, "openseespy", pkg)
    monkeypatch.setitem(sys.modules, "openseespy.opensees", ops)
    to_opensees(fit, tmp_path, style="python", tag=11)
    script = tmp_path / "records.py"
    ns = {"__file__": str(script)}
    exec(script.read_text(encoding="utf-8"), ns)
    assert [c[1] for c in calls] == [11, 12, 13, 14, 15, 16]
    assert [p[1:4] for p in ns["pairs"]] == [(11, 12, 0.01), (13, 14, 0.005), (15, 16, 0.01)]
    for i, (_, _, _, dt, _, path) in enumerate(calls):
        assert dt == [0.01, 0.005, 0.01][i // 2]
        np.testing.assert_allclose(np.loadtxt(path), expected(fit, i // 2, "XY"[i % 2],
                                                              [1, 1 / 980.665, 1][i // 2]),
                                   rtol=1e-7, atol=1e-12)


def test_opensees_tcl_script_and_warning(fit, tmp_path):
    to_opensees(fit, tmp_path)
    s = (tmp_path / "records.tcl").read_text(encoding="utf-8")
    assert s.isascii() and s.count("timeSeries Path") == 6 and "WARNING" not in s
    assert s.count("{") == s.count("}") and "$1" not in s
    low = RecordSet(fit.records).scale_nec(TARGET, t=1.0, factors=0.5 * fit.factors)
    to_opensees(low, tmp_path)
    assert "WARNING, conditions not met: Minimum" in (tmp_path / "records.tcl").read_text()


def test_opensees_arguments(fit, tmp_path):
    with pytest.raises(ValueError, match="tag"):
        to_opensees(fit, tmp_path / "x", tag=0)
    with pytest.raises(ValueError, match="style"):
        to_opensees(fit, tmp_path / "x", style="matlab")
    assert not (tmp_path / "x").exists()
