"""Clause citations, tabulated spectra, plot_spectra and the JSON export."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from apeQuake import Record
from apeQuake.code_spectrum import (
    MPRS_PERIODS,
    TabulatedSpectrum,
    available_codes,
    plot_spectra,
    to_etabs,
    to_json,
)
from apeQuake.code_spectrum.codes import (
    ASCE7_10Spectrum,
    ASCE7_16Spectrum,
    ASCE7_22MultiPeriodSpectrum,
    ASCE7_22Spectrum,
    NCh433Spectrum,
    NECSpectrum,
)

A16 = ASCE7_16Spectrum(1.5, 0.6, "C", 8.0)
NEC = NECSpectrum(z=0.4, site_class="D")
MODELS = [
    ASCE7_10Spectrum(1.5, 0.6, "D", 8.0), A16, A16.vertical(),
    ASCE7_22Spectrum(1.5, 0.9, 8.0, "C"),
    ASCE7_22MultiPeriodSpectrum(MPRS_PERIODS, np.linspace(1.0, 0.1, 22), 8.0, "C"),
    NEC, NCh433Spectrum(2, "B"),
]


def test_every_registered_code_is_covered_here():
    assert set(available_codes()) <= {m.code for m in MODELS}


@pytest.mark.parametrize("model", MODELS, ids=lambda m: m.code)
def test_every_parameter_cites_a_clause(model):
    assert set(model.parameters()) == set(model.clauses)
    t = model.clause_table()
    assert list(t.symbol) == list(model.parameters())
    assert (t.clause != "").all() and (t.description != "").all()


def test_given_values_do_not_cite_a_table():
    t = ASCE7_16Spectrum.from_sds_sd1(1.0, 0.6, 8.0).clause_table().set_index("symbol")
    assert t.clause["SDS"] == t.clause["SMS"] == "given" and "Fa" not in t.index
    t = NECSpectrum(z=0.4, site_class="D", fa=1.3).clause_table().set_index("symbol")
    assert t.clause["Fa"] == "given" and "Tabla 4" in t.clause["Fd"]
    assert (NEC.clause_table().clause != "given").all()


def test_clause_report_formats():
    text = A16.clause_report()
    assert "Table 11.4-1" in text and text.splitlines()[0] == "ASCE7-16"
    md = A16.reduced(8.0).clause_report(markdown=True)
    assert "| R | 8 |" in md and "| SDS | 1.2 g |" in md      # the operation, then its source


def test_notes_follow_derived_spectra_except_nec_reduced(tmp_path):
    env = NEC.scaled(1.5).envelope(A16)
    assert env.notes() == NEC.notes() != ()
    assert env.clause_report().count("ascending branch") == 1
    assert "ascending branch" in to_etabs(env, tmp_path / "e.txt").read_text()
    assert NEC.reduced(8.0).notes() == ()                     # it uses the plateau


# ------------------------------------------------------------ tabulated
def test_tabulated_interpolates_and_decays():
    m = TabulatedSpectrum([0.1, 0.5, 2.0], [0.5, 1.0, 0.4], tl=4.0)
    np.testing.assert_allclose(m.sa([0.0, 0.1, 0.3, 2.0, 4.0, 8.0]),
                               [0.5, 0.5, 0.75, 0.4, 0.2, 0.4 * 2.0 * 4.0 / 64.0])
    assert TabulatedSpectrum([0.1, 2.0], [0.5, 0.4]).sa(8.0)[0] == pytest.approx(0.1)
    g = TabulatedSpectrum([0.0, 1.0], [9.80665, 4.903325], units="m/s2")
    np.testing.assert_allclose(g.sa([0.0, 1.0]), [1.0, 0.5])


def test_tabulated_site_specific_floor():
    s = TabulatedSpectrum([0.0, 0.5, 2.0], [0.3, 1.0, 0.3], label="Site study")
    f = s.floored_by(A16, 0.8)
    T = np.linspace(0, 2, 101)
    np.testing.assert_allclose(f.sa(T), np.maximum(s.sa(T), 0.8 * A16.sa(T)))
    assert "Site study" in f.code and 0.5 in f.default_periods()


@pytest.mark.parametrize("T, sa, match", [
    ([0.0, 1.0], [1.0], "length"), ([1.0], [1.0], "increasing"),
    ([0.0, 0.0], [1.0, 1.0], "increasing"), ([0.0, 1.0], [1.0, np.nan], "finite"),
    ([-1.0, 1.0], [1.0, 1.0], ">= 0"),
])
def test_tabulated_validation(T, sa, match):
    with pytest.raises(ValueError, match=match):
        TabulatedSpectrum(T, sa)


# ------------------------------------------------------- plot and JSON
def test_plot_spectra():
    fig, ax = plot_spectra(A16, NEC, labels=["a", "b"], units="m/s2", knees=True, show=False)
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["a", "b"]
    T, sa = ax.lines[0].get_data()
    np.testing.assert_allclose(sa, 9.80665 * A16.sa(T))
    assert A16.ts in T
    plt.close(fig)
    with pytest.raises(ValueError, match="labels"):
        plot_spectra(A16, labels=["a", "b"], show=False)
    with pytest.raises(ValueError, match="at least one"):
        plot_spectra(show=False)


@pytest.mark.parametrize("model", [*MODELS, NEC.reduced(8.0)], ids=lambda m: m.code)
def test_json_export_is_strict_and_complete(model, tmp_path):
    def refuse(token):
        raise AssertionError(token)

    d = json.loads(to_json(model, tmp_path / "s.json").read_text(encoding="utf-8"),
                   parse_constant=refuse)
    assert d["code"] == model.code and d["units"] == "g" and d["notes"] == list(model.notes())
    assert [p["symbol"] for p in d["parameters"]] == list(model.clause_table().symbol)
    np.testing.assert_allclose(d["Sa"], model.sa(d["T"]), atol=1e-5)


def test_json_writes_null_where_the_code_gives_no_value(tmp_path):
    d = json.loads(to_json(A16.vertical(), tmp_path / "v.json", [1.0, 3.0]).read_text())
    assert d["Sa"][1] is None


def test_json_through_the_composite(tmp_path):
    rec = Record(x=np.zeros(10), dt=0.01)
    rec.code_spectrum.add("NCh433", zone=2, site_class="B")
    assert rec.code_spectrum.export("NCh433", tmp_path / "a.json", format="json").exists()
