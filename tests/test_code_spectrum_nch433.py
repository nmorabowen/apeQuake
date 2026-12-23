"""NCh433.Of1996 Mod.2009 / DS 61: values from the PDF (Tablas 6.1-6.4, Eqs. 6-8 to 6-10).

Agreement with codeSpectra's ``NCh433`` was checked outside the suite.
"""
import numpy as np
import pytest

from apeQuake.code_spectrum import get_model_class
from apeQuake.code_spectrum.codes import NCh433Spectrum

T = np.linspace(0.0, 5.0, 251)


@pytest.mark.parametrize("zone, ao", [(1, 0.2), ("2", 0.3), (3, 0.4)])
def test_tabla_6_2(zone, ao):
    assert NCh433Spectrum(zone, "B").ao == ao


@pytest.mark.parametrize("sc, row", [
    ("A", (0.90, 0.15, 0.20, 1.00, 2.0)), ("B", (1.00, 0.30, 0.35, 1.33, 1.5)),
    ("C", (1.05, 0.40, 0.45, 1.40, 1.6)), ("D", (1.20, 0.75, 0.85, 1.80, 1.0)),
    ("E", (1.30, 1.20, 1.35, 1.80, 1.0)),
])
def test_tabla_6_3(sc, row):
    m = NCh433Spectrum(1, sc)
    assert (m.s, m.to, m.t_prime, m.n, m.p) == row


def test_spectrum_eqs_6_8_and_6_9_by_hand():
    m = get_model_class("NCh 433")(zone=3, site_class="d", category="IV")
    # at T = To alpha = 5.5 / 2 for every soil; at T = 0 alpha = 1
    np.testing.assert_allclose(m.sa([0.0, 0.75]), [1.2 * 1.2 * 0.4, 1.2 * 1.2 * 0.4 * 2.75])
    x = 2.0 / 0.75
    assert m.alpha(2.0)[0] == pytest.approx((1 + 4.5 * x) / (1 + x**3))


def test_r_star_and_design_spectrum():
    m = NCh433Spectrum(2, "B")
    r = 1.0 + 1.0 / (0.1 * 0.3 + 1.0 / 7.0)
    assert m.reduction_factor(1.0, 7.0) == pytest.approx(r)
    np.testing.assert_allclose(m.design(1.0, 7.0).sa(T), m.sa(T) / r)
    with pytest.raises(ValueError, match="category="):
        m.reduced(7.0, Ie=1.2)                            # I would count twice
    with pytest.raises(ValueError, match="t_star"):
        m.reduction_factor(0.0, 7.0)


def test_seismic_coefficient_limits():
    m = NCh433Spectrum(2, "D")
    sao = 1.2 * 0.3
    assert m.c_min == pytest.approx(sao / 6.0)
    printed = {2: 0.90, 3: 0.60, 4: 0.55, 5.5: 0.40, 6: 0.35, 7: 0.35}      # Tabla 6.4
    for r, k in printed.items():
        assert m.c_max(r) == pytest.approx(k * sao)


def test_importance_is_stated():
    assert NCh433Spectrum(2, "B").notes() == ()
    m = NCh433Spectrum(2, "B", "III")
    assert "I = 1.2" in m.notes()[0] and m.notes() == m.design(1.0, 7.0).notes()


@pytest.mark.parametrize("args, match", [
    ((4, "B"), "zone"), ((2, "F"), "special study"), ((2, "G"), "site_class"),
    ((2, "B", "V"), "category"),
])
def test_validation(args, match):
    with pytest.raises(ValueError, match=match):
        NCh433Spectrum(*args)
