"""Lookup of NEC-SE-DS Tabla 19 by town name."""
import pytest

from apeQuake.nec import AmbiguousTownError, TownNotFoundError, find_towns, table19, town


def test_no_page_of_the_table_is_repeated():
    # Regression: the page shared by two parts of the PDF was parsed twice (545 rows).
    t = table19()
    assert len(t) == 515
    assert ((t.poblacion == "PALLATANGA") & (t.canton == "PALLATANGA")).sum() == 1


@pytest.mark.parametrize("name, z, region", [
    ("Quito", 0.40, "sierra"), ("cuenca", 0.25, "sierra"), ("GUAYAQUIL", 0.40, "costa"),
    ("Sucua", 0.30, "oriente"), ("sucúa", 0.30, "oriente"),
])
def test_by_name_ignores_case_and_accents(name, z, region):
    t = town(name)
    assert (t.z, t.region) == (z, region)


def test_ambiguous_names_raise_until_resolved():
    with pytest.raises(AmbiguousTownError, match="different Z") as e:
        town("Bolívar")
    assert {t.province for t in e.value.candidates} == {"CARCHI", "ESMERALDAS"}
    assert town("Bolívar", province="Carchi").z == 0.40
    esm = town("Bolívar", province="esmeraldas")
    assert (esm.z, esm.zone, esm.region) == (0.50, "VI", "esmeraldas")


def test_province_abbreviation_and_unplaced_region():
    rows = find_towns(province="Santo Domingo de los Tsáchilas")
    assert rows and rows == find_towns(province="Sto. Domingo de los Tsachilas")
    with pytest.raises(ValueError, match="3.3.1"):
        _ = rows[0].region


def test_every_other_province_has_a_region():
    for t in find_towns():
        if "DOMINGO DE LOS" not in t.province and "DELIMITADA" not in t.province:
            assert t.region


def test_not_found_suggests_similar_names():
    with pytest.raises(TownNotFoundError, match="Similar: .*CARCHI"):
        town("Bolivar", province="Loja")
    with pytest.raises(TownNotFoundError, match="zone_at"):
        town("Lima, Peru")
    with pytest.raises(TownNotFoundError):
        town("  ")
    assert find_towns("???") == ()


def test_find_towns_contains():
    assert len(find_towns("san", contains=True)) > len(find_towns("san")) == 0
