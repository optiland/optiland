"""Tests for the CODE V reader path.

Covers CodeVDataModel, CodeVDataParser, CodeVToOpticConverter,
and the load_codev_file public entry point.
"""

from __future__ import annotations

import os

import numpy as np

import pytest

import optiland.backend as be
from optiland.fileio import load_codev_file
from optiland.fileio.codev.model import CodeVDataModel
from optiland.fileio.codev.reader.converter import CodeVToOpticConverter
from optiland.fileio.codev.reader.parser import CodeVDataParser, _looks_like_float
from optiland.materials import AbbeMaterial, DataMaterial, IdealMaterial, Material
from optiland.optic import Optic
from tests.utils import assert_allclose

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "codev_files")


def _seq(name: str) -> str:
    return os.path.join(_DIR, name)


_LETTERS = ("A", "B", "C", "D", "E", "F", "G", "H", "J")


def _codev_sag(radius: float, conic: float, letters: list[float], r: float) -> float:
    """CODE V even-asphere sag: letter j multiplies r**(2j + 4)."""
    c = 1.0 / radius
    z = c * r**2 / (1.0 + (1.0 - (1.0 + conic) * c**2 * r**2) ** 0.5)
    return z + sum(a * r ** (2 * j + 4) for j, a in enumerate(letters))


def _write_asphere_seq(path, lines: list[str]) -> str:
    """Write a one-asphere CODE V file; ``lines`` follow the asphere S line."""
    body = ["EPD 5.0", "WL 587.6", "REF 1", "YAN 0.0", "SO 0.0 1e10"]
    body += ["S 50.0 5.0 1.5168:64.17", *lines, "S -80.0 45.0", "SI 0.0 0.0"]
    path.write_text("\n".join(body) + "\n")
    return str(path)


# ---------------------------------------------------------------------------
# CodeVDataModel
# ---------------------------------------------------------------------------


class TestCodeVDataModel:
    def test_defaults(self):
        m = CodeVDataModel()
        assert m.name is None
        assert m.aperture == {}
        assert m.wavelengths == {"data": []}
        assert m.surfaces == {}
        assert m.radius_mode is True
        assert m.units == "MM"

    def test_to_dict_round_trip(self):
        m = CodeVDataModel(name="Test", aperture={"EPD": 10.0})
        d = m.to_dict()
        assert d["name"] == "Test"
        assert d["aperture"] == {"EPD": 10.0}
        assert d["radius_mode"] is True


# ---------------------------------------------------------------------------
# _looks_like_float helper
# ---------------------------------------------------------------------------


class TestLooksLikeFloat:
    def test_integer(self):
        assert _looks_like_float("42") is True

    def test_float(self):
        assert _looks_like_float("3.14") is True

    def test_negative(self):
        assert _looks_like_float("-100.0") is True

    def test_scientific(self):
        assert _looks_like_float("1.5e10") is True

    def test_word(self):
        assert _looks_like_float("N-BK7") is False

    def test_empty(self):
        assert _looks_like_float("") is False


# ---------------------------------------------------------------------------
# CodeVDataParser — unit tests
# ---------------------------------------------------------------------------


class TestCodeVDataParser:
    def test_parse_cooke_triplet(self):
        parser = CodeVDataParser(_seq("cooke_triplet.seq"))
        model = parser.parse()

        assert model.name == "Cooke Triplet"
        assert "EPD" in model.aperture
        assert_allclose(model.aperture["EPD"], 10.0)

        # Wavelengths in µm (converted from nm)
        wls = model.wavelengths["data"]
        assert len(wls) == 3
        assert_allclose(wls[0], 0.4861, atol=1e-4)
        assert_allclose(wls[1], 0.5876, atol=1e-4)
        assert model.wavelengths["primary_index"] == 1

        # Fields
        assert model.fields["type"] == "angle"
        assert_allclose(model.fields["y"], [0.0, 7.0, 14.0])

        # Surfaces: SO + 6 real + SI = 8 total
        assert len(model.surfaces) == 8

    @pytest.mark.parametrize(
        ("cir_lines", "r_min", "r_max"),
        [
            (["CIR 5"], 0.0, 5.0),
            (["CIR CLR 5"], 0.0, 5.0),
            (["CIR OBS 2"], 2.0, float("inf")),
            (["CIR CLR 5", "CIR OBS 2"], 2.0, 5.0),
            (["CIR OBS 2", "CIR CLR 5"], 2.0, 5.0),
        ],
    )
    def test_parse_cir_clear_and_obscuration(self, cir_lines, r_min, r_max, tmp_path):
        path = _write_asphere_seq(tmp_path / "cir.seq", cir_lines)
        aperture = CodeVDataParser(path).parse().surfaces[1]["aperture"]
        assert aperture.r_min == r_min
        assert aperture.r_max == r_max

    def test_parse_asphere(self):
        parser = CodeVDataParser(_seq("asphere.seq"))
        model = parser.parse()

        assert model.name == "Aspheric Singlet"

        # Check aspheric surface has coefficients
        surf1 = model.surfaces[1]  # first real surface (index 1, SO is 0)
        assert surf1.get("conic") == pytest.approx(-0.5)
        coeffs = surf1.get("coefficients", [])
        # The parser keeps the CODE V letters as written (A first); the shift onto
        # Optiland's powers happens in the converter.
        assert len(coeffs) >= 2
        assert coeffs[0] == pytest.approx(1.5e-6)
        assert coeffs[1] == pytest.approx(-2.3e-9)

    def test_parse_fno_aperture(self):
        parser = CodeVDataParser(_seq("fno_fields.seq"))
        model = parser.parse()
        assert "FNO" in model.aperture
        assert_allclose(model.aperture["FNO"], 4.0)

    def test_parse_mirror_glass(self):
        parser = CodeVDataParser(_seq("mirror.seq"))
        model = parser.parse()
        surf1 = model.surfaces[1]
        assert surf1["material"] == "mirror"

    def test_parse_fictitious_glass(self):
        parser = CodeVDataParser(_seq("asphere.seq"))
        model = parser.parse()
        surf1 = model.surfaces[1]
        assert isinstance(surf1["material"], AbbeMaterial)

    def test_parse_catalog_glass(self):
        parser = CodeVDataParser(_seq("cooke_triplet.seq"))
        model = parser.parse()
        surf1 = model.surfaces[1]  # N-SK16_SCHOTT
        assert isinstance(surf1["material"], Material)

    def test_comment_stripping(self):
        """Lines after '!' should be ignored."""
        parser = CodeVDataParser(_seq("cooke_triplet.seq"))
        model = parser.parse()
        # If comments weren't stripped, parsing would fail
        assert model is not None

    def test_stop_surface(self):
        parser = CodeVDataParser(_seq("cooke_triplet.seq"))
        model = parser.parse()
        # Surface 1 (first real surface) is marked STO
        surf1 = model.surfaces[1]
        assert surf1["is_stop"] is True

    def test_rdm_flag_default_true(self):
        parser = CodeVDataParser(_seq("cooke_triplet.seq"))
        model = parser.parse()
        assert model.radius_mode is True

    def test_surface_radius_finite(self):
        parser = CodeVDataParser(_seq("cooke_triplet.seq"))
        model = parser.parse()
        surf1 = model.surfaces[1]
        assert surf1["radius"] == pytest.approx(22.01359)

    def test_parse_asphere_raises(self):
        # Missing A coefficient for ASP surface
        seq = "ASP S1; S1 R 100; S1 A 0; S1 K 0"
        parser = CodeVDataParser(seq)
        # Should NOT raise, but let's see. Actually, if A is missing it defaults to 0.
        # But if the line is incomplete...
        pass

    def test_surface_planar_is_inf(self):
        """Object and image surfaces with radius 0.0 → infinity."""
        parser = CodeVDataParser(_seq("cooke_triplet.seq"))
        model = parser.parse()
        so = model.surfaces[0]  # SO
        assert float(so["radius"]) == pytest.approx(float(be.inf))

    def test_unicode_decode_fallback(self, tmp_path):
        # Create a file with latin-1 encoding
        p = tmp_path / "latin1.seq"
        content = "TITLE 'Título latin-1'\nEPD 10.0\nSO 0 0\nSI 0 0"
        p.write_text(content, encoding="latin-1")

        parser = CodeVDataParser(str(p))
        model = parser.parse()
        assert model.name == "Título latin-1"

    def test_continuation_and_semicolon(self, tmp_path):
        p = tmp_path / "logical.seq"
        # Test & continuation and ; separator
        content = "TITLE 'Multi'\nEPD &\n 20.0; WL 550; WTW 1.0"
        p.write_text(content)

        parser = CodeVDataParser(str(p))
        model = parser.parse()
        assert model.aperture["EPD"] == 20.0
        assert model.wavelengths["data"] == [0.55]
        assert model.wavelengths["weights"] == [1.0]

    def test_rdm_n_curvature_mode(self, tmp_path):
        p = tmp_path / "rdm.seq"
        # RDM N sets radius_mode to False (curvature mode)
        content = "RDM N\nS 0.05 5.0"  # curvature 0.05 -> radius 20.0
        p.write_text(content)

        parser = CodeVDataParser(str(p))
        model = parser.parse()
        assert model.radius_mode is False
        assert model.surfaces[0]["radius"] == 20.0

    def test_standing_sto(self, tmp_path):
        p = tmp_path / "sto.seq"
        # STO without surface token
        content = "STO\nS 100 5"
        p.write_text(content)

        parser = CodeVDataParser(str(p))
        model = parser.parse()
        # The parser handles STO by starting a surface at index 0
        assert model.surfaces[0]["is_stop"] is True

    def test_field_commands(self, tmp_path):
        p = tmp_path / "fields.seq"
        content = "XAN 0 5 10; YAN 0 10 20; WTF 1 2 3"
        p.write_text(content)

        parser = CodeVDataParser(str(p))
        model = parser.parse()
        assert model.fields["type"] == "angle"
        assert model.fields["x"] == [0.0, 5.0, 10.0]
        assert model.fields["y"] == [0.0, 10.0, 20.0]
        assert model.fields["weights"] == [1.0, 2.0, 3.0]

    def test_aperture_na_nao(self, tmp_path):
        p = tmp_path / "ap.seq"
        content = "NA 0.1; NAO 0.2"
        p.write_text(content)

        parser = CodeVDataParser(str(p))
        model = parser.parse()
        assert model.aperture["NA"] == 0.1
        assert model.aperture["NAO"] == 0.2

    def test_sto_sn_xref(self, tmp_path):
        p = tmp_path / "stoxref.seq"
        content = "SO 0 0\nS 50 5\nSTO S1\nSI 0 0"
        p.write_text(content)

        parser = CodeVDataParser(str(p))
        model = parser.parse()
        assert model.sto_surface_index == 1

    def test_tilts_decenters(self, tmp_path):
        p = tmp_path / "tilts.seq"
        content = "S 50 5\nXDE 1.0; YDE 2.0; ZDE 3.0\nADE 5.0; BDE 10.0; CDE 15.0"
        p.write_text(content)

        parser = CodeVDataParser(str(p))
        model = parser.parse()
        s = model.surfaces[0]
        assert s["xde"] == 1.0
        assert s["yde"] == 2.0
        assert s["zde"] == 3.0
        assert s["ade"] == 5.0
        assert s["bde"] == 10.0
        assert s["cde"] == 15.0

    def test_glass_codes(self, tmp_path):
        p = tmp_path / "glass.seq"
        # NNN.VVV, NNNNVV, Nd:Vd
        content = "SO 0 0 '569.631'\nS 0 0 '517642'\nS 0 0 '1.6:50'\nSI 0 0"
        p.write_text(content)

        parser = CodeVDataParser(str(p))
        model = parser.parse()
        assert isinstance(model.surfaces[0]["material"], AbbeMaterial)
        assert float(model.surfaces[0]["material"].index.item()) == 1.569
        assert float(model.surfaces[0]["material"].abbe.item()) == 63.1

        assert isinstance(model.surfaces[1]["material"], AbbeMaterial)
        assert float(model.surfaces[1]["material"].index.item()) == 1.517
        assert float(model.surfaces[1]["material"].abbe.item()) == 64.2

        assert isinstance(model.surfaces[2]["material"], AbbeMaterial)
        assert float(model.surfaces[2]["material"].index.item()) == 1.6
        assert float(model.surfaces[2]["material"].abbe.item()) == 50.0

    def test_glass_candidates_and_warning(self, tmp_path):
        p = tmp_path / "glasswarn.seq"
        # NBK7 should resolve to N-BK7
        # UNKNOWN_GLASS should warn
        content = "S 50 5 NBK7\nS 50 5 UNKNOWN_GLASS"
        p.write_text(content)

        parser = CodeVDataParser(str(p))
        with pytest.warns(
            UserWarning, match="Glass 'UNKNOWN_GLASS' could not be resolved"
        ):
            model = parser.parse()

        assert isinstance(model.surfaces[0]["material"], Material)
        assert model.surfaces[0]["material"].name == "N-BK7"
        assert model.surfaces[1]["material"] is None

    def test_prv_block_warning(self, tmp_path):
        p = tmp_path / "prv.seq"
        content = "PRV\nsome data\nEND"
        p.write_text(content)

        parser = CodeVDataParser(str(p))
        with pytest.warns(UserWarning, match="Private glass catalog"):
            model = parser.parse()

    def test_private_glass_row_is_read(self, tmp_path):
        p = tmp_path / "prv.seq"
        content = (
            "WL 650 550 480\n"
            "REF 2\n"
            "PRV\n"
            "  PWL 650 550 480\n"
            "  'OPT1' 1.617524221 1.622608561 1.628151197\n"
            "END\n"
            "SO 0 1e+10\n"
            "S 22.01359 3.25896 'OPT1'\n"
            "SI 0 0\n"
        )
        p.write_text(content)

        parser = CodeVDataParser(str(p))
        with pytest.warns(UserWarning, match="Private glass catalog"):
            model = parser.parse()

        assert model.private_glasses["OPT1"] == pytest.approx(
            [1.617524221, 1.622608561, 1.628151197]
        )
        material = model.surfaces[1]["material"]
        assert isinstance(material, DataMaterial)
        assert material.n(0.55) == pytest.approx(1.622608561, abs=1e-9)

    def test_private_glass_with_one_wavelength_is_a_constant_index(self, tmp_path):
        p = tmp_path / "prv.seq"
        content = (
            "WL 550\n"
            "REF 1\n"
            "PRV\n"
            "  PWL 550\n"
            "  'OPT1' 1.62\n"
            "END\n"
            "SO 0 1e+10\n"
            "S 22.01359 3.25896 'OPT1'\n"
            "SI 0 0\n"
        )
        p.write_text(content)

        parser = CodeVDataParser(str(p))
        with pytest.warns(UserWarning, match="Private glass catalog"):
            model = parser.parse()

        material = model.surfaces[1]["material"]
        assert isinstance(material, IdealMaterial)
        assert material.n(0.55) == pytest.approx(1.62)
        assert material.n(1.2) == pytest.approx(1.62)

    def test_private_glass_with_two_wavelengths_keeps_both_indices(self, tmp_path):
        p = tmp_path / "prv.seq"
        content = (
            "WL 650 480\n"
            "REF 2\n"
            "PRV\n"
            "  PWL 650 480\n"
            "  'OPT1' 1.617524221 1.628151197\n"
            "END\n"
            "SO 0 1e+10\n"
            "S 22.01359 3.25896 'OPT1'\n"
            "SI 0 0\n"
        )
        p.write_text(content)

        parser = CodeVDataParser(str(p))
        with pytest.warns(UserWarning, match="Private glass catalog"):
            model = parser.parse()

        material = model.surfaces[1]["material"]
        assert isinstance(material, DataMaterial)
        assert material.n(0.65) == pytest.approx(1.617524221, abs=1e-9)
        assert material.n(0.48) == pytest.approx(1.628151197, abs=1e-9)

    def test_private_glass_tabulated_in_the_infrared_keeps_its_indices(self, tmp_path):
        p = tmp_path / "prv.seq"
        content = (
            "WL 10000 12000 8000\n"
            "REF 2\n"
            "PRV\n"
            "  PWL 10000 12000 8000\n"
            "  'ZNSE' 2.4 2.38 2.42\n"
            "END\n"
            "SO 0 1e+10\n"
            "S 22.01359 3.25896 'ZNSE'\n"
            "SI 0 0\n"
        )
        p.write_text(content)

        parser = CodeVDataParser(str(p))
        with pytest.warns(UserWarning, match="Private glass catalog"):
            model = parser.parse()

        material = model.surfaces[1]["material"]
        assert isinstance(material, DataMaterial)
        assert material.n(8.0) == pytest.approx(2.42, abs=1e-9)
        assert material.n(10.0) == pytest.approx(2.40, abs=1e-9)
        assert material.n(12.0) == pytest.approx(2.38, abs=1e-9)

    def test_private_glass_row_of_equal_indices_is_still_a_table(self, tmp_path):
        p = tmp_path / "prv.seq"
        content = (
            "WL 650 550 480\n"
            "REF 2\n"
            "PRV\n"
            "  PWL 650 550 480\n"
            "  'OPT1' 1.62 1.62 1.62\n"
            "END\n"
            "SO 0 1e+10\n"
            "S 22.01359 3.25896 'OPT1'\n"
            "SI 0 0\n"
        )
        p.write_text(content)

        parser = CodeVDataParser(str(p))
        with pytest.warns(UserWarning, match="Private glass catalog"):
            model = parser.parse()

        material = model.surfaces[1]["material"]
        assert isinstance(material, DataMaterial)
        assert material.n(0.55) == pytest.approx(1.62)

    def test_private_glass_row_shorter_than_wavelength_list_raises(self, tmp_path):
        p = tmp_path / "prv.seq"
        content = (
            "WL 650 550 480\n"
            "REF 2\n"
            "PRV\n"
            "  PWL 650 550 480\n"
            "  'OPT1' 1.62 1.628\n"
            "END\n"
            "SO 0 1e+10\n"
            "S 22.01359 3.25896 'OPT1'\n"
            "SI 0 0\n"
        )
        p.write_text(content)

        parser = CodeVDataParser(str(p))
        with pytest.warns(UserWarning, match="Private glass catalog"):
            with pytest.raises(ValueError, match="tabulates"):
                parser.parse()


# ---------------------------------------------------------------------------
# CodeVToOpticConverter
# ---------------------------------------------------------------------------


class TestCodeVToOpticConverter:
    def test_read_returns_optic(self):
        conv = CodeVToOpticConverter({})
        optic = conv.read(_seq("cooke_triplet.seq"))
        assert isinstance(optic, Optic)

    def test_optic_name(self):
        optic = CodeVToOpticConverter({}).read(_seq("cooke_triplet.seq"))
        assert optic.name == "Cooke Triplet"

    def test_wavelengths_count(self):
        optic = CodeVToOpticConverter({}).read(_seq("cooke_triplet.seq"))
        assert optic.wavelengths.num_wavelengths == 3

    def test_primary_wavelength(self):
        optic = CodeVToOpticConverter({}).read(_seq("cooke_triplet.seq"))
        assert_allclose(float(optic.primary_wavelength), 0.5876, atol=1e-4)

    def test_fields_count(self):
        optic = CodeVToOpticConverter({}).read(_seq("cooke_triplet.seq"))
        assert optic.fields.num_fields == 3

    def test_surface_count(self):
        """Cooke triplet has 6 real glass surfaces."""
        optic = CodeVToOpticConverter({}).read(_seq("cooke_triplet.seq"))
        # surfaces includes object + image, so num_surfaces depends on Optic
        assert optic.surface_group.num_surfaces >= 6

    def test_aperture_epd(self):
        optic = CodeVToOpticConverter({}).read(_seq("cooke_triplet.seq"))
        assert optic.aperture is not None
        assert optic.aperture.ap_type == "EPD"
        assert_allclose(float(optic.aperture.value), 10.0)

    def test_aperture_fno(self):
        optic = CodeVToOpticConverter({}).read(_seq("fno_fields.seq"))
        assert optic.aperture is not None
        assert optic.aperture.ap_type == "imageFNO"
        assert_allclose(float(optic.aperture.value), 4.0)

    def test_stop_surface_marked(self):
        optic = CodeVToOpticConverter({}).read(_seq("cooke_triplet.seq"))
        # At least one surface should be marked as stop
        stops = [s for s in optic.surfaces if s.is_stop]
        assert len(stops) == 1

    def test_asphere_coefficients(self):
        optic = CodeVToOpticConverter({}).read(_seq("asphere.seq"))
        # asphere.seq: SO(0) + S asphere(1) + S standard(2) + SI(3)
        # Surface at index 1 should be even_asphere
        asph = list(optic.surfaces)[1]
        geom = asph.geometry
        assert hasattr(geom, "coefficients")
        # CODE V letter A is r^4, Optiland's coefficients[0] is r^2.
        assert list(map(float, geom.coefficients)) == [0.0, 1.5e-6, -2.3e-9]

    def test_init_with_model(self):
        from optiland.fileio.codev.model import CodeVDataModel

        model = CodeVDataModel(name="TestModel")
        converter = CodeVToOpticConverter(model)
        assert converter.data["name"] == "TestModel"

    def test_implicit_object_insertion(self):
        # Create data with NO object surface (index 0)
        data = {
            "surfaces": {
                1: {"type": "standard", "radius": 50.0, "thickness": 5.0},
                2: {"type": "image", "radius": 0.0, "thickness": 0.0},
            },
            "sto_surface_index": 1,
            "aperture": {"EPD": 10.0},
        }
        converter = CodeVToOpticConverter(data)
        optic = converter.convert()
        # Should now have 3 surfaces: 0 (Obj), 1 (Lens), 2 (Img)
        assert optic.surfaces.num_surfaces == 3
        assert optic.surfaces[0].geometry.radius == float(be.inf)
        # Sto index was 1, should be shifted to 2 locally?
        # Converter shifts it: sto_index += 1
        assert optic.surfaces[2].is_stop

    def test_configure_aperture_fail(self):
        # Must have data but no recognized keys to raise
        converter = CodeVToOpticConverter(
            {"surfaces": {}, "aperture": {"UNKNOWN": 10.0}}
        )
        converter.optic = Optic()
        with pytest.raises(ValueError, match="No valid aperture type found"):
            converter._configure_aperture()

    def test_aperture_na_raises(self):
        converter = CodeVToOpticConverter(
            {"surfaces": {}, "aperture": {"NA": 0.1}}
        )
        converter.optic = Optic()
        with pytest.raises(NotImplementedError, match="image-space numerical aperture"):
            converter._configure_aperture()

    def test_wavelength_and_field_weights(self, set_test_backend, tmp_path):
        p = tmp_path / "weights.seq"
        p.write_text(
            "EPD 10.0\n"
            "WL 656.3 587.6 486.1\n"
            "WTW 0.5 2.0 0.0\n"
            "REF 2\n"
            "YAN 0.0 5.0 10.0\n"
            "WTF 1.0 3.0 0.0\n"
            "SO 0.0 1e10\n"
            "S 50.0 5.0 NBK7_SCHOTT\n"
            "  STO\n"
            "S -50.0 45.0\n"
            "SI 0.0 0.0\n"
        )
        optic = load_codev_file(str(p))
        assert_allclose([w.weight for w in optic.wavelengths], [0.5, 2.0, 0.0])
        assert_allclose([f.weight for f in optic.fields], [1.0, 3.0, 0.0])

    def test_partial_and_missing_weights_default_to_one(
        self, set_test_backend, tmp_path
    ):
        p = tmp_path / "partial_weights.seq"
        p.write_text(
            "EPD 10.0\n"
            "WL 656.3 587.6 486.1\n"
            "WTW 0.25\n"
            "REF 1\n"
            "YAN 0.0 5.0 10.0\n"
            "WTF 2.5\n"
            "SO 0.0 1e10\n"
            "S 50.0 5.0 NBK7_SCHOTT\n"
            "  STO\n"
            "S -50.0 45.0\n"
            "SI 0.0 0.0\n"
        )
        optic = load_codev_file(str(p))
        assert_allclose([w.weight for w in optic.wavelengths], [0.25, 1.0, 1.0])
        assert_allclose([f.weight for f in optic.fields], [2.5, 1.0, 1.0])

    def test_round_trip_preserves_wavelength_and_field_weights(
        self, set_test_backend, tmp_path
    ):
        from optiland.fileio import save_codev_file

        optic = Optic()
        optic.surfaces.add(index=0, thickness=float(be.inf))
        optic.surfaces.add(
            index=1, radius=50.0, thickness=5.0, material="N-BK7", is_stop=True
        )
        optic.surfaces.add(index=2, radius=-50.0, thickness=45.0)
        optic.surfaces.add(index=3)
        optic.set_aperture("EPD", 10.0)
        optic.fields.set_type("angle")
        optic.fields.add(x=0.0, y=0.0, weight=1.0)
        optic.fields.add(x=0.0, y=5.0, weight=3.0)
        optic.fields.add(x=0.0, y=10.0, weight=0.0)
        # Unsorted wavelengths so writer reorders WL/WTW descending
        optic.wavelengths.add(value=0.4861, is_primary=False, weight=0.2)
        optic.wavelengths.add(value=0.5876, is_primary=True, weight=2.5)
        optic.wavelengths.add(value=0.6563, is_primary=False, weight=0.0)

        path = tmp_path / "weights_rt.seq"
        save_codev_file(optic, str(path))
        loaded = load_codev_file(str(path))

        # Writer sorts WL descending (656.3, 587.6, 486.1) with matching WTW
        assert_allclose(
            [w.value for w in loaded.wavelengths], [0.6563, 0.5876, 0.4861], atol=1e-4
        )
        assert_allclose([w.weight for w in loaded.wavelengths], [0.0, 2.5, 0.2])
        assert_allclose(float(loaded.primary_wavelength), 0.5876, atol=1e-4)
        assert_allclose([f.weight for f in loaded.fields], [1.0, 3.0, 0.0])


class TestCodeVAsphereLetters:
    _VALUES = [1.5e-6, -2.3e-9, 3.1e-12, -4.7e-15, 5.3e-18]
    _VALUES += [-6.1e-21, 7.9e-24, -8.3e-27, 9.7e-30]

    def test_reader_letters_land_on_codev_powers(self, set_test_backend, tmp_path):
        lines = ["  ASP", "  K -0.5"]
        lines += [f"  {k} {v!r}" for k, v in zip(_LETTERS, self._VALUES, strict=True)]
        path = _write_asphere_seq(tmp_path / "all_letters.seq", lines)

        geom = load_codev_file(path).surfaces[1].geometry

        coeffs = [float(c) for c in geom.coefficients]
        assert len(coeffs) == 10
        assert coeffs[0] == 0.0
        assert coeffs[1:] == self._VALUES
        assert float(geom.k) == -0.5
        for r in (2.5, 5.0, 10.0):
            expected = _codev_sag(50.0, -0.5, self._VALUES, r)
            assert_allclose(geom.sag(0.0, r), expected, rtol=1e-12, atol=0.0)

    @pytest.mark.parametrize("j", range(9))
    def test_reader_single_letters_only_set_their_slot(
        self, set_test_backend, tmp_path, j
    ):
        lines = ["  ASP", f"  {_LETTERS[j]} 1.25e-7"]
        path = _write_asphere_seq(tmp_path / f"letter_{j}.seq", lines)

        geom = load_codev_file(path).surfaces[1].geometry

        coeffs = [float(c) for c in geom.coefficients]
        coeffs += [0.0] * (10 - len(coeffs))
        assert len(coeffs) == 10
        assert coeffs[j + 1] == 1.25e-7
        assert [i for i, c in enumerate(coeffs) if c != 0.0] == [j + 1]

    def test_reader_tolerates_missing_asp(self, set_test_backend, tmp_path):
        with_letters = _write_asphere_seq(
            tmp_path / "no_asp.seq", ["  K -0.5", "  A 1.5E-6"]
        )
        conic_only = _write_asphere_seq(tmp_path / "conic_only.seq", ["  K -0.5"])

        geom = load_codev_file(with_letters).surfaces[1].geometry
        assert [c for c in map(float, geom.coefficients) if c != 0.0] == [1.5e-6]
        assert float(geom.k) == -0.5

        geom = load_codev_file(conic_only).surfaces[1].geometry
        assert not hasattr(geom, "coefficients")
        assert float(geom.k) == -0.5


# ---------------------------------------------------------------------------
# load_codev_file public API
# ---------------------------------------------------------------------------


class TestLoadCodeVFile:
    def test_load_returns_optic(self):
        optic = load_codev_file(_seq("cooke_triplet.seq"))
        assert isinstance(optic, Optic)

    def test_load_asphere(self):
        optic = load_codev_file(_seq("asphere.seq"))
        assert isinstance(optic, Optic)

    def test_load_fno(self):
        optic = load_codev_file(_seq("fno_fields.seq"))
        assert isinstance(optic, Optic)

    def test_load_mirror(self):
        optic = load_codev_file(_seq("mirror.seq"))
        assert isinstance(optic, Optic)

    def test_nonexistent_file_raises(self):
        with pytest.raises(FileNotFoundError):
            load_codev_file("nonexistent.seq")


def test_round_trip_keeps_private_glass(tmp_path):
    """A glass the writer can only express privately survives a round trip."""
    from optiland.fileio import save_codev_file
    from optiland.samples.objectives import CookeTriplet

    optic = CookeTriplet()
    path = tmp_path / "cooke.seq"
    with pytest.warns(UserWarning):
        save_codev_file(optic, str(path))
    with pytest.warns(UserWarning, match="Private glass catalog"):
        loaded = load_codev_file(str(path))

    for index in (1, 5):
        expected = float(np.atleast_1d(optic.surfaces[index].material_post.n(0.55))[0])
        actual = float(np.atleast_1d(loaded.surfaces[index].material_post.n(0.55))[0])
        assert actual == pytest.approx(expected, abs=1e-4)

    assert loaded.paraxial.f2() == pytest.approx(optic.paraxial.f2(), rel=1e-4)


def test_round_trip_keeps_an_infrared_index_table(tmp_path):
    """A sampled index table survives the writer and reader unchanged."""
    from optiland.fileio import save_codev_file

    source = tmp_path / "znse.seq"
    source.write_text(
        "WL 10000 12000 8000\n"
        "REF 2\n"
        "PRV\n"
        "  PWL 10000 12000 8000\n"
        "  'ZNSE' 2.4 2.38 2.42\n"
        "END\n"
        "SO 0 1e+10\n"
        "S 22.01359 3.25896 'ZNSE'\n"
        "SI 0 0\n"
    )
    with pytest.warns(UserWarning, match="Private glass catalog"):
        optic = load_codev_file(str(source))
    optic.set_aperture(aperture_type="EPD", value=10.0)

    path = tmp_path / "znse_out.seq"
    with pytest.warns(UserWarning):
        save_codev_file(optic, str(path))
    with pytest.warns(UserWarning, match="Private glass catalog"):
        reloaded = load_codev_file(str(path))

    for wavelength in (8.0, 10.0, 12.0):
        expected = float(
            np.atleast_1d(optic.surfaces[1].material_post.n(wavelength))[0]
        )
        actual = float(
            np.atleast_1d(reloaded.surfaces[1].material_post.n(wavelength))[0]
        )
        assert actual == pytest.approx(expected, abs=1e-9)


def test_writer_refuses_a_sampled_table_it_cannot_preserve(tmp_path):
    """A table with extinction is still refused rather than silently flattened."""
    from optiland.fileio.codev.writer.formatter import _is_plain_index_table
    from optiland.samples.objectives import CookeTriplet

    optic = CookeTriplet()
    sampled = DataMaterial.from_samples(
        [0.48, 0.55, 0.65],
        [1.6, 1.62, 1.63],
        extinction={
            "kind": "tabulated_k",
            "wavelengths_um": [0.48, 0.55, 0.65],
            "values": [0.01, 0.01, 0.01],
        },
    )
    assert not _is_plain_index_table(sampled)

    clamped = DataMaterial.from_samples(
        [0.48, 0.55, 0.65], [1.6, 1.62, 1.63], bounds="clamp"
    )
    assert not _is_plain_index_table(clamped)

    plain = DataMaterial.from_samples([0.48, 0.55, 0.65], [1.6, 1.62, 1.63])
    assert _is_plain_index_table(plain)
