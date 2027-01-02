"""Tests for the Zemax writer path (.zmx export).

Covers:
- Round-trip tests (load → save → reload → compare)
- Warning assertions for MODEL glass and pickups/solves
- NotImplementedError for unsupported surface types
- Backend parametrization via set_test_backend fixture
"""

from __future__ import annotations

import math
import os

import pytest

import optiland.backend as be
from optiland.fileio import load_zemax_file, save_zemax_file
from optiland.fileio.zemax.writer.formatter import OpticToZemaxConverter
from optiland.materials import (
    AbbeMaterial,
    AbbeMaterialE,
    IdealMaterial,
    ModelMaterial,
)
from optiland.materials.base import BaseMaterial
from optiland.optic import Optic
from optiland.physical_apertures import OffsetRadialAperture
from tests.utils import assert_allclose

_ZEMAX_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "zemax_files"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _zemax(filename: str) -> str:
    return os.path.join(_ZEMAX_DIR, filename)


def _round_trip(filename: str, tmp_path) -> tuple[Optic, Optic]:
    """Load a zmx, save it, reload it, return (original, reloaded)."""
    original = load_zemax_file(_zemax(filename))
    out = tmp_path / "out.zmx"
    save_zemax_file(original, str(out))
    reloaded = load_zemax_file(str(out))
    return original, reloaded


def _surfaces_match(orig: Optic, reloaded: Optic, rtol: float = 1e-5) -> None:
    """Assert that surface radii and thicknesses match within rtol."""
    assert orig.surfaces.num_surfaces == reloaded.surfaces.num_surfaces
    for i in range(orig.surfaces.num_surfaces):
        s1 = orig.surfaces[i]
        s2 = reloaded.surfaces[i]
        r1 = float(s1.geometry.radius)
        r2 = float(s2.geometry.radius)
        if math.isinf(r1):
            assert math.isinf(r2), f"Surface {i}: radius {r1} vs {r2}"
        else:
            assert_allclose(r1, r2, rtol=rtol)

        t1 = float(s1.thickness)
        t2 = float(s2.thickness)
        if math.isinf(t1):
            assert math.isinf(t2), f"Surface {i}: thickness {t1} vs {t2}"
        else:
            assert_allclose(t1, t2, rtol=rtol)


# ---------------------------------------------------------------------------
# Round-trip: standard spherical lens (Cooke-style triplet)
# ---------------------------------------------------------------------------


class TestRoundTripStandard:
    def test_surfaces(self, tmp_path, set_test_backend):
        orig, reloaded = _round_trip("lens1.zmx", tmp_path)
        _surfaces_match(orig, reloaded)

    def test_aperture(self, tmp_path, set_test_backend):
        orig, reloaded = _round_trip("lens1.zmx", tmp_path)
        assert orig.aperture.ap_type == reloaded.aperture.ap_type
        assert_allclose(orig.aperture.value, reloaded.aperture.value, rtol=1e-5)

    def test_fields(self, tmp_path, set_test_backend):
        orig, reloaded = _round_trip("lens1.zmx", tmp_path)
        assert orig.fields.num_fields == reloaded.fields.num_fields

    def test_wavelengths(self, tmp_path, set_test_backend):
        orig, reloaded = _round_trip("lens1.zmx", tmp_path)
        assert orig.wavelengths.num_wavelengths == reloaded.wavelengths.num_wavelengths
        for w1, w2 in zip(orig.wavelengths, reloaded.wavelengths, strict=False):
            assert_allclose(w1.value, w2.value, rtol=1e-6)

    def test_stop_surface(self, tmp_path, set_test_backend):
        orig, reloaded = _round_trip("lens1.zmx", tmp_path)
        orig_stops = [i for i, s in enumerate(orig.surfaces) if s.is_stop]
        new_stops = [i for i, s in enumerate(reloaded.surfaces) if s.is_stop]
        assert orig_stops == new_stops


# ---------------------------------------------------------------------------
# Round-trip: even asphere
# ---------------------------------------------------------------------------


class TestRoundTripAsphere:
    def test_roundtrip(self, tmp_path, set_test_backend):
        orig, reloaded = _round_trip("lens2.zmx", tmp_path)
        _surfaces_match(orig, reloaded)

    def test_aspheric_coefficients(self, tmp_path, set_test_backend):
        orig, reloaded = _round_trip("lens2.zmx", tmp_path)
        # Find the first even_asphere surface and compare coefficients
        from optiland.geometries import EvenAsphere

        for i in range(orig.surfaces.num_surfaces):
            s1 = orig.surfaces[i]
            s2 = reloaded.surfaces[i]
            if isinstance(s1.geometry, EvenAsphere):
                c1 = list(s1.geometry.coefficients)
                c2 = list(s2.geometry.coefficients)
                for a, b in zip(c1, c2, strict=False):
                    assert_allclose(float(a), float(b), rtol=1e-5)
                break


# ---------------------------------------------------------------------------
# Round-trip: toroidal surface
# ---------------------------------------------------------------------------


class TestRoundTripToroidal:
    def test_roundtrip(self, tmp_path, set_test_backend):
        orig, reloaded = _round_trip("thorlabs_lj1598l1.zmx", tmp_path)
        _surfaces_match(orig, reloaded)

    def test_toroidal_radii(self, tmp_path, set_test_backend):
        orig, reloaded = _round_trip("thorlabs_lj1598l1.zmx", tmp_path)
        from optiland.geometries import ToroidalGeometry

        for i in range(orig.surfaces.num_surfaces):
            s1 = orig.surfaces[i]
            s2 = reloaded.surfaces[i]
            if isinstance(s1.geometry, ToroidalGeometry):
                assert_allclose(s1.geometry.R_yz, s2.geometry.R_yz, rtol=1e-5)


    @staticmethod
    def _toroid_optic() -> Optic:
        optic = Optic()
        optic.surfaces.add(index=0, thickness=be.inf)
        optic.surfaces.add(
            index=1,
            surface_type="toroidal",
            radius_y=20.0,
            radius_x=50.0,
            toroidal_coeffs_poly_y=[1e-3, 2e-5],
            thickness=4.0,
            material="N-BK7",
            is_stop=True,
        )
        optic.surfaces.add(index=2, thickness=30.0)
        optic.surfaces.add(index=3)
        optic.set_aperture(aperture_type="EPD", value=5.0)
        optic.fields.set_type("angle")
        optic.fields.add(y=0.0)
        optic.wavelengths.add(0.55, is_primary=True)
        return optic

    def test_writes_radius_of_rotation(self):
        # PARM 1 of a TOROIDAL surface is the radius of rotation, not its
        # curvature; PARM 2 onward are the coefficients on y^2, y^4, ...
        model = OpticToZemaxConverter(self._toroid_optic()).convert()
        toroid = next(
            s for s in model.surfaces.values() if s.get("TYPE") == "TOROIDAL"
        )
        assert_allclose(toroid["PARM_1"], 50.0)
        assert_allclose(toroid["PARM_2"], 1e-3)
        assert_allclose(toroid["PARM_3"], 2e-5)

    def test_radius_of_rotation_round_trip(self, tmp_path, set_test_backend):
        optic = self._toroid_optic()
        out = tmp_path / "toroid.zmx"
        save_zemax_file(optic, str(out))
        reloaded = load_zemax_file(str(out))
        geometry = reloaded.surfaces[1].geometry
        assert_allclose(geometry.R_yz, 20.0)
        assert_allclose(geometry.R_rot, 50.0)
        assert_allclose(geometry.coeffs_poly_y[:2], [1e-3, 2e-5])


# ---------------------------------------------------------------------------
# Paraxial surface
# ---------------------------------------------------------------------------


class TestParaxialSurface:
    @staticmethod
    def _paraxial_optic() -> Optic:
        optic = Optic()
        optic.surfaces.add(index=0, thickness=be.inf)
        optic.surfaces.add(
            index=1, surface_type="paraxial", f=50.0, thickness=50.0, is_stop=True
        )
        optic.surfaces.add(index=2)
        optic.set_aperture(aperture_type="EPD", value=5.0)
        optic.fields.set_type("angle")
        optic.fields.add(y=0.0)
        optic.wavelengths.add(0.55, is_primary=True)
        return optic

    def test_writes_focal_length_and_opd_mode(self):
        # PARM 1 is the focal length and PARM 2 the OPD mode, which
        # OpticStudio writes as 1 in its own files.
        model = OpticToZemaxConverter(self._paraxial_optic()).convert()
        paraxial = next(
            s for s in model.surfaces.values() if s.get("TYPE") == "PARAXIAL"
        )
        assert_allclose(paraxial["PARM_1"], 50.0)
        assert_allclose(paraxial["PARM_2"], 1.0)

    def test_focal_length_round_trip(self, tmp_path, set_test_backend):
        out = tmp_path / "paraxial.zmx"
        save_zemax_file(self._paraxial_optic(), str(out))
        reloaded = load_zemax_file(str(out))
        assert_allclose(float(reloaded.surfaces[1].interaction_model.f), 50.0)


# ---------------------------------------------------------------------------
# Round-trip: floating stop aperture
# ---------------------------------------------------------------------------


class TestRoundTripFloaAperture:
    def test_aperture_type(self, tmp_path, set_test_backend):
        orig, reloaded = _round_trip("lens_floa.zmx", tmp_path)
        assert reloaded.aperture.ap_type == "float_by_stop_size"

    def test_aperture_value(self, tmp_path, set_test_backend):
        orig, reloaded = _round_trip("lens_floa.zmx", tmp_path)
        assert_allclose(orig.aperture.value, reloaded.aperture.value, rtol=1e-5)


# ---------------------------------------------------------------------------
# Round-trip: decentered circular surface aperture
# ---------------------------------------------------------------------------


class TestRoundTripOffsetAperture:
    def test_offset_survives_round_trip(self, tmp_path, set_test_backend):
        original, reloaded = _round_trip("lens_offset_aperture.zmx", tmp_path)

        original_aperture = original.surfaces[1].aperture
        reloaded_aperture = reloaded.surfaces[1].aperture
        assert isinstance(original_aperture, OffsetRadialAperture)
        assert isinstance(reloaded_aperture, OffsetRadialAperture)
        assert reloaded_aperture.r_min == original_aperture.r_min
        assert reloaded_aperture.r_max == original_aperture.r_max
        assert reloaded_aperture.offset_x == original_aperture.offset_x
        assert reloaded_aperture.offset_y == original_aperture.offset_y

    def test_writer_places_obdc_after_clap(self, tmp_path, set_test_backend):
        optic = load_zemax_file(_zemax("lens_offset_aperture.zmx"))
        out = tmp_path / "offset.zmx"
        save_zemax_file(optic, str(out))
        surface_lines = [line.strip() for line in out.read_text(encoding="utf-16").splitlines()]

        clap_index = next(
            index
            for index, line in enumerate(surface_lines)
            if line.startswith("CLAP ")
        )
        assert surface_lines[clap_index + 1].startswith("OBDC ")
        obdc_tokens = surface_lines[clap_index + 1].split()
        assert float(obdc_tokens[1]) == 2.25
        assert float(obdc_tokens[2]) == -3.5

    def test_writer_omits_zero_obdc(self):
        from optiland.fileio.zemax.model import ZemaxDataModel
        from optiland.fileio.zemax.writer.encoder import ZemaxFileEncoder

        encoder = ZemaxFileEncoder(ZemaxDataModel())
        lines = []
        encoder._encode_physical_aperture(
            lines,
            {"CLAP": OffsetRadialAperture(r_min=0, r_max=5)},
            idx=1,
        )

        assert len(lines) == 1
        assert lines[0].strip().startswith("CLAP ")


# ---------------------------------------------------------------------------
# Round-trip: reflective (mirror) surfaces
# ---------------------------------------------------------------------------


class TestRoundTripMirror:
    """Reflective surfaces must be written as ``GLAS MIRROR``.

    Regression: mirrors were previously detected only by comparing the material
    against the string ``"mirror"``, which never matched because the material has
    already been resolved to an object by then. The mirrors were silently dropped
    and the reloaded system was not an imaging system at all.
    """

    def test_mirror_surfaces_written(self, set_test_backend):
        from optiland.samples.telescopes import HubbleTelescope

        model = OpticToZemaxConverter(HubbleTelescope()).convert()
        mirrors = [
            s
            for s in model.surfaces.values()
            if s.get("GLAS", {}).get("name") == "MIRROR"
        ]
        assert len(mirrors) == 2

    def test_roundtrip_preserves_focal_length(self, tmp_path, set_test_backend):
        from optiland.samples.telescopes import HubbleTelescope

        original = HubbleTelescope()
        out = tmp_path / "hubble.zmx"
        save_zemax_file(original, str(out))
        reloaded = load_zemax_file(str(out))

        assert_allclose(original.paraxial.f2(), reloaded.paraxial.f2(), rtol=1e-6)

    def test_roundtrip_preserves_surfaces(self, tmp_path, set_test_backend):
        from optiland.samples.telescopes import HubbleTelescope

        original = HubbleTelescope()
        out = tmp_path / "hubble.zmx"
        save_zemax_file(original, str(out))
        reloaded = load_zemax_file(str(out))
        _surfaces_match(original, reloaded)


# ---------------------------------------------------------------------------
# Warning: MODEL glass
# ---------------------------------------------------------------------------


class TestModelGlassWarning:
    def test_abbe_material_warns(self, tmp_path, set_test_backend):
        """An AbbeMaterial has no catalog; it must trigger a MODEL glass warning."""
        from optiland.materials import AbbeMaterial

        optic = Optic(name="test")
        optic.surfaces.add(index=0, thickness=be.inf, material="Air")
        optic.surfaces.add(
            index=1,
            surface_type="standard",
            radius=50.0,
            thickness=5.0,
            material=AbbeMaterial(n=1.5, abbe=50.0),
        )
        optic.surfaces.add(
            index=2,
            surface_type="standard",
            radius=be.inf,
            thickness=0.0,
            is_stop=True,
        )
        optic.surfaces.add(index=3)
        optic.set_aperture("EPD", 10.0)
        optic.fields.set_type("angle")
        optic.fields.add(x=0, y=0)
        optic.wavelengths.add(value=0.5876, is_primary=True)

        out = tmp_path / "model_glass.zmx"
        with pytest.warns(UserWarning, match="MODEL glass"):
            save_zemax_file(optic, str(out))


# ---------------------------------------------------------------------------
# Warning: pickups
# ---------------------------------------------------------------------------


class TestPickupWarning:
    def test_pickup_warns(self, tmp_path, set_test_backend):
        """A pickup on the optic must trigger a warning during export."""
        orig = load_zemax_file(_zemax("lens1.zmx"))

        # Add a pickup: link surface 1 thickness to surface 3
        orig.pickups.add(
            source_surface_idx=1,
            attr_type="thickness",
            target_surface_idx=3,
            scale=1.0,
            offset=0.0,
        )

        out = tmp_path / "pickup.zmx"
        with pytest.warns(UserWarning, match="pickup"):
            save_zemax_file(orig, str(out))


# ---------------------------------------------------------------------------
# NotImplementedError: unsupported surface type
# ---------------------------------------------------------------------------


class TestUnsupportedSurface:
    def test_unsupported_geometry_raises(self, tmp_path, set_test_backend):
        """A surface with a Zernike or NURBS geometry must raise NotImplementedError."""

        optic = Optic(name="test_unsupported")
        optic.surfaces.add(index=0, thickness=be.inf, material="Air")
        optic.surfaces.add(
            index=1,
            surface_type="zernike",
            radius=50.0,
            thickness=5.0,
        )
        optic.surfaces.add(index=2)
        optic.set_aperture("EPD", 10.0)
        optic.fields.set_type("angle")
        optic.fields.add(x=0, y=0)
        optic.wavelengths.add(value=0.5876, is_primary=True)

        with pytest.raises(NotImplementedError):
            save_zemax_file(optic, str(tmp_path / "unsupported.zmx"))


# ---------------------------------------------------------------------------
# OpticToZemaxConverter Extended
# ---------------------------------------------------------------------------


class TestOpticToZemaxConverterExtended:
    def test_field_type_string_none(self):
        from optiland.fileio.common import field_type_string

        optic = Optic()
        # No fields added
        assert field_type_string(optic) == "angle"

    def test_warn_unknown_aperture(self):
        optic = Optic()

        # Mock an unknown aperture type
        class UnknownAp:
            ap_type = "unknown"
            value = 0.0

        optic.aperture = UnknownAp()
        conv = OpticToZemaxConverter(optic)
        with pytest.warns(UserWarning, match="Unknown aperture type"):
            conv.convert()

    def test_coordinate_break_insertion(self):
        optic = Optic()
        optic.surfaces.add(index=0, thickness=0.0)
        optic.surfaces.add(index=1, radius=50.0, thickness=5.0, dx=1.0)
        optic.surfaces.add(index=2, thickness=0.0)
        conv = OpticToZemaxConverter(optic)
        model = conv.convert()
        # Obj(0) + CB(1) + Surf(2) + Img(3) = 4 surfaces?
        # Actually OpticToZemaxConverter adds a CB AFTER to return to original CS if needed?
        # Let's check the length and that at least one CB exists.
        assert any(s.get("TYPE") == "COORDBRK" for s in model.surfaces.values())
        # Find the CB
        cb = next(s for s in model.surfaces.values() if s.get("TYPE") == "COORDBRK")
        assert cb["PARM_1"] == 1.0  # dx

    def test_format_glass_model(self):
        from optiland.materials import IdealMaterial

        optic = Optic()
        optic.surfaces.add(index=0, thickness=0.0)
        # Use an IdealMaterial to trigger the MODEL glass branch
        optic.surfaces.add(
            index=1, radius=50.0, thickness=5.0, material=IdealMaterial(1.6)
        )
        optic.surfaces.add(index=2, thickness=0.0)
        optic.add_wavelength(0.5876, is_primary=True)
        conv = OpticToZemaxConverter(optic)
        with pytest.warns(UserWarning, match="writing as MODEL glass"):
            model = conv.convert()
        assert model.surfaces[1]["GLAS"]["name"] == "___BLANK"

    def test_is_air_ideal(self):
        from optiland.fileio.common import is_air
        from optiland.materials import IdealMaterial

        assert is_air(IdealMaterial(1.0)) is True
        assert is_air(IdealMaterial(1.5)) is False


# ---------------------------------------------------------------------------
# GLAS encoding
# ---------------------------------------------------------------------------


class TestGlasEncoding:
    def test_encode_catalog_glass(self):
        from optiland.fileio.zemax.writer.encoder import ZemaxFileEncoder
        from optiland.fileio.zemax.model import ZemaxDataModel

        encoder = ZemaxFileEncoder(ZemaxDataModel())
        glas = {"name": "N-BK7"}
        res = encoder._encode_glas(glas)
        assert res == "  GLAS N-BK7 0 0 0 0 0 0 0 0 0 0"

    def test_encode_mirror(self):
        from optiland.fileio.zemax.writer.encoder import ZemaxFileEncoder
        from optiland.fileio.zemax.model import ZemaxDataModel

        encoder = ZemaxFileEncoder(ZemaxDataModel())
        glas = {"name": "MIRROR"}
        res = encoder._encode_glas(glas)
        assert res == "  GLAS MIRROR 0 0 0 0 0 0 0 0 0 0"

    def test_encode_model_glass(self):
        from optiland.fileio.zemax.writer.encoder import ZemaxFileEncoder
        from optiland.fileio.zemax.model import ZemaxDataModel

        encoder = ZemaxFileEncoder(ZemaxDataModel())
        glas = {"name": "___BLANK", "n": 1.5, "V": 50.0, "dPgF": -0.001}
        res = encoder._encode_glas(glas)
        # Compare parsed values rather than the rendered text, so the assertion
        # survives a change to the formatter's digit count.
        tokens = res.split()
        assert tokens[:4] == ["GLAS", "___BLANK", "1", "0"]
        assert [float(token) for token in tokens[4:7]] == [1.5, 50.0, -0.001]
        assert tokens[7:] == ["0"] * 5


class TestModelGlass:
    """A model glass is written as ``___BLANK`` with its d-line nd, Vd and dPgF,
    whatever the primary wavelength."""

    @staticmethod
    def _save_and_reload(material, tmp_path, primary=1.064):
        """Save a singlet; return the numbers on its GLAS line and the glass read."""
        optic = Optic()
        optic.surfaces.add(index=0, thickness=be.inf)
        optic.surfaces.add(
            index=1, radius=50.0, thickness=5.0, material=material, is_stop=True
        )
        optic.surfaces.add(index=2, radius=-50.0, thickness=45.0)
        optic.surfaces.add(index=3)
        optic.set_aperture("EPD", 5.0)
        optic.fields.set_type("angle")
        optic.fields.add(y=0.0)
        optic.wavelengths.add(primary, is_primary=True)

        out = tmp_path / "model.zmx"
        with pytest.warns(UserWarning, match="MODEL glass"):
            save_zemax_file(optic, str(out))
        lines = out.read_text(encoding="utf-16").splitlines()
        tokens = next(line.split() for line in lines if "GLAS" in line)
        assert tokens[:4] == ["GLAS", "___BLANK", "1", "0"]
        numbers = [float(token) for token in tokens[4:7]]
        return numbers, load_zemax_file(str(out)).surfaces[1].material_post

    # 1.064 um is outside the polynomial model's range.
    @pytest.mark.parametrize("primary", [0.48613, 1.064])
    @pytest.mark.parametrize("model", ["polynomial", "buchdahl"])
    def test_abbe_material_numbers(self, model, primary, tmp_path, set_test_backend):
        material = AbbeMaterial(1.56, 64.17, model=model)
        numbers, reloaded = self._save_and_reload(material, tmp_path, primary)

        assert_allclose(numbers, [1.56, 64.17, 0.0])
        assert_allclose(reloaded.index, 1.56)
        assert_allclose(reloaded.abbe, 64.17)

    def test_model_material_keeps_partial_dispersion(self, tmp_path, set_test_backend):
        material = ModelMaterial(nd=1.56, vd=64.17, dPgF=-0.0009)
        numbers, reloaded = self._save_and_reload(material, tmp_path)

        assert_allclose(numbers, [1.56, 64.17, -0.0009])
        assert_allclose(reloaded.index, 1.56)
        assert_allclose(reloaded.abbe, 64.17)

    def test_e_line_material_gets_d_line_numbers(self, tmp_path, set_test_backend):
        material = AbbeMaterialE(1.56, 64.0)
        numbers, reloaded = self._save_and_reload(material, tmp_path)

        n_d = material.n(0.5875618)
        v_d = BaseMaterial.abbe(material)
        assert_allclose(numbers[0], n_d)
        assert_allclose(numbers[1], v_d)
        assert_allclose(reloaded.n(0.5875618), n_d)
        assert_allclose(reloaded.abbe, v_d)

    def test_no_dispersion_is_written_with_vd_zero(self, tmp_path, set_test_backend):
        numbers, reloaded = self._save_and_reload(IdealMaterial(1.6), tmp_path)

        assert_allclose(numbers, [1.6, 0.0, 0.0])
        assert isinstance(reloaded, IdealMaterial)
        assert_allclose(reloaded.index, 1.6)


# ---------------------------------------------------------------------------
# Glass catalog disambiguation (#713)
# ---------------------------------------------------------------------------


class TestGlassCatalogDisambiguation:
    """A name present in several declared catalogs must round-trip to the
    catalog it was originally declared in, not whichever one a bare,
    catalog-unaware lookup happens to prefer.

    Regression: the writer recorded catalogs only at file level (``GCAT``),
    so on reload a name like "F2" (present in ``cdgm``, ``hikari`` and
    ``schott``) resolved to whichever catalog a global fuzzy-match landed on,
    silently swapping the glass and shifting EFL by ~1.2e-05 relative on
    ``CookeTriplet``.
    """

    def test_cooke_triplet_preserves_per_surface_catalog(
        self, tmp_path, set_test_backend
    ):
        from optiland.samples.objectives import CookeTriplet

        original = CookeTriplet()
        out = tmp_path / "cooke.zmx"
        save_zemax_file(original, str(out))
        reloaded = load_zemax_file(str(out))

        for i in range(original.surfaces.num_surfaces):
            mat = original.surfaces[i].material_post
            catalog = getattr(mat, "reference", None)
            if not catalog:
                continue
            reloaded_mat = reloaded.surfaces[i].material_post
            assert getattr(reloaded_mat, "reference", None) == catalog, (
                f"Surface {i}: catalog {catalog!r} did not survive round trip"
            )

        assert_allclose(original.paraxial.f2(), reloaded.paraxial.f2(), rtol=1e-12)


# ---------------------------------------------------------------------------
# Writer precision
# ---------------------------------------------------------------------------


def _precision_sample(name: str) -> Optic:
    """Build a sample system in memory (never via a file)."""
    if name == "hubble":
        from optiland.samples.telescopes import HubbleTelescope

        return HubbleTelescope()
    if name == "cooke":
        from optiland.samples.objectives import CookeTriplet

        return CookeTriplet()
    from optiland.samples.objectives import DoubleGauss

    return DoubleGauss()


def _image_intercept(optic: Optic, Hx, Hy, Px, Py, wavelength):
    """Trace one ray and return its (x, y, L, M) at the image surface."""
    rays = optic.trace_generic(Hx, Hy, Px, Py, wavelength)
    return tuple(
        float(be.to_numpy(getattr(rays, attr)).reshape(-1)[-1]) for attr in "xyLM"
    )


_PRECISION_SAMPLES = ["hubble", "double_gauss", "cooke"]

# (Hx, Hy, Px, Py) — on-axis marginal, full-field chief, and a skew ray.
_PRECISION_RAYS = [(0.0, 0.0, 0.0, 0.7), (0.0, 1.0, 0.0, 0.0), (0.0, 0.7, 0.7, 0.0)]


class TestWriterPrecision:
    """A saved .zmx must reproduce the system it was written from.

    The other round-trip tests in this module start from a .zmx on disk, so both
    sides of the comparison have already been through the writer's float
    formatting once and any precision loss cancels out. These start from an
    in-memory sample instead, which is what actually exercises the formatter.

    Regression: ``_fmt`` used ``%.8E`` (9 significant digits). On
    ``HubbleTelescope`` (EFL ~5.76e4, R = -11040.02286 so CURV =
    9.05795225862422e-05 written as ``-9.05795226E-05``) one save/load shifted
    EFL by 1.1e-03 mm and real-ray image-surface intercepts by 1.8e-06 mm. That
    exceeds the 1e-06 mm threshold used when validating Optiland against
    OpticStudio and CODE V, so the writer was manufacturing apparent
    disagreements that had nothing to do with the tracing.
    """

    def _reload(self, optic: Optic, tmp_path) -> Optic:
        out = tmp_path / "precision.zmx"
        save_zemax_file(optic, str(out))
        return load_zemax_file(str(out))

    @pytest.mark.parametrize("sample_name", _PRECISION_SAMPLES)
    def test_paraxial_survives_round_trip(
        self, sample_name, tmp_path, set_test_backend
    ):
        original = _precision_sample(sample_name)
        reloaded = self._reload(original, tmp_path)
        for quantity in ("f2", "EPD", "FNO", "EPL", "XPD"):
            assert_allclose(
                getattr(original.paraxial, quantity)(),
                getattr(reloaded.paraxial, quantity)(),
                rtol=1e-12,
            )

    @pytest.mark.parametrize("sample_name", _PRECISION_SAMPLES)
    def test_real_rays_survive_round_trip(
        self, sample_name, tmp_path, set_test_backend
    ):
        original = _precision_sample(sample_name)
        reloaded = self._reload(original, tmp_path)
        wavelength = original.primary_wavelength
        for Hx, Hy, Px, Py in _PRECISION_RAYS:
            before = _image_intercept(original, Hx, Hy, Px, Py, wavelength)
            after = _image_intercept(reloaded, Hx, Hy, Px, Py, wavelength)
            for a, b in zip(before, after, strict=True):
                assert math.isclose(a, b, rel_tol=0.0, abs_tol=1e-9), (
                    f"{sample_name} H=({Hx},{Hy}) P=({Px},{Py}): "
                    f"{a!r} != {b!r} after save/load"
                )

    def test_formatter_round_trips_a_hard_value(self):
        """The formatter itself must not lose bits."""
        from optiland.fileio.zemax.writer.encoder import _fmt

        for value in (9.05795225862422e-05, -11040.02286, 1.0 / 3.0, 6365.20955):
            assert float(_fmt(value)) == value


# ---------------------------------------------------------------------------
# Number of polynomial coefficients
# ---------------------------------------------------------------------------


class TestPolynomialTermLimit:
    """EVENASPH, ODDASPHE and TOROIDAL surfaces hold 8 coefficients."""

    # Surface type, coefficient argument, and the powers of the coefficients.
    CASES = (
        ("even_asphere", "coefficients", range(2, 18, 2)),
        ("odd_asphere", "coefficients", range(1, 9)),
        ("toroidal", "toroidal_coeffs_poly_y", range(2, 18, 2)),
    )

    @staticmethod
    def _optic(surface_type: str, argument: str, coefficients) -> Optic:
        radius = (
            {"radius_x": 40.0, "radius_y": 50.0}
            if surface_type == "toroidal"
            else {"radius": 50.0}
        )
        optic = Optic()
        optic.surfaces.add(index=0, thickness=be.inf)
        optic.surfaces.add(
            index=1,
            surface_type=surface_type,
            thickness=48,
            is_stop=True,
            **radius,
            **{argument: coefficients},
        )
        optic.surfaces.add(index=2)
        optic.set_aperture("EPD", 20)
        optic.fields.set_type("angle")
        optic.fields.add(y=0)
        optic.wavelengths.add(0.55, is_primary=True)
        return optic

    @pytest.mark.parametrize("surface_type, argument, powers", CASES)
    def test_ninth_coefficient_is_refused(
        self, surface_type, argument, powers, tmp_path, set_test_backend
    ):
        optic = self._optic(surface_type, argument, [0.0] * 8 + [1e-20])
        path = tmp_path / "nine.zmx"
        with pytest.raises(NotImplementedError, match="Surface 1: .*8 polynomial"):
            save_zemax_file(optic, str(path))
        assert not path.exists()

    @pytest.mark.parametrize("surface_type, argument, powers", CASES)
    @pytest.mark.parametrize("padding", [0, 2])
    def test_eight_coefficients_keep_the_sag(
        self, surface_type, argument, powers, padding, tmp_path, set_test_backend
    ):
        # Every term adds 0.01 mm at y = 10; zeros after the 8th add nothing.
        y = 10.0
        coefficients = [0.01 / y**p for p in powers] + [0.0] * padding
        path = str(tmp_path / "eight.zmx")
        save_zemax_file(self._optic(surface_type, argument, coefficients), path)
        geometry = load_zemax_file(path).surfaces[1].geometry
        expected = 50.0 - math.sqrt(50.0**2 - y**2) + 8 * 0.01
        sag = geometry.sag(be.array([0.0]), be.array([y]))
        assert_allclose(sag, [expected], atol=1e-9)


class TestCoatingsApodizationAndPhase:
    """Coatings and BSDFs warn, Gaussian apodization exports, phases are refused."""

    @staticmethod
    def _singlet(**surface_1) -> Optic:
        lens = Optic()
        lens.surfaces.add(index=0, thickness=math.inf)
        kw = dict(radius=50.0, thickness=5.0, material="N-BK7", is_stop=True)
        lens.surfaces.add(index=1, **{**kw, **surface_1})
        lens.surfaces.add(index=2, radius=-50.0, thickness=45.0)
        lens.surfaces.add(index=3)
        lens.set_aperture("EPD", 10.0)
        lens.fields.set_type("angle")
        lens.fields.add(x=0.0, y=0.0)
        lens.fields.add(x=0.0, y=5.0)
        lens.wavelengths.add(0.55, is_primary=True)
        return lens

    def test_coating_warns(self, tmp_path, set_test_backend):
        from optiland.coatings import SimpleCoating

        lens = self._singlet(coating=SimpleCoating(0.5, 0.1))
        with pytest.warns(UserWarning, match=r"Surface\(s\) 1: coatings"):
            save_zemax_file(lens, str(tmp_path / "coated.zmx"))

    def test_bsdf_warns(self, tmp_path, set_test_backend):
        from optiland.scatter import LambertianBSDF

        lens = self._singlet(bsdf=LambertianBSDF())
        with pytest.warns(UserWarning, match=r"Surface\(s\) 1: BSDF scattering"):
            save_zemax_file(lens, str(tmp_path / "scattering.zmx"))

    def test_phase_profile_raises(self, tmp_path, set_test_backend):
        from optiland.phase import RadialPhaseProfile

        lens = self._singlet(
            interaction_type="phase", phase_profile=RadialPhaseProfile([-1.0])
        )
        out = tmp_path / "phase.zmx"
        with pytest.raises(NotImplementedError, match="phase profiles"):
            save_zemax_file(lens, str(out))
        assert not out.exists()

    def test_gaussian_apodization_round_trips(self, tmp_path, set_test_backend):
        import warnings

        from optiland.apodization import GaussianApodization

        lens = self._singlet()
        lens.updater.set_apodization(GaussianApodization(sigma=0.7))
        out = tmp_path / "apodized.zmx"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            save_zemax_file(lens, str(out))
        assert [w for w in caught if issubclass(w.category, UserWarning)] == []
        reloaded = load_zemax_file(str(out))
        assert isinstance(reloaded.apodization, GaussianApodization)
        assert_allclose(reloaded.apodization.sigma, 0.7, rtol=1e-12)

    def test_non_gaussian_apodization_warns(self, tmp_path, set_test_backend):
        from optiland.apodization import HannApodization

        lens = self._singlet()
        lens.updater.set_apodization(HannApodization())
        with pytest.warns(UserWarning, match="Pupil apodization"):
            save_zemax_file(lens, str(tmp_path / "hann.zmx"))

    def test_uniform_apodization_does_not_warn(self, tmp_path, set_test_backend):
        import warnings

        from optiland.apodization import UniformApodization

        lens = self._singlet()
        lens.updater.set_apodization(UniformApodization())
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            save_zemax_file(lens, str(tmp_path / "uniform.zmx"))
        assert [w for w in caught if issubclass(w.category, UserWarning)] == []
