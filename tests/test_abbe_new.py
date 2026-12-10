from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.materials import (
    AbbeMaterial,
    AbbeMaterialE,
    IdealMaterial,
    Material,
    ModelMaterial,
    OffsetMaterial,
)
from optiland.materials.abbe import AbbePolynomialModel, BuchdahlDModel, BuchdahlEModel
from optiland.materials.base import BaseMaterial
from optiland.optic import Optic

from .utils import assert_allclose


class TestAbbePolynomialModel:
    def test_initialization(self, set_test_backend):
        model = AbbePolynomialModel(index=1.5, abbe=50.0)
        assert model.index == 1.5
        assert model.abbe == 50.0
        assert model._p is not None

    def test_predict_n(self, set_test_backend):
        # Known legacy behavior check
        model = AbbePolynomialModel(1.5, 64.17)  # Roughly N-BK7
        n_d = model.predict_n(0.5875618)
        assert_allclose(n_d, 1.5, atol=1e-3)  # Polynomial approximation

    def test_predict_k(self, set_test_backend):
        model = AbbePolynomialModel(1.5, 64.17)
        assert model.predict_k(0.5) == 0


class TestBuchdahlDModel:
    def test_initialization(self, set_test_backend):
        model = BuchdahlDModel(index=1.5, abbe=50.0)
        assert model.index == 1.5
        assert model.abbe == 50.0
        # Coefficients should be calculated
        assert model.v1 is not None
        assert model.v2 is not None
        assert model.v3 is not None
        assert model.WAVE_REF == 0.5875618

    def test_predict_n_at_d_line(self, set_test_backend):
        # By definition, n(lambda_d) should be close to nd
        nd_input = 1.5168
        vd_input = 64.17
        model = BuchdahlDModel(nd_input, vd_input)
        n_pred = model.predict_n(0.5875618)  # lambda_d
        assert_allclose(n_pred, nd_input, atol=1e-6)

    def test_predict_k(self, set_test_backend):
        model = BuchdahlDModel(1.5, 64.17)
        assert model.predict_k(0.5) == 0


class TestBuchdahlEModel:
    def test_initialization(self, set_test_backend):
        # Test values roughly corresponding to N-BK7 e-line
        # N-BK7: nd=1.5168, vd=64.17
        # ne ~ 1.5187, ve ~ 63.96 (approximate conversion for testing init)
        ne = 1.51872
        ve = 63.96
        model = BuchdahlEModel(index=ne, abbe=ve)
        assert model.index == ne
        assert model.abbe == ve
        assert model.WAVE_REF == 0.546074
        assert model.v1 is not None

    def test_predict_n_at_e_line(self, set_test_backend):
        ne = 1.51872
        ve = 63.96
        model = BuchdahlEModel(ne, ve)
        n_pred = model.predict_n(0.546074)  # lambda_e
        assert_allclose(n_pred, ne, atol=1e-6)


class TestAbbeMaterialWrapper:
    def test_default_legacy_model(self, set_test_backend):
        # Should raise warning and use polynomial model
        with pytest.warns(
            FutureWarning, match="default model for AbbeMaterial will change"
        ):
            mat = AbbeMaterial(1.5, 64.17)
        assert isinstance(mat.model, AbbePolynomialModel)
        assert mat.model_name == "polynomial"

    def test_explicit_polynomial_model(self, set_test_backend):
        # Should NOT raise warning
        import warnings

        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter(
                "always"
            )  # Cause all warnings to always be triggered.
            mat = AbbeMaterial(1.5, 64.17, model="polynomial")
            # Check that no FutureWarning was raised related to AbbeMaterial
            future_warnings = [
                w
                for w in record
                if issubclass(w.category, FutureWarning)
                and "AbbeMaterial" in str(w.message)
            ]
            assert len(future_warnings) == 0
        assert isinstance(mat.model, AbbePolynomialModel)

    def test_buchdahl_model(self, set_test_backend):
        # Should NOT raise warning
        import warnings

        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter(
                "always"
            )  # Cause all warnings to always be triggered.
            mat = AbbeMaterial(1.5, 64.17, model="buchdahl")
            # Check that no FutureWarning was raised related to AbbeMaterial
            future_warnings = [
                w
                for w in record
                if issubclass(w.category, FutureWarning)
                and "AbbeMaterial" in str(w.message)
            ]
            assert len(future_warnings) == 0
        assert isinstance(mat.model, BuchdahlDModel)

    def test_unknown_model(self, set_test_backend):
        with pytest.raises(ValueError, match="Unknown model"):
            AbbeMaterial(1.5, 64.17, model="invalid")

    def test_to_dict_polynomial(self, set_test_backend):
        mat = AbbeMaterial(1.5, 64.17, model="polynomial")
        d = mat.to_dict()
        assert d["type"] == "AbbeMaterial"
        assert d["index"] == 1.5
        assert d["abbe"] == 64.17
        assert d["model"] == "polynomial"

    def test_to_dict_buchdahl(self, set_test_backend):
        mat = AbbeMaterial(1.5, 64.17, model="buchdahl")
        d = mat.to_dict()
        assert d["model"] == "buchdahl"

    def test_from_dict_legacy_data(self, set_test_backend):
        # Legacy data won't have "model" key, should default to polynomial (and warn ideally, but init handles warning)
        data = {"type": "AbbeMaterial", "index": 1.5, "abbe": 64.17}
        with pytest.warns(FutureWarning):
            mat = AbbeMaterial.from_dict(data)
        assert isinstance(mat.model, AbbePolynomialModel)

    def test_from_dict_explicit_model(self, set_test_backend):
        data = {
            "type": "AbbeMaterial",
            "index": 1.5,
            "abbe": 64.17,
            "model": "buchdahl",
        }
        mat = AbbeMaterial.from_dict(data)
        assert isinstance(mat.model, BuchdahlDModel)


class TestAbbeMaterialE:
    def test_initialization(self, set_test_backend):
        ne = 1.51872
        ve = 63.96
        mat = AbbeMaterialE(ne, ve)
        assert isinstance(mat.model, BuchdahlEModel)
        assert mat.index == ne
        assert mat.abbe == ve

    def test_prediction(self, set_test_backend):
        ne = 1.51872
        ve = 63.96
        mat = AbbeMaterialE(ne, ve)
        n_pred = mat.n(0.546074)
        assert_allclose(n_pred, ne, atol=1e-6)

    @pytest.mark.parametrize("glass", ["N-BK7", "N-BAK1", "F2", "SF2", "N-SF11"])
    def test_reproduces_real_glass_dispersion(self, set_test_backend, glass):
        # Regression test for issue #1087: the model must reproduce the V_e it
        # was built from and track the real glass across the visible band.
        real = Material(glass, catalog="schott")
        ne = float(be.to_numpy(real.n(0.5460740)).item())
        dn_real = real.n(0.4799914) - real.n(0.6438469)
        ve = (ne - 1) / float(be.to_numpy(dn_real).item())

        mat = AbbeMaterialE(ne, ve)
        dn_model = mat.n(0.4799914) - mat.n(0.6438469)
        assert_allclose((ne - 1) / dn_model, ve, atol=0.1)

        wavelengths = be.linspace(0.42, 0.68, 14)
        assert_allclose(mat.n(wavelengths), real.n(wavelengths), atol=5e-4)

    def test_to_dict(self, set_test_backend):
        mat = AbbeMaterialE(1.5, 60.0)
        d = mat.to_dict()
        assert d["type"] == "AbbeMaterialE"
        assert d["index"] == 1.5
        assert d["abbe"] == 60.0

    def test_from_dict(self, set_test_backend):
        data = {"type": "AbbeMaterialE", "index": 1.5, "abbe": 60.0}
        mat = AbbeMaterialE.from_dict(data)
        assert mat.index == 1.5
        assert mat.abbe == 60.0
        assert isinstance(mat.model, BuchdahlEModel)


def _abbe_material(kind):
    """Return one of the three Abbe material flavours, with made-up values."""
    if kind == "buchdahl":
        return AbbeMaterial(1.52, 58.0, model="buchdahl")
    if kind == "polynomial":
        return AbbeMaterial(1.52, 58.0, model="polynomial")
    return AbbeMaterialE(1.52, 58.0)


def _scalar(value):
    """First element of a backend array or tensor as a Python float."""
    return float(np.ravel(be.to_numpy(value))[0])


def _computed_vd(material):
    """V_d = (n_d - 1) / (n_F - n_C) from the material's own indices."""
    nd, nf, nc = (_scalar(material.n(w)) for w in (0.5875618, 0.4861327, 0.6562725))
    return (nd - 1.0) / (nf - nc)


def _lens(*materials):
    """A made-up lens (not a design): one element per material, no real prescription."""
    lens = Optic()
    lens.surfaces.add(index=0, thickness=np.inf)
    for i, material in enumerate(materials):
        lens.surfaces.add(
            index=2 * i + 1,
            radius=20.0,
            thickness=3.0,
            material=material,
            is_stop=(i == 0),
        )
        lens.surfaces.add(
            index=2 * i + 2,
            radius=-20.0,
            thickness=1.0 if i < len(materials) - 1 else 40.0,
        )
    lens.surfaces.add(index=2 * len(materials) + 1)
    lens.set_aperture("EPD", 5.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(0.55, is_primary=True)
    return lens


def _expected_vd(kind, material):
    """What a V_d reader must return: stored for AbbeMaterial, computed for E."""
    if kind == "e_line":
        # AbbeMaterialE stores V_e, so V_d is computed from its indices
        value = _scalar(BaseMaterial.abbe(material))
        assert abs(value - 58.0) > 1e-3
        return value
    return 58.0


@pytest.mark.parametrize("kind", ["buchdahl", "polynomial", "e_line"])
class TestAbbeMaterialShadowedMethod:
    """The ``abbe`` property must not break the callers of ``BaseMaterial.abbe()``."""

    def test_dpgf_on_material(self, set_test_backend, kind):
        material = _abbe_material(kind)
        vd = _computed_vd(material)
        expected = _scalar(material.PgF()) - (0.6438 - 0.001682 * vd)
        value = material.dPgF()
        assert np.all(np.isfinite(be.to_numpy(value)))
        assert_allclose(value, expected, rtol=1e-9, atol=1e-12)

    def test_surface_group_abbe_and_dpgf(self, set_test_backend, kind):
        material = _abbe_material(kind)
        lens = _lens(material)
        assert_allclose(
            lens.surfaces.abbe()[1], _expected_vd(kind, material), rtol=1e-12, atol=0
        )
        # dPgF always uses the computed V_d
        assert_allclose(lens.surfaces.dPgF()[1], material.dPgF())

    def test_set_abbe(self, set_test_backend, kind):
        material = _abbe_material(kind)
        lens = _lens(material)
        nd = _scalar(material.n(0.5875618))
        lens.updater.set_abbe(57.0, 1)
        new_material = lens.surfaces[1].material_post
        assert isinstance(new_material, ModelMaterial)
        assert_allclose(new_material.vd, 57.0)
        assert_allclose(new_material.nd, nd)

    def test_set_index(self, set_test_backend, kind):
        material = _abbe_material(kind)
        lens = _lens(material)
        expected_vd = _expected_vd(kind, material)
        dpgf = _scalar(material.dPgF())
        lens.updater.set_index(1.53, 1)
        new_material = lens.surfaces[1].material_post
        assert isinstance(new_material, ModelMaterial)
        assert_allclose(new_material.nd, 1.53)
        # V_d as the readers give it, and dPgF still the one of the Abbe material
        assert_allclose(new_material.vd, expected_vd, rtol=1e-12, atol=0)
        assert_allclose(new_material.dPgF(), dpgf)

    def test_catalog_surface_next_to_abbe_surface(self, set_test_backend, kind):
        # SurfaceGroup.abbe() loops over all surfaces, so one Abbe material
        # used to break set_abbe / set_index on the catalog surface as well.
        lens = _lens(_abbe_material(kind), Material("N-SF5"))
        catalog = lens.surfaces[3].material_post
        nd = _scalar(catalog.n(0.5875618))

        lens.updater.set_abbe(30.0, 3)
        new_material = lens.surfaces[3].material_post
        assert isinstance(new_material, ModelMaterial)
        assert_allclose(new_material.vd, 30.0)
        assert_allclose(new_material.nd, nd)

        lens.updater.set_index(1.7, 3)
        new_material = lens.surfaces[3].material_post
        assert_allclose(new_material.nd, 1.7)
        assert_allclose(new_material.vd, 30.0)
        # the Abbe surface itself is left alone
        assert isinstance(lens.surfaces[1].material_post, (AbbeMaterial, AbbeMaterialE))


def test_mixed_lens_abbe_and_dpgf(set_test_backend):
    """One Abbe material: its surface gives the stored number, the others V_d."""
    catalog = [Material("N-SF5"), Material("N-BK7")]
    lens = _lens(AbbeMaterial(1.52, 58.0, model="buchdahl"), *catalog)
    abbe = be.to_numpy(lens.surfaces.abbe())
    dpgf = be.to_numpy(lens.surfaces.dPgF())
    assert_allclose(abbe[1], 58.0, rtol=0, atol=0)
    for index, material in ((3, catalog[0]), (5, catalog[1])):
        assert_allclose(abbe[index], BaseMaterial.abbe(material), rtol=1e-12, atol=0)
        assert_allclose(dpgf[index], material.dPgF(), rtol=1e-12, atol=0)


def test_abbe_number_helper(set_test_backend):
    """AbbeMaterial: stored V_d. Every other material: V_d computed from n(w)."""
    for model in ("buchdahl", "polynomial"):
        assert_allclose(
            BaseMaterial._abbe_number(AbbeMaterial(1.52, 58.0, model=model)),
            58.0,
            rtol=0,
            atol=0,
        )
    for material in (AbbeMaterialE(1.52, 58.0), Material("N-BK7")):
        assert_allclose(
            BaseMaterial._abbe_number(material),
            BaseMaterial.abbe(material),
            rtol=0,
            atol=0,
        )
    # a material without dispersion gives the Python float 0.0
    for material in (
        IdealMaterial(n=1.5),
        OffsetMaterial(IdealMaterial(n=1.5), delta_nd=0.01),
    ):
        value = BaseMaterial._abbe_number(material)
        assert isinstance(value, float)
        assert value == 0.0
