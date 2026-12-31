"""Tests for the pluggable distortion strategies.

These cover the reference-point strategies (chief ray vs. energy centroid), the
distortion models (rotational vs. affine), the factory, and the integration of
the non-paraxial path into the standard distortion analysis, grid distortion,
and image-simulation warper.

Kramer Harrison, 2026
"""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose

import optiland.backend as be
from optiland import analysis
from optiland.analysis.distortion_strategies import (
    AffineDistortionModel,
    CentroidReferencePoint,
    ChiefRayReferencePoint,
    DistortionModel,
    RotationalDistortionModel,
    create_distortion_model,
)
from optiland.analysis.image_simulation import DistortionWarper
from optiland.optic import Optic
from optiland.samples.objectives import CookeTriplet


@pytest.fixture
def cooke_triplet():
    return CookeTriplet()


def _fold_relay(fold: bool, back: bool = False) -> Optic:
    """Two-singlet system from #1210, optionally folded by a 45 deg mirror.

    With ``fold=True`` the beam is turned to +y by a flat mirror and the
    elements after it are placed in global coordinates. ``back=True`` makes
    their local +z point against the beam (the Zemax negative-thickness
    convention). The unfolded copy replaces the mirror by a dummy plane, so
    all three systems are optically identical.
    """
    op = Optic()
    op.surfaces.add(index=0, thickness=be.inf)
    op.surfaces.add(index=1, thickness=0, is_stop=True)
    op.surfaces.add(index=2, radius=50, thickness=3, material="N-BK7")
    op.surfaces.add(index=3, radius=-50, thickness=40)
    if fold:
        sign = -1 if back else 1
        rx = np.pi / 2 if back else -np.pi / 2
        op.surfaces.add(index=4, material="mirror", rx=np.pi / 4, thickness=0)
        op.surfaces.add(
            index=5, radius=sign * 30, material="N-BK7", y=30, z=43, rx=rx
        )
        op.surfaces.add(index=6, radius=-sign * 30, y=34, z=43, rx=rx)
        op.surfaces.add(index=7, y=60, z=43, rx=rx)
    else:
        op.surfaces.add(index=4, thickness=30)
        op.surfaces.add(index=5, radius=30, thickness=4, material="N-BK7")
        op.surfaces.add(index=6, radius=-30, thickness=26)
        op.surfaces.add(index=7)
    op.set_aperture("EPD", 10)
    op.fields.set_type("angle")
    for y in (0, 5, 10):
        op.fields.add(y=y)
    op.wavelengths.add(0.55, is_primary=True)
    return op


# The near-axis probe is resolved in global coordinates, which sit ~43 mm from
# the origin along the folded axis. That float64 floor shifts every distortion
# value slightly, so compare in absolute percentage points.
_FOLD_RTOL = 1e-5
_FOLD_ATOL_PCT = 1e-3


class TestReferencePointStrategies:
    def test_chief_ray_locate_shapes(self, set_test_backend, cooke_triplet):
        locator = ChiefRayReferencePoint()
        Hx = be.array([0.0, 0.0, 0.0])
        Hy = be.array([0.0, 0.5, 1.0])
        x, y = locator.locate(cooke_triplet, Hx, Hy, 0.55)
        assert x.shape[0] == 3
        assert y.shape[0] == 3
        # On-axis field lands near the origin for this symmetric system.
        assert_allclose(be.to_numpy(x)[0], 0.0, atol=1e-9)
        assert_allclose(be.to_numpy(y)[0], 0.0, atol=1e-9)

    def test_centroid_matches_chief_for_symmetric_system(
        self, set_test_backend, cooke_triplet
    ):
        # For a well-behaved rotationally symmetric system, the transmitted
        # centroid coincides with the chief-ray intercept to high accuracy.
        chief = ChiefRayReferencePoint()
        centroid = CentroidReferencePoint(num_rays=32)
        Hy = be.array([0.0, 0.7])
        Hx = be.zeros_like(Hy)
        xc, yc = chief.locate(cooke_triplet, Hx, Hy, 0.55)
        xb, yb = centroid.locate(cooke_triplet, Hx, Hy, 0.55)
        assert_allclose(be.to_numpy(xb), be.to_numpy(xc), atol=5e-3)
        assert_allclose(be.to_numpy(yb), be.to_numpy(yc), atol=5e-3)

    def test_centroid_unweighted_runs(self, set_test_backend, cooke_triplet):
        centroid = CentroidReferencePoint(num_rays=20, flux_weighted=False)
        x, y = centroid.locate(cooke_triplet, be.array([0.3]), be.array([0.3]), 0.55)
        assert np.all(np.isfinite(be.to_numpy(x)))
        assert np.all(np.isfinite(be.to_numpy(y)))


class TestRotationalModel:
    def test_invalid_distortion_type(self, set_test_backend):
        with pytest.raises(ValueError):
            RotationalDistortionModel(distortion_type="invalid")

    def test_evaluate_before_fit_raises(self, set_test_backend, cooke_triplet):
        model = RotationalDistortionModel()
        with pytest.raises(RuntimeError):
            model.evaluate(cooke_triplet, be.array([0.0]), be.array([0.5]), 0.55)

    def test_field_center_is_zero_distortion(self, set_test_backend, cooke_triplet):
        model = RotationalDistortionModel()
        result = model.compute(cooke_triplet, be.array([0.0]), be.array([1e-10]), 0.55)
        pct = model.percent(result, signed=True)
        assert_allclose(be.to_numpy(pct)[0], 0.0, atol=1e-6)


class TestAffineModel:
    def test_invalid_projection(self, set_test_backend):
        with pytest.raises(ValueError):
            AffineDistortionModel(field_projection="invalid")

    def test_evaluate_before_fit_raises(self, set_test_backend, cooke_triplet):
        model = AffineDistortionModel(fit_grid_size=5)
        with pytest.raises(RuntimeError):
            model.evaluate(cooke_triplet, be.array([0.0]), be.array([0.5]), 0.55)

    def test_reference_radius_positive(self, set_test_backend, cooke_triplet):
        model = AffineDistortionModel(
            reference_point=CentroidReferencePoint(num_rays=16), fit_grid_size=7
        )
        model.fit(cooke_triplet, 0.55)
        assert float(be.to_numpy(model._reference_radius)) > 0.0

    def test_affine_residual_finite(self, set_test_backend, cooke_triplet):
        model = AffineDistortionModel(
            reference_point=CentroidReferencePoint(num_rays=16), fit_grid_size=7
        )
        result = model.compute(
            cooke_triplet, be.array([0.0, 0.5]), be.array([0.0, 0.5]), 0.55
        )
        pct = model.percent(result)
        assert np.all(np.isfinite(be.to_numpy(pct)))


class TestFactory:
    def test_paraxial_alias(self, set_test_backend):
        model = create_distortion_model("paraxial")
        assert isinstance(model, RotationalDistortionModel)

    def test_nonparaxial_alias(self, set_test_backend):
        model = create_distortion_model("centroid")
        assert isinstance(model, AffineDistortionModel)

    def test_instance_passthrough(self, set_test_backend):
        custom = AffineDistortionModel()
        assert create_distortion_model(custom) is custom

    def test_unknown_method_raises(self, set_test_backend):
        with pytest.raises(ValueError):
            create_distortion_model("bogus")

    def test_distortion_type_forwarded(self, set_test_backend):
        model = create_distortion_model("paraxial", distortion_type="f-theta")
        assert isinstance(model, RotationalDistortionModel)
        assert model.distortion_type == "f-theta"

    def test_is_distortion_model(self, set_test_backend):
        assert isinstance(create_distortion_model("paraxial"), DistortionModel)


class TestNonParaxialIntegration:
    def test_radial_distortion_nonparaxial(self, set_test_backend, cooke_triplet):
        dist = analysis.Distortion(cooke_triplet, method="nonparaxial")
        assert len(dist.data) == len(cooke_triplet.wavelengths.get_wavelengths())
        for arr in dist.data:
            assert np.all(np.isfinite(be.to_numpy(arr)))

    def test_grid_distortion_nonparaxial(self, set_test_backend, cooke_triplet):
        dist = analysis.GridDistortion(cooke_triplet, method="nonparaxial")
        assert dist.data["xr"].shape == (10, 10)
        assert dist.data["yp"].shape == (10, 10)
        assert float(be.to_numpy(dist.data["max_distortion"])) >= 0.0

    def test_grid_distortion_custom_model(self, set_test_backend, cooke_triplet):
        model = AffineDistortionModel(
            reference_point=CentroidReferencePoint(num_rays=16), fit_grid_size=7
        )
        dist = analysis.GridDistortion(cooke_triplet, method=model)
        assert dist.data["xr"].shape == (10, 10)

    def test_warper_with_centroid_reference(self, set_test_backend, cooke_triplet):
        warper = DistortionWarper(
            cooke_triplet, reference_point=CentroidReferencePoint(num_rays=16)
        )
        grid = warper.generate_distortion_map(
            0.55, (16, 16), num_grid_points=7, degree=3
        )
        assert tuple(grid.shape) == (1, 16, 16, 2)
        assert np.all(np.isfinite(be.to_numpy(grid)))


class TestFoldedSystems:
    """Distortion of a folded system equals that of its unfolded copy (#1210)."""

    @pytest.mark.parametrize("back", [False, True])
    def test_chief_ray_in_image_frame(self, set_test_backend, back):
        Hx = be.array([0.0, 1.0, 0.7])
        Hy = be.array([1.0, 0.0, 0.7])
        locator = ChiefRayReferencePoint()
        x0, y0 = locator.locate(_fold_relay(False), Hx, Hy, 0.55)
        x1, y1 = locator.locate(_fold_relay(True, back), Hx, Hy, 0.55)
        # Local +z along the beam after one mirror mirrors the image in y.
        y_sign = 1.0 if back else -1.0
        assert_allclose(be.to_numpy(x1), be.to_numpy(x0), atol=1e-9)
        assert_allclose(be.to_numpy(y1), y_sign * be.to_numpy(y0), atol=1e-9)

    @pytest.mark.parametrize("back", [False, True])
    def test_centroid_in_image_frame(self, set_test_backend, back):
        Hx = be.array([0.0, 0.5])
        Hy = be.array([1.0, 0.5])
        locator = CentroidReferencePoint(num_rays=12)
        x0, y0 = locator.locate(_fold_relay(False), Hx, Hy, 0.55)
        x1, y1 = locator.locate(_fold_relay(True, back), Hx, Hy, 0.55)
        y_sign = 1.0 if back else -1.0
        assert_allclose(be.to_numpy(x1), be.to_numpy(x0), atol=1e-9)
        assert_allclose(be.to_numpy(y1), y_sign * be.to_numpy(y0), atol=1e-9)

    @pytest.mark.parametrize("back", [False, True])
    def test_distortion_matches_unfolded(self, set_test_backend, back):
        ref = analysis.Distortion(_fold_relay(False))
        folded = analysis.Distortion(_fold_relay(True, back))
        for a, b in zip(folded.data, ref.data, strict=True):
            assert_allclose(be.to_numpy(a), be.to_numpy(b), atol=_FOLD_ATOL_PCT)

    @pytest.mark.parametrize("back", [False, True])
    def test_grid_distortion_matches_unfolded(self, set_test_backend, back):
        ref = analysis.GridDistortion(_fold_relay(False))
        folded = analysis.GridDistortion(_fold_relay(True, back))
        assert_allclose(
            float(be.to_numpy(folded.data["max_distortion"])),
            float(be.to_numpy(ref.data["max_distortion"])),
            rtol=_FOLD_RTOL,
        )

    @pytest.mark.parametrize("back", [False, True])
    def test_affine_grid_distortion_matches_unfolded(self, set_test_backend, back):
        def model():
            return AffineDistortionModel(
                reference_point=CentroidReferencePoint(num_rays=12), fit_grid_size=5
            )

        ref = analysis.GridDistortion(_fold_relay(False), method=model())
        folded = analysis.GridDistortion(_fold_relay(True, back), method=model())
        assert_allclose(
            float(be.to_numpy(folded.data["max_distortion"])),
            float(be.to_numpy(ref.data["max_distortion"])),
            rtol=_FOLD_RTOL,
        )


def _ideal_lens_far_from_origin(folded: bool) -> Optic:
    """A paraxial lens 5 m from the origin, its image optionally behind a fold.

    The lens has no distortion. Behind the 45 deg mirror the image's y axis lies
    along global z, where the coordinates are about 5000 mm.
    """
    fold_z, focal_length, lens_to_fold = 5000.0, 12.5, 6.0
    lens_z = fold_z - lens_to_fold
    op = Optic()
    op.surfaces.add(index=0, thickness=be.inf)
    op.surfaces.add(index=1, z=0.0)
    op.surfaces.add(
        index=2, z=lens_z, surface_type="paraxial", f=focal_length, is_stop=True
    )
    if folded:
        op.surfaces.add(index=3, z=fold_z, rx=np.pi / 4, material="mirror")
        op.surfaces.add(index=4, z=fold_z, y=focal_length - lens_to_fold, rx=np.pi / 2)
    else:
        op.surfaces.add(index=3, z=lens_z + focal_length)
    op.set_aperture("EPD", 2.0)
    op.fields.set_type("angle")
    for y in (0.0, 5.0):
        op.fields.add(y=y)
    op.wavelengths.add(0.55, is_primary=True)
    return op


@pytest.mark.parametrize("folded", [False, True])
def test_no_distortion_far_from_the_origin(set_test_backend, folded):
    # A near-axis field of 1e-10 was lost in the rounding of the coordinates
    # behind the fold, which gave 0.05 % at every field.
    op = _ideal_lens_far_from_origin(folded)
    line = analysis.Distortion(op, num_points=11)
    grid = analysis.GridDistortion(op)
    # All samples, so that the one next to the axis is checked too.
    assert_allclose(be.to_numpy(line.data[0]), 0.0, atol=1e-5)
    assert_allclose(be.to_numpy(grid.data["max_distortion"]), 0.0, atol=1e-5)


class _NaNModel(RotationalDistortionModel):
    """Rotational model whose distortion is undefined everywhere."""

    def percent(self, result, *, signed=False):
        return be.full_like(result.x_real, be.nan)


def test_grid_distortion_raises_when_undefined(set_test_backend, cooke_triplet):
    with pytest.raises(ValueError, match="no field point gives a finite"):
        analysis.GridDistortion(cooke_triplet, method=_NaNModel())


def _ideal_lens(field_type: str, object_distance: float = 100.0) -> Optic:
    """A paraxial lens (f = 50 mm), which has no distortion."""
    op = Optic()
    op.surfaces.add(index=0, thickness=object_distance)
    image_distance = 50.0 if be.isinf(object_distance) else 100.0
    op.surfaces.add(
        index=1,
        surface_type="paraxial",
        f=50.0,
        thickness=image_distance,
        is_stop=True,
    )
    op.surfaces.add(index=2)
    op.set_aperture("EPD", 4.0)
    op.fields.set_type(field_type)
    for y in (0.0, 20.0):
        op.fields.add(y=y)
    op.wavelengths.add(0.55, is_primary=True)
    return op


@pytest.mark.parametrize("method", ["paraxial", "nonparaxial"])
@pytest.mark.parametrize(
    "field_type, object_distance",
    [
        ("object_height", 100.0),
        ("paraxial_image_height", 100.0),
        ("paraxial_image_height", np.inf),
        ("real_image_height", 100.0),
        ("real_image_height", np.inf),
    ],
)
def test_f_tan_is_linear_for_height_fields(
    set_test_backend, field_type, object_distance, method
):
    # Treating the 20 mm field as 20 degrees gave about 2 % distortion.
    op = _ideal_lens(field_type, object_distance)
    grid = analysis.GridDistortion(op, num_points=5, method=method)
    assert float(be.to_numpy(grid.data["max_distortion"])) < 1e-4
    if method == "paraxial":
        line = analysis.Distortion(op, num_points=5)
        assert_allclose(be.to_numpy(line.data[0]), 0.0, atol=1e-4)


@pytest.mark.parametrize("field_type", ["paraxial_image_height", "real_image_height"])
def test_f_theta_uses_the_angle_for_image_height_fields(set_test_backend, field_type):
    # A perfect lens maps tan(angle) linearly, so against an ideal linear in
    # the angle it shows tan(a) / a - 1. Here tan(a) = 20 mm / 50 mm.
    op = _ideal_lens(field_type, np.inf)
    line = analysis.Distortion(op, num_points=5, distortion_type="f-theta")
    expected = 100 * (0.4 / np.arctan(0.4) - 1)
    assert_allclose(be.to_numpy(line.data[0])[-1], expected, rtol=1e-4)


@pytest.mark.parametrize("distortion_type", ["f-tan", "f-theta"])
def test_real_image_height_matches_the_equivalent_angle_field(
    set_test_backend, distortion_type
):
    # The same chief rays, given by angle or by their real image height, must
    # give the same distortion. Treating the image height in mm as degrees
    # gave -3.4 % instead of 0.064 % at the f-tan edge.
    angle_lens = CookeTriplet()
    by_angle = analysis.Distortion(
        angle_lens, num_points=5, distortion_type=distortion_type
    )
    angle_lens.trace_generic(
        Hx=0.0, Hy=1.0, Px=0.0, Py=0.0, wavelength=angle_lens.primary_wavelength
    )
    edge_height = float(be.to_numpy(angle_lens.surfaces.y[-1]).ravel()[0])

    height_lens = CookeTriplet()
    height_lens.fields.set_type("real_image_height")
    for index in reversed(range(height_lens.fields.num_fields)):
        height_lens.fields.remove(index)
    for y in (0.0, edge_height):
        height_lens.fields.add(y=y)
    by_height = analysis.Distortion(
        height_lens, num_points=5, distortion_type=distortion_type
    )

    assert_allclose(
        be.to_numpy(by_height.data[0])[-1],
        be.to_numpy(by_angle.data[0])[-1],
        rtol=1e-6,
    )
