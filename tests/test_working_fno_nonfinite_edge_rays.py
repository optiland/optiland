"""Working F/# with non-finite or clipped marginal (edge) rays (issue #1339)."""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland.optic import Optic
from optiland.physical_apertures import RadialAperture
from optiland.samples.objectives import CookeTriplet
from optiland.utils import get_working_FNO
from tests.utils import assert_allclose

# Edge-ray order used by get_working_FNO: chief, +Y, -Y, +X, -X.
PX = [0.0, 0.0, 0.0, 1.0, -1.0]
PY = [0.0, 1.0, -1.0, 0.0, 0.0]


def _issue_lens(r2):
    """Singlet of issue #1339; r2 = -9 makes the -Y edge ray miss surface 2."""
    optic = Optic()
    optic.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
    optic.surfaces.add(
        index=1, radius=20.0, thickness=4.0, material="N-BK7", is_stop=True
    )
    optic.surfaces.add(index=2, radius=r2, thickness=20.0)
    optic.surfaces.add(index=3, radius=np.inf)
    optic.set_aperture("EPD", 10.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.fields.add(y=15.0)
    optic.wavelengths.add(0.5876, is_primary=True)
    return optic


def _singlet(r_max=None):
    """Singlet with a 10 degree field; r_max clips surface 2 (None: no aperture).

    r_max=4.5 clips all four edge rays but leaves the chief ray.
    """
    aperture = None if r_max is None else RadialAperture(r_max=r_max, r_min=0.0)
    optic = Optic()
    optic.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
    optic.surfaces.add(
        index=1, radius=102.4, thickness=3.58, material="N-BK7", is_stop=True
    )
    optic.surfaces.add(index=2, radius=-102.4, thickness=98.806, aperture=aperture)
    optic.surfaces.add(index=3, radius=np.inf)
    optic.set_aperture("EPD", 10.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.fields.add(y=10.0)
    optic.wavelengths.add(0.6328, is_primary=True)
    return optic


def _edit_rays(optic, edits):
    """Overwrite ray attributes of every 5-ray edge trace made through ``optic``.

    Args:
        optic: The optic whose ``trace_generic`` is wrapped.
        edits: Mapping of attribute name to ``{ray index: value}``.
    """
    original = optic.trace_generic

    def trace_generic(*args, **kwargs):
        rays = original(*args, **kwargs)
        if be.to_numpy(kwargs.get("Px", [])).size == 5:
            for name, values in edits.items():
                data = be.to_numpy(getattr(rays, name)).copy()
                for index, value in values.items():
                    data[index] = value
                setattr(rays, name, be.array(data))
        return rays

    optic.trace_generic = trace_generic
    return optic


def _poison(optic, indices, fields=("x", "y", "z", "L", "M", "N", "i")):
    """Make the given edge rays NaN in the named attributes."""
    return _edit_rays(optic, {n: dict.fromkeys(indices, np.nan) for n in fields})


def _fno(optic, field, wavelength):
    return float(be.to_numpy(get_working_FNO(optic, field, wavelength)))


def _traced(optic, field, wavelength):
    rays = optic.trace_generic(
        *field, Px=be.array(PX), Py=be.array(PY), wavelength=wavelength
    )
    direction = np.stack([be.to_numpy(a) for a in (rays.L, rays.M, rays.N)], axis=-1)
    return rays, direction


def _expected_fno(direction, edge_indices):
    """F/# in air from the traced direction cosines, without arccos.

    sin^2 of the angle to the chief ray is 1 - cos^2; the F/# is
    1 / (2 sqrt(mean(NA^2))) over the chosen marginal rays.
    """
    cos = direction[edge_indices] @ direction[0]
    return 1.0 / (2.0 * np.sqrt(np.mean(1.0 - cos**2)))


def test_issue_reproduction_leaves_the_failed_edge_ray_out(set_test_backend):
    lens = _issue_lens(-9.0)
    rays, direction = _traced(lens, (0.0, 1.0), 0.5876)
    finite = np.isfinite(be.to_numpy(rays.L))
    # the issue's precondition: only the -Y edge ray fails to trace
    assert finite.tolist() == [True, True, False, True, True]
    fno = _fno(lens, (0.0, 1.0), 0.5876)
    assert np.isfinite(fno)
    assert_allclose(fno, _expected_fno(direction, [1, 3, 4]), rtol=1e-9, atol=0)
    assert_allclose(fno, 0.8995899150704116, rtol=1e-9, atol=0)


def test_issue_lens_without_a_failed_ray_is_unchanged(set_test_backend):
    lens = _issue_lens(-10.0)
    rays, direction = _traced(lens, (0.0, 1.0), 0.5876)
    assert np.isfinite(be.to_numpy(rays.L)).all()
    fno = _fno(lens, (0.0, 1.0), 0.5876)
    assert_allclose(fno, 0.9858123870762336, rtol=1e-9, atol=0)  # value on master
    assert_allclose(fno, 0.986, atol=5e-4)  # as quoted in the issue
    assert_allclose(fno, _expected_fno(direction, [1, 2, 3, 4]), rtol=1e-9, atol=0)


def test_clean_lens_is_unchanged(set_test_backend):
    """Reference values were taken from upstream master before this change."""
    lens = CookeTriplet()
    fnos = [4.97930318157542, 5.2218700884806974, 5.483737609001272]
    for field, expected in zip([(0, 0), (0, 0.7), (0, 1.0)], fnos, strict=True):
        assert_allclose(_fno(lens, field, 0.5876), expected, rtol=1e-9, atol=0)


def test_nan_edge_rays_are_left_out(set_test_backend):
    lens = _poison(_singlet(), [1, 2, 3])
    clean = _singlet()
    _, direction = _traced(clean, (0.0, 1.0), 0.6328)
    fno = _fno(lens, (0.0, 1.0), 0.6328)
    assert np.isfinite(fno)
    # three NaN edge rays: the fourth alone sets the F/#
    assert_allclose(fno, _expected_fno(direction, [4]), rtol=1e-9, atol=0)


def test_direction_only_nan_edge_ray_is_left_out(set_test_backend):
    # intensity stays positive, so only the finite check can exclude this ray
    lens = _poison(_singlet(), [1], fields=("L", "M", "N"))
    _, direction = _traced(_singlet(), (0.0, 1.0), 0.6328)
    assert_allclose(
        _fno(lens, (0.0, 1.0), 0.6328),
        _expected_fno(direction, [2, 3, 4]),
        rtol=1e-9,
        atol=0,
    )


def test_position_only_nan_edge_ray_is_left_out(set_test_backend):
    """A ray that missed a surface may keep a finite-looking direction."""
    lens = _poison(_singlet(), [1], fields=("x", "y", "z"))
    _, direction = _traced(_singlet(), (0.0, 1.0), 0.6328)
    assert_allclose(
        _fno(lens, (0.0, 1.0), 0.6328),
        _expected_fno(direction, [2, 3, 4]),
        rtol=1e-9,
        atol=0,
    )


def test_clipped_edge_ray_is_left_out(set_test_backend):
    """A clipped ray (intensity 0) with a finite direction must not count."""
    lens = _edit_rays(
        _singlet(),
        {"L": {1: 0.3}, "M": {1: 0.3}, "N": {1: 0.9}, "i": {1: 0.0}},
    )
    _, direction = _traced(_singlet(), (0.0, 1.0), 0.6328)
    assert_allclose(
        _fno(lens, (0.0, 1.0), 0.6328),
        _expected_fno(direction, [2, 3, 4]),
        rtol=1e-9,
        atol=0,
    )


def test_all_edge_rays_clipped_uses_those_rays(set_test_backend):
    lens = _singlet(4.5)
    rays, direction = _traced(lens, (0.0, 1.0), 0.6328)
    assert (be.to_numpy(rays.i)[1:] == 0).all()
    assert be.to_numpy(rays.i)[0] > 0
    assert_allclose(
        _fno(lens, (0.0, 1.0), 0.6328),
        _expected_fno(direction, [1, 2, 3, 4]),
        rtol=1e-9,
        atol=0,
    )


def test_clipped_fallback_ignores_nan_edge_rays(set_test_backend):
    """No unclipped edge ray: the finite clipped ones set the F/#, NaN ones do not."""
    lens = _poison(_singlet(), [1, 2])
    lens = _edit_rays(lens, {"i": {3: 0.0, 4: 0.0}})  # clipped, directions kept
    _, direction = _traced(_singlet(), (0.0, 1.0), 0.6328)
    fno = _fno(lens, (0.0, 1.0), 0.6328)
    assert np.isfinite(fno)
    assert_allclose(fno, _expected_fno(direction, [3, 4]), rtol=1e-9, atol=0)


@pytest.mark.parametrize(
    "fields", [("x", "y", "z", "L", "M", "N", "i"), ("x", "y", "z")]
)
def test_non_finite_chief_ray_raises(set_test_backend, fields):
    # the second case has a NaN position but a finite direction
    lens = _poison(_singlet(), [0], fields=fields)
    with pytest.raises(ValueError, match="raytrace errors"):
        get_working_FNO(lens, (0.0, 1.0), 0.6328)


def test_no_finite_marginal_ray_raises(set_test_backend):
    lens = _poison(_singlet(), [1, 2, 3, 4])
    with pytest.raises(ValueError, match="raytrace errors"):
        get_working_FNO(lens, (0.0, 1.0), 0.6328)


def test_fno_gradient_is_finite_with_a_nan_edge_ray(set_test_backend):
    """A NaN marginal ray must not put NaN into a PyTorch gradient.

    The NaN is added inside the autograd graph of the trace, so it is only kept
    out of the gradient if the ray is dropped before ``arccos``/``sin``.
    """
    if be.get_backend() != "torch":
        pytest.skip("gradients need the torch backend")
    import torch

    lens = _singlet()
    radius = lens.surfaces[1].geometry.radius
    radius.requires_grad_(True)
    original = lens.trace_generic

    def trace_generic(*args, **kwargs):
        rays = original(*args, **kwargs)
        hole = torch.zeros_like(rays.L)
        hole[1] = float("nan")
        rays.L = rays.L + hole  # edge ray 1 is NaN but still part of the graph
        return rays

    lens.trace_generic = trace_generic
    fno = get_working_FNO(lens, (0.0, 1.0), 0.6328)
    assert torch.isfinite(fno)
    fno.backward()
    assert radius.grad is not None
    assert torch.isfinite(radius.grad).all()
