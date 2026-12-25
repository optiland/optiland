"""Regression checks for coating-independent ray power conventions."""

from __future__ import annotations

import numpy as np
import pytest

import optiland.backend as be
from optiland import coatings, jones, materials, optic, rays

from .utils import assert_allclose


@pytest.mark.parametrize("polarization", ["H", "V", "unpolarized"])
@pytest.mark.parametrize(
    ("front", "rear", "expected"),
    [("ar", "bare", 0.96), ("bare", "zero-layer", 0.9216)],
)
def test_mixed_coating_trace_power(
    set_test_backend, polarization, front, rear, expected
):
    """A first-pass trace must multiply power, irrespective of coating type."""
    wavelength = 0.55
    air = materials.IdealMaterial(n=1.0)
    glass = materials.IdealMaterial(n=1.5)

    def make_coating(kind, pre, post):
        if kind == "bare":
            return coatings.FresnelCoating(pre, post)
        if kind == "ar":
            n = np.sqrt(1.5)
            # A lossless quarter-wave matching film is exactly reflectionless.
            layers = [(materials.IdealMaterial(n=n), 1000 * wavelength / (4 * n), "AR")]
            return coatings.ThinFilmCoating(pre, post, layers=layers)
        return coatings.ThinFilmCoating(pre, post)

    system = optic.Optic()
    system.surfaces.add(index=0, thickness=np.inf)
    system.surfaces.add(index=1, thickness=10, material=glass, is_stop=True)
    system.surfaces.add(index=2, thickness=5, material=air)
    system.surfaces.add(index=3)
    system.set_aperture(aperture_type="EPD", value=2)
    system.fields.set_type("angle")
    system.fields.add(y=0)
    system.wavelengths.add(wavelength, is_primary=True)
    system.surfaces[1].interaction_model.coating = make_coating(front, air, glass)
    system.surfaces[2].interaction_model.coating = make_coating(rear, glass, air)
    system.updater.set_polarization(rays.create_polarization(polarization))

    result = system.trace(0.0, 0.0, wavelength, 3, "hexapolar")
    power = np.ravel(be.to_numpy(result.i))
    assert power.size == 37
    assert_allclose(power, np.full(37, expected), rtol=1e-12, atol=1e-12)


def _ray_batch(count, wavelength=0.55):
    zero, one = be.zeros(count), be.ones(count)
    return rays.RealRays(
        x=zero,
        y=zero,
        z=zero,
        L=zero,
        M=zero,
        N=one,
        intensity=one,
        wavelength=be.full((count,), wavelength),
    )


def _fresnel_reference(n0, ns, theta, pol):
    """Full-field Fresnel amplitudes and exact normal Poynting power factors."""
    cos_i = np.cos(theta)
    cos_t = np.sqrt(1 - (n0 * np.sin(theta) / complex(ns)) ** 2 + 0j)
    # Select the physical transmitted wave, including total internal reflection.
    normal_k = ns * cos_t
    cos_t = np.where(normal_k.imag < 0, -cos_t, cos_t)
    if pol == "s":
        denominator = n0 * cos_i + ns * cos_t
        r = (n0 * cos_i - ns * cos_t) / denominator
        flux = np.real(ns * cos_t) / (n0 * cos_i)
    else:
        denominator = ns * cos_i + n0 * cos_t
        r = (ns * cos_i - n0 * cos_t) / denominator
        flux = np.real(ns * np.conj(cos_t)) / (n0 * cos_i)
    t = 2 * n0 * cos_i / denominator
    return r, t * np.sqrt(flux)


@pytest.mark.parametrize("model", ["fresnel", "zero-layer"])
@pytest.mark.parametrize(
    ("n0", "ns", "degrees"),
    [
        (1.0, 1.5, [0.0, 20.0, 40.0, 70.0]),
        (1.5, 1.0, [0.0, 30.0, 60.0]),
        (1.0, 1.5 + 0.2j, [0.0, 20.0, 40.0, 70.0]),
    ],
)
@pytest.mark.parametrize(("pol", "axis"), [("s", 0), ("p", 1)])
def test_interface_jones_flux(set_test_backend, model, n0, ns, degrees, pol, axis):
    """Both interfaces conserve Fresnel power and preserve their reflection phase."""
    pre = materials.IdealMaterial(n=n0)
    post = materials.IdealMaterial(n=ns.real, k=ns.imag)
    interface = (
        jones.JonesFresnel(pre, post)
        if model == "fresnel"
        else coatings.JonesThinFilm(coatings.ThinFilmStack(pre, post))
    )
    theta = np.radians(degrees)
    ray = _ray_batch(len(theta))
    aoi = be.array(theta)
    reflected = interface.calculate_matrix(ray, reflect=True, aoi=aoi)[:, axis, axis]
    transmitted = interface.calculate_matrix(ray, reflect=False, aoi=aoi)[:, axis, axis]
    expected_r, expected_t = _fresnel_reference(n0, ns, theta, pol)
    if model == "zero-layer":
        # Preserve the stack's existing reflection phase. Its evanescent
        # branch has a different reflection-phase convention than Fresnel;
        # at TIR this test checks power conservation, not phase equivalence.
        stack_r = interface.stack.compute_rtRTA_elementwise(ray.w, aoi, pol)["r"]
        assert_allclose(
            reflected, stack_r if pol == "s" else -stack_r, rtol=1e-12, atol=1e-12
        )
        evanescent = (ns.imag == 0) & (n0 * np.sin(theta) > ns.real)
        assert_allclose(
            be.to_numpy(reflected)[~evanescent],
            expected_r[~evanescent],
            rtol=1e-12,
            atol=1e-12,
        )
    else:
        assert_allclose(reflected, expected_r, rtol=1e-12, atol=1e-12)
    assert_allclose(
        be.abs(reflected) ** 2, np.abs(expected_r) ** 2, rtol=1e-12, atol=1e-12
    )
    assert_allclose(transmitted, expected_t, rtol=1e-12, atol=1e-12)
    assert_allclose(
        be.abs(reflected) ** 2 + be.abs(transmitted) ** 2,
        np.ones(len(theta)),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize(("pol", "axis"), [("s", 0), ("p", 1)])
@pytest.mark.parametrize("k", [0.0, 0.08])
def test_multilayer_jones_matches_stack_power(set_test_backend, pol, axis, k):
    """A real multilayer stack preserves TMM phase and accounts for absorption."""
    theta = np.radians([0.0, 20.0, 40.0, 70.0])
    wavelength = 0.55
    pre = materials.IdealMaterial(n=1.0)
    ns = 1.5 + 0.02j
    post = materials.IdealMaterial(n=ns.real, k=ns.imag)
    stack = coatings.ThinFilmStack(pre, post)
    stack.add_layer_nm(materials.IdealMaterial(n=1.3), 120.0)
    stack.add_layer_nm(materials.IdealMaterial(n=1.8, k=k), 90.0)
    ray = _ray_batch(len(theta), wavelength)
    aoi = be.array(theta)
    coeff = stack.compute_rtRTA_elementwise(ray.w, aoi, pol)
    film = coatings.JonesThinFilm(stack)
    reflected = film.calculate_matrix(ray, reflect=True, aoi=aoi)[:, axis, axis]
    transmitted = film.calculate_matrix(ray, reflect=False, aoi=aoi)[:, axis, axis]
    raw_t = be.to_numpy(coeff["t"])
    if pol == "p":
        raw_t = raw_t * np.cos(theta) / np.sqrt(1 - (np.sin(theta) / ns) ** 2)
    # The full-field phase, not tangential p phase, is the Jones convention.
    expected_t = raw_t / np.abs(raw_t) * np.sqrt(be.to_numpy(coeff["T"]))
    expected_r = coeff["r"] if pol == "s" else -coeff["r"]
    assert_allclose(transmitted, expected_t, rtol=1e-12, atol=1e-12)
    assert_allclose(reflected, expected_r, rtol=1e-12, atol=1e-12)
    assert_allclose(be.abs(transmitted) ** 2, coeff["T"], rtol=1e-12, atol=1e-12)
    assert_allclose(be.abs(reflected) ** 2, coeff["R"], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("model", ["fresnel", "zero-layer"])
@pytest.mark.parametrize(("pol", "axis"), [("s", 0), ("p", 1)])
def test_interface_power_gradient_at_total_internal_reflection(
    set_test_backend, model, pol, axis
):
    """An evanescent ray must not poison the gradient of propagating rays."""
    if be.get_backend() != "torch":
        pytest.skip("Autograd is a Torch capability")
    import torch

    n0, ns = 1.5, 1.0
    pre, post = materials.IdealMaterial(n=n0), materials.IdealMaterial(n=ns)
    interface = (
        jones.JonesFresnel(pre, post)
        if model == "fresnel"
        else coatings.JonesThinFilm(coatings.ThinFilmStack(pre, post))
    )
    theta = np.radians([0.0, 30.0, 60.0])
    aoi = torch.tensor(theta, dtype=torch.float64, requires_grad=True)
    ray = _ray_batch(len(theta))
    matrix = interface.calculate_matrix(ray, reflect=False, aoi=aoi)
    power = torch.abs(matrix[:, axis, axis]) ** 2
    (gradient,) = torch.autograd.grad(power.sum(), aoi)

    def reference_power(angle):
        return np.abs(_fresnel_reference(n0, ns, angle, pol)[1]) ** 2

    step = 1e-6
    expected_gradient = (
        reference_power(theta + step) - reference_power(theta - step)
    ) / (2 * step)
    assert_allclose(power, reference_power(theta), rtol=1e-12, atol=1e-12)
    assert_allclose(gradient, expected_gradient, rtol=1e-6, atol=1e-9)
    assert power[-1].item() == gradient[-1].item() == 0
