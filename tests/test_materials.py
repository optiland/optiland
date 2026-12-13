from __future__ import annotations

import gc
import time
import warnings
from importlib import resources
from unittest.mock import MagicMock

import numpy as np
import pytest

import optiland.backend as be
from optiland import materials
from optiland.materials.base import BaseMaterial
from optiland.optic import Optic

from .utils import assert_allclose


class TestBaseMaterial:
    def test_caching(self, set_test_backend):
        class DummyMaterial(BaseMaterial):
            def _cache_state(self):
                return ()

            def _calculate_n(self, wavelength, **kwargs):
                pass

            def _calculate_k(self, wavelength, **kwargs):
                pass

        material = DummyMaterial()
        material._calculate_n = MagicMock(return_value=1.5)

        # Test with scalar value
        result1 = material.n(0.5, temperature=25)
        assert result1 == 1.5
        material._calculate_n.assert_called_once_with(0.5, temperature=25)

        result2 = material.n(0.5, temperature=25)
        assert result2 == 1.5
        material._calculate_n.assert_called_once()

        # Test with numpy array
        wavelength_np = np.array([0.5, 0.6])
        material.n(wavelength_np, temperature=25)
        assert material._calculate_n.call_count == 2

        material.n(wavelength_np, temperature=25)
        assert material._calculate_n.call_count == 2

        # Test with torch tensor if backend is torch
        if set_test_backend == "torch":
            # a torch tensor with same values should be a cache hit
            wavelength_torch = be.asarray(np.array([0.5, 0.6]))
            material.n(wavelength_torch, temperature=25)
            assert material._calculate_n.call_count == 2

            # a torch tensor with different values should be a cache miss
            wavelength_torch_2 = be.asarray(np.array([0.7, 0.8]))
            material.n(wavelength_torch_2, temperature=25)
            assert material._calculate_n.call_count == 3

            # and a cache hit
            material.n(wavelength_torch_2, temperature=25)
            assert material._calculate_n.call_count == 3

    def test_detach_if_tensor_plain_value(self, set_test_backend):
        """_detach_if_tensor returns plain values unchanged."""
        assert BaseMaterial._detach_if_tensor(1.5) == 1.5
        assert BaseMaterial._detach_if_tensor(None) is None

    def test_large_array_cache_key_avoids_python_scalar_overhead(self, set_test_backend):
        """Bound Python overhead for large-array content checks.

        Mutable arrays require O(N) inspection on every lookup. A digest should
        still cost much less than constructing a tuple of 200,000 Python scalars.
        """

        class DummyMaterial(BaseMaterial):
            def _calculate_n(self, wavelength, **kwargs):
                return wavelength

            def _calculate_k(self, wavelength, **kwargs):
                return wavelength

        material = DummyMaterial()

        large = np.linspace(0.45, 0.65, 200_000, dtype=np.float64)

        # Warm up once to reduce one-time effects.
        material._create_cache_key(large, temperature=25)
        tuple(large.tolist())

        iters = 5
        t0 = time.perf_counter()
        for _ in range(iters):
            material._create_cache_key(large, temperature=25)
        large_avg_s = (time.perf_counter() - t0) / iters

        # Reference: the cheapest per-element key, a tuple of Python floats.
        t0 = time.perf_counter()
        for _ in range(iters):
            tuple(large.tolist())
        scalar_tuple_avg_s = (time.perf_counter() - t0) / iters

        assert large_avg_s < scalar_tuple_avg_s, (
            "Large-array content checks incur excessive per-element overhead "
            f"(large_avg={large_avg_s:.3e}s, "
            f"scalar_tuple_avg={scalar_tuple_avg_s:.3e}s)"
        )

        # Keys should still be deterministic for repeated calls on same input.
        key1 = material._create_cache_key(large, temperature=25)
        key2 = material._create_cache_key(large, temperature=25)
        assert key1 == key2

    def test_large_array_key_is_content_addressed(self, set_test_backend):
        """#630: the cache key must depend on array *contents*, not on the
        array's memory location.

        The old key embedded the buffer address, so two equal-content arrays
        got different keys and -- worse -- a freed array's address could be
        reused by a different array and collide, leaking the previous
        wavelength's refractive index. Keying on a content digest makes equal
        content yield an equal key regardless of identity or address.
        """

        class DummyMaterial(BaseMaterial):
            def _calculate_n(self, wavelength, **kwargs):
                return 1.0

            def _calculate_k(self, wavelength, **kwargs):
                return 0.0

        material = DummyMaterial()

        n = 2_000  # > _MAX_VALUE_KEY_ARRAY_SIZE -> metadata-key path
        a = np.linspace(0.45, 0.65, n, dtype=np.float64)
        b = a.copy()  # identical content, different object and buffer address
        assert a.__array_interface__["data"][0] != b.__array_interface__["data"][0]

        # Equal content -> equal key. (The location-based key failed this.)
        assert material._create_cache_key(a) == material._create_cache_key(b)

    def test_large_array_key_distinguishes_unsampled_difference(self, set_test_backend):
        """The content digest must distinguish arrays that differ only at an
        index the old 3-point (first/middle/last) sample never inspected --
        otherwise n() leaks one wavelength's index to another once their
        buffers alias (issue #630).
        """

        class DummyMaterial(BaseMaterial):
            def _calculate_n(self, wavelength, **kwargs):
                return 1.0

            def _calculate_k(self, wavelength, **kwargs):
                return 0.0

        material = DummyMaterial()

        n = 2_000
        a = np.zeros(n, dtype=np.float64)
        b = np.zeros(n, dtype=np.float64)
        a[1] = 1.0  # differ only at an interior, unsampled index
        b[2] = 1.0
        # endpoints and midpoint coincide -> defeats the old 3-point sample key
        assert (a[0], a[n // 2], a[-1]) == (b[0], b[n // 2], b[-1])

        assert material._create_cache_key(a) != material._create_cache_key(b)

    def test_large_array_cache_does_not_reuse_dead_array_content(self, set_test_backend):
        """#630: recycled array addresses must never return an old optical value.

        Content is re-inspected; no per-array identity memo is retained.
        """
        class DummyMaterial(BaseMaterial):
            def _cache_state(self):
                return ()

            def _calculate_n(self, wavelength, **kwargs):
                return float(np.asarray(wavelength)[1])

            def _calculate_k(self, wavelength, **kwargs):
                return 0.0

        material = DummyMaterial()
        n = 2_000

        gc.collect()
        for i in range(50):
            arr = np.zeros(n, dtype=np.float64)
            # content (and so the expected n) differs each round; the +1 keeps
            # the array non-uniform so every round takes the digest path
            arr[1] = float(i) + 1.0
            assert material.n(arr) == float(i) + 1.0  # never a stale value
            # Dropping the last reference frees the buffer at once (arrays hold
            # no reference cycles), so the next array reuses its address.
            del arr

        gc.collect()
        assert len(material._n_cache) == 50

    def test_large_array_key_handles_non_weakref_sequence(self, set_test_backend):
        """list/tuple wavelengths are content-addressed too, but cannot be
        weak-referenced, so the digest memo is skipped (no error) while the keys
        stay correct.
        """

        class DummyMaterial(BaseMaterial):
            def _calculate_n(self, wavelength, **kwargs):
                return 1.0

            def _calculate_k(self, wavelength, **kwargs):
                return 0.0

        material = DummyMaterial()

        # A list has no .shape, so it takes the metadata-key path; it also can't
        # be weak-referenced, exercising the memo-skip branch.
        a = [0.5] * 2_000
        other = list(a)
        other[7] = 0.6  # differ at one interior index

        assert material._create_cache_key(a) == material._create_cache_key(list(a))
        assert material._create_cache_key(a) != material._create_cache_key(other)
        # tuples take the same (non-weak-referenceable) path without error
        material._create_cache_key(tuple(a))

    def test_detach_if_tensor_numpy(self, set_test_backend):
        """_detach_if_tensor returns numpy arrays unchanged."""
        arr = np.array([1.5, 1.6])
        result = BaseMaterial._detach_if_tensor(arr)
        np.testing.assert_array_equal(result, arr)

    def test_requires_grad_plain_value(self, set_test_backend):
        """_requires_grad returns False for plain values."""
        assert BaseMaterial._requires_grad(1.5) is False
        assert BaseMaterial._requires_grad(np.array(1.5)) is False

    def test_abbe_pgF_and_p_ref_return_zero_for_flat_dispersion(self, set_test_backend):
        class FlatDispersion(BaseMaterial):
            def _calculate_n(self, wavelength, **kwargs):
                return be.array(1.5)

            def _calculate_k(self, wavelength, **kwargs):
                return be.array(0.0)

        material = FlatDispersion()

        # n_F == n_C -> the guards return 0.0 instead of dividing by zero
        assert material.abbe() == 0.0
        assert material.PgF() == 0.0
        assert material.P_ref(0.6) == 0.0

    def test_dPgF_returns_zero_for_zero_abbe(self, set_test_backend):
        class ZeroAbbe(BaseMaterial):
            def _calculate_n(self, wavelength, **kwargs):
                return be.array(1.5)

            def _calculate_k(self, wavelength, **kwargs):
                return be.array(0.0)

            def abbe(self):
                return 0.0

        # flat n -> PgF() == 0.0; Vd == 0.0 -> the dPgF guard returns 0.0
        assert ZeroAbbe().dPgF() == 0.0


@pytest.mark.skipif(
    "torch" not in be.list_available_backends(),
    reason="PyTorch not installed",
)
class TestUniformWavelengthFastPath:
    """A large wavelength bundle holding one repeated value — the shape every
    single-wavelength trace produces — is keyed by that value, evaluated on a
    single element, and served back as a broadcast view. The cache then holds
    one number per wavelength instead of one full-size array per bundle, and
    no device-to-host content hash is needed."""

    @staticmethod
    def _dispersive_dummy():
        class DummyMaterial(BaseMaterial):
            def _cache_state(self):
                return ()

            def _calculate_n(self, wavelength, **kwargs):
                return 1.0 + 0.1 * wavelength**2

            def _calculate_k(self, wavelength, **kwargs):
                return 0.01 * wavelength

        return DummyMaterial()

    def test_matches_full_evaluation(self, set_test_backend):
        material = self._dispersive_dummy()
        n_rays = 5_000  # above _MAX_VALUE_KEY_ARRAY_SIZE -> large-array path
        uniform = be.full((n_rays,), 0.55)
        result = be.to_numpy(material.n(uniform))
        assert result.shape == (n_rays,)
        assert_allclose(result, np.full(n_rays, 1.0 + 0.1 * 0.55**2))

    def test_cache_holds_single_value_not_full_bundle(self, set_test_backend):
        material = self._dispersive_dummy()
        # Built from numpy so the bundle never requires grad — differentiable
        # results bypass the cache by design, and here the cache is the point.
        uniform = be.asarray(np.full(50_000, 0.55))
        material.n(uniform)
        material.k(uniform)
        (cached_n,) = material._n_cache.values()
        (cached_k,) = material._k_cache.values()
        assert be.size(cached_n) == 1
        assert be.size(cached_k) == 1

    def test_equal_value_bundles_share_key(self, set_test_backend):
        material = self._dispersive_dummy()
        a = be.full((5_000,), 0.55)
        b = be.full((5_000,), 0.55)  # same content, different object/buffer
        nonuniform = be.asarray(np.linspace(0.4, 0.7, 5_000))
        assert material._create_cache_key(a) == material._create_cache_key(b)
        assert material._create_cache_key(a) != material._create_cache_key(nonuniform)

    def test_nonuniform_bundle_still_evaluated_elementwise(self, set_test_backend):
        material = self._dispersive_dummy()
        values = np.linspace(0.4, 0.7, 5_000)
        result = be.to_numpy(material.n(be.asarray(values)))
        assert_allclose(result, 1.0 + 0.1 * values**2)

    def test_inference_mode_does_not_crash(self, set_test_backend):
        """Torch inference tensors have no version counter; the cache-key
        builder must inspect their content without raising."""
        if be.get_backend() != "torch":
            pytest.skip("torch-only regression")
        import torch

        material = self._dispersive_dummy()
        with torch.inference_mode():
            uniform = be.full((5_000,), 0.55)
            result = material.n(uniform)
        assert be.to_numpy(result).shape == (5_000,)


class TestBaseMaterialTorchCaching:
    """Tests for material caching behavior specific to torch backend.

    These tests verify:
    - Cached tensors are detached (no stale computation graph)
    - Repeated forward+backward passes don't raise RuntimeError
    - Cache is bypassed when the result requires grad (optimizable index)
    """

    @pytest.fixture(autouse=True)
    def _setup_torch(self):
        pytest.importorskip("torch")
        be.set_backend("torch")
        be.set_device("cpu")
        be.grad_mode.enable()
        be.set_precision("float64")
        yield
        be.set_backend("numpy")

    def test_detach_if_tensor_torch(self):
        """_detach_if_tensor detaches torch tensors."""
        import torch

        t = torch.tensor(1.5, requires_grad=True) * 2.0  # has grad_fn
        result = BaseMaterial._detach_if_tensor(t)
        assert not result.requires_grad
        assert result.grad_fn is None

    def test_requires_grad_torch(self):
        """_requires_grad correctly detects torch tensors with grad."""
        import torch

        leaf = torch.tensor(1.5, requires_grad=True)
        assert BaseMaterial._requires_grad(leaf) is True

        no_grad = torch.tensor(1.5)
        assert BaseMaterial._requires_grad(no_grad) is False

    def test_large_array_key_is_content_addressed(self):
        """#630 (torch): the large-array key is content-addressed, so two
        tensors with equal content but different storage share a key, and an
        in-place edit (which bumps tensor._version) invalidates it.
        """
        import torch

        class DummyMaterial(BaseMaterial):
            def _calculate_n(self, wavelength, **kwargs):
                return 1.0

            def _calculate_k(self, wavelength, **kwargs):
                return 0.0

        material = DummyMaterial()
        n = 2_000  # > _MAX_VALUE_KEY_ARRAY_SIZE -> metadata-key path

        t = torch.linspace(0.45, 0.65, n, dtype=torch.float64)
        t2 = t.clone()  # equal content, different storage / data_ptr
        assert t.data_ptr() != t2.data_ptr()
        assert material._create_cache_key(t) == material._create_cache_key(t2)

        # An in-place edit bumps tensor._version, invalidating the cached digest.
        c = torch.zeros(n, dtype=torch.float64)
        key_before = material._create_cache_key(c)
        c[5] += 1.0
        assert material._create_cache_key(c) != key_before

    def test_cached_value_is_detached_when_no_grad(self):
        """Cached n/k values must be detached when they don't require grad.

        When grad_mode is off, Sellmeier formula results are torch tensors
        without requires_grad. These should be cached and detached to prevent
        stale computation graph references if grad_mode is later re-enabled.
        """
        import torch

        be.grad_mode.disable()
        try:
            mat = materials.Material("N-BK7")
            result = mat.n(0.5876)

            # Should be cached since result doesn't require grad
            assert len(mat._n_cache) > 0, "Result should be cached"

            cached = list(mat._n_cache.values())[0]
            if isinstance(cached, torch.Tensor):
                assert cached.grad_fn is None, (
                    "Cached tensor should be detached (no grad_fn)"
                )
        finally:
            be.grad_mode.enable()

    def test_cache_bypassed_for_real_material_under_grad_mode(self):
        """Under torch + grad_mode, real material results require_grad=True
        because be.array() creates grad-enabled tensors. The cache must be
        bypassed in this case.
        """
        mat = materials.Material("N-BK7")
        mat.n(0.5876)

        assert len(mat._n_cache) == 0, (
            "Cache should be empty — Sellmeier result requires_grad under "
            "grad_mode, so caching must be skipped"
        )

    def test_no_runtime_error_on_repeated_backward(self):
        """Repeated forward+backward passes must not raise RuntimeError.

        This is the regression test for the 'backward through the graph a
        second time' error. We simulate a multi-step optimization by calling
        material.n() repeatedly and computing a loss that flows through it.
        """
        import torch

        mat = materials.Material("N-BK7")

        # Simulate multiple optimizer steps
        param = torch.nn.Parameter(torch.tensor(0.55, dtype=torch.float64))

        for _ in range(3):
            # Forward: compute n at a wavelength that depends on param
            n_val = mat.n(param)
            loss = (n_val - 1.5) ** 2
            loss.backward()

            with torch.no_grad():
                param.data -= 0.01 * param.grad
                param.grad.zero_()

    def test_cache_bypassed_when_result_requires_grad(self):
        """n() must NOT cache when the result requires_grad.

        If the refractive index itself is an optimization variable (e.g.
        IdealMaterial with a nn.Parameter index), caching would break
        gradient flow — grad(loss, n) would always be zero.
        """
        import torch

        # Create an IdealMaterial whose index is a nn.Parameter
        mat = materials.IdealMaterial(n=1.5)
        mat.index = torch.nn.Parameter(torch.tensor([1.5], dtype=torch.float64))

        # First call — result requires grad, should NOT be cached
        result1 = mat.n(0.55)
        assert result1.requires_grad, "Result should require grad"
        assert len(mat._n_cache) == 0, "Should not cache requires_grad result"

        # Second call — should recompute (not return stale cached value)
        result2 = mat.n(0.55)
        assert result2.requires_grad, "Second result should also require grad"
        assert len(mat._n_cache) == 0, "Cache should still be empty"

        # Verify gradient actually flows through
        loss = result2.sum()
        loss.backward()
        assert mat.index.grad is not None, "Gradient should flow to index"
        assert mat.index.grad.abs().sum() > 0, "Gradient should be non-zero"

    def test_cache_bypassed_for_k_when_requires_grad(self):
        """k() has the same bypass logic as n()."""
        import torch

        mat = materials.IdealMaterial(n=1.5, k=0.1)
        mat.absorp = torch.nn.Parameter(torch.tensor([0.1], dtype=torch.float64))

        result = mat.k(0.55)
        assert result.requires_grad
        assert len(mat._k_cache) == 0

        loss = result.sum()
        loss.backward()
        assert mat.absorp.grad is not None


def build_model(material: BaseMaterial, primary: float = 0.550):
    lens = Optic()

    lens.fields.set_type("angle")
    lens.fields.add(0, 0)
    lens.wavelengths.add(primary)
    lens.set_aperture("EPD", 2)

    lens.surfaces.add(index=0)
    lens.surfaces.add(index=1, material=material, radius=10, thickness=10, is_stop=True)
    lens.surfaces.add(index=2, radius=-10, thickness=10)
    lens.surfaces.add(index=3, radius=np.inf)

    return lens


class TestIdealMaterial:
    def test_ideal_material_n(self, set_test_backend):
        material = materials.IdealMaterial(n=1.5)
        assert material.n(0.5) == 1.5
        assert material.n(1.0) == 1.5
        assert material.n(2.0) == 1.5
        assert material.k(2.0) == 0.0

    def test_ideal_material_k(self, set_test_backend):
        material = materials.IdealMaterial(n=1.5, k=0.2)
        assert material.k(0.5) == 0.2
        assert material.k(1.0) == 0.2
        assert material.k(2.0) == 0.2

    def test_ideal_to_dict(self, set_test_backend):
        material = materials.IdealMaterial(n=1.5, k=0.2)
        assert material.to_dict() == {
            "index": 1.5,
            "absorp": 0.2,
            "type": materials.IdealMaterial.__name__,
            "propagation_model": {"class": "HomogeneousPropagation"},
        }

    def test_ideal_from_dict(self, set_test_backend):
        material = materials.IdealMaterial.from_dict(
            {"index": 1.5, "absorp": 0.2, "type": materials.IdealMaterial.__name__},
        )
        assert material.n(0.5) == 1.5
        assert material.k(0.5) == 0.2

    def test_ray_trace(self, set_test_backend):
        material = materials.IdealMaterial(n=1.5, k=0.0)
        lens = build_model(material)

        lens.trace(Hx=0, Hy=0, wavelength=0.55)


class TestAbbeMaterial:
    def test_refractive_index(self, set_test_backend):
        abbe_material = materials.AbbeMaterial(n=1.5, abbe=50, model="polynomial")
        wavelength = 0.58756  # in microns
        value = abbe_material.n(wavelength)
        assert_allclose(value, 1.4999167964912952)

    def test_extinction_coefficient(self, set_test_backend):
        abbe_material = materials.AbbeMaterial(n=1.5, abbe=50, model="polynomial")
        wavelength = 0.58756  # in microns
        assert abbe_material.k(wavelength) == 0

    def test_coefficients(self, set_test_backend):
        abbe_material = materials.AbbeMaterial(n=1.5, abbe=50, model="polynomial")
        # Access the private method on the underlying model (AbbePolynomialModel)
        coefficients = abbe_material.model._get_coefficients()
        assert coefficients.shape == (4,)  # Assuming the polynomial is of degree 3

    def test_abbe_to_dict(self, set_test_backend):
        abbe_material = materials.AbbeMaterial(n=1.5, abbe=50, model="polynomial")
        abbe_dict = abbe_material.to_dict()
        assert abbe_dict == {
            "type": "AbbeMaterial",
            "index": 1.5,
            "abbe": 50.0,
            "model": "polynomial",
            "propagation_model": {"class": "HomogeneousPropagation"},
        }

    def test_abbe_from_dict(self, set_test_backend):
        # Legacy dict without model= key triggers FutureWarning; explicitly consume it.
        abbe_dict = {"type": "AbbeMaterial", "index": 1.5, "abbe": 50}
        with pytest.warns(FutureWarning, match="default model for AbbeMaterial"):
            abbe_material = materials.BaseMaterial.from_dict(abbe_dict)
        assert abbe_material.index == 1.5
        assert abbe_material.abbe == 50

    def test_abbe_out_of_bounds_wavelength(self, set_test_backend):
        abbe_material = materials.AbbeMaterial(n=1.5, abbe=50, model="polynomial")
        with pytest.raises(ValueError):
            abbe_material.n(0.3)
        with pytest.raises(ValueError):
            abbe_material.n(0.8)

    def test_ray_trace(self, set_test_backend):
        abbe_material = materials.AbbeMaterial(n=1.5, abbe=50, model="polynomial")
        lens = build_model(abbe_material)

        lens.trace(Hx=0, Hy=0, wavelength=0.55)


class TestModelMaterial:
    """Tests for the catalogue-glass -> model-glass conversion.

    ``Optic.set_index`` (with ``wavelength=None``) rebuilds the surface material
    as a ``ModelMaterial`` from the Nd, Vd and dPgF of the current glass. The
    conversion must keep those three descriptors within a tight tolerance and
    must not couple them: changing only Nd or only Vd has to leave the other
    descriptors - and the IR-anchor metadata - untouched.
    """

    GLASS_NAMES = ("N-BK7", "N-SF11", "N-LAK22")
    D_LINE = 0.5875618

    @staticmethod
    def _as_float(value):
        """Reduce a backend scalar/array to a float, detaching torch tensors."""
        return np.ravel(be.to_numpy(value)).item()

    @classmethod
    def _glass_descriptors(cls, lens, surface=1):
        """Read Nd, Vd and dPgF of the material currently on ``surface``."""
        material = lens.surfaces[surface].material_post
        return {
            "nd": cls._as_float(material.n(cls.D_LINE)),
            "vd": cls._as_float(material.abbe()),
            "dPgF": cls._as_float(material.dPgF()),
        }

    @staticmethod
    def _model(lens, surface=1):
        """Return the model glass on ``surface``, asserting the conversion ran."""
        material = lens.surfaces[surface].material_post
        assert isinstance(material, materials.ModelMaterial)
        return material

    @classmethod
    def _model_parameters(cls, lens, surface=1):
        """Read the explicit descriptor attributes of the model glass."""
        material = cls._model(lens, surface)
        return {
            "nd": float(material.nd),
            "vd": float(material.vd),
            "dPgF": float(material.dPgf),
            "P_ref": material.p_ref,
            "lambda_ref": material.lambda_ref,
        }

    @pytest.mark.parametrize("glass_name", GLASS_NAMES)
    def test_glass_to_model_material_preserves_descriptors(
        self, set_test_backend, glass_name
    ):
        lens = build_model(materials.Material(glass_name))
        glass = self._glass_descriptors(lens)

        # wavelength=None rebuilds the material as a ModelMaterial
        lens.updater.set_index(glass["nd"], 1)
        model = self._model_parameters(lens)

        # the descriptors are copied verbatim, so the difference is numerical noise
        assert_allclose(model["nd"], glass["nd"], rtol=0, atol=1e-12)
        assert_allclose(model["vd"], glass["vd"], rtol=0, atol=1e-12)
        assert_allclose(model["dPgF"], glass["dPgF"], rtol=0, atol=1e-12)

        # A visible primary wavelength keeps the model on the visible route, so the IR anchor is not set.
        assert model["P_ref"] is None
        assert model["lambda_ref"] is None

    def test_converted_material_reproduces_glass_dispersion(self, set_test_backend):
        lens = build_model(materials.Material("N-BK7"))
        glass = self._glass_descriptors(lens)

        lens.updater.set_index(glass["nd"], 1)
        material = self._model(lens)

        # the Buchdahl curve is anchored on the d, F, C and g lines, so the
        # descriptors recomputed from n(lambda) must return the glass values
        assert_allclose(material.n(self.D_LINE), glass["nd"], rtol=0, atol=1e-12)
        assert_allclose(material.abbe(), glass["vd"], rtol=1e-8, atol=1e-8)
        assert_allclose(material.dPgF(), glass["dPgF"], rtol=1e-8, atol=1e-8)

    def test_set_index_only_updates_nd(self, set_test_backend):
        lens = build_model(materials.Material("N-BK7"))
        lens.updater.set_index(self._glass_descriptors(lens)["nd"], 1)
        before = self._model_parameters(lens)

        lens.updater.set_index(before["nd"] + 0.02, 1)
        after = self._model_parameters(lens)

        assert_allclose(after["nd"], before["nd"] + 0.02, rtol=0, atol=1e-12)
        assert_allclose(after["vd"], before["vd"], rtol=0, atol=1e-12)
        assert_allclose(after["dPgF"], before["dPgF"], rtol=0, atol=1e-12)
        assert after["P_ref"] == before["P_ref"]
        assert after["lambda_ref"] == before["lambda_ref"]

    def test_set_abbe_only_updates_vd(self, set_test_backend):
        lens = build_model(materials.Material("N-SF11"))
        lens.updater.set_index(self._glass_descriptors(lens)["nd"], 1)
        before = self._model_parameters(lens)

        lens.updater.set_abbe(before["vd"] + 2.0, 1)
        after = self._model_parameters(lens)

        assert_allclose(after["vd"], before["vd"] + 2.0, rtol=0, atol=1e-12)
        assert_allclose(after["nd"], before["nd"], rtol=0, atol=1e-12)
        assert_allclose(after["dPgF"], before["dPgF"], rtol=0, atol=1e-12)
        assert after["P_ref"] == before["P_ref"]
        assert after["lambda_ref"] == before["lambda_ref"]

    def test_set_abbe_without_primary_wavelength(self, set_test_backend):
        # A prescription can be built before any wavelength is defined.
        lens = Optic()
        lens.surfaces.add(index=0)
        lens.surfaces.add(
            index=1, material=materials.Material("N-BK7"), radius=50, thickness=5
        )
        lens.surfaces.add(index=2)
        nd_before = self._glass_descriptors(lens)["nd"]

        lens.updater.set_abbe(45.0, 1)

        material = lens.surfaces[1].material_post
        assert isinstance(material, materials.ModelMaterial)
        # no wavelength system yet -> visible route, no infrared anchor
        assert material.p_ref is None
        assert material.lambda_ref is None
        # Evaluate the curve: an anchor at the d-line would make the IR system
        # singular, which only surfaces when the coefficients are solved.
        assert_allclose(material.n(self.D_LINE), nd_before, rtol=0, atol=1e-12)
        assert_allclose(material.abbe(), 45.0, rtol=0, atol=1e-8)

    def test_set_index_without_primary_wavelength_keeps_visible_route(
        self, set_test_backend
    ):
        lens = Optic()
        lens.surfaces.add(index=0)
        lens.surfaces.add(
            index=1,
            material=materials.ModelMaterial(1.5168, 64.17, 0.0),
            radius=50,
            thickness=5,
        )
        lens.surfaces.add(index=2)

        lens.updater.set_index(1.52, 1)

        material = lens.surfaces[1].material_post
        assert material.p_ref is None
        assert material.lambda_ref is None
        assert_allclose(material.n(self.D_LINE), 1.52, rtol=0, atol=1e-12)

    def test_conversion_at_the_d_line_uses_visible_route(self, set_test_backend):
        # An infrared anchor exactly at the d-line is degenerate.
        lens = build_model(materials.Material("N-BK7"), primary=self.D_LINE)
        lens.updater.set_index(self._glass_descriptors(lens)["nd"], 1)

        material = self._model(lens)
        assert material.p_ref is None
        assert material.lambda_ref is None
        assert_allclose(
            material.n(0.55),
            materials.Material("N-BK7").n(0.55),
            rtol=0,
            atol=1e-3,
        )

    def test_ir_primary_adds_the_reference_anchor(self, set_test_backend):
        lens = build_model(materials.Material("N-BK7"), primary=1.55)
        glass = materials.Material("N-BK7")

        lens.updater.set_index(self._glass_descriptors(lens)["nd"], 1)

        material = self._model(lens)
        assert material.lambda_ref == pytest.approx(
            materials.ModelMaterial.IR_REF_WTH
        )
        assert material.p_ref is not None
        # the anchor reproduces the true glass index at the reference wavelength
        assert_allclose(
            material.n(materials.ModelMaterial.IR_REF_WTH),
            glass.n(1.55),
            rtol=0,
            atol=1e-9,
        )

    def test_existing_anchor_keeps_its_reference_wavelength(self, set_test_backend):
        lens = build_model(
            materials.ModelMaterial(1.5168, 64.17, 0.0, P_ref=0.60, lambda_ref=1.0)
        )

        lens.updater.set_index(1.52, 1)

        material = self._model(lens)
        # the anchor is defined at 1.0 um and must not be relabelled to 1.55 um
        assert material.lambda_ref == pytest.approx(1.0)
        assert material.p_ref == pytest.approx(0.60)
        # and the curve is re-anchored at that wavelength, not at 1.55 um
        expected = material.nd + material.p_ref * (material.nd - 1.0) / material.vd
        assert_allclose(material.n(1.0), expected, rtol=0, atol=1e-10)

    def test_set_abbe_on_ideal_material_raises(self, set_test_backend):
        lens = Optic()
        lens.surfaces.add(index=0)
        lens.surfaces.add(
            index=1,
            material=materials.IdealMaterial(n=1.5),
            radius=10,
            thickness=5,
        )
        lens.surfaces.add(index=2)

        with pytest.raises(ValueError, match="does not have a defined vd"):
            lens.updater.set_abbe(45.0, 1)

    def test_set_index_and_abbe_values_unchanged(self, set_test_backend):
        # Reference values traced on master before the setters kept tensors, so
        # this guards the numbers on both backends.
        lens = build_model(materials.Material("N-BK7"))
        lens.updater.set_index(1.52, 1)
        lens.updater.set_abbe(55.0, 1)

        material = self._model(lens)
        assert_allclose(material.n(0.45), 1.5300156511565821, rtol=0, atol=1e-12)
        assert_allclose(material.n(0.55), 1.522012475187821, rtol=0, atol=1e-12)
        assert_allclose(material.n(0.65), 1.5172775623535488, rtol=0, atol=1e-12)
        assert_allclose(lens.paraxial.f2(), 11.56085887300611, rtol=0, atol=1e-10)

    def test_set_index_and_abbe_accept_backend_arrays(self, set_test_backend):
        # The value of an optimization variable is a backend array (a tensor on
        # torch), and must give the same material as the equivalent float.
        reference = build_model(materials.Material("N-BK7"))
        reference.updater.set_index(1.52, 1)
        reference.updater.set_abbe(55.0, 1)

        lens = build_model(materials.Material("N-BK7"))
        lens.updater.set_index(be.array(1.52), 1)
        lens.updater.set_abbe(be.array(55.0), 1)

        for wavelength in (0.45, 0.55, 0.65):
            assert_allclose(
                lens.surfaces[1].material_post.n(wavelength),
                reference.surfaces[1].material_post.n(wavelength),
                rtol=0,
                atol=1e-12,
            )

    @staticmethod
    def _f2_after(nd=None, vd=None, primary=0.550, wavelength=None):
        """EFL of the one-lens model after ``set_index(nd)`` / ``set_abbe(vd)``."""
        lens = build_model(materials.Material("N-BK7"), primary=primary)
        if nd is not None:
            lens.updater.set_index(nd, 1, wavelength=wavelength)
        if vd is not None:
            lens.updater.set_abbe(vd, 1)
        return lens.paraxial.f2()

    @pytest.mark.parametrize("primary", [0.550, 1.55])
    def test_set_index_keeps_gradient(self, set_test_backend, primary):
        if be.get_backend() != "torch":
            pytest.skip("gradients need the torch backend")
        import torch

        # model glass, once with the visible and once with the infrared route
        nd0, h = 1.5168, 1e-6
        nd = torch.tensor(nd0, dtype=torch.float64, requires_grad=True)
        self._f2_after(nd=nd, primary=primary).backward()

        assert nd.grad is not None
        assert torch.isfinite(nd.grad)
        # central finite difference, step h in nd (float inputs, no autograd)
        # (measured agreement is about 1e-10 relative, rtol=1e-8 leaves margin)
        fd = (
            float(self._f2_after(nd=nd0 + h, primary=primary))
            - float(self._f2_after(nd=nd0 - h, primary=primary))
        ) / (2 * h)
        assert_allclose(nd.grad, fd, rtol=1e-8, atol=0)

    def test_set_index_with_wavelength_keeps_gradient(self, set_test_backend):
        # wavelength given: the surface gets an IdealMaterial (constant index)
        if be.get_backend() != "torch":
            pytest.skip("gradients need the torch backend")
        import torch

        nd0, h, wavelength = 1.5168, 1e-6, 0.550
        nd = torch.tensor(nd0, dtype=torch.float64, requires_grad=True)
        self._f2_after(nd=nd, wavelength=wavelength).backward()

        assert nd.grad is not None
        assert torch.isfinite(nd.grad)
        # central finite difference, step h in nd (float inputs, no autograd)
        # (measured agreement is about 6e-11 relative, rtol=1e-8 leaves margin)
        fd = (
            float(self._f2_after(nd=nd0 + h, wavelength=wavelength))
            - float(self._f2_after(nd=nd0 - h, wavelength=wavelength))
        ) / (2 * h)
        assert_allclose(nd.grad, fd, rtol=1e-8, atol=0)

    @pytest.mark.parametrize("primary", [0.550, 1.55])
    def test_set_abbe_keeps_gradient(self, set_test_backend, primary):
        if be.get_backend() != "torch":
            pytest.skip("gradients need the torch backend")
        import torch

        vd0, h = 64.17, 1e-3
        vd = torch.tensor(vd0, dtype=torch.float64, requires_grad=True)
        self._f2_after(vd=vd, primary=primary).backward()

        assert vd.grad is not None
        assert torch.isfinite(vd.grad)
        # central finite difference, step h in vd (float inputs, no autograd)
        # (measured agreement is about 6e-10 relative; rtol=1e-7 leaves margin,
        # because the rounding error of this step size is near 5e-9)
        fd = (
            float(self._f2_after(vd=vd0 + h, primary=primary))
            - float(self._f2_after(vd=vd0 - h, primary=primary))
        ) / (2 * h)
        assert_allclose(vd.grad, fd, rtol=1e-7, atol=0)

    @pytest.mark.parametrize("abbe_first", [False, True])
    def test_index_and_abbe_on_same_surface_keep_gradients(
        self, set_test_backend, abbe_first
    ):
        # Whichever setter runs first must not drop the tensor of the other one.
        if be.get_backend() != "torch":
            pytest.skip("gradients need the torch backend")
        import torch

        nd0, vd0 = 1.5168, 64.17
        h_nd, h_vd = 1e-6, 1e-3
        nd = torch.tensor(nd0, dtype=torch.float64, requires_grad=True)
        vd = torch.tensor(vd0, dtype=torch.float64, requires_grad=True)

        lens = build_model(materials.Material("N-BK7"))
        if abbe_first:
            lens.updater.set_abbe(vd, 1)
            lens.updater.set_index(nd, 1)
        else:
            lens.updater.set_index(nd, 1)
            lens.updater.set_abbe(vd, 1)
        lens.paraxial.f2().backward()

        assert nd.grad is not None
        assert vd.grad is not None
        fd_nd = (
            float(self._f2_after(nd=nd0 + h_nd, vd=vd0))
            - float(self._f2_after(nd=nd0 - h_nd, vd=vd0))
        ) / (2 * h_nd)
        fd_vd = (
            float(self._f2_after(nd=nd0, vd=vd0 + h_vd))
            - float(self._f2_after(nd=nd0, vd=vd0 - h_vd))
        ) / (2 * h_vd)
        assert_allclose(nd.grad, fd_nd, rtol=1e-8, atol=0)
        assert_allclose(vd.grad, fd_vd, rtol=1e-7, atol=0)


class TestMaterialFile:
    def test_formula_1(self, set_test_backend):
        filename = str(
            resources.files("optiland.database").joinpath(
                "data-nk/glass/ami/AMTIR-3.yml",
            ),
        )
        material = materials.MaterialFile(filename)
        assert_allclose(material.n(4), 2.6208713861212907)
        assert_allclose(material.n(6), 2.6144067565243265)
        assert_allclose(material.n(8), 2.6087270552683854)

        # force invalid coefficients to test the exception
        material.coefficients = [1.0, 0.58, 0.12, 0.87]
        with pytest.raises(ValueError):
            material._calculate_n(1.0)

    def test_formula_2(self, set_test_backend):
        filename = str(
            resources.files("optiland.database").joinpath(
                "data-nk/glass/schott/BAFN6.yml",
            ),
        )
        material = materials.MaterialFile(filename)
        assert_allclose(material.n(0.4), 1.6111748495969627)
        assert_allclose(material.n(0.8), 1.5803913968709888)
        assert_allclose(material.n(1.2), 1.573220342181897)
        assert_allclose(material.k(0.56), 1.3818058823529405e-08)
        assert_allclose(material.k(0.88), 1.18038e-08)
        assert_allclose(material.abbe(), 48.44594399734635)

        # force invalid coefficients to test the exception
        material.coefficients = [1.0, 0.58, 0.12, 0.87]
        with pytest.raises(ValueError):
            material._calculate_n(1.0)

    def test_formula_3(self, set_test_backend):
        filename = str(
            resources.files("optiland.database").joinpath(
                "data-nk/glass/hikari/BASF6.yml",
            ),
        )
        material = materials.MaterialFile(filename)
        assert_allclose(material.n(0.4), 1.6970537915318815)
        assert_allclose(material.n(0.5), 1.6767571448173404)
        assert_allclose(material.n(0.6), 1.666577226760647)
        assert_allclose(material.k(0.4), 3.3537e-07)
        assert_allclose(material.k(0.5), 2.3945e-08)
        assert_allclose(material.k(0.6), 1.4345e-08)
        assert_allclose(material.abbe(), 42.00944974180074)

        # force invalid coefficients to test the exception
        material.coefficients = [1.0, 0.58, 0.12, 0.87]
        with pytest.raises(ValueError):
            material._calculate_n(1.0)

    def test_formula_4(self, set_test_backend):
        rel_file = "data-nk/main/CaGdAlO4/Loiko-o.yml"
        filename = str(resources.files("optiland.database").joinpath(rel_file))
        material = materials.MaterialFile(filename)
        assert_allclose(material.n(0.4), 1.9829612788706874)
        assert_allclose(material.n(0.6), 1.9392994674994937)
        assert_allclose(material.n(1.5), 1.9081487808757178)
        assert_allclose(material.abbe(), 40.87771013627357)

        # This material has no k values, check that it raises a warning
        assert material.k(1.0) == 0.0

        # force invalid coefficients to test the exception
        material.coefficients = [1.0, 0.58, 0.12, 0.87]
        with pytest.raises(ValueError):
            material._calculate_n(1.0)

    def test_formula_5(self, set_test_backend):
        filename = str(
            resources.files("optiland.database").joinpath(
                "data-nk/main/YbF3/Amotchkina.yml",
            ),
        )
        material = materials.MaterialFile(filename)
        assert_allclose(material.n(0.4), 1.5874342875)
        assert_allclose(material.n(1.0), 1.487170596)
        assert_allclose(material.n(5.0), 1.4844954023999999)
        assert_allclose(material.k(10), 0.004800390585878816)
        assert_allclose(material.k(11), 0.016358499999999998)
        assert_allclose(material.k(12), 0.032864500000000005)
        assert_allclose(material.abbe(), 15.36569851094505)

        # force invalid coefficients to test the exception
        material.coefficients = [1.0, 0.58, 0.12, 0.87]
        with pytest.raises(ValueError):
            material._calculate_n(1.0)

    def test_formula_6(self, set_test_backend):
        filename = str(
            resources.files("optiland.database").joinpath(
                "data-nk/main/CO2/Bideau-Mehu.yml",
            ),
        )
        material = materials.MaterialFile(filename)
        assert_allclose(material.n(0.4), 1.0004592281255849)
        assert_allclose(material.n(1.0), 1.0004424189669583)
        assert_allclose(material.n(1.5), 1.0004386003514163)
        assert_allclose(material.abbe(), 76.08072467952312)

        # This material has no k values, check that it raises a warning
        assert material.k(1.0) == 0.0

        # force invalid coefficients to test the exception
        material.coefficients = [1.0, 0.58, 0.12, 0.87]
        with pytest.raises(ValueError):
            material._calculate_n(1.0)

    def test_formula_7(self, set_test_backend):
        filename = str(
            resources.files("optiland.database").joinpath(
                "data-nk/main/Y2O3/Nigara.yml",
            ),
        )
        # No material in the database currently uses formula 7, so we fake it
        material = materials.MaterialFile(filename)
        material._n_formula = "formula 7"
        material.coefficients = [1.0, 0.58, 0.12, 0.87, 0.21, 0.81]

        # We test only the equations. These values are meaningless.
        assert_allclose(material.n(0.4), 12.428885495537186)
        assert_allclose(material.n(1.0), 3.6137209774932684)
        assert_allclose(material.n(1.5), 13.532362213339358)
        assert_allclose(material.abbe(), 1.0836925045533496)

        # force invalid coefficients to test the exception
        material.coefficients = [1.0, 0.58]
        with pytest.raises(ValueError):
            material._calculate_n(1.0)

    def test_formula_8(self, set_test_backend):
        filename = str(
            resources.files("optiland.database").joinpath(
                "data-nk/main/AgBr/Schroter.yml",
            ),
        )
        material = materials.MaterialFile(filename)
        assert_allclose(material.n(0.5), 2.3094520454859557)
        assert_allclose(material.n(0.55), 2.275584479878346)
        assert_allclose(material.n(0.65), 2.237243954654548)
        assert_allclose(material.abbe(), 14.551572168536392)

        # This material has no k values, check that it raises a warning
        assert material.k(1.0) == 0.0

        # force invalid coefficients to test the exception
        material.coefficients = [1.0, 0.58, 0.12]
        with pytest.raises(ValueError):
            material._calculate_n(1.0)

    def test_formula_9(self, set_test_backend):
        rel_file = "data-nk/organic/CH4N2O - urea/Rosker-e.yml"
        filename = str(resources.files("optiland.database").joinpath(rel_file))
        material = materials.MaterialFile(filename)
        assert_allclose(material.n(0.3), 1.7043928702073146)
        assert_allclose(material.n(0.6), 1.605403788031452)
        assert_allclose(material.n(1.0), 1.5908956870937045)
        assert_allclose(material.abbe(), 34.60221948120884)

        # This material has no k values, check that it raises a warning
        assert material.k(1.0) == 0.0

        # force invalid coefficients to test the exception
        material.coefficients = [1.0, 0.58, 0.12, 0.87]
        with pytest.raises(ValueError):
            material._calculate_n(1.0)

    def test_tabulated_n(self, set_test_backend):
        rel_file = "data-nk/main/Y3Al5O12/Bond.yml"
        filename = str(resources.files("optiland.database").joinpath(rel_file))
        material = materials.MaterialFile(filename)
        assert_allclose(material.n(1.0), 1.8197)
        assert_allclose(material.n(2.0), 1.8035)
        assert_allclose(material.n(3.0), 1.7855)
        assert_allclose(material.abbe(), 52.043469741225195)

        # This material has no k values, check that it raises a warning
        assert material.k(1.0) == 0.0

        # Test case when no tabulated data available
        material._n = None
        with pytest.raises((ValueError, TypeError)):
            material._calculate_n(1.0)

    def test_tabulated_nk(self, set_test_backend):
        rel_file = "data-nk/main/B/Fernandez-Perea.yml"
        filename = str(resources.files("optiland.database").joinpath(rel_file))
        material = materials.MaterialFile(filename)
        assert_allclose(material.n(0.005), 0.9947266437313135)
        assert_allclose(material.n(0.02), 0.9358854820031199)
        assert_allclose(material.n(0.15), 1.990336423662574)
        assert_allclose(material.k(0.005), 0.0038685437228138607)
        assert_allclose(material.k(0.02), 0.008158161793528261)
        assert_allclose(material.k(0.15), 1.7791319513647896)

    def test_set_formula_type_twice(self, set_test_backend):
        filename = str(
            resources.files("optiland.database").joinpath(
                "data-nk/glass/ami/AMTIR-3.yml",
            ),
        )
        material = materials.MaterialFile(filename)
        with pytest.raises(ValueError):
            material._set_formula_type("formula 2")

    def test_to_dict(self, set_test_backend):
        filename = str(
            resources.files("optiland.database").joinpath(
                "data-nk/glass/ami/AMTIR-3.yml",
            ),
        )
        material = materials.MaterialFile(filename)
        assert material.to_dict() == {
            "filename": filename,
            "bounds": "clamp",
            "type": materials.MaterialFile.__name__,
            "propagation_model": {"class": "HomogeneousPropagation"},
        }

    def test_from_dict(self, set_test_backend):
        filename = str(
            resources.files("optiland.database").joinpath(
                "data-nk/glass/ami/AMTIR-3.yml",
            ),
        )
        material_dict = {"filename": filename, "type": materials.MaterialFile.__name__}
        assert materials.MaterialFile.from_dict(material_dict).filename == filename


class TestMaterial:
    def test_standard_material(self, set_test_backend):
        material = materials.Material("N-BK7")
        assert material.n(0.5) == 1.5214144757734767
        assert material.k(0.5) == 9.5781e-09
        assert material.abbe() == 64.1673362374998

    def test_nonexistent_material(self, set_test_backend):
        with pytest.raises(ValueError):
            materials.Material("nonexistent material")

        with pytest.raises(ValueError):
            materials.Material(
                "nonexistent material",
                reference="it really does not exist",
            )

    def test_non_robust_failure(self, set_test_backend):
        # There are many materials matches for BK7. Without robust search
        # (now STRICT), multiple ambiguous exact matches raise ValueError.
        with pytest.raises(ValueError):
            materials.Material("BK7", robust_search=False)

        # With reference="schott", only one exact match remains (N-BK7), so
        # STRICT policy resolves successfully — no longer raises.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            materials.Material("BK7", reference="schott", robust_search=False)

    def test_min_wavelength_filtering(self, set_test_backend):
        material = materials.Material("SF11", min_wavelength=2.0)
        df = material._load_dataframe()
        df_filtered = material._find_material_matches(df)

        # Check that all materials have wavelength ranges including 2.0 µm
        assert np.all(df_filtered["max_wavelength"] >= 2.0)
        assert np.all(df_filtered["min_wavelength"] <= 2.0)

    def test_max_wavelength_filtering(self, set_test_backend):
        material = materials.Material("SF11", max_wavelength=2.0)
        df = material._load_dataframe()
        df_filtered = material._find_material_matches(df)

        # Check that all materials have wavelength ranges including 2.0 µm
        assert np.all(df_filtered["max_wavelength"] >= 2.0)
        assert np.all(df_filtered["min_wavelength"] <= 2.0)

    def test_raise_material_error_method(self, set_test_backend):
        material = materials.Material("SF11")
        with pytest.raises(ValueError):
            material._raise_material_error(no_matches=False, multiple_matches=False)

        # Confirm error raise when wavelength ranges are passed
        material = materials.Material("SF11", min_wavelength=0.5, max_wavelength=0.7)
        with pytest.raises(ValueError):
            material._raise_material_error(no_matches=False, multiple_matches=False)

    def test_to_dict(self, set_test_backend):
        material = materials.Material("SF11")
        mat_dict = material.to_dict()
        assert mat_dict == {
            "type": "Material",
            "bounds": "clamp",
            "filename": material.filename,
            "name": "SF11",
            "reference": None,
            "catalog": None,
            "match_policy": "warn",
            "robust_search": None,
            "min_wavelength": None,
            "max_wavelength": None,
            "propagation_model": {"class": "HomogeneousPropagation"},
        }

    def test_from_dict(self, set_test_backend):
        material_dict = {"name": "SF11", "type": materials.Material.__name__}
        assert materials.Material.from_dict(material_dict).name == "SF11"

    def test_raise_warning(self, set_test_backend):
        materials.Material("LITHOTEC-CAF2")  # prints a warning


def test_glasses_selection(set_test_backend):
    glasses = materials.glasses_selection(0.3, 2.5, catalogs=["schott"])
    expected_glasses = [
        "FK3",
        "FK5HTi",
        "K10",
        "LITHOTEC-CAF2",
        "N-BAK1",
        "N-BAK2",
        "N-BK10",
        "N-BK7",
        "N-BK7HT",
        "N-BK7HTi",
        "N-FK5",
        "N-FK51",
        "N-FK51A",
        "N-FK58",
        "N-LAK33B",
        "N-LAK34",
        "N-LAK7",
        "N-PK51",
        "N-PK52A",
        "N-PSK3",
        "N-SK11",
        "N-SK5",
        "N-ZK7",
        "N-ZK7A",
        "P-LAK35",
        "P-SK60",
    ]
    assert glasses == expected_glasses


def test_get_nd_vd(set_test_backend):
    assert materials.get_nd_vd(glass="N-BK7") == (1.5168, 64.17)


def test_downsample_glass_map(set_test_backend):
    glass_dict = {g: materials.get_nd_vd(g) for g in ["N-BK7", "FK3", "FK5HTi", "K10"]}
    downsampled_glass_dict = materials.downsample_glass_map(
        glass_dict,
        num_glasses_to_keep=3,
    )
    expected_downsample_glass_dict = {
        "K10": (1.50137, 56.41),
        "N-BK7": (1.5168, 64.17),
        "FK5HTi": (1.48748, 70.47),
    }
    assert downsampled_glass_dict == expected_downsample_glass_dict


def test_find_closest_glass(set_test_backend):
    assert (
        materials.find_closest_glass(
            nd_vd=(1.5168, 64.17), catalog=["N-BK7", "F5", "SF5"]
        )
        == "N-BK7"
    )


def test_plot_nk():
    from matplotlib.figure import Figure

    mat = materials.Material("BK7")
    fig, axes = materials.plot_nk(mat, wavelength_range=(0.1, 15))
    assert fig is not None
    assert isinstance(fig, Figure)
    assert isinstance(axes, tuple)
    assert len(axes) == 2


def test___eq__():
    ideal1 = materials.IdealMaterial(1.0, 0.0)
    ideal2 = materials.IdealMaterial(1.0, 0.0)
    ideal3 = materials.IdealMaterial(1.0, 0.1)
    abbe = materials.AbbeMaterial(1.5, 60.0, model="polynomial")
    assert ideal1 == ideal2
    assert ideal1 != ideal3
    assert abbe != ideal1
