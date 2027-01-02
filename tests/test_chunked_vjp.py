"""Tests for optiland.ml.chunked_vjp.

The tests compare chunked_vjp with plain autograd, which computes the same
result in one graph, without batches. A bug in the chunking cannot then hide
by being present on both sides of the comparison.
"""

from __future__ import annotations

import importlib

import pytest

import optiland.backend as be
from optiland.distribution import RandomDistribution
from optiland.materials import Material
from optiland.ml.chunked_vjp import chunked_vjp
from optiland.optic import Optic

from .nr_implicit_test_utils import backend_state

torch = pytest.importorskip("torch")


# ---------------------------------------------------------------------------
# Backend
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _torch_backend_float64_cpu():
    with backend_state("torch", precision="float64"):
        yield


# ---------------------------------------------------------------------------
# Helpers for a synthetic reduction
# ---------------------------------------------------------------------------


# The synthetic reduction contains no optical system, because chunked_vjp is
# not specific to ray tracing. A small reduction also makes a failure easy to
# locate.

N_SAMPLES = 60
OUTPUT_SIZE = 4


def _make_samples(device="cpu"):
    """Return a fixed set of samples that stands in for pre-generated rays.

    The samples are generated on the CPU with a separate random number
    generator and then moved to device. They are the same on every device.
    """
    generator = torch.Generator().manual_seed(0)
    samples = torch.randn(
        N_SAMPLES, OUTPUT_SIZE, dtype=torch.float64, generator=generator
    )
    return samples.to(device)


def _make_theta(device="cpu"):
    """Return a new tensor for theta.

    The tests compare theta.grad, the gradient of the loss with respect to
    theta. Each run needs its own tensor, because .grad accumulates over
    calls to backward(). The tensor is created directly on device. Calling
    .to() with another device would return a tensor that is not a leaf, and
    its .grad would stay None.
    """
    return torch.full(
        (OUTPUT_SIZE,), 0.7, dtype=torch.float64, device=device, requires_grad=True
    )


def _reduce(samples, theta):
    """Sum a function of each sample over the samples.

    The sum over samples makes the reduction additive, as chunked_vjp
    requires. tanh makes it nonlinear in theta, so the gradient depends on
    the value of theta.
    """
    return torch.tanh(samples * theta).sum(dim=0)


def _loss(total):
    """Return a loss that is nonlinear in the total.

    The gradient of this loss with respect to the total is 2 * total. It
    depends on the total, so a forward pass that computed the wrong total
    would change the gradient. It also differs between elements, so a
    backward() that ignored grad_output would change it too.
    """
    return (total**2).sum()


def _batches(num_samples, batch_size):
    """Return slices that split num_samples samples into batches.

    The last batch is shorter when batch_size does not divide num_samples.
    """
    return [slice(i, i + batch_size) for i in range(0, num_samples, batch_size)]


def _run_plain_autograd(samples):
    """Return the total and theta.grad, computed with plain autograd.

    Plain autograd builds one graph over all the samples at once.
    """
    theta = _make_theta()
    total = _reduce(samples, theta)
    _loss(total).backward()
    return total.detach(), theta.grad


def _run_chunked_vjp(samples, batch_size):
    """Return the total and theta.grad, computed with chunked_vjp."""
    theta = _make_theta()
    total = chunked_vjp(
        lambda batch: _reduce(samples[batch], theta),
        _batches(len(samples), batch_size),
        params=[theta],
    )
    _loss(total).backward()
    return total.detach(), theta.grad


# ---------------------------------------------------------------------------
# Test: gradient matches non-chunked autograd
# ---------------------------------------------------------------------------


def test_gradient_matches_non_chunked_autograd():
    """chunked_vjp gives the same theta.grad as plain autograd."""
    samples = _make_samples()
    _, grad_plain = _run_plain_autograd(samples)
    # With 60 samples in batches of 8, the last batch holds only 4.
    _, grad_chunked = _run_chunked_vjp(samples, batch_size=8)

    # The two differ only in the order of summation, which in float64 changes
    # the result by far less than this tolerance.
    torch.testing.assert_close(grad_chunked, grad_plain, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# Test: result is invariant to batch size
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("batch_size", [1, 7, 12, N_SAMPLES])
def test_result_is_invariant_to_batch_size(batch_size):
    """chunked_vjp gives the same total and theta.grad as plain autograd for any split.

    A batch size of 1 gives 60 batches of one sample each. A batch size of 7
    gives 9 batches, the last of which holds only 4 samples. A batch size of
    12 gives 5 batches of equal size. A batch size of 60 gives a single batch,
    so nothing is split. Each batch size is compared with plain autograd, so
    a failure shows which batch size gives the wrong result.
    """
    samples = _make_samples()
    total_plain, grad_plain = _run_plain_autograd(samples)
    total_chunked, grad_chunked = _run_chunked_vjp(samples, batch_size)

    # A wrong total points at the forward pass. A correct total with a wrong
    # gradient points at the backward pass.
    torch.testing.assert_close(total_chunked, total_plain, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(grad_chunked, grad_plain, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# Test: setup_fn runs before every batch in both passes
# ---------------------------------------------------------------------------


class _SystemWithStoredValue:
    """Stand in for an optical system that stores its own value of a parameter.

    In OpticalSystemModule, the tensor that the optimizer changes is an
    nn.Parameter, and the optic stores its own value of the parameter. Before
    each trace, the module computes that value from the nn.Parameter with
    Variable.update(), which applies inverse_scale() and writes the result
    into the optic. Here theta plays the part of the nn.Parameter, and
    update() multiplies it by a scale factor in place of inverse_scale().
    """

    # Stands in for the factor that inverse_scale() applies. Any value other
    # than 0 works. The test needs update() to compute the stored value from
    # theta with a torch operation, which autograd records as a node in the
    # graph. The node's input is theta and its output is the stored value.
    SCALE = 2.0

    def __init__(self):
        # The stored value starts out of date, as it is after an optimizer
        # step changes theta.
        self.value = torch.full((OUTPUT_SIZE,), 0.5, dtype=torch.float64)

    def update(self, theta):
        self.value = theta * self.SCALE


def test_setup_fn_runs_before_every_batch_in_both_passes():
    """setup_fn runs before every batch, in both passes.

    chunked_vjp also gives the same total and theta.grad as plain autograd.
    Autograd records the multiplication in update() as a node whose input is
    theta. After computing each batch's gradient, the backward pass frees the
    tensors that the batch's graph saved, including those of that node. The
    node cannot be used again, so setup_fn has to compute the stored value
    again before the next batch. The stored value starts out of date, so a
    forward pass that skipped setup_fn would compute the wrong total.
    """
    samples = _make_samples()
    batches = _batches(N_SAMPLES, 8)

    # theta_plain plays the part of the optimizer's nn.Parameter, and
    # system_plain plays the part of the optic.
    theta_plain = _make_theta()
    system_plain = _SystemWithStoredValue()
    # Compute the stored value from theta_plain. Plain autograd builds one
    # graph, so it needs to do this only once.
    system_plain.update(theta_plain)
    # Reduce all 60 samples at once, reading the stored value.
    total_plain = _reduce(samples, system_plain.value)
    # Compute the gradient of the loss and store it in theta_plain.grad.
    _loss(total_plain).backward()

    # theta and system play the same parts on the chunked side.
    theta = _make_theta()
    system = _SystemWithStoredValue()
    # calls records the order in which chunked_vjp calls setup_fn and batch_fn.
    calls = []

    def setup_fn():
        calls.append("setup_fn")
        # Compute the stored value from theta. chunked_vjp calls setup_fn
        # before every batch, in both passes.
        system.update(theta)

    def batch_fn(batch):
        calls.append("batch_fn")
        # Reduce one batch of samples, reading the stored value.
        return _reduce(samples[batch], system.value)

    total = chunked_vjp(batch_fn, batches, params=[theta], setup_fn=setup_fn)
    _loss(total).backward()

    # The forward pass and the backward pass each run all 8 batches.
    assert calls == ["setup_fn", "batch_fn"] * (2 * len(batches))
    torch.testing.assert_close(
        total.detach(), total_plain.detach(), rtol=1e-12, atol=1e-12
    )
    torch.testing.assert_close(theta.grad, theta_plain.grad, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# Helpers for a real trace
# ---------------------------------------------------------------------------


# The real trace uses a singlet whose front surface is an even asphere. Each
# ray's intersection with an asphere is found by Newton-Raphson iteration and
# differentiated implicitly. Tests with this trace also check that chunked_vjp
# works with implicit differentiation.


def _make_aspheric_singlet():
    """Return the singlet and its front radius, which requires grad."""
    lens = Optic()
    lens.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    lens.surfaces.add(
        index=1,
        surface_type="even_asphere",
        radius=50.0,
        thickness=10.0,
        material=Material("N-BK7"),
        is_stop=True,
        conic=-1.5,
        coefficients=[0.0, 1e-5],
    )
    lens.surfaces.add(index=2, radius=-50.0, thickness=66.5)
    lens.surfaces.add(index=3)
    lens.set_aperture(aperture_type="EPD", value=25.0)
    lens.fields.set_type("angle")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(value=0.55, is_primary=True)
    radius = lens.surfaces.surfaces[1].geometry.radius
    radius.requires_grad_(True)
    return lens, radius


def _make_pupil_points(num_rays):
    """Return fixed pupil coordinates for the rays.

    Every batch then traces a subset of the same rays.
    """
    distribution = RandomDistribution(seed=42)
    distribution.generate_points(num_rays)
    return distribution.x, distribution.y


def _spot_sums(lens, px, py):
    """Return the sums of x, y and x**2 + y**2 over the rays at the image plane.

    Each is a sum over rays, so the reduction is additive over rays, as
    chunked_vjp requires.
    """
    rays = lens.trace_generic(Hx=0.0, Hy=0.0, Px=px, Py=py, wavelength=0.55)
    return torch.stack([rays.x.sum(), rays.y.sum(), (rays.x**2 + rays.y**2).sum()])


def _rms_spot_radius(total, num_rays):
    """Return the RMS spot radius about the centroid, computed from the sums.

    The centroid is a mean over all rays, so the RMS radius cannot be computed
    batch by batch. The sums it is computed from are additive, so chunked_vjp
    accumulates the sums, and the RMS radius is computed from the total.
    """
    mean_x, mean_y, mean_r2 = total / num_rays
    return torch.sqrt(mean_r2 - mean_x**2 - mean_y**2)


# ---------------------------------------------------------------------------
# Test: gradient matches non-chunked autograd through a trace
# ---------------------------------------------------------------------------


def test_gradient_matches_non_chunked_autograd_through_a_trace():
    """chunked_vjp gives the same gradient as plain autograd through a real trace.

    The gradient is that of the loss, the RMS spot radius, with respect to the
    front radius of the lens. The test traces 256 rays through an aspheric
    singlet in 4 batches of 64. It also checks the total, with a looser
    tolerance that the comment before the checks explains.
    """
    num_rays = 256
    px, py = _make_pupil_points(num_rays)

    with be.grad_mode.temporary_enable():
        lens_plain, radius_plain = _make_aspheric_singlet()
        total_plain = _spot_sums(lens_plain, px, py)
        _rms_spot_radius(total_plain, num_rays).backward()

        lens_chunked, radius_chunked = _make_aspheric_singlet()
        total_chunked = chunked_vjp(
            lambda batch: _spot_sums(lens_chunked, px[batch], py[batch]),
            _batches(num_rays, 64),
            params=[radius_chunked],
        )
        _rms_spot_radius(total_chunked, num_rays).backward()

    # The total has a looser tolerance than the gradient: 1e-6 against 1e-12.
    # The front surface of the singlet is an even asphere, and each ray's
    # intersection with it is found by a Newton-Raphson solver. The solver
    # stops once it has converged to its tolerance. When gradients are
    # recorded, the solver then applies one more Newton iteration to the
    # converged result. This iteration is called the implicit correction, and
    # autograd computes the gradient through it. Inside torch.no_grad(),
    # gradients are not recorded, so the solver skips the implicit correction.
    # chunked_vjp computes the total inside torch.no_grad(), while plain
    # autograd records gradients, so the two totals differ by up to 3.5e-10. A
    # bug that drops or repeats a batch would change the total by that batch's
    # whole contribution. Each batch of 64 rays adds more than 1600 to the sum
    # of x**2 + y**2, so a tolerance of 1e-6 accepts the 3.5e-10 difference
    # and rejects such a bug. The backward pass of chunked_vjp records
    # gradients, so it includes the implicit correction, and the gradient
    # matches plain autograd to rounding.
    torch.testing.assert_close(
        total_chunked.detach(), total_plain.detach(), rtol=0.0, atol=1e-6
    )
    torch.testing.assert_close(
        radius_chunked.grad, radius_plain.grad, rtol=1e-12, atol=1e-12
    )


# ---------------------------------------------------------------------------
# Test: backward pass after be.grad_mode was disabled
# ---------------------------------------------------------------------------


def test_backward_after_grad_mode_was_disabled(monkeypatch):
    """The backward pass works after be.grad_mode was disabled, as with plain autograd.

    If only the forward pass runs inside be.grad_mode.temporary_enable(),
    be.grad_mode is disabled when .backward() is called. The backward pass would then
    trace the rays without a graph. chunked_vjp enables be.grad_mode for its own
    trace and then restores the previous setting.
    """
    # Disable be.grad_mode first, because an earlier test can leave it enabled.
    monkeypatch.setattr(be.grad_mode, "requires_grad", False)
    num_rays = 64
    px, py = _make_pupil_points(num_rays)

    with be.grad_mode.temporary_enable():
        lens_plain, radius_plain = _make_aspheric_singlet()
        total_plain = _spot_sums(lens_plain, px, py)

        lens_chunked, radius_chunked = _make_aspheric_singlet()
        total_chunked = chunked_vjp(
            lambda batch: _spot_sums(lens_chunked, px[batch], py[batch]),
            _batches(num_rays, 16),
            params=[radius_chunked],
        )

    _rms_spot_radius(total_plain, num_rays).backward()
    _rms_spot_radius(total_chunked, num_rays).backward()

    assert not be.grad_mode.requires_grad
    torch.testing.assert_close(
        radius_chunked.grad, radius_plain.grad, rtol=1e-12, atol=1e-12
    )


# ---------------------------------------------------------------------------
# Tests: errors that chunked_vjp raises
# ---------------------------------------------------------------------------


def _batch_fn_that_must_not_run(batch):
    """Stand in for batch_fn in tests where chunked_vjp raises before running a batch.

    These tests give chunked_vjp an invalid argument, such as an empty list as
    params, or run it without torch installed or with a backend other than
    torch. chunked_vjp checks for each of these before it runs any batch, so
    batch_fn is never called. If a check is missing, or runs only after a
    batch, this function is called and fails the test with a message that
    names the cause.
    """
    raise AssertionError("batch_fn ran before chunked_vjp raised the expected error")


def test_missing_torch_raises(monkeypatch):
    """chunked_vjp raises RuntimeError if torch is not installed."""
    # The test needs the module chunked_vjp.py, because torch is one of its
    # variables. Writing optiland.ml.chunked_vjp would give the function of
    # the same name instead, because optiland/ml/__init__.py imports the
    # function under that name. import_module looks the module up by its
    # full name and returns the module itself.
    module = importlib.import_module("optiland.ml.chunked_vjp")
    monkeypatch.setattr(module, "torch", None)
    with pytest.raises(RuntimeError, match="requires the 'torch' package"):
        chunked_vjp(_batch_fn_that_must_not_run, [slice(0, 8)], params=[_make_theta()])


def test_non_torch_backend_raises():
    """chunked_vjp raises RuntimeError if the active backend is not torch."""
    theta = _make_theta()
    with (
        backend_state("numpy"),
        pytest.raises(RuntimeError, match="requires the 'torch' backend"),
    ):
        chunked_vjp(_batch_fn_that_must_not_run, [slice(0, 8)], params=[theta])


def test_empty_batches_raise():
    """chunked_vjp raises ValueError if batches is empty."""
    with pytest.raises(ValueError, match="batches is empty"):
        chunked_vjp(_batch_fn_that_must_not_run, [], params=[_make_theta()])


def test_single_tensor_as_params_raises():
    """chunked_vjp raises ValueError if params is a single tensor."""
    with pytest.raises(ValueError, match="a single tensor was given"):
        chunked_vjp(_batch_fn_that_must_not_run, [slice(0, 8)], params=_make_theta())


def test_empty_params_raise():
    """chunked_vjp raises ValueError if params is empty."""
    with pytest.raises(ValueError, match="params is empty"):
        chunked_vjp(_batch_fn_that_must_not_run, [slice(0, 8)], params=[])


def test_params_that_do_not_require_grad_raise():
    """chunked_vjp raises ValueError if a tensor in params does not require grad.

    The error names the position of that tensor in params.
    """
    constant = torch.ones(OUTPUT_SIZE, dtype=torch.float64)
    with pytest.raises(
        ValueError, match=r"params at position\(s\) \[1\] do not require grad"
    ):
        chunked_vjp(
            _batch_fn_that_must_not_run,
            [slice(0, 8)],
            params=[_make_theta(), constant],
        )


def test_contribution_of_a_different_shape_raises():
    """chunked_vjp raises ValueError if one batch returns a different shape."""
    samples = _make_samples()
    theta = _make_theta()
    batches = _batches(N_SAMPLES, 8)

    def batch_fn(batch):
        contribution = _reduce(samples[batch], theta)
        # The last batch returns only part of the total.
        return contribution[:2] if batch == batches[-1] else contribution

    with pytest.raises(
        ValueError, match=r"returned \(2,\), but the first batch's contribution"
    ):
        chunked_vjp(batch_fn, batches, params=[theta])


def test_contribution_that_changes_shape_in_the_backward_pass_raises():
    """The backward pass raises ValueError if batch_fn returns a different shape.

    The backward pass compares each contribution with grad_output, the
    gradient of the loss with respect to the total, which has the shape of
    the total.
    """
    samples = _make_samples()
    theta = _make_theta()

    def batch_fn(batch):
        contribution = _reduce(samples[batch], theta)
        # The backward pass records gradients and the forward pass does not,
        # so this batch_fn returns a different shape in the backward pass.
        return contribution[:2] if torch.is_grad_enabled() else contribution

    total = chunked_vjp(batch_fn, _batches(N_SAMPLES, 8), params=[theta])
    with pytest.raises(ValueError, match=r"returned \(2,\), but grad_output"):
        _loss(total).backward()


def test_param_that_no_batch_reaches_raises():
    """The backward pass raises RuntimeError if no batch reaches a tensor in params.

    The test passes params=[theta, unused], and its batch_fn uses only theta.
    After the loop over batches, the backward pass checks that every tensor in
    params received a gradient from at least one batch. Without that check,
    the gradient of unused would come back as zero, with nothing to show that
    batch_fn never used it. The RuntimeError names the position of unused in
    params, which is 1.
    """
    samples = _make_samples()
    theta = _make_theta()
    unused = _make_theta()

    def batch_fn(batch):
        return _reduce(samples[batch], theta)

    total = chunked_vjp(batch_fn, _batches(N_SAMPLES, 8), params=[theta, unused])
    with pytest.raises(
        RuntimeError, match=r"No gradient reached params at position\(s\) \[1\]"
    ):
        _loss(total).backward()


def test_param_modified_in_place_before_the_backward_pass_raises():
    """The backward pass raises RuntimeError if a param was modified in place.

    This can happen if an optimizer step runs before .backward(). Without the
    exception, the total would come from the old value of theta and the gradient
    from the new one.
    """
    samples = _make_samples()
    theta = _make_theta()
    total = chunked_vjp(
        lambda batch: _reduce(samples[batch], theta),
        _batches(N_SAMPLES, 8),
        params=[theta],
    )
    with torch.no_grad():
        theta += 0.1
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        _loss(total).backward()


# ---------------------------------------------------------------------------
# Tests: iterators in batches
# ---------------------------------------------------------------------------


def test_batch_that_is_an_iterator_raises():
    """chunked_vjp raises ValueError if a batch is an iterator.

    The forward pass would use the iterator up, and the backward pass would
    find it empty, so without the check theta.grad would come back as zero.
    The error names the position of the iterator in batches.
    """
    batches = [slice(0, 30), iter(range(30, N_SAMPLES))]
    with pytest.raises(
        ValueError, match=r"batches at position\(s\) \[1\] are iterators"
    ):
        chunked_vjp(_batch_fn_that_must_not_run, batches, params=[_make_theta()])


def test_batches_given_as_a_generator_work():
    """batches itself can be a generator, as long as no batch is an iterator.

    chunked_vjp copies batches into a list before the forward pass, so both
    passes read the same batches. The check for iterators looks at each batch,
    not at batches itself.
    """
    samples = _make_samples()
    total_plain, grad_plain = _run_plain_autograd(samples)

    theta = _make_theta()
    total = chunked_vjp(
        lambda batch: _reduce(samples[batch], theta),
        (batch for batch in _batches(N_SAMPLES, 8)),
        params=[theta],
    )
    _loss(total).backward()

    torch.testing.assert_close(total.detach(), total_plain, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(theta.grad, grad_plain, rtol=1e-12, atol=1e-12)


# ---------------------------------------------------------------------------
# Tests: random numbers in batch_fn
# ---------------------------------------------------------------------------


def _global_generator(device):
    """Return torch's global random number generator for device.

    Tests that use random numbers in batch_fn seed this random number
    generator and read its state. This function lets the CPU and GPU runs
    share the same code.
    """
    if device == "cuda":
        return torch.cuda.default_generators[torch.cuda.current_device()]
    return torch.default_generator


def _fork_rng(device):
    """Return fork_rng() for the random number generator of device.

    fork_rng() always saves and restores the state of the CPU's random number
    generator. The state of the GPU's random number generator is saved and
    restored only when device is "cuda". This avoids initializing CUDA in the
    CPU runs.
    """
    gpus = [torch.cuda.current_device()] if device == "cuda" else []
    return torch.random.fork_rng(devices=gpus)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_same_gradient_as_plain_autograd_when_batch_fn_draws_random_numbers(device):
    """chunked_vjp gives the same theta.grad as plain autograd when batch_fn draws
    random numbers.

    Each batch is a slice of rows of samples, which stand in for
    pre-generated rays. batch_fn multiplies each value in these rows by a
    random factor between 0 and 1 from torch.rand. This represents a random
    step such as jittering the pupil coordinates of the rays. The factors
    affect theta.grad because _reduce multiplies the rows by theta.

    theta.grad is correct only if both passes of chunked_vjp use the same
    factors. For plain autograd, the test generates the same factors, batch by
    batch in the same order, from the same seed.
    """
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    samples = _make_samples(device)
    batches = _batches(N_SAMPLES, 8)

    def draw_factors(batch):
        return torch.rand(samples[batch].shape, dtype=torch.float64, device=device)

    # Only the random number generator that generates the factors is seeded.
    # fork_rng() restores its state at the end, so that the seed does not
    # affect later tests.
    with _fork_rng(device):
        _global_generator(device).manual_seed(0)
        factors = torch.cat([draw_factors(batch) for batch in batches])
        theta_plain = _make_theta(device)
        _loss(_reduce(samples * factors, theta_plain)).backward()

        _global_generator(device).manual_seed(0)
        theta = _make_theta(device)
        total = chunked_vjp(
            lambda batch: _reduce(samples[batch] * draw_factors(batch), theta),
            batches,
            params=[theta],
        )
        _loss(total).backward()

    torch.testing.assert_close(theta.grad, theta_plain.grad, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_backward_leaves_the_callers_random_state_unchanged(device):
    """.backward() leaves torch's global random state unchanged.

    The backward pass starts from the same random state as the forward pass
    and generates the same random numbers. Without a final restore, it would
    end in the same state as the forward pass.

    The test generates random numbers between the two passes. This represents
    a loss that uses random numbers, for example in a dropout layer. The state
    before .backward() then differs from the state at the end of the forward
    pass, and the test can detect a missing restore.
    """
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    samples = _make_samples(device)
    theta = _make_theta(device)

    def batch_fn(batch):
        factors = torch.rand(samples[batch].shape, dtype=torch.float64, device=device)
        return _reduce(samples[batch] * factors, theta)

    with _fork_rng(device):
        total = chunked_vjp(batch_fn, _batches(N_SAMPLES, 8), params=[theta])
        torch.rand(5, device=device)
        state_before = _global_generator(device).get_state()
        _loss(total).backward()
        assert torch.equal(_global_generator(device).get_state(), state_before)


# ---------------------------------------------------------------------------
# Tests: several backward passes
# ---------------------------------------------------------------------------


def _gradients_of_two_losses(total, theta):
    """Return the gradients of two losses that are computed from one total.

    Each loss has its own backward pass. The first pass needs retain_graph=True,
    because the second pass uses the same graph.
    """
    (first,) = torch.autograd.grad(_loss(total), theta, retain_graph=True)
    (second,) = torch.autograd.grad((total**3).sum(), theta)
    return first, second


def test_same_gradients_as_plain_autograd_for_two_backward_passes():
    """Two losses computed from the same total get the same gradients as with plain
    autograd.

    batch_fn multiplies the samples by random factors. The gradients only match if
    both backward passes use the same factors as the forward pass.
    """
    samples = _make_samples()
    batches = _batches(N_SAMPLES, 8)

    def draw_factors(batch):
        return torch.rand(samples[batch].shape, dtype=torch.float64)

    # fork_rng() restores the previous state of the random number generator when the
    # test is done. That way, the seed does not affect later tests.
    with _fork_rng("cpu"):
        _global_generator("cpu").manual_seed(0)
        factors = torch.cat([draw_factors(batch) for batch in batches])
        theta_plain = _make_theta()
        total_plain = _reduce(samples * factors, theta_plain)
        expected = _gradients_of_two_losses(total_plain, theta_plain)

        _global_generator("cpu").manual_seed(0)
        theta = _make_theta()
        total = chunked_vjp(
            lambda batch: _reduce(samples[batch] * draw_factors(batch), theta),
            batches,
            params=[theta],
        )
        gradients = _gradients_of_two_losses(total, theta)

    torch.testing.assert_close(gradients, expected, rtol=1e-12, atol=1e-12)


def test_second_backward_pass_without_retain_graph_raises():
    """A second backward pass raises RuntimeError if the first one did not use
    retain_graph=True.

    Plain autograd raises the same exception.
    """
    samples = _make_samples()
    theta = _make_theta()
    total = chunked_vjp(
        lambda batch: _reduce(samples[batch], theta),
        _batches(N_SAMPLES, 8),
        params=[theta],
    )
    _loss(total).backward()
    with pytest.raises(RuntimeError, match="backward through the graph a second time"):
        _loss(total).backward()
