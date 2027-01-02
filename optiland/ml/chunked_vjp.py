"""Chunked vector-Jacobian product accumulation.

Differentiating a ray trace with reverse-mode autograd requires memory
proportional to the number of rays, because autograd retains the full graph
until the backward pass runs. Many optical quantities are *reductions* over
rays: they combine the contributions of all rays into a single total. Two
examples are a rendered image and an irradiance map. With enough rays, the
graph of such a reduction exceeds device memory.

The caller divides the rays into *batches* and provides ``batch_fn``, a
function that returns the contribution of one batch to the total. Summing these
contributions in an ordinary Python loop does not lower peak graph memory,
because every batch's graph remains reachable from the total until
``.backward()`` runs. :func:`chunked_vjp` computes the total without recording a
graph. During ``.backward()``, it evaluates the batches again, one at a time,
and frees each batch's graph before it builds the next. As a result, peak graph
memory does not grow with the number of batches.

Because the total is the plain sum of the contributions, every call to
``batch_fn`` must return a tensor with the shape of the whole total. If the
total is a rendered image, each contribution is a complete image, with zeros in
the pixels that the batch's rays do not reach. An image tile would have the
wrong shape.

Every ray is traced twice: once in the forward pass to accumulate the total,
and once in the backward pass to differentiate it. Smaller batches lower peak
graph memory. They also increase the number of calls to ``batch_fn``.

How the computation is split
----------------------------
``params`` are the tensors to differentiate with respect to, such as surface
radii. The scalar loss ``L`` is computed from them in two steps::

    params --ray trace and reduction--> total --merit function--> L

The merit function is any differentiable function that computes a scalar from
the total. Examples are a least-squares loss and a neural network followed by a
perceptual loss. The chain rule gives::

    dL/d(params) = dL/d(total) * d(total)/d(params)

The two factors can be evaluated in separate passes. Wang et al. (section II-D)
call this the **separability property** and split the computation into three
stages:

- Stage 1 (forward pass): :func:`chunked_vjp` sums the contributions of all
  batches with gradient recording disabled, and returns the total.
- Stage 2 (merit function): The caller computes ``L`` from the total and calls
  ``L.backward()``. Autograd backpropagates through the merit function once and
  obtains ``dL/d(total)``.
- Stage 3 (backward pass): Autograd then runs the backward pass of
  :func:`chunked_vjp`. It evaluates the batches again, one at a time, with
  gradient recording enabled. For each batch, it computes the vector-Jacobian
  product of the contribution with ``dL/d(total)``. The sum of these products is
  ``dL/d(params)``.

Preconditions
-------------
Two conditions must hold: the reduction must be additive over rays, and
``batch_fn`` must be reproducible. :func:`chunked_vjp` cannot check the first
condition. It detects only some violations of the second one. For example, it
raises ``ValueError`` if a contribution has a different shape in the backward
pass. In this version, it does not compare the values of the two passes.

.. warning::
   The reduction must be **additive** over rays: for any division into batches,
   the value for all rays must be the sum of the values for the batches. The
   maximum, the mean and the RMS spot radius are not additive.

   For a mean or an RMS spot radius, ``batch_fn`` can return the number of rays
   and sums over the rays, such as the sums of ``x``, ``y`` and
   ``x**2 + y**2``. The merit function then computes the mean or the radius from
   the total.

   A reduction that is not additive gives a wrong total and wrong gradients
   without an exception. As a check, compute the total for the same rays with two
   batch sizes. If the totals differ by more than rounding, the reduction is not
   additive.

.. warning::
   ``batch_fn`` must be **reproducible**: in the backward pass, every batch must
   give the same contribution as in the forward pass, even if ``batch_fn`` uses
   random numbers. Otherwise, the backward pass differentiates a total that
   differs from the one passed to the merit function.

   ``chunked_vjp`` saves the state of torch's global random number generators
   before the forward pass and restores it before the backward pass. As a
   result, functions such as ``torch.rand`` produce the same random numbers in
   both passes. After the backward pass, the state from just before the
   backward pass is restored so that calling ``.backward()`` does not affect
   the random numbers that the program draws later. The state of the CUDA
   random number generators is also saved and restored if CUDA was initialized
   before ``chunked_vjp`` was called, for example by creating a tensor on the
   GPU.

   Other random numbers are not reproduced automatically. Examples are:

   - a ``torch.Generator`` created outside ``batch_fn``, such as the one in an
     existing ``RandomDistribution``;
   - NumPy's ``np.random`` functions, including calls in Numba-compiled code;
   - Python's ``random`` module.

   In these cases, create the random number generator inside ``batch_fn`` and
   seed it with a value that depends only on the batch.

   ``batch_fn`` must use the same rays in both passes. The following approaches
   ensure this:

   - Generate all rays before calling ``chunked_vjp``, and pass slices into the
     array of rays as ``batches``. This is the recommended approach.
   - Generate the rays inside ``batch_fn`` with torch's global random number
     generators. Examples are ``torch.rand`` and
     ``trace(..., distribution="sobol")``.
   - Create a distribution inside ``batch_fn`` with a seed that depends only on
     the batch. If the batches are slices, an example is
     ``RandomDistribution(seed=batch.start)``.

   Do not use the same seed for all batches. Every batch would then contain the
   same rays. Adding batches would not improve the sampling.

   Each batch must be readable in both passes. ``chunked_vjp`` raises
   ``ValueError`` if a batch is an iterator, such as a generator, which the
   forward pass would use up.

Relation to implicit differentiation
------------------------------------
:func:`chunked_vjp` can be combined with the implicit differentiation used by the
Newton-Raphson surface solvers (see :ref:`implicit_differentiation`). Implicit
differentiation bounds the size of the graph per ray. :func:`chunked_vjp` bounds
the number of rays in the graph at one time.

Reference
---------
Wang, Chen and Heidrich, "dO: A Differentiable Engine for Deep Lens Design of
Computational Imaging Systems", IEEE Transactions on Computational Imaging,
2022. Section II-D introduces the separability property and calls the
three-stage procedure adjoint back-propagation.

Ashish Verma, 2026
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

try:
    import torch
except ImportError:  # pragma: no cover - only runs when torch is not installed
    torch = None

import optiland.backend as be

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence


# Fall back to object if torch is not installed, because optiland.ml always
# imports this module. chunked_vjp() checks for torch before it uses _ChunkedVJP.
_AutogradFunction = torch.autograd.Function if torch is not None else object

# Second-order derivatives are not supported. Without this decorator, they can be
# wrong without an exception. With it, autograd raises RuntimeError if the loss
# is nonlinear in the total.
if torch is not None:
    _once_differentiable = torch.autograd.function.once_differentiable
else:  # pragma: no cover - only runs when torch is not installed

    def _once_differentiable(fn):
        return fn


def _check_contribution_shape(contribution, expected, expected_desc: str) -> None:
    """Raise ValueError if ``contribution`` does not have the shape of ``expected``.

    The expected shape also comes from ``batch_fn``. As a result, the check does
    not detect a ``batch_fn`` that returns the same wrong shape on every call.
    """
    if contribution.shape != expected.shape:
        raise ValueError(
            f"batch_fn must return the same shape on every call. It returned "
            f"{tuple(contribution.shape)}, but {expected_desc} has shape "
            f"{tuple(expected.shape)}. The total is the sum of the batch "
            f"contributions, so every contribution must match the shape of the "
            f"total."
        )


class _ChunkedVJP(_AutogradFunction):
    """Custom ``autograd.Function`` used by :func:`chunked_vjp`.

    :meth:`forward` implements stage 1 of the module docstring. :meth:`backward`
    implements stage 3, using ``grad_output`` from stage 2.
    """

    @staticmethod
    def forward(
        ctx,
        batch_fn: Callable[[Any], torch.Tensor],
        setup_fn: Callable[[], None] | None,
        batches: Sequence[Any],
        *params: torch.Tensor,
    ) -> torch.Tensor:
        """Accumulate the total over the batches without building a graph."""
        total = None

        # Record the state of torch's global random number generators so that
        # backward() can draw the same random numbers. Record the state of the
        # CUDA random number generators only if CUDA is already initialized,
        # because reading it would initialize CUDA. torch.utils.checkpoint with
        # use_reentrant=True follows the same rule.
        ctx.rng_state = torch.get_rng_state()
        ctx.cuda_rng_state = (
            torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
        )

        # apply() already disables gradient recording. no_grad() is needed only if
        # forward() is called directly.
        with torch.no_grad():
            for batch in batches:
                if setup_fn is not None:
                    setup_fn()
                contribution = batch_fn(batch)
                if total is None:
                    # Clone to avoid modifying the tensor that batch_fn
                    # returned. The next contributions are added in place.
                    total = contribution.clone()
                else:
                    # Check the shape explicitly. The addition would also accept
                    # a shape that broadcasts into the total, such as (1, 4)
                    # into (3, 4).
                    _check_contribution_shape(
                        contribution, total, "the first batch's contribution"
                    )
                    total += contribution

        # Keep these as long as the total exists, because the caller can run several
        # backward passes.
        ctx.batch_fn = batch_fn
        ctx.setup_fn = setup_fn
        ctx.batches = batches
        # Use save_for_backward(), because it detects if a param is modified in
        # place before backward() runs. backward() then raises RuntimeError.
        ctx.save_for_backward(*params)

        return total

    @staticmethod
    @_once_differentiable
    def backward(ctx, grad_output: torch.Tensor) -> tuple:
        """Evaluate each batch again and accumulate its vector-Jacobian product.

        ``grad_output`` is ``dL/d(total)``. Because the total is a plain sum,
        ``grad_output`` is also the gradient of ``L`` with respect to each
        contribution.
        """
        params = ctx.saved_tensors
        param_grads = [torch.zeros_like(p) for p in params]
        # Track which params receive a gradient. The zeros in param_grads do not
        # show this, because a correct gradient can also be zero.
        connected = [False] * len(params)

        # Gradient recording is disabled in this method. Enable it so that
        # setup_fn and batch_fn build a graph. Enable be.grad_mode as well, because
        # rays are traced without a graph if it is disabled.
        #
        # Restore the random state from the start of the forward pass. batch_fn
        # then draws the same random numbers, because both passes run the batches
        # in the same order. fork_rng() restores the caller's random state at the
        # end, even if an exception is raised.
        cuda_devices = (
            list(range(len(ctx.cuda_rng_state)))
            if ctx.cuda_rng_state is not None
            else []
        )
        with (
            torch.enable_grad(),
            be.grad_mode.temporary_enable(),
            torch.random.fork_rng(devices=cuda_devices),
        ):
            torch.set_rng_state(ctx.rng_state)
            if ctx.cuda_rng_state is not None:
                torch.cuda.set_rng_state_all(ctx.cuda_rng_state)
            for batch in ctx.batches:
                if ctx.setup_fn is not None:
                    # Compute the stored values of the optical system again, such
                    # as a radius from its scaled value. Autograd frees the graph
                    # of this computation together with the graph of each batch.
                    ctx.setup_fn()

                contribution = ctx.batch_fn(batch)
                _check_contribution_shape(
                    contribution,
                    grad_output,
                    "grad_output (the gradient of the loss with respect to the total)",
                )

                # Return the gradients and let autograd apply them. Calling
                # contribution.backward() here would apply them twice.
                vjps = torch.autograd.grad(
                    contribution,
                    params,
                    grad_outputs=grad_output,
                    # Free this batch's graph before building the next one.
                    retain_graph=False,
                    # One batch may use only some of the params.
                    allow_unused=True,
                )

                for i, vjp in enumerate(vjps):
                    if vjp is not None:
                        param_grads[i] += vjp
                        connected[i] = True

        unused = [i for i, ok in enumerate(connected) if not ok]
        if unused:
            raise RuntimeError(
                f"No gradient reached params at position(s) {unused}. They are "
                "not connected to the graph batch_fn builds, so their gradients "
                "would silently be zero. Check that batch_fn uses these tensors. "
                "If you pass a setup_fn, check that it writes them into the "
                "system without detaching them."
            )

        # None for batch_fn, setup_fn and batches, which are not tensors.
        return (None, None, None, *param_grads)


def chunked_vjp(
    batch_fn: Callable[[Any], torch.Tensor],
    batches: Sequence[Any],
    params: Sequence[torch.Tensor],
    *,
    setup_fn: Callable[[], None] | None = None,
) -> torch.Tensor:
    """Compute a differentiable sum of ``batch_fn`` over ``batches``.

    ``chunked_vjp`` returns the total as an ordinary autograd tensor. Calling
    ``.backward()`` on a loss computed from the total produces the same
    first-order gradients for ``params`` as plain autograd, up to floating-point
    rounding. Peak graph memory does not grow with the number of batches.
    Second-order derivatives are not supported.

    Args:
        batch_fn: Function that takes one batch and returns its contribution to
            the total. Must return a tensor of the same shape for every batch.
            Random numbers from torch's global random number generators are the
            same in both passes. See the module docstring for other random
            numbers.
        batches: The batches of rays to reduce over. A typical choice is to
            generate all the rays once, then pass slices into that array. Each
            batch is passed to ``batch_fn`` unchanged, once in each pass. A
            batch must not be an iterator, because the forward pass would use it
            up. Other objects that can be read only once are not detected. Such
            a batch is empty in the backward pass. The gradient can then be
            wrong without an exception.
        params: The tensors to differentiate with respect to. Each must require
            grad and be part of the graph of at least one batch. A single tensor
            must also be passed in a sequence, such as ``params=[radius]``.
        setup_fn: Optional function without arguments that is called before every
            batch, in both passes. Use it if the optical system holds stored
            values computed from ``params``, such as a radius computed from its
            scaled value. It must update these values and be idempotent.

    Returns:
        torch.Tensor: The total, the sum of every batch's contribution.

    Raises:
        RuntimeError: If torch is not installed or the active backend is not
            torch. Also raised during ``.backward()`` if a tensor in ``params``
            is not part of the graph of any batch, or if it was modified in
            place after the forward pass, for example by an optimizer step.
        ValueError: If ``batches`` is empty or contains an iterator, or if
            ``params`` is empty, is a single tensor, or contains a tensor that
            does not require grad. Also raised if the contributions differ in
            shape, during this call or during ``.backward()``.

    Warning:
        The result is correct only if the reduction is additive over rays and
        ``batch_fn`` is reproducible. Most violations raise no exception. The
        module docstring explains both conditions.

    Example:
        >>> total = chunked_vjp(
        ...     render_batch,
        ...     [slice(i, i + 10_000) for i in range(0, 1_000_000, 10_000)],
        ...     params=[radius],
        ... )
        >>> loss = criterion(total, target)
        >>> loss.backward()
    """
    if torch is None:
        raise RuntimeError(
            "chunked_vjp requires the 'torch' package. Install PyTorch to use "
            "this function."
        )
    if be.get_backend() != "torch":
        raise RuntimeError(
            "chunked_vjp requires the 'torch' backend, but the active backend "
            f"is '{be.get_backend()}'. This feature accumulates gradients "
            "through PyTorch autograd and has no numpy equivalent; call "
            "optiland.backend.set_backend('torch') first."
        )

    # Copy batches into a list, because a generator can be read only once.
    batches = list(batches)
    if not batches:
        raise ValueError("batches is empty; there is nothing to reduce over.")

    # Reject a batch that is an iterator, such as a generator or the result of
    # map(). Other objects that can be read only once are not detected.
    iterators = [i for i, batch in enumerate(batches) if isinstance(batch, Iterator)]
    if iterators:
        raise ValueError(
            f"batches at position(s) {iterators} are iterators. The forward "
            "pass uses up an iterator, so the backward pass would find it empty "
            "and the gradient would come back zero. Pass batches that can be "
            "read more than once, such as index slices, lists or arrays."
        )

    # Reject a single tensor here. Otherwise, an exception that does not name the
    # cause would be raised later.
    if isinstance(params, torch.Tensor):
        raise ValueError(
            "params must be a sequence of tensors, but a single tensor was "
            "given. Iterating it differentiates with respect to its rows "
            "instead of the tensor itself, and no gradient reaches the tensor "
            "you passed. Write params=[tensor] instead of params=tensor."
        )

    params = tuple(params)
    if not params:
        raise ValueError("params is empty; there is nothing to accumulate.")

    no_grad = [i for i, p in enumerate(params) if not p.requires_grad]
    if no_grad:
        raise ValueError(
            f"params at position(s) {no_grad} do not require grad, so no "
            "gradient can be accumulated for them. Call requires_grad_(True) "
            "on them, or leave them out of params."
        )

    # Pass params as separate arguments, because autograd does not record tensors
    # inside a list.
    return _ChunkedVJP.apply(batch_fn, setup_fn, batches, *params)
