One Backend Interface for NumPy and PyTorch
===========================================

Problem
-------

NumPy is fast and simple on a CPU. PyTorch gives gradients and GPU support. Two
versions of the physics would drift apart.

Decision
--------

Numerical code is written once against ``optiland.backend`` (``be``). The active
backend is chosen at run time with ``be.set_backend``. Code outside
``optiland/backend/`` does not import NumPy or PyTorch for calculations.

Consequences
------------

- Every feature must work on both backends, and tests run on both with the
  ``set_test_backend`` fixture.
- Shared code cannot write into arrays in place, because that breaks gradients.
- Code for one library only, such as a compiled NumPy kernel, is an exception.
  It needs a stated domain and a fallback to the shared code (see
  :doc:`generic_trace_is_the_reference`).

The interface is described in :doc:`/developers_guide/configurable_backend`.

Reconsider when
---------------

One library covers both needs at the speed that small NumPy traces have today.
