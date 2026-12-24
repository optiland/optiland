.. _configurable_backend:

Configurable Backend
====================

All numerical code in Optiland goes through one module, ``optiland.backend``, which sends each call to either NumPy or PyTorch. The same code therefore runs on both: NumPy is fast on the CPU, and PyTorch adds gradients and the GPU.

Importing and Selecting a Backend
----------------------------------

Begin by importing the backend module instead of `numpy` or `torch` directly:

.. code:: python

   import optiland.backend as be

By default, Optiland uses the NumPy backend. To switch to PyTorch:

.. code:: python

   be.set_backend("torch")

PyTorch must be installed first, with CUDA support if you want to use a GPU (see :ref:`installation`). To go back to NumPy:

.. code:: python

   be.set_backend("numpy")

It is generally recommended to restart the Python kernel after switching backends to avoid unexpected behavior.

NumPy Backend
-------------

The NumPy backend runs on the CPU and compiles hotspots with Numba. Common functions (e.g., `sum`, `cos`, `sin`, `dot`, etc.) are automatically proxied from NumPy into `optiland.backend`:

.. code:: python

   # under the hood, be.sum == numpy.sum, etc.
   x = be.arange(0.0, 1.0, 0.1)    # array creation
   y = be.sin(x)                   # trigonometric
   total = be.sum(y)               # reduction

Because of automatic patching, you do not need to re‑implement any basic routines in the `NumpyBackend` class.

Threads of the compiled trace
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

In its domain, the NumPy backend traces real rays with a compiled kernel
(see :ref:`performance_internals`). The kernel uses one thread by default.
To trace large bundles on several threads:

.. code:: python

   be.set_trace_threads(8)    # or -1 for the number of logical CPUs
   be.get_trace_threads()     # 8

The results are the same, bit for bit, as with one thread. The limits:

- Only bundles of 8192 rays or more use several threads. For a smaller
  bundle, the threads cost about as much time as they save.
- The setting has no effect outside the compiled trace: the generic trace,
  the traces in parts, the ray generation and the PyTorch backend use one
  thread.
- For a medium that absorbs (k > 0), the step that applies the absorption
  to the intensity uses at most 4 threads.
- ``-1`` sets the number of logical CPUs: ``os.process_cpu_count()`` on
  Python 3.13 and later, and ``os.cpu_count()`` before. ``os.cpu_count()``
  counts all CPUs of the system, also those that the CPU affinity mask of
  the process excludes. The number is fixed when ``set_trace_threads`` is
  called.
- The threads are a private pool of Python threads. The setting does not
  change, and does not depend on, ``numba.set_num_threads``,
  ``NUMBA_NUM_THREADS``, ``torch.set_num_threads`` or BLAS variables such as
  ``OMP_NUM_THREADS``.
- If the program already traces in parallel processes, for example an
  optimizer with several workers, keep one thread in each process.
- ``set_trace_threads`` changes global state and is not thread-safe, like
  ``set_backend``. Call it before other threads start to trace.

PyTorch Backend
---------------

The PyTorch backend routes operations through `torch.*` and adds configurable device, precision, and gradient settings.

The backend loads on first use: the first ``be.set_backend("torch")`` or
``be.list_available_backends()`` imports PyTorch, which takes a few seconds. If
that import fails, the backend counts as missing. ``be.ndarray`` is
``numpy.ndarray`` until PyTorch is loaded, and then the pair of
``numpy.ndarray`` and ``torch.Tensor``.

Its settings are:

- **Device management**  
  Select CPU or CUDA:

  .. code:: python

     be.set_device("cuda")   # or "cpu"

- **Precision control**  
  Choose between single- and double‑precision floats:

  .. code:: python

     be.set_precision("float32")   # or "float64"

- **Global gradient mode**  
  Enable or disable autograd across all PyTorch operations:

  .. code:: python

     be.grad_mode.enable()    # all ops will track gradients
     be.grad_mode.disable()   # disable gradient tracking

- **Copying with** ``copy.deepcopy``
  PyTorch refuses to deep-copy a tensor that is not a graph leaf, so ``Optic``,
  ``SurfaceGroup`` and ``Surface`` copy such tensors (for example the
  semi-apertures set by a paraxial update, or a radius set to ``1 / c``) as
  detached clones. The copy has the same values but no autograd history, so
  gradients do not flow from it back to the variables of the original. The
  original keeps its graph, and leaf tensors keep ``requires_grad``.

Example usage:

.. code:: python

   import optiland.backend as be

   be.set_backend("torch")
   be.set_device("cuda")
   be.set_precision("float64")
   be.grad_mode.enable()

   # now every be.* call (e.g. be.matmul, be.exp) uses torch.cuda.FloatTensor,
   # with gradient support enabled.

.. tip::
   On VRAM-limited GPUs (e.g. 4-8 GB laptop/consumer cards), throughput is
   **not monotonic** with ray count. As allocations approach the physical
   VRAM limit, the CUDA driver starts spilling/evicting memory, and trace
   speed can collapse by 5-10x well before you get an actual out-of-memory
   error -- which makes the underlying cause easy to misdiagnose. If a
   ``trace()`` call is much slower than expected, check
   ``torch.cuda.max_memory_allocated()`` first: if it is close to your
   card's total VRAM, reduce ``num_rays`` (or split the trace into smaller
   batches) or switch to ``be.set_precision("float32")`` rather than
   assuming there is a bug. When only the returned rays are needed,
   ``trace(..., record=False)`` skips the per-surface ray snapshots and
   roughly triples the ray count that fits on the card.

   .. figure:: ../images/gpu_trace_before_after.png
      :width: 85%

      Throughput vs ray count on a 12 GB card (Cooke triplet, float64,
      single wavelength). Traces stay fast until allocations reach physical
      VRAM; skipping per-surface snapshots moves that point out by roughly
      3x.

Adding New Functionality
------------------------

When extending Optiland, always import operations from `optiland.backend` to ensure compatibility across both backends:

.. code:: python

   from optiland.backend import array, dot, sqrt

   def my_custom_metric(x, y):
       return dot(x, y) / sqrt(dot(x, x) * dot(y, y))

If you define a function that relies on a backend-specific feature, add it to the `NumpyBackend` and `TorchBackend` classes, as well as the `AbstractBackend` interface, following the existing patterns.

Backend Implementation Details
------------------------------

- **Dynamic Dispatch**: The backend uses a `__getattr__` function to dynamically dispatch calls to the active backend class instance.
- **Abstract Backend**: The `backend.base.AbstractBackend` class defines the contract and common interfaces for all backends.
- **NumPy Backend**: The `backend.numpy_backend.NumpyBackend` class defines a `_lib` attribute that points to the `numpy` library, allowing for a fallback to the NumPy namespace for functions not explicitly defined.
- **PyTorch Backend**: The `backend.torch_backend.TorchBackend` class explicitly defines or maps all supported functions to PyTorch operations.
- **`to_numpy` Utility**: The `optiland.backend.utils` module provides a `to_numpy` function to convert backend-specific arrays to NumPy arrays.

Best Practices
--------------

- **Use `be.*` everywhere**. Never import `np` or `torch` directly in Optiland modules - you’ll break backend neutrality. There are exceptions, but they are rare.
- **Test on both backends**. Our CI includes pytest fixtures that run the full test suite under both NumPy and PyTorch modes. If you add a new feature, follow existing testing patterns to ensure it works on both backends.
- **Document backend-specific behavior**. If a function has different characteristics, note it in the docstring.
- **Use `to_numpy` for conversions**: When you need to convert a backend array to a NumPy array (e.g., for plotting), use the `to_numpy` function from `optiland.backend.utils`.

Troubleshooting
---------------

- **“Module ‘torch’ not found”**  
  Ensure you have installed a PyTorch build with appropriate CUDA support (if you wish to use GPU).
- **Precision mismatches**  
  Verify `be.get_precision()` matches your expectations before heavy computations. PyTorch is strict about tensor types and will raise errors if you mix types.
- **Device mismatches**  
  Check `be.get_device()` and confirm your tensors reside on the correct device.

Potential Future Backends
-------------------------

- **JAX** and **CuPy** backends are under consideration. If you have experience with these libraries and would like to contribute, please reach out!

.. note::
   For new contributions or questions about the backend layer, please open an issue or pull request on our GitHub repository. We welcome feedback and improvements!

How to Extend This
------------------

**Scenario:** Add a backend-agnostic utility function to Optiland.

**Step 1:** Write the function using only ``import optiland.backend as be``; never import
``numpy`` or ``torch`` directly inside Optiland modules.
**Step 2:** If the function needs a backend-specific API (e.g., ``torch.autograd.grad``), add
abstract and concrete implementations to ``AbstractBackend``, ``NumpyBackend``, and
``TorchBackend`` in ``optiland/backend/``.
**Step 3:** Test on both backends using the ``set_test_backend`` fixture from
``tests/conftest.py`` and ``assert_allclose`` from ``tests/utils.py``.

For step-by-step guidance, see :ref:`extension_recipes`.
