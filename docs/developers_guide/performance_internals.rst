.. _performance_internals:

Performance Internals
=====================

Optiland has one reference implementation of each calculation: the generic
code, which runs on all backends. Some calculations also have a fast path.
In a stated domain, a fast path gives results that are bit-identical to the
results of the generic code. Outside that domain, the generic code runs. No
fast path changes the public API.

This page gives the rules for fast paths and the domain of each one. Read it
before you change a module in the overview table, or code that a fast path
calls.

The equivalence rule
--------------------

Each number in a fast-path result has the same bits as the number that the
generic code gives. This includes the sign of a zero, and the position and
the sign bit of each NaN, for example of a ray that misses a surface. A
result that is only close is not equal.

The tests check this rule with ``assert_bits_equal`` from ``tests/utils.py``.
It compares the dtype, the shape, the positions of NaN, the bytes of all
other entries and the sign bits of NaN. Compiled code can give a NaN another
sign bit. A test of such code passes ``ignore_nan_sign=True``, and the
section of that fast path says why. Each test computes a result twice in one
process, once with the fast path and once without it, and compares the two.
If you change an expression of the generic code, these tests fail until you
make the same change in the fast path. Do not change a test to accept a
difference.

Two facts about floating-point arithmetic limit what a fast path can do:

- Addition and multiplication are not associative. ``(a * b) * c`` and
  ``a * (b * c)`` can differ in the last bit, so a fast path must do the
  operations of the generic code in the same order.
- An element-wise NumPy function gives the same value for an element at any
  position in an array, and for any length of the array. This is true for
  contiguous float64 arrays, one NumPy build and one CPU. NumPy can use
  another loop for strided or overlapping memory, and a SIMD loop can differ
  in the last bit from the function of the C library.

Overview
--------

``optiland/surfaces/_trace_paths.py`` chooses how rays go through the surfaces.
It holds two lists of paths, in the order they are tried. ``FULL_TRACE`` has
the compiled trace plan, the trace in parts, the loop with host copies and the
loop. ``RESUMED_TRACE``, for resumed partial traces and for the traces of ray
aiming to the stop, has the compiled trace plan and the loop. A path returns True if it has traced the rays. If it returns
False, the rays are unchanged and the next path runs. The loop over
``Surface.trace`` is last and traces everything. The tests of the order are in
``tests/test_trace_paths.py``.

.. list-table::
   :header-rows: 1
   :widths: 20 26 28 26

   * - Fast path
     - Module
     - Domain
     - How to check or switch off
   * - Evaluation epoch of a direct trace
     - ``optiland/surfaces/surface_group.py`` and ``optiland/_epoch.py``
     - ``SurfaceGroup.trace`` of more than 128 rays when no epoch is open,
       on all backends
     - Spy on ``SurfaceGroup._trace_surfaces`` and read
       ``optiland._epoch.current()``. Call ``_trace_surfaces`` to trace
       without an epoch.
   * - Field runs
     - ``optiland/fields/field_types/_runs.py``
     - ``AngleField.get_ray_origins`` on NumPy with float64, for 4096 rays
       or more in runs of 64 rays or more on average
     - Patch ``optiland.fields.field_types.angle.field_runs`` to return
       None, as ``tests/test_ray_generation_paths.py`` does.
   * - Compiled aim directions
     - ``optiland/backend/numpy_backend/_aim.py``
     - The directions of ``ParaxialRayAimer`` on NumPy, for C-contiguous
       1-D float64 arrays of one length, with Numba and its JIT compiler
     - Patch ``optiland.backend.numpy_backend._aim.compiled_directions``
       to return None, as ``tests/test_ray_generation_paths.py`` does.
   * - Traces in parts
     - ``optiland/surfaces/_chunked_trace.py`` and
       ``optiland/_trace_probe.py``
     - NumPy traces of 131072 rays or more, in parts of 65536 rays, for the
       types of ``_allowed_types``, outside the domain of the compiled trace
       plan
     - Spy on ``optiland.surfaces._chunked_trace.trace_in_parts`` (see
       below). It runs on Windows only (``_ENABLED``). Set ``_MIN_RAYS``
       above the bundle size to switch it off.
   * - Compiled trace plan
     - ``optiland/surfaces/_trace_plan.py`` and
       ``optiland/backend/numpy_backend/_trace_kernel.py``
     - ``SurfaceGroup.trace`` of real rays with the NumPy backend, in the
       domain listed below, the propagation past the image surface in
       ``RealRayTracer``, the resumed partial traces of finite-difference
       Jacobians, and the traces of ray aiming to the stop
     - Spy on ``optiland.surfaces._trace_plan.trace_with_plan`` (see
       below). Set its private switch ``_ENABLED`` to False to switch it
       off.
   * - Threads of the compiled trace
     - ``optiland/surfaces/_trace_plan.py`` (``_run_kernel`` and
       ``_run_parts``)
     - Traces of the compiled trace plan of 8192 rays or more, with
       ``be.set_trace_threads(n)`` and n > 1
     - Spy on ``optiland.surfaces._trace_plan._run_kernel`` and read its
       ``threads`` argument. ``be.set_trace_threads(1)``, the default,
       switches it off.
   * - Host-value scope of a CUDA trace
     - ``optiland/_host_values.py`` and
       ``optiland/surfaces/_trace_paths.py``
     - The generic trace in ``SurfaceGroup.trace`` of rays on a CUDA
       device
     - Spy on ``optiland._host_values._copy`` to count the copies. Set the
       private switch ``_ENABLED`` of ``optiland._host_values`` to False
       to switch it off.

Evaluation epoch of a direct trace
----------------------------------

An evaluation epoch (``optiland._epoch``) memoizes values that depend only
on a frozen optic state, for example the refractive index of a material for
one wavelength array. The optimizer evaluations and ``RealRayTracer`` open
an epoch. Many analyses, the paraxial tracer and scripts that trace explicit
rays call ``SurfaceGroup.trace`` directly.

``SurfaceGroup.trace`` reuses an open epoch. If no epoch is open, it opens
one for a bundle of more than 128 rays (``_MAX_RAYS_WITHOUT_EPOCH`` in
``optiland/surfaces/surface_group.py``). For a bundle of up to 128 rays, the
regular material cache costs less than the bookkeeping of an epoch. The
limit comes from a measurement with the system of the gate scenario
``surfaces_trace_small``, so measure it again when the trace changes.

The reference is ``SurfaceGroup._trace_surfaces`` without an epoch. The
epoch changes how a material evaluates a constant wavelength array: in the
epoch, the material evaluates the array at one element and broadcasts the
result. Without an epoch, a constant array of up to 1024 values is evaluated
at each element. The bits are the same because the material formulas are
element-wise. A custom material must also be element-wise, because constant
wavelength arrays are evaluated at one element.

A trace changes only the ray records of the surfaces, and no memoized value
depends on them, so the epoch contract holds during a trace. The
``OPTILAND_EPOCH_CHECK=1`` debug guard compares the optics that are passed
to ``evaluation_epoch`` at the start and at the end of the epoch. A direct
trace passes no optics, so the guard cannot see changes to the optic during
a direct trace. To check a trace with the guard, trace inside
``with _epoch.evaluation_epoch((optic,)):``. The trace then reuses that
epoch.

Field runs
----------

``RealRayTracer.trace`` repeats each field point for each pupil point, so a
large bundle has few different field points, in long runs.
``AngleField.get_ray_origins`` is the only user of these runs. For each run
of equal field points, it computes the validity checks of the field angles,
their tangents and the launch distances once. ``FieldRuns.expand`` then
repeats the results to one value per ray. The pupil offsets are computed
per ray. For a finite object, the values are repeated to one value per ray
before the sag of the object surface and the coordinate transform, because
these take any geometry.

The domain is the NumPy backend with float64, 1-D float64 arrays of one
length, at least 4096 rays (``_MIN_RAYS``) and an average run of at least
64 rays (``_MIN_RUN``). The runs are found by the bits of the field
coordinates, not by their values: ``-0.0 == 0.0``, but the tangent of
``-0.0`` is ``-0.0``. The reference is the per-ray expressions of
``AngleField.get_ray_origins``. NumPy computes each element of a contiguous
float64 array with the same loop, whatever its length, so each ray gets the
same bits. The runs keep the order of the rays, so a validity check reports
the same first bad field as the check on one value per ray.

Torch never uses runs. A gradient through a repeated value would add its
parts in another order.

Compiled aim directions
-----------------------

Paraxial ray aiming (``ParaxialRayAimer``) sends each ray from its origin
toward its aim point on the entrance pupil. The direction cosines of a ray
are the unit vector from the origin to the aim point. The NumPy code makes
one pass over all rays, with a new array, for each step: the difference
vector, its length, the unit vector, the zero test and the reversal. With
the NumPy backend, the kernel ``_directions`` in
``optiland/backend/numpy_backend/_aim.py`` does all steps for one ray at a
time. The reference is the NumPy code of
``ParaxialRayAimer._aim_rays_impl``, in its helper ``_unit_directions``
(``optiland/rays/ray_aiming/paraxial.py``). The kernel repeats its
expressions in the same order, so each ray gets the same bits. Compiled
code can give a NaN another sign bit, so the tests pass
``ignore_nan_sign=True`` for the directions.

The domain is the NumPy backend, Numba with its JIT compiler, and ray
origins and aim points that are C-contiguous 1-D float64 arrays of one
length. There is no limit on the number of rays. ``compiled_directions``
returns None outside the domain, and the NumPy code runs. The kernel
handles two special cases as the NumPy code does:

- The zero test: a ray whose aim point is less than ``_MIN_AIM_DISTANCE``
  (1e-9 mm) from its origin gets the direction (0, 0, 1). Both paths read
  this one constant. The test comes before the reversal, so the reversal
  can turn (0, 0, 1) into (-0, -0, -1).
- The reversal: a finite object can be closer to the lens than its virtual
  entrance pupil. The pupil is then behind the object, and so is each aim
  point. Such a ray gets the opposite direction, so that it goes toward the
  lens on the same line. The test uses the z component of the vector from
  the origin to the aim point, or its component along the entry axis of a
  folded system. Each component of the entry axis must be one number.

The kernel does not cover the telecentric launches with an object-space NA
(``ObjectNAAperture``). They have no aim points: the aimer computes their
directions from the NA.

Traces in parts
---------------

Each step of the generic trace makes new arrays of the bundle size. On
64-bit Windows, the heap gets blocks of about 1 MB or more from the
operating system (VirtualAlloc) and gives them back when they are freed.
Each new array of that size then pays a page fault for each page. A bundle
of 131072 rays (1 MiB per float64 array) is the smallest power of two above
that limit, and a part of 65536 rays (512 KiB per array) stays below it. So
``trace_in_parts`` traces a NumPy bundle of 131072 rays or more through all
surfaces in parts of 65536 rays. A trace of one million rays is then about
three times faster on Windows.

On Linux, the parts cost time instead. glibc gives the memory of each part
back to the system after the part, so each new part pays the page faults.
With the scenarios of the performance gate, a trace in parts took 1.4 to 1.6
times the time of the whole bundle, and with that memory kept, it was not
faster than the whole bundle. So ``trace_in_parts`` runs only on Windows
(``_ENABLED``), and returns False on Linux and macOS (not measured). The
tests set ``_ENABLED`` to True, so that they test the parts on each
platform.

A full trace calls ``trace_in_parts`` when the compiled trace plan (see below)
returns False. The reference is the loop over the surfaces (``_loop`` in
``optiland/surfaces/_trace_paths.py``). It runs on the other backends and each
time ``trace_in_parts`` returns False. The domain is in
``_allowed_types``:

- the NumPy backend, and rays of exactly the type ``RealRays`` whose arrays
  are 1-D float64 arrays of one length;
- the surfaces ``Surface``, ``ObjectSurface`` and ``ImageSurface``;
- the geometries ``StandardGeometry``, ``Plane``, ``EvenAsphere``,
  ``OddAsphere``, ``PolynomialGeometry``, ``BiconicGeometry`` and
  ``ToroidalGeometry``;
- the interaction models ``RefractiveReflectiveModel`` and
  ``ThinLensInteractionModel``, with no BSDF;
- no coating, or a ``SimpleCoating``, ``FresnelCoating``,
  ``ThinFilmCoating``, ``PolarizerCoating``, ``RetarderCoating`` or
  ``CartesianJonesCoating``;
- no aperture, or a ``RadialAperture``, ``OffsetRadialAperture``,
  ``EllipticalAperture`` or ``RectangularAperture``;
- ``HomogeneousPropagation`` in each medium.

The type checks are exact (``type(x) is T``), because a subclass can add a
step. Each type in this list traces each ray independently, or reports each
decision that uses all rays through the probe (``optiland._trace_probe``).
A step can take one decision for all rays of a call only if both outcomes
give each ray the same bits, as the early exit and the plane seed of the
Newton-Raphson solver do. Two decisions can change the bits. The tolerance
floor of the Newton-Raphson solver depends on the largest ``|t|`` of the
start values, so a part that uses it asks for the whole bundle
(``require_whole_bundle``). Absorption applies only if a ray has k > 0, so
each part reports this decision (``note_decision``), and the whole bundle is
traced if the parts report different decisions.

The ray arrays must be float64. For contiguous float64 arrays, one NumPy
build and one CPU, an element-wise NumPy function gives the same value for
an element at any position in an array, so a part gets the values that its
rays get in the whole bundle. The part size is also chosen for 8-byte
values.

The types of the materials are not checked, only their propagation models.
A material must compute the value of a ray from that ray alone, as the
built-in ones do. A part can have one wavelength while the whole bundle has
several. The part is then evaluated at one element and broadcast, and the
whole bundle element by element. Each built-in coating also computes the
value of a ray from that ray alone.

No step may write into a ray array in place. Each part holds read-only views
of the input arrays, so such a write raises. Each fallback runs the generic
loop on the whole bundle from the unchanged input: after an exception in a
part, a request for the whole bundle, different decisions, or a part whose
arrays differ from those of the first part. Nothing is written to the rays
or to the surfaces until all parts are traced.

The tests in ``tests/test_chunked_trace.py`` set ``_CHUNK_SIZE`` and
``_MIN_RAYS`` to small values, so that small bundles are traced in many
parts. They have one system for each allowed type.

The compiled trace plan
-----------------------

The generic trace runs each step of each surface as NumPy operations on the
whole bundle. For a small bundle, the Python work of the steps costs more
than the arithmetic. For a large bundle, each step reads and writes arrays
of the bundle size. A trace therefore first calls ``trace_with_plan``
(``optiland/surfaces/_trace_plan.py``). In its domain, one compiled kernel
(``optiland/backend/numpy_backend/_trace_kernel.py``) traces the rays through
all surfaces, so the Python cost is paid once per trace.

At each trace, ``trace_with_plan`` reads the live objects and builds a plan:
two small tables with one row per surface, an integer table (the kind of
each step) and a float table (the values of each step). The build reads a
few attributes per surface, so it costs little compared with the NumPy
operations of the generic trace. No plan is kept between traces, so a
change to a surface, a material or a coordinate system applies at the next
trace. If one object is outside the domain, the build stops, nothing
changes, and the trace in parts or the generic loop runs.

A trace with a plan has four steps:

1. A compiled kernel traces the rays in blocks of 256 rays (see "Two
   kernels" below). For each block, each surface runs short loops over the
   rays of the block, one function per step of the generic trace. These
   loops vectorize, and the buffers of a block stay in the L1 or L2 cache
   while the block goes through all surfaces. With
   ``be.set_trace_threads(n)`` and n > 1, n threads trace parts of a large
   bundle (see "Threads" below). A trace of ``RealRayTracer`` can add a final
   step, the propagation past the image surface (see below).
2. Only if a surface is an even asphere: ``_floor_applies`` checks the
   tolerance of its Newton-Raphson iteration (see "Even aspheres" below).
   If the generic code would raise the tolerance, ``trace_with_plan``
   returns False.
3. Only if a medium absorbs: the kernel writes the exponent
   ``-alpha * t * 1e3`` of each ray in each absorbing medium, with the
   absorption coefficient of the medium or of the ray, and the clip mask of
   each aperture. A NumPy pass then computes the intensity from the input
   intensity with ``numpy.exp`` and the expressions of
   ``RealRays.attenuate`` and ``RealRays.clip``, in the order of the generic
   trace, in parts of 65536 rays. A ray without power keeps ``i = 0``, also
   when a later miss gives a factor that is not finite. Without absorption,
   the kernel applies the clips to the intensity itself.
4. The new arrays go to the rays, and the records go to the surfaces.

The first trace compiles the kernel, which takes some seconds. Numba keeps
the compiled code in its cache on disk, so later processes load it in a
fraction of a second.

Domain
~~~~~~

Each limit has its reason:

- The NumPy backend: the kernel works on NumPy arrays, and Torch needs the
  generic trace for its gradients. The precision float64
  (``be.set_precision``): the generic trace converts the translations and
  the rotation angles with ``be.array`` to the backend precision. Numba with
  its JIT compiler: with ``NUMBA_DISABLE_JIT=1``, the kernel would run as
  Python code.
- Rays of exactly the type ``RealRays``: other ray types, for example
  ``PolarizedRays``, have other steps. The arrays ``x``, ``y``, ``z``,
  ``L``, ``M``, ``N``, ``i``, ``opd`` and ``w`` are 1-D float64
  ``np.ndarray`` (exact type) of one length, with at least one ray: the
  kernel reads float64 arrays, and the bit-identity argument is made for
  float64. ``w`` can also have one element, the wavelength of all rays, as in
  ray aiming: only the materials read ``w``, and their values then have one
  element too. ``is_normalized`` is True: otherwise
  ``HomogeneousPropagation`` normalizes the directions after each
  propagation.
- At least one surface: an empty list gives no tables.
- Surfaces of exactly the types ``Surface``, ``ImageSurface`` and
  ``ObjectSurface``: no subclass, because it can override a step.
- Geometries of exactly the types ``StandardGeometry``, ``EvenAsphere`` and
  ``Plane``: each other geometry has its own distance and normal. The
  radius and the conic constant are 0-d float64 arrays: NumPy squares a 0-d
  array as ``R * R``, and the builder does the same. A NumPy scalar would
  be squared with ``pow``.
- For an ``EvenAsphere``, the coefficients are a 1-D float64 array or a
  list of float64 numbers (Python int or float, NumPy float64, or 0-d
  float64 arrays), ``tol`` is such a number, and ``max_iter`` is a Python
  int in the range of int64: the kernel takes float64 values and an int64
  iteration limit. ``OddAsphere`` is a subclass of ``EvenAsphere`` with
  another sag, so it uses the generic trace, as the other Newton-Raphson
  geometries do.
- A ``CoordinateSystem`` (exact type) without a reference coordinate
  system: a reference frame adds transforms. Its coordinates and angles are
  0-d float64 arrays: the kernel takes one value per surface.
- No aperture, or exactly a ``RadialAperture`` or an
  ``OffsetRadialAperture``: each other aperture has its own ``contains``.
  Its radii and offsets are numbers (Python int or float, NumPy float64, or
  0-d float64 arrays): the builder computes ``r_max**2`` and ``r_min**2``
  with the objects of the aperture, as ``contains`` does.
- A ``RefractiveReflectiveModel`` (exact type, a refraction or a mirror)
  whose ``parent_surface`` is the surface: a shared model takes the geometry
  and the media of another surface. No coating and no BSDF: per-ray NumPy code changes the
  intensity, the polarization or the direction.
- ``HomogeneousPropagation`` (exact type) in the media before and after
  each surface: no GRIN, because the index changes along the path. The
  index at the surface is then ``material.n(w)``, the ``boundary_index`` of
  ``BasePropagationModel``.
- ``n(w)`` and ``k(w)`` are float64 values: a Python float, a NumPy
  float64, a 0-d array, or a 1-D array of length 1 or of the ray count. The
  kernel takes one value per surface or one value per ray. An array with
  different values, for example the index of a glass in a bundle of several
  wavelengths, goes into a row of the table of per-ray values, and so does
  an absorption coefficient ``alpha = 4 * pi * k / lambda`` that differs
  from ray to ray. Each array gets one row.

The types of the materials are not checked. As for the traces in parts, a
material must compute the value of a ray from that ray alone, and give the
same value at each call during a trace: the plan evaluates each material
once per trace. If a material raises an error, the plan returns False, and
the generic trace raises the error.

Tables and records
~~~~~~~~~~~~~~~~~~

The docstring of ``_trace_kernel.py`` has the one table of the columns:
their meaning, unit, the steps that read them and their default. The
builder starts each row from the defaults, and ``NO_ROW = -1`` is the
default of each column that names a row of another table. New columns go at
the end, so a column keeps its number.

``trace_with_plan`` owns the records of the surfaces that it traces. Before
the kernel runs, it replaces the records of the previous trace with one
read-only empty array, so a large trace does not hold two sets of records.
Then it sets the records as the generic trace does: with ``record=True``,
``x``, ``y``, ``z``, ``L``, ``M``, ``N``, ``intensity`` and ``opd`` get the
ray state after the surface, and ``u`` and ``aoi`` an empty array. Each
record is a row of one array per name, so a record keeps that array alive.
With ``record=False``, it calls ``Surface.reset``. When it returns False
before the kernel runs, the records are unchanged. Only the tolerance floor
of an even asphere gives False after the kernel, and the records of the
previous trace are then released. After each False, a full trace resets the
records before it tries the parts. ``SurfaceGroup._trace_surfaces`` resets the
surfaces before ``skip`` before the plan.

Propagation past the image surface
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The surface trace ends on the image surface. ``RealRayTracer.trace`` and
``trace_generic`` then propagate the rays past the image surface by its
thickness, usually 0, in the medium after it
(``HomogeneousPropagation.propagate``). They call
``SurfaceGroup._trace_with_final_propagation``: trace through all surfaces,
then propagate past the image surface. The plan does both in one pass if it
can. It gets the propagation as a ``FinalPropagation``, adds it to the plan
as a final step, and then sets ``FinalPropagation.applied``. The kernel
function ``_propagate_past_last_surface`` moves each part of
``_FINAL_PART`` (16384) rays right after the kernel has traced it, while
the rays of the part are in the cache. The part size is a multiple of the
block size, because a kernel takes only a first ray at a block boundary.

The domain of the final step:

- Exactly ``HomogeneousPropagation`` in the medium after the image surface:
  a subclass can change ``propagate``. A refraction at the image surface
  already needs this type for its own step, so this limit matters for a
  mirror.
- A thickness that is a number: a Python int or float, a NumPy float64, or
  a 0-d float64 array. The kernel takes one float64 distance for all rays.
- An absorption coefficient that the plan can take, as for the media before
  the surfaces.
- At least one surface step: a plan of object surfaces only gives the rays
  their own arrays back, so it has no new arrays to move.

Outside this domain, the plan has no final step. It traces the surfaces,
and then the generic ``propagate`` runs (``FinalPropagation.finish``). When
``trace_with_plan`` returns False, the generic trace runs, and then the
generic ``propagate``.

The final step changes what the generic code changes, in the same order:

- The absorption of the medium after the image surface comes last in the
  intensity pass.
- The surfaces get no record of the final step, because the generic code
  records the rays at the image surface before it propagates them.
- The optical path (``opd``) and ``L0``, ``M0`` and ``N0`` stay as they
  are: ``propagate`` changes only the positions and the intensity of
  normalized rays.

``SurfaceGroup.trace`` has no final step, so a direct trace of the surfaces
does not change. A resumed partial trace has a final step too (see below).

The final step is a separate compiled function, not a last step of the
loop nest. Adding this step to the kernel, after its loop over the
surfaces, made the sphere trace about 4 percent slower.

Resumed partial traces
~~~~~~~~~~~~~~~~~~~~~~

Partial-trace finite differences (``optiland/raytrace/_resume.py``) take a
snapshot of the ray state before each surface once, in
``RealRayTracer._trace``. For each column of the Jacobian, they resume the
snapshot at the first surface k that the variable changes, in
``_trace_from``. ``_trace`` always loops over the surfaces itself, because
it copies the ray state before each surface.

``_trace_from`` traces the surfaces from k on the paths of ``RESUMED_TRACE``:
first the plan, with the propagation past the image surface as the final step.
It does not call ``SurfaceGroup.trace(rays, skip=k)``, which would reset the
records of the surfaces before k. Outside the domain of the plan, or when the
tolerance floor of an even asphere applies, the loop over the surfaces runs.
The loop resets the records that the plan has released. The tests are in
``tests/test_resume_plan.py``.

Traces of ray aiming to the stop
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The ``"iterative"`` and ``"robust"`` aimers trace trial rays from the object
to the stop many times for each bundle. ``trace_to_stop``
(``optiland/rays/ray_aiming/_stop_trace.py``) runs these traces through
``RealRayTracer._trace_range``, on the paths of ``RESUMED_TRACE`` without
records. For an object at infinity, the trace starts at surface 1.

A trace without records clears the records of its surfaces, in the plan and in
the loop. ``_trace_range`` therefore puts the previous records back after the
trace, also after an error, so aiming does not change what
``optic.surfaces.x`` and the other records show.

There is no size limit: the plan is faster than the loop for a single ray too.
For 1, 5, 127 and 3169 rays, a trace to the stop takes between 0.25 and 0.6
of the time of the loop (Cooke triplet, double Gauss and a 170 degree lens on
NumPy), and an iterative solve takes less time in each case. The tests are in
``tests/test_trace_plan.py`` and
``tests/rays/ray_aiming/test_stop_trace.py``.

The ``"robust"`` aimer takes the stop radius from the real marginal ray, and
traces a fan of 33 rays to check that the height on the stop rises up to that
ray. The fan takes about 0.9 ms on NumPy (Cooke triplet). A lens whose center
ray, marginal ray and stop radius have not changed since its fan was found
regular does not trace it again (``_RegularReferenceStrategy`` in
``optiland/rays/ray_aiming/initialization.py``). The tests are in
``tests/rays/ray_aiming/test_stop_radius.py``.

Robust ray aiming
~~~~~~~~~~~~~~~~~

The time of an aiming call depends on its number of traces and hardly on its
number of rays: up to a few hundred rays, a trace to the stop takes about
0.25 ms, and the Python code around it more than that. ``AimingEngine``
(``optiland/rays/ray_aiming/_engine.py``) therefore

- solves all fields and wavelengths of a call in the same traces;
- gets the stop point and its Jacobian from one trace of the ray and its
  neighbors, so that a Newton step is one trace;
- keeps the pupil maps of a state of the system. An unchanged system needs no
  calibration, and a changed one starts from the earlier chief rays;
- fits a map only for groups with at least 37 rays. Smaller groups start from the
  chief ray and the edge rays;
- keeps the result of the fallback, the slow way for rays that the map does not
  lead to, for an identical request in the same state of the system.

A stored value is only a starting point: each returned launch has been traced to
its target in the same call. The reference is ``IterativeRayAimer`` and, for which
targets can be reached at all, the dense scan in
``tests/rays/ray_aiming/aiming_checks.py``. The tests are in
``tests/rays/ray_aiming/test_aiming_engine.py``,
``test_batch_calibration.py`` and ``test_aiming_fallback.py``.

Two kernels
~~~~~~~~~~~

``_trace_kernel.py`` compiles one loop nest, ``_trace_blocks``, into two
kernels. ``trace_plan`` traces all plans. ``trace_basic_plan`` traces a
basic plan: a plan without rows of per-ray values and without even
aspheres, for example of a trace with one wavelength through spheres and
conics. Two flags of the loop nest, ``per_ray`` and ``newton``, are
constants in each kernel. Numba removes the branches that the constants do
not take before it compiles a kernel, so ``trace_basic_plan`` has no code
for per-ray values and for the Newton-Raphson iteration. It does not take
the tables of per-ray values, coefficients and seeds, and does not allocate
the buffers of the iteration.

The second kernel exists because this code made the other steps slower.
With the code for per-ray values in its loop nest, the kernel traced the
Cooke triplet with one wavelength in 5 to 7 percent more time (30000 and
200000 rays), although it ran none of that code. The code of the
Newton-Raphson iteration added about 1 percent at 200000 rays, and 1 us
to each kernel call of 64 rays, 0.2 us of it for its three tables and its
two buffers. The branches of that code run once per surface and block of
256 rays, and LLVM vectorizes the same loops with and without that code.
The cause is other machine code of the larger loop nest.

Both kernels run the same steps on a basic plan, so they give the same
bits. Keep it so: a step that a basic plan uses must not depend on a flag.
``tests/test_trace_plan.py`` checks which kernel each plan gets, and traces
a basic plan of each system with both kernels and compares the bits.

The scalar rule
~~~~~~~~~~~~~~~

The builder computes each value of a surface in Python with the expression
of the generic code, so the kernel gets the same value. Examples are
``1 + k``, ``R**2``, the ratio ``u = n1 / n2`` of the refractive indices
and ``u**2``, and the absorption coefficient. Python floats give the same
bits as NumPy float64 for ``+ - * /``: each is one correctly rounded IEEE
754 operation. ``x**2`` is different. NumPy computes ``x**2`` as ``x * x``
only for an array (also a 0-d array). For a NumPy or Python scalar, NumPy
and Python call the C function ``pow``, which does not promise the rounding
of ``x * x``. For example, with the C library of Windows, ``pow(u, 2)`` and
``u * u`` differ in the last bit for about one value in 2000 (``u`` from 0.5
to 2). In ``RealRays.refract``, ``u`` is an array if one index is an array,
and a scalar if both indices are scalars, for example the ``numpy.float64``
that ``IdealMaterial`` returns for one ray. The builder repeats the case
(``_index_ratio``).

Even aspheres
~~~~~~~~~~~~~

An ``EvenAsphere`` has no closed-form intersection with a ray.
``NewtonRaphsonGeometry._solve_distance_primal`` starts at a seed and runs a
Newton-Raphson iteration on the ray parameter t. The kernel repeats this
solve (``_newton`` in ``_trace_kernel.py``):

- The seed is the distance to the base conic, as
  ``StandardGeometry.distance`` computes it: with ``geometry.radius``, not
  ``paraxial_radius``, and with the root preference of the aperture.
- A ray that misses the base conic starts on the vertex plane z = 0. The
  ray is kept only if the iteration converges to a root in front of it,
  t > 0. Otherwise it misses the surface.
- The rays of a block iterate together, with the rules of the generic
  solve: the residual F(t) = sag(x + t L, y + t M) - (z + t N), the slopes
  of the sag from r**2 and the conic root of the last sag evaluation (no
  unit normal), the floor of dF/dt, the strict test ``abs(F) < tol``, the
  early exit when no ray is active, ``max_iter``, and NaN for a ray that
  did not converge within ``max_iter`` (a NaN residual never converges). A
  ray that converged, or that has a NaN residual, takes no more steps, so
  each ray takes the steps that it takes in the generic solve.

The sag and its slopes use Horner's method, as ``EvenAsphere`` does. The
builder computes the products i * C_i in Python, with the objects of the
geometry, as ``EvenAsphere._slopes_from_terms`` does.

The generic solve gets these values from two methods of
``NewtonRaphsonGeometry``. ``_sag_and_terms(x, y)`` returns the sag and the
terms that its slopes share with it, and ``_slopes_from_terms(x, y,
terms)`` returns the slopes. A geometry that overrides both evaluates each
iterate once, and its slopes enter dF/dt directly. The sag must keep the
bits of ``sag()``. A geometry without them, or a subclass that overrides
``sag()`` or ``_surface_normal()`` but not the two methods, gets the loop
with ``sag()`` and ``_surface_normal()``. A class can also override
``_has_terms()``: an instance for which it returns False gets the loop with
``sag()`` and ``_surface_normal()``, because the shared loop has nothing to
share there and only adds its fixed cost. ``PolynomialGeometry`` does this
for a NumPy array without a term. The loop asks only the instances of such
a class.

One value depends on all rays. ``_effective_tolerance`` raises ``tol`` to
the round-off floor ``8 * eps * max(1, max|t|)``, with the largest
``abs(t)`` over the seeds of all rays of the call. If one seed is NaN,
NumPy's max is NaN, and Python's ``max(1.0, nan)`` is 1.0, so the floor is
``8 * eps``. The kernel iterates with ``tol`` and writes a summary of the
seeds of each asphere: a flag for a NaN seed, and the largest ``abs(t)`` of
the other seeds. After the kernel, ``_floor_applies`` computes the floor.
It is above ``tol`` only if a seed is above ``tol / (8 * eps)``: about
5.6e4 mm for the default ``tol = 1e-10``, and 563 mm for ``tol = 1e-12``.
Then ``trace_with_plan`` returns False and the generic trace runs, so such
a trace pays for both traces.

Rules for compiled code
~~~~~~~~~~~~~~~~~~~~~~~

- Repeat the NumPy expression in the same order (see the equivalence rule).
- Do not use ``fastmath``. It lets LLVM change the order of the operations
  and fuse a multiplication and an addition.
- Use ``error_model="numpy"``, so that a division by zero gives inf or NaN,
  as in NumPy.
- Do not compute ``exp``, ``sin``, ``cos`` or ``tan`` in the kernel when
  the generic code computes them with NumPy: two implementations can
  differ in the last bit. Compute them with NumPy before or after the
  kernel, as the intensity pass does with ``numpy.exp`` and the builder
  with the cosines and sines of the rotations. ``sqrt`` is correctly
  rounded in both, so the kernel computes it.
- Do not use a power function in an expression of the generic code that
  the kernel repeats, for example ``r2**i`` with i > 2. NumPy calls the
  ``pow`` of its C library for each element, and compiled code computes a
  power in another way, so the last bit can differ. ``EvenAsphere`` uses
  Horner's method, which needs only multiplications and additions, and the
  kernel repeats it.
- Write each step as a function that Numba inlines into the loop nest
  ``_trace_blocks`` (``inline="always"``). A function that calls an inline
  overload, such as the conic arithmetic of
  ``optiland/backend/numpy_backend/conic.py``, stays a separate compiled
  function: after Numba inlines an overload, it removes code that it finds
  dead, and in the kernel (Numba 0.65) it removed stores into the block
  buffers.

A NaN of the plan is at the same position as in the generic trace, but its
sign bit can differ. One cause: when both operands of an addition or a
multiplication are NaN, x86 returns the first one, and LLVM can swap the
operands of these operations. A NaN marks a ray that missed a surface, and
only its position matters. The tests of the plan pass
``ignore_nan_sign=True`` for this reason.

Add a step to the plan
~~~~~~~~~~~~~~~~~~~~~~

1. In ``_trace_plan.py``, accept the new type in ``_types()`` with an exact
   type check, and fill its columns in a ``_*_columns`` method of
   ``_Builder``. Return False for each value that the kernel cannot take.
2. In ``_trace_kernel.py``, add the step kind or the columns at the end of
   the tables, with their rows in the layout table of the docstring, and
   add the step as a function with the expressions of the generic code.
3. Extend the domain list on this page. The module docstring of
   ``_trace_plan.py`` refers to it.
4. Add a system with the new step to ``SYSTEMS`` in
   ``tests/test_trace_plan.py``. The tests compare the plan with the
   generic trace, bit for bit, for many ray counts, with and without
   records. Add a test for each new fallback.
5. Run the performance gate (see below). A change to the loop nest
   ``_trace_blocks`` can change how LLVM vectorizes the loops, also for
   systems that do not use the new step. If the gate shows a slower trace, put the new step
   behind a flag of the loop nest, so that ``trace_basic_plan`` has no code
   for it (see "Two kernels"), or in a separate compiled function, as
   ``_propagate_past_last_surface`` does.

Threads
-------

``be.set_trace_threads(n)`` with n > 1 lets the compiled trace plan trace a
bundle of ``_MIN_THREADED_RAYS`` (8192) rays or more on n threads. The
default is one thread. ``_run_kernel`` in ``optiland/surfaces/_trace_plan.py``
divides the rays into parts of whole blocks: about ``_PARTS_PER_THREAD`` (4)
parts for each thread, with at least ``_MIN_PART_BLOCKS`` (8) blocks in a
part. ``_run_parts`` runs the parts: the calling thread and the n - 1
threads of a private pool (``concurrent.futures.ThreadPoolExecutor``) take
the next part from a shared counter until no part is left, so a thread that
the system slows down does not hold back the others. The kernel releases the
GIL (``nogil=True``), so the threads trace at the same time. The intensity
pass of a system that absorbs runs its parts on at most
``_MAX_INTENSITY_THREADS`` (4) threads, from
``_MIN_THREADED_INTENSITY_RAYS`` (65536) rays. Each of its NumPy operations
takes the GIL to start, so with more threads, or with shorter parts, the
threads wait for the GIL. The limits come from timings of the first version
on a CPU with 12 cores.

A trace on n threads gives the bits of a trace on one thread:

- Each kernel call traces the rays ``first`` to ``last - 1``, and writes
  only these entries of each per-ray array and of each row of the exponent,
  clip and record arrays. The final step writes only the entries of its
  range too. The ranges of the parts do not overlap, so there is no data
  race.
- ``first`` is a multiple of the block size, so each block of a part holds
  the rays of a block of a trace on one thread, and runs the same
  operations on them.
- No kernel step combines values of several rays. The one exception is the
  seed summary of an even asphere: a NaN flag and the largest ``abs(t)``.
  The kernel updates it in place, so each part has its own summary, and the
  summary of the trace is the maximum over the parts. A maximum does not
  depend on the order of the parts.
- The intensity pass applies element-wise NumPy operations to parts of the
  bundle. As for the traces in parts, an element-wise NumPy function gives
  the same value for an element at any position in a contiguous float64
  array.

The pool threads run without the context variables of the calling thread:
there is no evaluation epoch and no host-value scope, and NumPy has its
default floating-point error state (``numpy.errstate``). The kernel and the
intensity pass need no epoch and no scope, because the builder evaluates
the materials before the kernel runs. Only the parts in the calling thread
see a changed error state. For example, with ``numpy.seterr(over="raise")``,
an overflow of ``numpy.exp`` in the intensity pass raises in the calling
thread, but gives a ``RuntimeWarning`` in a pool thread.

Several Python threads can trace at the same time. They share the pool, and
each one waits only for its own parts. If a part raises, ``_run_parts``
waits for all parts and then raises the exception, so no thread writes into
the outputs after the trace ends. After a fork, the child makes a new pool,
because the threads of the parent's pool do not exist in the child.

The threads are Python threads around a ``nogil`` kernel, not Numba
``prange``, for three reasons:

- A ``prange`` kernel is a second compiled kernel. Numba compiles the trace
  kernel again for it, which added about 23 s to the first threaded trace
  in a test of the first version.
- The workqueue threading layer of Numba, which is always available, is not
  safe when several Python threads call a parallel kernel at the same time.
- The OpenMP threading layer has known problems with ``fork``.

A pool of Python threads has none of these problems, and the setting does
not depend on ``numba.set_num_threads`` or ``NUMBA_NUM_THREADS``.

The tests in ``tests/test_trace_threads.py`` set ``_MIN_THREADED_RAYS``,
``_MIN_PART_BLOCKS`` and ``_MIN_THREADED_INTENSITY_RAYS`` to 1, so that
small bundles are traced on threads, in parts of one block. They compare 1
and 3 threads bit for bit for all systems of ``tests/test_trace_plan.py``.

Host-value scope (CUDA)
-----------------------

The trace checks some tensor values in Python, with ``bool()`` or
``math.isinf()``. On a CUDA device, each such check copies the value to the
host, and the copy waits until the device has done all queued work (a CUDA
synchronization). A full trace therefore opens a host-value scope
(``optiland/_host_values.py``) around the loop of the generic trace when the
rays are on a CUDA device (``_loop_with_host_copies``). The scope copies the
values of these checks to the host in one device-to-host copy, and the
checks read the copies.

``_host_value_scope`` in ``optiland/surfaces/_trace_paths.py`` collects
the values:

- the rotation angles of each coordinate system and of its reference
  coordinate systems, for ``_needs_rotation`` in
  ``optiland/coordinate_system.py``;
- the radius of each geometry, for ``_is_radius_infinite`` in
  ``optiland/geometries/standard.py``;
- k of each medium with exactly ``HomogeneousPropagation``, for the check
  ``any(k > 0)`` in ``HomogeneousPropagation.propagate``.

The scope copies ``any(k > 0)`` only inside an evaluation epoch and when the
wavelengths do not require gradients, that is when
``BaseMaterial._epoch_key`` gives a key. Only then does the material memo of
the epoch give the trace the same k array again, so k is not evaluated
twice. Otherwise each absorption check still waits. The Newton-Raphson
warning of the Torch path (``_warn_rejected_rays``) also copies its four
counts in one copy, without the scope.

The invariants:

- A check that reads a copy takes the branch that it takes on the tensor,
  so the results and the gradients do not change. float64 holds each
  float32 and float64 value exactly, so a copy has the truth value, the
  sign and the infinity of its tensor.
- ``_needs_rotation`` checks ``requires_grad`` first, so an angle that
  requires a gradient is applied, also at zero, without a host read.
- The copies are taken when the scope opens and are not updated. Code in
  the scope must not change these tensors in place. The Optiland trace does
  not, and a custom geometry, material or surface must not either.
- A value without a copy keeps its own check: ``host`` and ``absorbs``
  return None, and the caller checks the value as before. NumPy arrays, CPU
  tensors, complex tensors, tensors with more than one element (for
  ``host``) and tensors on another device than the first CUDA tensor have
  no copy.
- The scope keeps each copied tensor alive, so no other object can get its
  id while the scope is open. The scope lives in a context variable, so
  other threads do not see it.

To batch a new check:

1. Find the check in the trace: ``bool(x)``, ``float(x)``, ``x.item()``,
   or a backend call such as ``be.any(x)``, on a tensor ``x``.
2. Add ``x`` to the values in ``_host_value_scope``: to ``scalars`` for a
   one-element value, or to a new kind of copy in ``_copy`` for another
   reduction, as ``absorbs`` does for ``any(k > 0)``.
3. In the check, read the copy first (``host(x)``). If it is None, check
   the tensor as before.
4. Add the check to ``test_a_cuda_trace_does_not_wait_in_the_batched_checks``
   in ``tests/test_host_values.py``, and a system that takes both branches
   of the check to the bit tests there.

The tests run without a GPU. They add the CPU to ``_DEVICE_TYPES``, so the
scope copies CPU tensors with the same code. Each test computes a trace or a
gradient with the scope and without it (``_ENABLED = False``) and compares
the bits. The tests do not use the ``set_test_backend`` fixture, because it
switches grad mode on: the wavelengths then require gradients, and the
scope does not copy ``any(k > 0)``. Only
``test_a_cuda_trace_does_not_wait_in_the_batched_checks`` needs a CUDA
device. It finds the source of each CUDA synchronization with
``torch.cuda.set_sync_debug_mode("warn")`` and checks that no
synchronization comes from a batched check.

How to verify a fast path
-------------------------

1. Find the tests of the fast path in the overview table and run them. Run
   them on both backends where both apply.
2. For a new case, write a test that computes the same result with the fast
   path and without it, in one process, and compares each array with
   ``assert_bits_equal``. Include rays that miss a surface or are clipped,
   so that the result has NaN and zero intensity.
3. Make a fault on purpose in the fast path, for example another order of
   two operations, and check that the test fails. Then undo the fault.
4. Run the performance gate (see below) to check that the fast path is
   faster.

Check which path a trace takes
------------------------------

A full trace first calls ``trace_with_plan`` (the compiled trace plan) and, if
it returns False, ``trace_in_parts``. ``optiland/surfaces/_trace_paths.py``
looks up both functions in their modules at each trace, so a spy on a module
attribute shows which path traced the rays. This spy on
``optiland.surfaces._chunked_trace.trace_in_parts`` shows whether a trace
ran in parts of 65536 rays. The Fresnel coatings put the system outside the
domain of the compiled trace plan:

.. code:: python

   import numpy as np

   import optiland.surfaces._chunked_trace as chunked
   from optiland.rays import RealRays
   from optiland.samples.objectives import CookeTriplet

   results = []
   original = chunked.trace_in_parts


   def spy(surfaces, rays, record):
       results.append(original(surfaces, rays, record))
       return results[-1]


   chunked.trace_in_parts = spy
   try:
       n = 200_000
       rays = RealRays(
           np.zeros(n), np.linspace(-2.0, 2.0, n), np.zeros(n),
           np.zeros(n), np.zeros(n), np.ones(n), np.ones(n), np.full(n, 0.55),
       )
       optic = CookeTriplet()
       optic.surfaces.set_fresnel_coatings()
       optic.surfaces.trace(rays)
   finally:
       chunked.trace_in_parts = original
   print(results)  # [True] on Windows: the trace ran in parts of 65536 rays

``False`` means that the generic loop traced the whole bundle. A spy on
``optiland.surfaces._trace_plan.trace_with_plan`` works in the same way: it
gives ``[True]`` for the Cooke triplet without coatings, and ``[False]``
with them. Compare a system with the domain of the plan to find the limit
that it breaks. For a system with an even asphere, a spy on
``optiland.surfaces._trace_plan._floor_applies`` shows whether the kernel
ran and the tolerance floor gave False (``[True]``), or the build stopped
(no call). With ``NUMBA_DISABLE_JIT=1``, the plan always gives
``False``. For ``optic.trace``, the spy also gets the ``FinalPropagation``
as the argument ``final``: after the call, ``final.applied`` is True if the
plan propagated the rays past the image surface. In a test, replace the
module attribute with ``monkeypatch`` instead, for example
``monkeypatch.setattr(trace_plan, "trace_with_plan", spy)``, and switch the
plan off with ``monkeypatch.setattr(trace_plan, "_ENABLED", False)``.

Measuring performance
---------------------

``benchmarks/perf_regression.py`` is the performance gate. It times two git
refs on the same machine and compares the time ratios of its scenarios. Its
module docstring describes how to run it and when it fails.
