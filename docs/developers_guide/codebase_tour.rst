.. _codebase_tour:

A Tour of the Codebase
======================

This page explains how the code works as a whole, in the order in which it is
easiest to learn. Read it before you open a source file. The other pages of
this guide each cover one part in detail, and :doc:`/decisions/index` records
why the main choices were made.

The packages
------------

.. figure:: ../images/package_layers.svg
   :alt: The packages of Optiland in seven layers, from the backend at the bottom to visualization and file formats at the top, with the GUI above them.
   :align: center
   :figwidth: 100%

   The layers of the ``optiland`` package. A module imports only from its own
   layer or from a layer below it.

The layers are a contract that CI checks (``[tool.importlinter]`` in
``pyproject.toml``). The few exceptions listed there are methods that draw, such
as ``Optic.draw``, and they import the viewers from ``visualization``.

Two packages stand apart:

- ``nonsequential`` is a separate ray tracing engine with its own scenes,
  backends and detectors. The sequential engine sends light through an ordered
  list of surfaces, which suits imaging systems. The non-sequential engine lets
  a ray hit any surface in any order, which is what stray light and illumination
  need. No other core package imports it. See :doc:`nonsequential_raytracing`.
- ``optiland_gui`` is a separate top-level package. It uses ``optiland``, and
  ``optiland`` never imports it.

The core idea
-------------

An ``Optic`` (``optic/optic.py``) is one lens system. It holds the surfaces,
the fields, the wavelengths and the aperture. Helpers such as ``Paraxial``,
``Aberrations`` and ``RealRayTracer`` do the calculations, and each keeps a
reference back to its ``Optic``. Almost everything else in the package takes an
``Optic`` as its first argument.

Numerical code uses ``import optiland.backend as be``, which sends each
call to NumPy or PyTorch. The same code therefore runs on both, and with
PyTorch it can give gradients. See :doc:`configurable_backend`.

What a surface is
-----------------

A ``Surface`` (``surfaces/standard_surface.py``) does little itself. It combines
parts that each answer one question:

.. list-table::
   :header-rows: 1
   :widths: 22 38 40

   * - Part
     - Question
     - Base class
   * - Geometry
     - Where does a ray hit, and what is the normal there?
     - ``BaseGeometry`` in ``geometries/base.py``
   * - Material
     - What is the index before and after the surface?
     - ``BaseMaterial`` in ``materials/base.py``
   * - Propagation model
     - How does a ray travel through that material?
     - ``BasePropagationModel`` in ``propagation/base.py``
   * - Interaction model
     - What happens at the surface: refraction, reflection, a phase change, a
       thin lens?
     - ``BaseInteractionModel`` in ``interactions/base.py``
   * - Coating, BSDF (optional, held by the interaction model)
     - How do intensity, polarization and direction change?
     - ``BaseCoating`` in ``coatings.py``, ``BaseBSDF`` in ``scatter.py``
   * - Aperture (optional)
     - Which rays are clipped?
     - ``BaseAperture`` in ``physical_apertures/base.py``

A surface stores only the material behind it. The material in front of it is
the one behind the previous surface, so the two cannot disagree.

To add a new kind of surface you normally write one new part, not a new
``Surface`` class. See :doc:`extension_recipes`.

What a surface type is called, and which parameters it has, stands in its
``GeometryDescriptor`` (``surfaces/factories/geometry_descriptors.py``). The GUI
reads it from there.

What happens when you trace a ray
---------------------------------

.. figure:: ../images/trace_flow.svg
   :alt: Flow of a real ray trace, from Optic.trace through ray generation and aiming to SurfaceGroup, which tries the compiled plan, then a trace in parts, then the generic loop.
   :align: center
   :figwidth: 100%

   A real ray trace. The generic loop at the bottom defines the result. The
   other two paths are faster ways to get the same bits.

1. ``Optic.trace`` calls ``RealRayTracer.trace``
   (``raytrace/real_ray_tracer.py``).
2. ``RayGenerator`` (``rays/ray_generator.py``) builds the rays at the start of
   the system. It asks a ray aimer (``rays/ray_aiming/``) where to point them,
   so that they fill the aperture stop. The modes are ``"paraxial"`` (the
   default), ``"iterative"`` and ``"robust"``.
3. ``SurfaceGroup`` (``surfaces/surface_group.py``) sends the rays through the
   surfaces. The list ``FULL_TRACE`` (``surfaces/_trace_paths.py``) says how.
4. Each surface can record the state of the rays (position, direction,
   intensity and optical path). Analyses and drawings read these records
   afterwards.

**To understand the physics, read only the generic loop.** It calls
``Surface.trace`` for each surface, which moves the rays into the coordinate
system of the surface, finds the intersection, clips, applies the interaction,
moves the rays back and records them.

The other paths exist for speed. ``surfaces/_trace_paths.py`` is the one place
that chooses between them: it lists the paths in the order they are tried, and
the first one that can trace the rays does it.

.. list-table::
   :header-rows: 1
   :widths: 26 40 34

   * - Path
     - Where
     - When it runs
   * - Generic loop, the reference
     - ``Surface.trace``
     - Always valid, on both backends
   * - Compiled plan
     - ``surfaces/_trace_plan.py``, ``backend/numpy_backend/_trace_kernel.py``
     - NumPy with float64, for a fixed list of common types
   * - Trace in parts
     - ``surfaces/_chunked_trace.py``
     - Large NumPy bundles on Windows
   * - Host copies
     - ``_host_values.py``
     - Wraps the generic loop on a CUDA device
   * - Resumed trace
     - ``raytrace/_resume.py``, ``partial_trace.py``, ``snapshot.py``
     - Finite-difference optimization, when a change affects only later
       surfaces

:doc:`performance_internals` gives the exact conditions of each path, and how
to check which one ran.

What sits on top
----------------

- ``wavefront``, ``psf``, ``mtf`` and ``analysis`` trace rays and turn them into
  results. Most analyses are a ``BaseAnalysis`` (``analysis/base.py``):
  ``_generate_data`` computes and ``view`` draws.
- ``optimization`` changes the system and measures it. A *variable* writes one
  value into the ``Optic``, an *operand* reads one number from it, and an
  ``OptimizationProblem`` (``optimization/problem.py``) holds both.
- ``tolerancing`` perturbs a system and reports how much worse it gets.
- ``multiconfig`` handles one design in several configurations, such as a zoom
  lens. ``sequences`` traces the same surfaces in another order, for example for
  ghost images.
- ``fileio`` reads and writes lens files. ``visualization`` draws systems.

The GUI
-------

``MainWindow`` (``optiland_gui/main_window.py``) hosts the panels, and
``PanelManager`` creates and arranges them. Panels do not own the lens. They
talk to ``OptilandConnector`` (``optiland_gui/optiland_connector.py``), which
forwards most calls to the classes in ``optiland_gui/services/``. One of them,
``Document``, owns the current ``Optic``, the undo history and the change
signals.

A change goes one way: a panel calls the connector, a service changes the
``Optic`` and commits it to the document, the connector emits a signal, and all
panels that show that data refresh. Long calculations run in a separate worker
process. To see how a panel is built, read ``AnalysisPages`` and
``AnalysisSettingsForm`` first, then ``AnalysisPanel``, which draws what they say.
See :doc:`gui`.

A reading order
---------------

About two hours. On the first pass, skip every module whose name starts with an
underscore: those are speedups and helpers.

1. ``optiland/surfaces/standard_surface.py``
2. ``optiland/geometries/base.py``
3. ``optiland/interactions/base.py``
4. ``optiland/surfaces/surface_group.py``, from the method ``trace``, then
   ``optiland/surfaces/_trace_paths.py``. That module is the exception to the
   rule above: it holds the generic loop.
5. ``optiland/raytrace/real_ray_tracer.py``
6. ``optiland/analysis/base.py``, then one small analysis such as
   ``optiland/analysis/longitudinal_aberration.py``
7. ``optiland/optimization/problem.py``

Where to go next
----------------

- To add something: :doc:`extension_recipes`.
- To make something faster: :doc:`performance_internals`.
- To know why something is the way it is: :doc:`/decisions/index`.
