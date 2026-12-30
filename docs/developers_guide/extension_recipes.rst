.. _extension_recipes:

Extension Recipes
=================

Step-by-step recipes for the 9 most common Optiland contribution scenarios. Each recipe lists the
file to create, what to subclass, which methods to implement, and where to register.

For the full architecture context behind each recipe, follow the cross-links to the relevant
Developer's Guide section.

.. seealso::
   :doc:`architecture` · :doc:`surface_overview` · :doc:`geometry_overview` ·
   :doc:`interaction_models` · :doc:`analysis_framework` · :doc:`optimization_framework` ·
   :doc:`tolerancing_framework` · :doc:`configurable_backend` · :doc:`visualization_framework` ·
   :doc:`performance_internals`

----

Recipe 1: Add a New Surface Geometry
--------------------------------------

**Scenario:** Add a new parametric surface shape (e.g., a Chebyshev variant, a metasurface sag).

**Step 1:** Create ``optiland/geometries/my_geometry.py``.

**Step 2:** Subclass ``BaseGeometry`` (closed-form) or ``NewtonRaphsonGeometry`` (iterative):

.. code-block:: python

   from __future__ import annotations
   import optiland.backend as be
   from optiland.geometries.base import BaseGeometry

   class MyGeometry(BaseGeometry):
       def distance(self, rays):
           # return propagation distance along ray to surface intersection.
           # Optionally accept a keyword argument ``aperture=None``: when the
           # signature accepts it, the tracer passes the surface's physical
           # aperture so ambiguous intersections (e.g. off-axis conics) can
           # prefer the root on the used region of the surface.
           ...

       def sag(self, x, y):
           # return sag (z deviation from vertex plane) at (x, y)
           ...

       def surface_normal(self, rays):
           # return (nx, ny, nz) unit normal at intersection
           ...

**Step 3:** Implement ``to_dict`` and a ``from_dict`` class method, so that a saved file
loads again. ``BaseGeometry.from_dict`` finds the class by its name and calls its
``from_dict``.

**Step 4:** Export the class in ``optiland/geometries/__init__.py``:

.. code-block:: python

   from .my_geometry import MyGeometry
   __all__ = [..., "MyGeometry"]

**Step 5:** Make it creatable from a ``surface_type`` string:

- ``optiland/surfaces/factories/geometry_configs.py``: add a ``GeometryConfig`` dataclass
  with the accepted arguments and a ``surface_type`` class variable. It registers itself.
- ``optiland/surfaces/factories/geometry_descriptors.py``: add a ``GeometryDescriptor``
  and set it as ``descriptor`` on that dataclass. It names the parameters, the
  coefficients and the start values of the type. The GUI reads all of these from it, so
  the type needs no edit in ``optiland_gui``. Only a new way to store coefficients
  needs an entry in ``optiland_gui/services/coefficient_layouts.py``. A type without a
  descriptor shows a radius, a conic and, if its geometry has them, the grating values
  and the normalization radius.
- ``optiland/surfaces/factories/geometry_factory.py``: add a ``_create_my_geometry``
  function and its ``geometry_mapper`` entry.
- ``optiland/_types.py``: add the string to the surface type literal.

A geometry in a separate package calls ``GeometryFactory.register`` instead (see
``optiland/plugins.py``). Its configuration class can have a ``descriptor`` too.

**Step 6:** Add tests in ``tests/test_geometries/test_my_geometry.py`` using both backends.

**Step 7:** Decide which of these places must know the new type. Each one lists
geometry types itself, so a type that it does not know is missing there.

.. list-table::
   :header-rows: 1
   :widths: 55 45

   * - Place
     - Needed for
   * - ``optiland/fileio/zemax/``, ``codev/``, ``oslo/``
     - Import from and export to these formats
   * - ``optiland/iso10110/_geometry.py``
     - ISO 10110 drawings
   * - ``optiland/visualization/info/lens_info_viewer.py``
     - The lens data table
   * - ``optiland/optimization/variable/radius.py``
     - Only if the type has more than one radius
   * - ``optiland/aberrations/third_order.py``
     - Only if the type adds aspheric terms to the third-order aberrations
   * - ``optiland/surfaces/_trace_plan.py``, ``_chunked_trace.py``,
       ``optiland/backend/numpy_backend/_trace_kernel.py``
     - Only for a fast path, see the note below

.. note::
   The NumPy trace has fast paths that check exact types. A new geometry or
   interaction model, or a subclass of a supported one, is traced by the
   generic code. The result is correct, but large bundles are slower. To
   check which path a trace takes, or to add the type to a fast path, see
   :doc:`performance_internals`.

See :doc:`../examples/Tutorial_8a_Custom_Surface_Types` for a worked example.

----

Recipe 2: Add a New Surface Interaction Model
----------------------------------------------

**Scenario:** Add a custom ray-surface interaction (e.g., a birefringent crystal, a holographic
element with a non-standard diffraction law).

**Step 1:** Create ``optiland/interactions/my_interaction.py``.

**Step 2:** Subclass ``BaseInteractionModel``:

.. code-block:: python

   from __future__ import annotations
   from optiland.interactions.base import BaseInteractionModel

   class MyInteractionModel(BaseInteractionModel):
       def interact_real_rays(self, rays):
           # modify rays.L, rays.M, rays.N, rays.intensity in-place;
           # self.parent_surface gives access to the owning Surface
           ...

       def interact_paraxial_rays(self, rays):
           # modify paraxial ray height and angle
           ...

       def flip(self):
           # flip the interaction model when the surface orientation reverses
           ...

       def scale(self, scale_factor):
           # only if the model holds a length, grating period or phase, see
           # "Scaling a System" in the interaction models guide
           ...

**Step 3:** Register in ``optiland/interactions/__init__.py``.

**Step 4:** Add tests in ``tests/test_interactions/test_my_interaction.py``.

.. note::
   The NumPy trace has fast paths that check exact types. A new geometry or
   interaction model, or a subclass of a supported one, is traced by the
   generic code. The result is correct, but large bundles are slower. To
   check which path a trace takes, or to add the type to a fast path, see
   :doc:`performance_internals`.

See :doc:`interaction_models` for the full interaction-model architecture.

----

Recipe 3: Add a New Geometry (Shortcut Path)
----------------------------------------------

If you only need to define a sag function and let Newton-Raphson handle the intersection:

**Step 1:** Subclass ``NewtonRaphsonGeometry`` from ``optiland/geometries/newton_raphson.py``:

.. code-block:: python

   from optiland.geometries.newton_raphson import NewtonRaphsonGeometry
   import optiland.backend as be

   class MyNRGeometry(NewtonRaphsonGeometry):
       def sag(self, x, y):
           # your sag formula; return be.array of same shape as x
           ...

       def _surface_normal(self, x, y):
           # return (nx, ny, nz) at (x, y), used internally
           ...

**Step 2 onward:** Same as Recipe 1, steps 3-5.

----

Recipe 4: Add a New Analysis Class
------------------------------------

**Scenario:** Add a new optical performance metric (e.g., ghost image intensity, scatter PSF).

**Step 1:** Create ``optiland/analysis/my_analysis.py``.

**Step 2:** Subclass ``BaseAnalysis``:

.. code-block:: python

   from __future__ import annotations
   from optiland.analysis.base import BaseAnalysis

   class MyAnalysis(BaseAnalysis):
       def _generate_data(self):
           # trace rays, compute metric, store results on self
           ...

       def view(self):
           # plot or print results
           ...

**Step 3:** Register in ``optiland/analysis/__init__.py``.

**Step 4:** Add tests in ``tests/test_analysis/test_my_analysis.py``.

See :doc:`analysis_framework` and :doc:`../examples/Tutorial_2c_Aberration_Analyses` for context.

----

Recipe 5: Add a New Optimization Operand
------------------------------------------

**Scenario:** Add a custom merit-function term (e.g., chief-ray angle at a specific surface,
image distortion at a given field).

**Step 1:** Add a new function to ``optiland/optimization/operand/operand.py`` (or one of the
sibling modules such as ``ray.py``, ``aberration.py``, ``paraxial.py``) and register it, either
by adding it to the ``METRIC_DICT`` dict near the top of ``operand.py``, or at runtime via the
``operand_registry`` singleton:

.. code-block:: python

   def my_operand(optic, surface_number, **kwargs):
       # compute and return a scalar value
       ...

   # Register (at runtime, e.g. from a plugin):
   from optiland.optimization.operand.operand import operand_registry
   operand_registry.register("my_operand", my_operand)

**Step 2:** Add tests in ``tests/test_optimization/test_operand.py``.

See :doc:`optimization_framework` and :doc:`../examples/Tutorial_3c_User_Defined_Optimization` for context.

----

Recipe 6: Add a Custom Tolerance Sensitivity Class
----------------------------------------------------

**Scenario:** Model a non-standard manufacturing error (e.g., index inhomogeneity, surface
irregularity described by Zernike coefficients).

**Preferred:** if the error is a deviation from nominal with limits, add a tolerance type:
subclass ``ToleranceType`` in ``optiland/tolerancing/registry.py``, implement ``label``,
``apply(delta)`` and ``reset()``, set ``phase`` and ``units``, and register it with
``tolerance_registry.register(name, cls)``. It is then available through
``Tolerancing.add_tolerance(name, ...)`` and in every analysis. See the example in
:doc:`tolerancing_framework`. The steps below cover the lower-level perturbations.

**Step 1:** Optiland's ``Perturbation`` class (``optiland/tolerancing/perturbation.py``) is not
subclassed per error type: it wraps an existing optimization ``Variable`` (selected by a
``variable_type`` string, e.g. ``"radius"``) and draws new values from a ``sampler``. To model a
new *kind* of randomization, subclass ``BaseSampler`` and implement ``sample()``:

.. code-block:: python

   from optiland.tolerancing.perturbation import BaseSampler

   class MySampler(BaseSampler):
       def __init__(self, magnitude):
           self._magnitude = magnitude

       def sample(self):
           # return the next perturbation value
           ...

If instead you need to perturb a parameter that has no existing optimization variable, add a new
variable type via ``VariableBehavior``/``Variable`` (see :doc:`optimization_framework`); the
tolerancing framework reuses that system directly.

**Step 2:** Register the perturbation on a ``Tolerancing`` instance:
``Tolerancing.add_perturbation(variable_type, sampler, **kwargs)``.

**Step 3:** Add tests in ``tests/test_tolerancing/``.

See :doc:`tolerancing_framework` for the complete workflow.

----

Recipe 7: Add a Backend-Agnostic Utility Function
---------------------------------------------------

**Scenario:** Add a numerical helper that must work with both NumPy and PyTorch tensors.

**Step 1:** Create your utility using only ``optiland.backend`` operations:

.. code-block:: python

   from __future__ import annotations
   import optiland.backend as be

   def my_metric(x, y):
       """Compute something using the active backend."""
       dot_xy = be.sum(x * y)
       norm_x = be.sqrt(be.sum(x * x))
       norm_y = be.sqrt(be.sum(y * y))
       return dot_xy / (norm_x * norm_y)

**Step 2:** If the function requires a backend-specific API (e.g., ``torch.autograd.grad``),
add abstract and concrete implementations to ``AbstractBackend``, ``NumpyBackend``, and
``TorchBackend`` in ``optiland/backend/``.

**Step 3:** Test on both backends using the ``set_test_backend`` fixture from ``tests/conftest.py``
and ``assert_allclose`` from ``tests/utils.py``.

See :doc:`configurable_backend` for the full backend architecture.

----

Recipe 8: Add a New 2D or 3D Renderer
----------------------------------------

**Scenario:** Add a new visualization component (e.g., plot a custom ray bundle, render a
focal-plane heat map, add a new 3D actor).

**For 2D (Matplotlib):**

**Step 1:** Create a component class in ``optiland/visualization/``:

.. code-block:: python

   class MyComponent2D:
       def __init__(self, optic, ax):
           self._optic = optic
           self._ax = ax

       def draw(self):
           # add matplotlib artists to self._ax
           ...

**Step 2:** Integrate with ``OpticViewer`` in ``optiland/visualization/system/optic_viewer.py`` if
the component should appear in the standard ``lens.draw()`` output.

**For 3D (VTK):**

**Step 1:** Create a component class that generates VTK actors:

.. code-block:: python

   import vtk

   class MyActor3D:
       def get_actor(self):
           # return a vtkActor (or vtkAssembly)
           ...

**Step 2:** Integrate with ``OpticViewer3D`` in ``optiland/visualization/system/optic_viewer_3d.py``.

**Step 3:** Add tests in ``tests/test_visualization/``.

See :doc:`visualization_framework` for the full viewer architecture.

----

Recipe 9: Add a Metric for Design Requirements
------------------------------------------------

**Scenario:** Let a :class:`~optiland.design.LensSpec` put a limit on another quantity of a lens.

**Step 1:** Write a function that takes an optic and the options, and returns one ``Sample`` per
field, wavelength or surface that it looked at. Use the existing analysis or operand for the
calculation:

.. code-block:: python

   from optiland.design import Metric, Sample, metric_registry
   from optiland.optimization.operand.operand import operand_registry

   def pupil_diameter(optic):
       value = operand_registry.get("XPD")(optic)
       return [Sample(float(value))]

**Step 2:** Register it. Put the unit in the name if there is one, and list every option with its
default (``REQUIRED`` if it has none):

.. code-block:: python

   metric_registry.register(
       Metric(
           "exit_pupil_mm",
           "mm",
           "Paraxial diameter of the exit pupil.",
           pupil_diameter,
           options={},
           label="Exit pupil diameter",
       )
   )

For a metric that belongs in Optiland, add the entry to ``optiland/design/_metrics.py`` and to the
table in :ref:`design_spec_metrics`.

**Step 3:** Return a NaN sample, with the reason in ``detail``, for anything that cannot be
measured. The report turns it into an ``ERROR``. Never skip such a field: the lens would look
better than it is.

**Step 4:** Add tests in ``tests/design/test_metrics.py``. Compare the value with its source, and
test a lens whose rays fail.

See :doc:`../decisions/requirements_as_data` for the reasons behind these rules.
