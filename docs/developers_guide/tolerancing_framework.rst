Tolerancing Framework
=====================

The tolerancing framework changes the parameters of a system by small amounts and measures how much worse it gets. It reuses the
variables and operands of the :doc:`optimization framework <optimization_framework>`.

Core Concepts
-------------

The tolerancing framework is built around the following key components:

- **Variables**: System parameters subject to perturbations, such as surface curvatures, thicknesses, or material indices. These are tied to the same variable definitions used in the optimization framework.

- **Operands**: Metrics used to quantify the system’s performance or deviations due to perturbations. These are also reused from the optimization framework, enabling compatibility with a wide range of analysis metrics.

  ``Tolerancing.add_operand`` uses the same target rules as optimization operands.
  An explicit ``target`` defines an equality objective.
  If ``target``, ``min_val``, and ``max_val`` are all omitted, the current metric value is captured once as the nominal target.
  Supplying ``min_val`` and/or ``max_val`` instead defines an allowed range: the residual is zero inside the range, including its endpoints, and equals the distance to the nearest bound outside it.
  Compensators therefore do not drive an acceptable perturbed value back to nominal merely because it differs from the original value.
  Equality targets and bounds cannot be combined on one operand.

- **Compensators**: Parameters that can be adjusted to minimize the impact of perturbations. Compensators operate by performing an optimization to restore system performance within acceptable limits.

- **Tolerances**: Signed deviations from the nominal design between two limits (``Tolerance``, added with ``Tolerancing.add_tolerance``). Each one binds a *tolerance type* (``ToleranceType``), which knows how to apply a deviation to one property of the optic and how to restore it, and a *distribution* (``Distribution``) used by Monte Carlo analyses.

- **Perturbations**: Defined changes to system parameters (e.g., a shift in lens position or a change in curvature) that simulate real-world manufacturing tolerances or environmental variations. A ``Perturbation`` sets absolute values of an optimization variable.

- **Samplers**: Sources of perturbation values (``ScalarSampler``, ``RangeSampler``, ``DistributionSampler``), used by perturbations during sensitivity analyses or Monte Carlo simulations. These can be customized to model specific manufacturing processes or environmental conditions.

Tolerances and perturbations share one interface, ``BasePerturbation`` (``optiland/tolerancing/base.py``): a ``label``, ``apply()``, ``reset()`` and a ``phase``. The analyses depend on this interface only. Within a trial, ``Tolerancing.ordered_perturbations()`` applies them phase by phase (``Phase.STRUCTURE``, ``MATERIAL``, ``FORM``, ``RIGID_BODY``) and in insertion order within a phase; ``Tolerancing.reset()`` undoes them in reverse order, so that a thickness change applied first does not overwrite a decenter applied later.

Core Classes
------------

The tolerancing framework centers around the following classes:

- **Tolerancing**: This is the core class that orchestrates all tolerancing operations. It manages variables, operands, compensators, and perturbations, providing a unified interface for sensitivity and robustness analyses.

- **SensitivityAnalysis**: This class evaluates the effect of individual perturbations on system performance. It computes the changes in operand values for each perturbation independently to identify critical sensitivities in the design.

- **GradientSensitivityAnalysis** estimates the effect of each independent perturbation at its range endpoints. See :ref:`tolerancing_first_order`.

- **InverseSensitivity**: This class searches, for each tolerance and each side, the largest deviation that keeps chosen operands within an allowed change from their compensated nominal values.

- **AsBuiltMeritBlock**: A residual block for the optimization framework. It turns the tolerances and compensators into the expected square of the as-built RMS wavefront error, from the nominal rays only (see :ref:`tolerancing_as_built`).

- **MonteCarlo**: This class performs stochastic simulations by applying random perturbations to system variables. The results provide insights into the statistical robustness of the design under realistic tolerances. Seeded runs spawn one generator per trial from ``numpy.random.SeedSequence``, which is also what makes a run split over ``workers`` processes equal to a serial run.

Supporting modules: ``tolerancing.registry`` (``ToleranceType`` and ``tolerance_registry``), ``tolerancing.types`` (the built-in types), ``tolerancing.distributions``, ``tolerancing.presets`` (``add_default_tolerances``), ``tolerancing.iso10110_bridge`` and ``tolerancing.compensator`` (``CompensatorOptimizer`` and ``QuickFocusCompensator``). The index and Abbe tolerances wrap the glass in an ``OffsetMaterial`` and the irregularity tolerance wraps the geometry in a ``SagErrorGeometry``, so the nominal objects are never modified.

Workflow
--------

1. **Create a Tolerancing Instance**: Instantiate an empty `Tolerancing` object.
2. **Define Tolerances or Perturbations**: Add tolerances with ``add_tolerance`` (or a table with ``add_default_tolerances``, or a drawing with ``add_tolerances_from_drawing``), or perturbations with a sampler with ``add_perturbation``.
3. **Add Operands and (optionally) Compensators**: Identify which metrics will be evaluated and specify any compensators (e.g., adjusting lens positions or tilts to counteract perturbations).
4. **Run Analysis**: Pass the `Tolerancing` class instance to the `SensitivityAnalysis`, `GradientSensitivityAnalysis`, `InverseSensitivity` or `MonteCarlo` class, depending on the desired type of study, and run the analysis.
5. **Interpret Results**: Use the output to identify sensitive parameters or assess the statistical robustness of the design. Optionally visualize the output using built-in plotting functions, or export the results as a `pandas.DataFrame` for further analysis.

.. tip::
   The user-facing reference is the :doc:`../tolerancing_guide`, and
   :doc:`Tutorial 6d <../examples/Tutorial_6d_Complete_Tolerance_Study>` runs a complete study. See the
   :ref:`learning_guide` for more demonstrations of sensitivity and Monte Carlo analyses.

.. _tolerancing_first_order:

First-order sensitivities
-------------------------

Use ``GradientSensitivityAnalysis`` to estimate the effect of small changes near the
nominal design. Its Jacobian has one row per scalar operand and one column per
independent perturbation, in registration order. A private ``OptimizationProblem``
uses a copy of the optic, unscaled variables and unweighted operand values. The
NumPy evaluator uses central differences where the variable bounds allow them.
The torch evaluator differentiates the same values with autograd.

``get_results()`` reports one row per pair. For example, if a radius of 50 mm
ranges from 49.98 to 50.01 mm, the signed offsets are -0.02 and +0.01 mm.
A sensitivity of -3 mm/mm predicts changes of +0.06 and -0.03 mm respectively.
``view()`` displays the larger magnitude (0.06 mm). Compare cells within a row
when operands have different units.

The range sets the two prediction points. The finite-difference evaluator
chooses its own step independently. Use ``SensitivityAnalysis`` to inspect
curvature, especially near a stationary point where a small slope can hide a
large change. It also supports drawing tolerances and compensation. The gradient
analysis accepts ``add_perturbation`` with ``RangeSampler`` only and leaves sampler
positions unchanged. See :doc:`Tutorial 6a <../examples/Tutorial_6a_Tolerancing_Sensitivity_Analysis>`
for an example.

How to Extend This
------------------

**Scenario:** Add a new kind of tolerance.

Subclass ``ToleranceType`` (``optiland/tolerancing/registry.py``) and register it. The
constructor reads and stores the nominal state; ``apply(delta)`` applies a signed deviation in
``units``; ``reset()`` must restore the nominal state exactly. Set ``phase`` so that the
deviation is applied in the right order, and ``units`` for result tables:

.. code-block:: python

   from optiland.tolerancing import ToleranceType, tolerance_registry
   from optiland.tolerancing.base import Phase


   class WedgeTolerance(ToleranceType):
       """Example: a wedge, in degrees, applied as a tilt of one surface."""

       phase = Phase.RIGID_BODY
       units = "degrees"

       def __init__(self, optic, surface_number: int) -> None:
           super().__init__(optic)
           self.surface_number = surface_number
           ...  # read and store the nominal state

       @property
       def label(self) -> str:
           return f"Wedge S{self.surface_number}"

       def apply(self, delta: float) -> None:
           ...  # apply the deviation to the nominal state

       def reset(self) -> None:
           ...  # restore the nominal state exactly


   tolerance_registry.register("wedge", WedgeTolerance)

``Tolerancing.rebind()`` takes a changed design as the new nominal by running the
constructor again with its original arguments. So the constructor must read the nominal state
from the optic and must not change the optic.

To make the type usable in ``AsBuiltMeritBlock``, also implement ``path_change(path)``: the
change of the optical path of each ray per unit deviation, to first order. ``path`` is a
``RayPath`` (``optiland/tolerancing/ray_path.py``) with the nominal rays and the common
deviations. The wedge above, in degrees, is a rotation about the vertex of its surface:

.. code-block:: python

       def path_change(self, path):
           number = self.surface_number
           axis = path.axis(number, "x", tilt_order=True)
           per_radian = path.rotate(number, number, axis, path.vertex(number))
           return per_radian * math.pi / 180

This is Fermat's principle: to first order the path does not depend on where the ray goes, so
a surface point that moves by :math:`\boldsymbol\delta` changes it by
:math:`(n_1 \mathbf{d}_1 - n_2 \mathbf{d}_2) \cdot \boldsymbol\delta`, with the ray
directions :math:`\mathbf{d}` before and after the surface. Test a new type against traces of
the perturbed lens, as ``tests/tolerancing/test_as_built_merit.py`` does.

The new type is then available as ``Tolerancing.add_tolerance("wedge", 0.01,
surface_number=2)`` and in every analysis. It is placed by ``add_default_tolerances``
only once it has an entry in ``tolerancing.presets.SCOPES``. Built-in types live in
``optiland/tolerancing/types/`` and are registered in ``types/__init__.py``.

**Scenario:** Add a custom perturbation sampling strategy to Optiland.

The ``Perturbation`` class in ``optiland/tolerancing/perturbation.py`` is not subclassed per
perturbation type: instead it wraps an existing optimization ``Variable`` (identified by a
``variable_type`` string, e.g. ``"radius"`` or ``"thickness"``) together with a sampler that
supplies new values. Its ``apply()`` method draws a value from the sampler and calls
``self.variable.update(value)``; ``reset()`` restores the variable's original value.

**Step 1:** To add a new *sampling* strategy, subclass ``BaseSampler`` in
``optiland/tolerancing/perturbation.py`` and implement ``sample()``.
**Step 2:** To perturb a new *kind of parameter*, add or reuse a variable type in the
optimization framework's ``Variable``/``VariableBehavior`` classes (see
:doc:`optimization_framework`); ``Perturbation`` will pick it up automatically via
``variable_type``.
**Step 3:** Register perturbations on a ``Tolerancing`` instance with
``Tolerancing.add_perturbation(variable_type, sampler, **kwargs)``.
**Step 4:** Add tests in ``tests/test_tolerancing/``.

For step-by-step guidance, see :ref:`extension_recipes`.
