.. _nsq_validation_report:

NSQ Validation Report
======================

What we check in the non-sequential (NSQ) engine, how, and to what tolerance.
All of these tests are in ``tests/nonsequential/`` and run in CI. If you plan to
use NSQ results in your own work, this page tells you what stands behind them.

Closed-form analytic benchmarks
--------------------------------

Each benchmark traces a scene whose answer is known exactly (or to a
well-defined statistical tolerance) from closed-form physics, independent
of the NSQ engine itself.

.. list-table::
   :header-rows: 1
   :widths: 30 45 25

   * - Benchmark
     - Asserted quantity
     - Module
   * - Point source -> small flat patch
     - Exact inverse-square law, :math:`E = F / (4\pi d^2)`
     - ``test_benchmark_inverse_square.py``
   * - Small Lambertian disc -> parallel plane
     - :math:`\cos^4\theta` off-axis falloff
     - ``test_benchmark_lambertian_cos4.py``
   * - Uncoated plane-parallel window
     - Total transmittance incl. all internal reflections:
       :math:`T = 2n/(n^2+1)`
     - ``test_benchmark_window_transmittance.py``
   * - Single interface, swept incidence angle
     - Unpolarized Fresnel :math:`R_\text{unpol}(\theta)` vs. the analytic
       curve
     - ``test_benchmark_fresnel_sweep.py``
   * - Total internal reflection
     - Sharp cutoff at :math:`\theta_c = \arcsin(n_2/n_1)`
     - ``test_benchmark_tir_critical_angle.py``
   * - Absorbing slab
     - Beer-Lambert :math:`\exp(-4\pi k L/\lambda)`, swept over :math:`k`
       and :math:`L`
     - ``test_benchmark_absorbing_slab.py``
   * - Thin lens
     - Focal spot sharpest near the paraxial thin-lens prediction
     - ``test_benchmark_thin_lens_focus.py``
   * - AR-coated interface
     - Reflectance/transmittance match ``optiland.coatings``
     - ``test_benchmark_ar_coating.py``

**Not covered yet:**

- **Prism at minimum deviation.** Requires a two-plane wedge geometry and a
  minimum-deviation angle search. The single-interface
  Fresnel and TIR benchmarks above already exercise the same underlying
  refraction code a prism would.
- **Integrating sphere.** Requires a detector patch conformal to a curved
  wall (a flat ``IrradianceDetector`` tangent to a sphere does not
  intersect the interior rays correctly) and enough bounce depth /
  Russian-roulette tuning for near-unity-reflectance convergence. The
  underlying mechanism (deterministic per-bounce reflectance loss via
  ``ReflectiveComponent`` + a Lambertian BSDF) is exercised by
  ``test_nsq_coatings.py`` and the roulette invariant tests, just not
  assembled into the full sphere-multiplier benchmark.

Invariants
----------

Checked as properties that must hold across a family of scenes and
settings, rather than against one closed-form number.

.. list-table::
   :header-rows: 1
   :widths: 30 45 25

   * - Invariant
     - Statement
     - Module
   * - Energy closure
     - ``in = detected + absorbed + escaped + lost``, to 1e-9 relative at
       the default (Fresnel) sampling policy; to a looser statistical bound
       under importance biasing or aggressive roulette, where the ledger
       only closes in expectation (see the module docstring)
     - ``test_invariant_energy_closure.py``
   * - Batch invariance
     - Bit-identical results for ``batch_size`` in ``{1, 7, 1024, 16384}``
       on the unsplit path. **Known gap:** bounded splitting does not currently carry this guarantee -- a spawned
       ray's id depends on how many other rays had already split by that
       point, which is itself batch-size dependent. Physics stays unbiased
       (checked statistically) even though the RNG stream is not
       reproduced bit-for-bit.
     - ``test_invariant_batch_independence.py``
   * - Convergence
     - Error shrinks as :math:`N^{-1/2}` over a swept ray count (fitted
       exponent :math:`-0.5 \pm 0.1`)
     - ``test_invariant_convergence_rate.py``
   * - Rigid invariance
     - A global rotation + translation of the entire scene (via a shared
       ``reference_cs``) leaves the detector's own-frame map unchanged
     - ``test_invariant_rigid_transform.py``
   * - Reciprocity
     - Swapping a matched-extent Lambertian source and detector transfers
       the same flux in both directions
     - ``test_invariant_reciprocity.py``
   * - Estimator unbiasedness
     - ``reflect_prob`` in ``{fresnel, 0.25, 0.5, auto}`` converge to the
       same detected flux
     - ``tests/nonsequential/test_nsq_sampling_policy.py``
   * - Splitting agreement
     - ``split_depth`` in ``{0, 1, 2, 3}`` converge to the same answer, with
       variance shrinking as depth increases
     - ``tests/nonsequential/test_nsq_sampling_policy.py``
   * - Sequential agreement
     - NSQ matches Optiland's sequential tracer for singlet/doublet/aspheric
       systems
     - ``tests/nonsequential/test_nsq_sequential_agreement.py``

Gradient validation
--------------------

Finite-difference checks for parameters documented as differentiable.
They cover source ``total_flux``, BSDF reflectance, lens and mirror geometry,
detector ``total_flux``, and:

- ``scatter_fraction``, in ``test_gradient_scatter_fraction.py``
- the Beer-Lambert extinction coefficient ``k``, in ``test_gradient_absorption_k.py``

Two more tests, both in ``test_nsq_geometric_gradients.py``, pin down what is
*not* differentiable:

- *Visibility* gradients are zero. This is a known limitation (see
  :ref:`nsq_limitations_and_roadmap`).
- A parameter that is not on the differentiable list raises an error if you
  give it a tensor that requires gradients. It is never detached silently.

Running the suite
------------------

.. code-block:: bash

   pytest -v tests/nonsequential/validation/
