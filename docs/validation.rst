.. _validation:

.. meta::
   :description: How Optiland is checked against closed-form optics, an independent high-precision ray trace, published ray traces, Zemax OpticStudio and CODE V.

Validation
==========

Most software tests show that a program agrees with *itself* over time. They
cannot show that the physics is right. This page lists only the checks whose
expected answer comes from **outside** Optiland. They run in CI, on both the
NumPy and PyTorch backends, so a change that breaks agreement fails the build.

.. admonition:: Summary
   :class: tip

   - **Ray tracing** agrees with exact solutions, and with a separate 50-digit
     ray trace, to the limit of double precision. This includes aspheres,
     toroids, biconics, XY polynomials and tilted surfaces, when their
     :ref:`solver tolerance <validation_open>` is tightened. It agrees with
     OpticStudio to the last digit OpticStudio printed.
   - **First-order properties and Seidel sums** agree with closed forms to
     double precision, and with CODE V to its last printed digit.
   - **PSF and MTF** agree with diffraction theory to about 0.2 % of the peak at
     128 samples across the pupil, and the error falls as sampling increases.
     MTF agrees with OpticStudio within 0.01 on three lenses.
   - **Large parts of Optiland are not covered here**, and there are
     :ref:`open items <validation_open>`. Read the
     :ref:`scope <validation_scope>` before you rely on this page.

What counts as evidence
-----------------------

The four kinds of reference are listed from strongest to weakest.

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Kind
     - Why it can be trusted, and its limits
   * - **Closed form**
     - A mathematical result, such as the focus of a paraboloid or the Airy
       pattern. Anyone can check it by hand. It exists only for simple systems.
   * - **Independent calculation**
     - A second ray tracer in 50-digit arithmetic, written for this purpose and
       short enough to read. It handles real lenses. It was written by the same
       project, so a shared misunderstanding is possible. The closed forms and
       published values guard against that.
   * - **Published value**
     - Numbers printed in a handbook or data sheet, by people who had never seen
       Optiland.
   * - **Commercial tool**
     - OpticStudio and CODE V results reported by users in
       `issue #710 <https://github.com/optiland/optiland/issues/710>`_. The
       maintainers have no licence and cannot repeat them. Each was run by one
       person.

Other open-source ray tracers are deliberately not used as references. Agreement
between two unvalidated programs is weak evidence.

Every tolerance has a stated reason: double-precision round-off, the number of
printed digits, or finite pupil sampling. Tolerances are never widened to make a
check pass.

.. _validation_results:

Results
-------

*Largest error* is the largest absolute difference over all compared values and
both backends.

.. include:: validation_tables.inc

Non-sequential ray tracing has its own
:doc:`validation report <gallery/nonsequential/validation_report>`.

Sign conventions
~~~~~~~~~~~~~~~~

OpticStudio reports S1 to S5 and lateral color with the opposite sign to
Optiland. CODE V's signs match Optiland's. In OpticStudio, use the plain *Seidel
Aberration Coefficients* listing, not the *in Waves* listing, which has a
different normalization.

Reported, but not checked automatically
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Issue #710 also has OpticStudio results for the image quality of some of the four
systems. Spot radii agree within 1.5 %, distortion and sagittal field curvature
to about the last printed digit, and Fringe Zernike coefficients within
3 × 10\ :sup:`-5` waves. These were compared once, by hand. Only the Hubble values
are part of the test suite, in ``tests/test_cross_tool_validation.py``.

.. _validation_open:

Open items
----------

The August 2026 report of a Double Gauss polychromatic MTF up to 0.05 away from
OpticStudio is closed. Measured again, the largest difference is 0.005.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Item
     - Status
   * - Gradient-index tracing is less accurate than the rest: about
       1 × 10\ :sup:`-5` mm at the default step size
     - Known cause. The last partial step onto the next surface is a straight
       line, so the error is bounded by the square of ``step_size``, not by its
       fourth power. Use a smaller ``step_size`` in ``GRINPropagation`` if this
       matters to you
   * - Aspheric and freeform surfaces added with ``surfaces.add`` are intersected
       to 1 × 10\ :sup:`-6` mm by default, not to double precision
     - Known cause: the default ``tol`` of these surface types. On the test
       asphere above, optical paths are wrong by up to 6 × 10\ :sup:`-7` mm, about
       0.001 waves. Pass ``tol=1e-10`` to ``surfaces.add`` if this matters to you
   * - Hubble tangential field-curvature shift differs by 0.6 % from OpticStudio
     - Optiland gives -1.6751509 mm and OpticStudio -1.6650954 mm. The 50-digit
       ray trace gives -1.6751509 mm. Why OpticStudio differs is unknown; a
       second OpticStudio run would help
   * - Hubble RMS wavefront error differs by 0.8 % from OpticStudio
     - OpticStudio printed 0.29438 waves. The 50-digit ray trace gives 0.29689
       waves over the obscured pupil, and Optiland approaches that value as
       sampling increases. Without the obscuration it would be 0.29362 waves.
       Why OpticStudio differs is unknown. Its sampling was not reported; a second
       run at higher sampling would help
   * - RMS wavefront error converges slowly with the number of rings, and reads
       several percent high at 32 rings
     - Known cause. The outermost ring of the hexapolar grid has too much weight.
       Increase the number of rings until the value is stable

.. _validation_scope:

Scope and limits
----------------

**Covered:** the quantities in the tables above, for the systems named there.

**Not covered by an outside reference on this page:**

- Chebyshev, Zernike, Forbes, NURBS and grid-sag surfaces
- off-axis PSFs, and polarized or vectorial diffraction
- coatings applied during a ray trace, birefringence and scattering
- radial gradient-index media, and gratings on curved surfaces
- ray aiming, vignetting and apodization
- tolerancing and optimization results
- all catalog glasses except N-BK7

Some of these have tests elsewhere in the repository. Not being listed means *not
compared with an outside reference here*, not *known to be wrong*. If your work
depends on one of them, check it for your own system first.

**Glass data.** Optiland resolves glasses from
`refractiveindex.info <https://refractiveindex.info>`_. The Cooke triplet uses
Hikari SK16, which CODE V's catalog does not carry. The closest CODE V glass
shifts EFL by 4 parts per million, and every Cooke residual in CODE V follows
from that. With a private glass carrying Optiland's exact indices, CODE V
reproduces Optiland's EFL, back focal point, color and rays.

.. _validation_full:

Reproduce it, or add your own
-----------------------------

.. code-block:: bash

   pytest tests/validation/

The references are in ``tests/validation/references.py``, which is not allowed to
import Optiland. To add a check, write a function decorated with ``@case`` in one
of the ``tests/validation/cases_*.py`` files, then regenerate the tables:

.. code-block:: bash

   python -m tests.validation.report

If you have OpticStudio, CODE V or another commercial tool, the most useful
contribution is to repeat a comparison in
`issue #710 <https://github.com/optiland/optiland/issues/710>`_ or fill in a
missing one. The issue has the prescriptions, tool settings, ``.zmx`` files,
further spot, wavefront and Zernike comparisons, and a reporting template.

What comes next
~~~~~~~~~~~~~~~

In order of how much confidence each step would add:

1. Check off-axis PSFs and MTF of real lenses with a direct, high-precision
   diffraction integral.
2. Extend the 50-digit ray trace to Chebyshev, Zernike and Forbes surfaces.
3. Trace polarized rays through coated surfaces and compare with the Fresnel
   equations and thin-film theory.
4. Check radial gradient-index media, whose ray paths are known exactly.
5. Add published designs that print their own ray traces and aberrations.
6. Compare more catalog glasses with manufacturer data sheets.
