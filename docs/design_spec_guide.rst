.. _design_spec_guide:

.. meta::
   :description: State what a lens must achieve as an Optiland LensSpec, evaluate any lens against it, and read the margins of the report.

Design Requirements Guide
=========================

:class:`optiland.design.LensSpec` states what a lens must achieve, and
:meth:`~optiland.design.LensSpec.evaluate` says whether a lens achieves it. A
merit function drives an optimizer with weights. A spec gives a verdict: each
requirement passes or fails, with its margin and the place where the lens is
worst.

A spec works with any lens that images an object at infinity, however it was
made. The one exception is a system with an odd number of mirrors, whose focal
length is negative in Optiland's sign convention. It is plain data, so it can be
saved next to the lens and checked again after every change. The spec features
are *experimental*: names may still change in a minor release.

:doc:`Tutorial 1g <examples/Tutorial_1g_From_Spec_to_Verified_Lens>` goes through
the whole workflow with one lens.

Write a spec
------------

.. code-block:: python

   from optiland.design import LensSpec

   spec = LensSpec(efl=50, fno=5, hfov=20, max_ttl=65, min_bfd=40)
   spec.require("rms_spot_um", max=20)
   spec.require("max_distortion_pct", max=0.5)
   spec.require("mtf", min=0.3, frequency=50)

The constructor takes the first-order requirements: focal length in mm,
F-number, half field of view in degrees, and optionally the longest total track
and the shortest back focal distance in mm. The focal length may differ from
its target by 1 % and the F-number by 2 %. Change that with ``efl_tol`` and
``fno_tol``. Set ``min_bfd=0`` if you want nothing more than a real image: a
lens whose image lies in front of its last surface then fails.

:meth:`~optiland.design.LensSpec.require` adds everything else. Give ``min``,
``max`` or both, in the unit of the metric. A misspelled metric or option
raises an error at once.

Evaluate a lens
---------------

.. code-block:: python

   from optiland.samples.objectives import CookeTriplet

   lens = CookeTriplet()
   report = spec.evaluate(lens)
   print(report)

.. code-block:: text

   The lens does not meet the spec (7 pass, 1 fail)
   +------------------------------+-----------------+-----------+----------+-------------------------------------+----------+
   | Requirement                  |           Limit |     Value |   Margin | Worst at                            | Status   |
   +==============================+=================+===========+==========+=====================================+==========+
   | Focal length                 | 49.5 to 50.5 mm |     50 mm |  +0.5 mm | -                                   | PASS     |
   | F-number                     |      4.9 to 5.1 |         5 |     +0.1 | -                                   | PASS     |
   | Half field of view           | at least 20 deg |    20 deg |    0 deg | field (0, 1), 0.55 um               | PASS     |
   | Total track length           |   at most 65 mm |  60.18 mm | +4.82 mm | -                                   | PASS     |
   | Back focal distance          |  at least 40 mm |  42.21 mm | +2.21 mm | -                                   | PASS     |
   | RMS spot radius              |   at most 20 um |  16.79 um | +3.21 um | field (0, 0.7), 0.55 um             | PASS     |
   | Maximum distortion           |   at most 0.5 % | 0.06202 % | +0.438 % | field (0, 1), 0.55 um               | PASS     |
   | MTF at 50 cycles/mm, 0.55 um |    at least 0.3 |   0.06031 |    -0.24 | field (0, 0.7), 0.55 um, tangential | FAIL     |
   +------------------------------+-----------------+-----------+----------+-------------------------------------+----------+
   Evaluated at fields (Hx, Hy) (0, 0), (0, 0.7), (0, 1) and wavelengths 0.48, 0.55, 0.65 um.

The lens is not changed. It is judged at its own fields and wavelengths, so
define the fields that matter to you before you evaluate. The half field of
view is a requirement of its own: a lens evaluated at a smaller field than you
asked for does not pass.

Each row shows the worst value over all fields that the metric looks at, and
over tangential and sagittal for the MTF. The margin is the distance to the
nearest limit. It is negative if the limit is violated. In a notebook, the
report is shown as a table with colors.

There are three results:

* ``PASS``: the limit is met.
* ``FAIL``: the limit is violated.
* ``ERROR``: the value could not be measured, for example because rays of a
  field fail to trace, or because the image is too blurred to calculate an MTF.
  A lens with an ``ERROR`` does not pass. The line below the table gives the
  reason.

Use the report in code
----------------------

.. code-block:: python

   report.passed             # True if every requirement passes
   report.worst              # the requirement to work on first
   report[-1].margin         # one result, in the order of the table
   report.summary()          # a pandas DataFrame
   report.to_dict()          # JSON-serializable data

Requirements have different units, so ``worst`` compares relative margins: the
margin divided by the limit, or by half the width of a range.

Save a spec, and check it from the command line
-----------------------------------------------

.. code-block:: python

   from optiland.fileio import save_optiland_file

   spec.save("spec.json")
   spec = LensSpec.load("spec.json")
   save_optiland_file(lens, "triplet.json")

.. code-block:: bash

   python -m optiland evaluate triplet.json spec.json

The exit code is 0 only if the lens passes, so a repository of lenses can be
checked in continuous integration. See :doc:`command_line`.

.. _design_spec_explore:

Find a lens that meets the spec
-------------------------------

:func:`~optiland.design.explore` optimizes several starting lenses for the spec
and ranks the results:

.. code-block:: python

   from optiland.design import ExploreOptions, explore

   relaxed = LensSpec(efl=50, fno=5, hfov=20, max_ttl=65, min_bfd=40)
   relaxed.require("rms_spot_um", max=18).require("mtf", min=0.25, frequency=30)

   found = explore(relaxed, ExploreOptions(maxiter=60), starts=[lens])
   found.passed              # True if the best lens meets the spec
   found.summary()           # one row per candidate, best first
   found.best.report         # what the best lens meets and misses
   better = found.best.optic

Without ``starts``, the starting lenses come from
:func:`~optiland.design.starting_points`, which needs the optional protolens
package (``pip install "optiland[design]"``).

Each start is first optimized for a small spot, then for the requirements. The
radii and gaps change; the glasses do not. The aperture and the fields of a lens
in ``starts`` stay as they are, so they must already suit the spec.

**Often nothing passes.** This search is young. It works well when a start is
already close to the spec. From generated starts it seldom meets a demanding
spec. In one trial we asked for f = 50 mm, a half field of 10°, an MTF of 0.3 at
50 cycles/mm and at most 1 % distortion, with four generated lenses each at
F/2.8, F/4 and F/8. Two of the twelve passed, both at F/4. If nothing passes, the
result has ``passed=False``, and the report of the best lens names what is
missing. Use it as a starting point for your own work, not as a verdict that the
spec is impossible.

Set ``max_ttl`` when you let ``explore`` generate the starts. Without it, one
generated lens in that trial was over 1.5 m long.

To run an optimization of your own on the same goals, use
:meth:`LensSpec.problem() <optiland.design.LensSpec.problem>` with
:func:`~optiland.optimization.minimize`, or pass the method as the problem
builder of :func:`~optiland.optimization.multi_start`:

.. code-block:: python

   from optiland.optimization import minimize

   minimize(relaxed.problem(lens), maxiter=20)
   print(relaxed.evaluate(lens).passed)

.. _design_spec_as_built:

Estimate the yield
------------------

A spec judges the lens as designed. :func:`~optiland.design.as_built` applies
tolerances to it and estimates how many built lenses would still pass:

.. code-block:: python

   from optiland.design import as_built
   from optiland.tolerancing import Tolerancing

   tolerancing = Tolerancing(better)
   for surface in range(1, 7):
       tolerancing.add_tolerance("fringes", 2, surface_number=surface)
   built = as_built(relaxed, tolerancing, num_trials=200, seed=0)
   print(built)

The report gives the yield with its 95 % interval, the yield of each
requirement, and the spread of each value. It also lists the requirements that
it cannot test, such as the relative illumination. In a lens whose apertures clip
rays, the RMS spot radius of the yield also counts the clipped rays, so it is
larger than in the report on the lens.

**Choose the compensator with care.** The focus of a real lens is usually set
after assembly, and without a compensator the yield is too low. The
``"quick_focus"`` compensator is fast, but it finds the best focus of one field
only. If the best compromise over the field lies elsewhere, as in most lenses
with field curvature, it moves even a perfect lens away from its best focus, and
the yield is again too low. Test this first: a run with very small tolerances
must give a yield of 100 %. If it does not, use an optimizer compensator on the
last gap. See the :doc:`tolerancing_guide`.

.. _design_spec_metrics:

Metrics
-------

The unit is part of the name. ``wavelength`` is ``"primary"`` by default. With
``"all"``, every wavelength must pass on its own.

.. list-table::
   :header-rows: 1
   :widths: 24 8 42 26

   * - Metric
     - Unit
     - What it measures
     - Options
   * - ``efl_mm``
     - mm
     - Effective focal length.
     - -
   * - ``fno``
     - -
     - Image-space F-number of the unclipped aperture.
     - -
   * - ``hfov_deg``
     - deg
     - Object-space angle of the chief ray at the largest field, for an object at infinity.
     - -
   * - ``ttl_mm``
     - mm
     - Track length, first optical surface to image.
     - -
   * - ``bfd_mm``
     - mm
     - Last gap before the image.
     - -
   * - ``rms_spot_um``
     - um
     - RMS spot radius of the rays that reach the image, at every field.
     - ``wavelength="primary"``, ``num_rings=6``
   * - ``rms_wfe_waves``
     - waves
     - RMS wavefront error at every field, against a sphere around the chief ray.
     - ``wavelength="primary"``, ``num_rays=6``
   * - ``mtf``
     - -
     - Monochromatic FFT MTF at one frequency in cycles/mm, tangential and sagittal, at every field.
     - ``frequency`` (required), ``wavelength="primary"``, ``num_rays=128``
   * - ``max_distortion_pct``
     - %
     - Largest absolute distortion for fields along +y.
     - ``wavelength="primary"``, ``num_points=32``
   * - ``min_relative_illumination``
     - -
     - Smallest relative illumination for fields along +y.
     - ``num_fields=16``
   * - ``lateral_color_um``
     - um
     - Largest chief-ray height spread between wavelengths, for fields along +y.
     - ``num_points=16``
   * - ``min_center_thickness_mm``
     - mm
     - Center thickness of each glass gap.
     - -
   * - ``min_edge_thickness_mm``
     - mm
     - Edge thickness of each glass gap.
     - -

To add a metric of your own, see :doc:`developers_guide/extension_recipes`.

What the numbers mean
---------------------

**MTF is monochromatic.** It is computed with the FFT method at one wavelength
at a time, and the report names that wavelength. A lens that passes at the
primary wavelength can still have a poor polychromatic MTF. Add a limit on
``lateral_color_um``, or use ``wavelength="all"`` to catch a wavelength that is
out of focus.

**Metrics can look at different fields.** Spot size, wavefront error and MTF
use the fields of the lens. Distortion, relative illumination and lateral color
sample the field along +y, up to the largest field.

**Vignetting is not an error.** Rays that an aperture clips carry no light and
are left out. Rays that fail to trace, through total internal reflection or a
missed surface, make the result an ``ERROR``. The F-number does not know about
clipped rays, so a spec should also limit ``min_relative_illumination`` if the
lens has apertures that clip.

**Tangential and sagittal** depend on the field. For a field along x or y the
report uses these names. For a field on a diagonal it says ``along y`` and
``along x``, the image directions of the two frequencies.

**Lateral color** needs a lens with at least two wavelengths; with one, the
result is an ``ERROR``.

**Precision.** PyTorch computes in float32 by default. Wavefront error, MTF and
distortion can then be wrong for a lens with long paths, and the report says
so. For a verdict you can rely on, call ``be.set_precision("float64")`` and
build the lens again.

**What a spec does not cover.** The lens is judged as designed. A pass says
nothing about manufacturing errors; use :ref:`as_built() <design_spec_as_built>`
for them.
