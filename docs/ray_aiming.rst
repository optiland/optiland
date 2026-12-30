.. _ray_aiming_guide:

Why does my lens need ray aiming?
=================================

**In one line:** in a wide, fast or tilted lens, the rays that Optiland launches
by default may miss the aperture stop, and every result computed from them is
then wrong. One call fixes it:

.. code-block:: python

   lens.ray_tracer.set_aiming("robust")

----

The stop and pupil aberration
-----------------------------

The **aperture stop** is the surface that limits the beam. Normalized pupil
coordinates ``(Px, Py)`` describe a point on it: ``(0, 0)`` is the chief ray
through its center and ``(0, 1)`` is the marginal ray at its rim.

A ray starts at the object, so Optiland has to work out where to launch it in
order to reach that point. The default, ``"paraxial"``, aims at the entrance
pupil of first-order optics: a flat image of the stop, at one place for all
fields. A real lens images its stop with aberrations. Off axis, the true pupil
moves, tilts and changes shape. This is **pupil aberration**, and it grows with
field angle, aperture and asymmetry.

Which lenses need it
--------------------

* Wide-angle and fisheye lenses.
* Fast lenses (small F-number or high numerical aperture).
* Tilted, decentred and folded systems.
* Lenses whose stop sits deep inside, behind strongly curved elements.

A slow lens with a small field usually traces correctly with paraxial aiming.

The symptom
-----------

The figure shows the full field of the ``WideAngle100FOV`` sample, seen on its
stop. The circle is the stop. With paraxial aiming the rays land far below it:
they trace without error, but they are not the beam that the lens passes. With
robust aiming they fill the stop.

.. figure:: images/ray_aiming_stop.png
   :alt: Ray positions on the stop with paraxial and with robust ray aiming
   :align: center

   Positions on the stop of 127 rays at full field, in units of the stop radius.
   Made by ``docs/_scripts/generate_ray_aiming_figure.py``.

Other signs are rays that disappear in a layout drawing, spot diagrams that are
empty or shaped unlike the pupil, and results that change abruptly with field.

The warning
~~~~~~~~~~~

You do not have to find this yourself. Analyses (including wavefront, PSF and
MTF) and layout drawings check a paraxially aimed lens. They issue a
``RayAimingWarning`` if the chief ray or an edge ray of a field misses its point
on the stop by more than 20% of the stop radius, or does not reach the stop. The
warning is given once until the lens changes. Plain ray traces, optimization and
tolerancing do not issue it.

With robust aiming the same warning class reports rays that are lost (see
below).

To filter it:

.. code-block:: python

   import warnings

   from optiland.rays.ray_aiming import RayAimingWarning

   warnings.filterwarnings("ignore", category=RayAimingWarning)

Turning it on
-------------

In Python:

.. code-block:: python

   lens.ray_tracer.set_aiming("robust")    # aim at the real stop
   lens.ray_tracer.set_aiming("paraxial")  # the default

The setting is saved with the lens file. The older ``"iterative"`` mode still
works as before, but it is legacy: use ``"robust"``.

In the GUI, open **System Properties**, then **Aperture**, and switch on
**Fill the real stop (ray aiming)**. The line under the switch says whether the
stop is filled and how many rays are lost.

NaN rays
--------

A ray that cannot be aimed comes back as NaN, and the other rays are not
affected. There are two reasons:

* **Unreachable:** no launch reaches that point of the stop, because of total
  internal reflection, a missed surface or a fold of the pupil. Such rays are
  treated as vignetted.
* **Not converged:** the solver gave up. Please report the lens.

If no ray of a field can be solved, a ``ValueError`` is raised instead.

Reading ``last_report``
~~~~~~~~~~~~~~~~~~~~~~~

After a trace with robust aiming, the aimer holds a report of its last call:

.. code-block:: python

   report = lens.ray_tracer.ray_generator.aimer.last_report

   print(report)                    # one-line summary
   report.num_converged, report.num_rays
   report.num_unreachable
   report.num_not_converged
   for field in report.field_reports:
       print(field.Hx, field.Hy, field.num_unreachable)

The report covers only the most recent aiming call, so read it right after the
trace you care about.

----

**See also:** the :doc:`ray aiming notebook <gallery/miscellaneous/ray_aiming>`
and :ref:`ray_overview` in the developer guide.
