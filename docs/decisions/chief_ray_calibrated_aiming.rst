Robust Ray Aiming Starts from the Chief Ray
===========================================

Problem
-------

Ray aiming finds the launch of each ray so that it hits its target point on the
aperture stop. In very wide-angle systems the paraxial starting guess is far
off. The earlier robust method deformed the paraxial solution into the real one
in recursive steps. It was slow, and it failed on a 170 degree lens.

Decision
--------

The ``"robust"`` mode works per field, in two stages:

1. **Calibrate.** Solve the chief ray, then four rays at the edge of the stop, then
   37 rays over the stop that start from these five. A polynomial fitted to them,
   the pupil map, gives a starting guess for every other ray.
2. **Correct.** Trace every ray from its guess and correct it until it hits its
   exact target. The map is only a guess and never the answer.

All fields and wavelengths of a call go through both stages together, because the
time of a solve depends on its number of traces and hardly on its number of rays.
A small request skips the fit, which would cost more than it saves.

If the chief ray of a field cannot be solved directly, the aimer walks out from
the axis in field angle, each step starting from the last ones that converged. A
ray that its map does not lead to is followed along the stop from solved rays.

Consequences
------------

- A partial walk is a failure. The launch contains the field angle, so the
  result of an unfinished walk would be a ray of another field that looks valid.
- A ray that cannot reach its target becomes NaN. If no ray of a field converges,
  the aimer raises an error.
- The calibration is kept as plain numbers and carries no gradient. The
  derivative comes from the converged solution (see
  :doc:`/developers_guide/implicit_differentiation`).
- Calibrations are kept between calls as starting guesses. A result can therefore
  depend on earlier calls within the solver tolerance, so resumed traces do not
  use this mode.

Reconsider when
---------------

A real system has rays that no path of regular rays connects to the chief ray.
