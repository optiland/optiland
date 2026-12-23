Design Requirements Are Data, Not a Merit Function
==================================================

Problem
-------

An optimizer needs one number to minimize. A designer needs to know whether a
lens is good enough, and where it is not. A merit function answers the second
question badly: its value depends on the weights, it mixes units, and a good
average can hide one bad field.

Decision
--------

:class:`~optiland.design.LensSpec` holds limits, without weights. Three rules
follow from that:

1. **Judge with the reference analysis.** Each metric uses the most trusted
   calculation that Optiland has, even if it is too slow for an optimizer. The
   MTF of a report comes from ``FFTMTF``.
2. **Report the worst sample, not an average.** The report names the field,
   wavelength and azimuth where the lens is worst.
3. **An unknown is never a pass.** A value that cannot be measured is an
   ``ERROR``, and a lens with an error does not pass.

A metric has one home, its entry in ``metric_registry``: name, unit,
calculation and options. The Python API and the command line read
the same registry and therefore give the same verdict.

The lens is judged as designed. As-built performance is a separate question,
because it needs tolerances that a spec does not hold.

Consequences
------------

- Evaluating a spec is slower than evaluating a merit function.
- A lens can have a low merit value and still fail its spec.
- The saved form has a schema number. An older version of Optiland refuses a
  newer schema instead of ignoring a requirement.

Reconsider when
---------------

Users need trade-offs between requirements, such as "distortion may be larger if
the MTF is higher", that separate limits cannot express.
