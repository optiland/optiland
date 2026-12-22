The Generic Trace Defines the Result
====================================

Problem
-------

The simple trace loop handles every surface type but is slow for common
systems. A faster version adds a second place where the physics is written, and
two versions can disagree.

Decision
--------

The loop over ``Surface.trace`` is the reference. A fast path may replace it only
in a stated domain, and only if every number has the same bits. Outside its
domain a fast path steps aside, and the reference runs.

For the compiled trace plan the domain is, in short: real rays, the NumPy
backend with float64, and a fixed list of exact surface, geometry and aperture
types without coatings. Types are compared exactly, because a subclass can add a
step that the kernel does not know.

Consequences
------------

- To learn or change the physics, read the reference only.
- A change to an expression in the reference fails the equivalence tests until
  the fast path makes the same change.
- "Close enough" is not accepted. That rules out some optimizations.
- A new fast path needs a benchmark, an equivalence test, and an entry in
  :doc:`/developers_guide/performance_internals`, which holds the full domains.

Reconsider when
---------------

A much faster method cannot give identical bits. It should then be a separate
mode that the user selects, not a silent replacement.
