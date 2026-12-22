Helpers Keep a Reference to Their Optic
=======================================

Problem
-------

Paraxial, aberration and ray tracing calculations all need the current
surfaces, fields and wavelengths. Written into ``Optic`` they would make it very
large. Written as free functions they would need the whole state as arguments.

Decision
--------

``Paraxial``, ``Aberrations`` and ``RealRayTracer`` are separate classes. Each
belongs to exactly one ``Optic``, stores it once in ``__init__``, and reads the
current state from it. The reference cycle is accepted.

Consequences
------------

- A helper always sees the current state, so nothing has to be synchronized.
- A helper cannot be used without an ``Optic``.
- Python's garbage collector frees the cycle. No code has to break it by hand.
- A new helper of this kind follows the same pattern: one owner, one purpose.

Reconsider when
---------------

A helper needs to serve several optics, or to run without one.
