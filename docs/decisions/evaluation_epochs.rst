Caching Only Inside an Evaluation Epoch
=======================================

Problem
-------

One evaluation of a design asks for the same refractive indices and paraxial
values many times. An ordinary cache must detect every change to the system, and
the check can cost as much as the calculation. A missed change gives a wrong
result without an error.

Decision
--------

Results that depend on the state of the system are cached only inside an
*evaluation epoch* (``optiland/_epoch.py``): a short period in which the system
must not change.
Optimizer evaluations and ``RealRayTracer`` open one, a direct
``SurfaceGroup.trace`` opens one for larger bundles, and a nested call reuses the
epoch that is already open. When the epoch ends, its cache is gone.

Consequences
------------

- The cache needs no rules for invalidation.
- Code that runs inside an epoch must not change the system. With
  ``OPTILAND_EPOCH_CHECK=1`` the system is compared at the start and at the end,
  and a difference raises an error.
- Users never open an epoch themselves.
- An epoch belongs to one thread, so GUI threads do not share caches.

Details are in :doc:`/developers_guide/performance_internals`.

Reconsider when
---------------

Systems become immutable. Values could then be cached for as long as the system
exists.
