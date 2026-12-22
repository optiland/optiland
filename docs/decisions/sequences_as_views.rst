Another Surface Order Is a Set of Views
=======================================

Problem
-------

A ghost image or a reverse trace visits the same surfaces in another order. A
list of the same ``Surface`` objects does not work. A second visit overwrites the
ray data recorded by the first. The material in front of a surface comes from its
neighbor in the original order, so refraction would be wrong.

Decision
--------

A sequence is a list of ``SurfaceView`` objects. A view shares the geometry and
materials of its surface, and owns its recorded rays, its neighbor and its
direction. Views go through the normal trace. There is no second trace loop.

Consequences
------------

- A change to a surface, by hand or by the optimizer, shows in every sequence.
- A change to the trace needs no second change for sequences. An early draft
  copied the loop, and the copy was out of date after the next change to it.
- A view must offer everything that the trace reads from a surface.
- Coatings that depend on the materials on both sides are rebuilt for the view.

Details are in :doc:`/developers_guide/sequences_framework`.

Reconsider when
---------------

Rays must choose their own next surface. That is the task of the
non-sequential engine (:doc:`nonsequential_scene_ir`).
