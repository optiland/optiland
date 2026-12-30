.. _gallery_optimization:

Optimization
============

Which optimizer to use, and how to run and cancel it, is explained in the
:doc:`../optimization_guide`. One-call merit functions and hard constraints are in
:doc:`../optimization_merit_constraints`.

Local Optimization
------------------

.. nbgallery::
    optimization/rms_spot_size
    optimization/merit_sensitivity
    optimization/wavefront_error
    optimization/asphere
    optimization/freeform
    optimization/beam_expander
    optimization/orthogonal_descent
    optimization/as_built

Constraints, Pickups and Scaling
--------------------------------

.. nbgallery::
    optimization/constrained
    optimization/bounded_operands
    optimization/pickups
    optimization/custom_scaler
    optimization/reciprocal_radii_optimization
    optimization/undo

Global and Glass Optimization
-----------------------------

A local optimizer stops in the nearest minimum. These methods search more widely, at the
cost of many more evaluations.

.. nbgallery::
    optimization/global
    optimization/basin_hopping
    optimization/shgo
    optimization/particle_swarm_optimization
    optimization/iterated_local_search
    optimization/multi_start
    optimization/glass_expert_example

PyTorch Optimization
--------------------

These notebooks use the gradients of the ray trace itself, computed by PyTorch's autograd.

.. nbgallery::
    optimization/torch_rms_spot_size
    optimization/torch_constrained
    optimization/torch_module_rms_spot
    optimization/torch_module_custom_objective