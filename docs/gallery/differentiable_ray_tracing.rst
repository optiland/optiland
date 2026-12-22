.. _gallery_drt:

Differentiable Ray Tracing
==========================

With the PyTorch backend, every ray trace is differentiable: you can get the gradient of any
result with respect to any lens parameter, and use it for optimization or sensitivity
analysis. New to this? Start with
:doc:`Tutorial 7a <../examples/Tutorial_7a_Differentiable_Ray_Tracing_Hello_World>`.

.. nbgallery::
    differentiable_ray_tracing/basic_pytorch_backend
    differentiable_ray_tracing/gradient_calculation
    differentiable_ray_tracing/simple_optimization
    differentiable_ray_tracing/solution_space_visualization
