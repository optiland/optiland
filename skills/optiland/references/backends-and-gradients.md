# Backends and gradients

Every snippet in this file runs in order, top to bottom.

Optiland computes with NumPy by default. The PyTorch backend gives autograd
gradients of any metric with respect to lens parameters, and GPU execution.
PyTorch is an optional dependency: `pip install optiland[torch]`.

## Switching backends

Set the backend **before** building the optic. Parameters created under one
backend stay arrays of that backend.

```python
import optiland.backend as be

print(be.list_available_backends())  # e.g. ['numpy', 'torch']
```

```python
be.set_backend("torch")
be.set_device("cpu")  # or "cuda"
be.set_precision("float64")  # "float32" is faster, less accurate
be.grad_mode.enable()
```

## Writing backend-agnostic code

Use `be` functions (`be.sqrt`, `be.sum`, `be.array`, `be.linspace`, …)
instead of `numpy` or `torch` directly for math on Optiland arrays; they
dispatch to the active backend.

## Gradients of a metric

```python
from optiland.analysis import SpotDiagram
from optiland.samples.objectives import CookeTriplet

lens = CookeTriplet()

# Make surface 1's radius a leaf tensor that requires gradients
surface = lens.surfaces.surfaces[1]
radius = surface.geometry.radius.clone().detach().requires_grad_(True)
surface.geometry.radius = radius

rms = SpotDiagram(lens).rms_spot_radius()[0][0]
rms.backward()
print("d(RMS spot)/d(R1):", radius.grad.item())
```

For gradient-based optimization of a whole design, use
`minimize(problem, "adam")` on the torch backend, or wrap the lens in a
PyTorch module:
https://www.optiland.org/docs/examples/Tutorial_7b_Differentiable_Lens_Optimization.html.

## Back to NumPy

```python
be.set_backend("numpy")
```

Speed: most performance work targets the NumPy backend. For large NumPy
traces (8192 rays or more), `be.set_trace_threads(n)` parallelizes the
compiled trace.
