# Optimization

Every snippet in this file runs in order, top to bottom.

An `OptimizationProblem` holds **variables** (what may change), **operands**
(what to hit or minimize) and optionally **constraints**. The merit is
`sum((effective_weight * (value - target)) ** 2)`.

## Variables

```python
import copy

from optiland.optimization import OptimizationProblem
from optiland.samples.objectives import CookeTriplet

lens = CookeTriplet()
start = copy.deepcopy(lens)  # optimization edits `lens` in place

problem = OptimizationProblem()
for k in range(1, 7):
    problem.add_variable(lens, "radius", surface_number=k)
problem.add_variable(lens, "thickness", surface_number=6, min_val=10.0, max_val=60.0)
```

Variable types include `"radius"`, `"reciprocal_radius"`, `"thickness"`,
`"conic"`, `"asphere_coeff"` (with `coeff_number=`), `"index"`,
`"material"` (categorical, for glass choice), `"tilt"`, `"decenter"`, and
freeform coefficients.

Bounds (`min_val`, `max_val`) are optional for local optimizers and
required by most global ones.

## Operands

`input_data` always includes the optic. Operand names are strings.

```python
problem.add_operand(
    operand_type="f2", target=50.0, weight=10.0, input_data={"optic": lens}
)
problem.add_operand(
    operand_type="rms_spot_size",
    target=0.0,
    weight=1.0,
    input_data={
        "optic": lens,
        "surface_number": -1,
        "Hx": 0,
        "Hy": 1,
        "wavelength": 0.5876,
        "distribution": "hexapolar",
        "num_rays": 5,
    },
)
```

An operand with `min_val` / `max_val` instead of `target` is a one-sided
penalty. Common operands: `"f2"`, `"f2_range"`, `"EPD"`, `"XPL"`,
`"magnification"`, `"total_track"`, `"rms_spot_size"`, `"rms_wavefront"`,
`"OPD_difference"`, `"mtf"`, `"distortion"`, `"real_x_intercept"`, `"real_y_intercept"`,
`"seidel"`, `"SC"`, `"TAchC"`, `"center_thickness"`, `"edge_thickness"`,
`"clearance"`, and more.

List every registered operand with
`sorted(optiland.optimization.operand.operand_registry)`, and read
an operand's arguments from its function in
`optiland/optimization/operand/`.

## Default merit and physical constraints

Instead of hand-built spot operands, one call adds a spot (or wavefront)
merit over all fields and wavelengths:

```python
problem.add_default_merit(lens, kind="spot", rings=3, arms=6)
problem.add_physical_constraints(
    lens, min_center_glass=2.0, min_edge_glass=1.0, min_center_air=0.5
)
problem.info()
```

Hard constraints (`add_constraint`, `add_physical_constraints` with the
default `mode="constraint"`) are only enforced by the native `"dls"` method.

## Running

`minimize()` is the recommended entry point. `"auto"` picks the native damped
least squares (`"dls"`).

```python
from optiland.optimization import minimize

result = minimize(problem, "dls", maxiter=200)
print(result.stop_reason, result.fun)
print("EFL after:", lens.paraxial.f2())
```

- The optic holds the best design on return. Restore with the deep copy if
  needed.
- `maxiter` counts residual evaluations (Jacobian columns included), not
  iterations.
- Unknown options raise `ConfigurationError`.
- A failed ray trace in a trial design gives `NaN` residuals; `"dls"`
  rejects that step. The *starting* design must trace.
- Other methods: SciPy names (`"l-bfgs-b"`, `"slsqp"`, …),
  `"least_squares"`, and `"adam"` / `"sgd"` on the PyTorch backend.
- Global search: `DualAnnealing`, `DifferentialEvolution`, `BasinHopping`,
  `SHGO`, `ParticleSwarm` (classes in `optiland.optimization`; call
  `.optimize()`; every variable needs bounds).
- Glass selection: `GlassExpert`.

After optimizing, re-run `check_system`, redraw the lens and check edge
thicknesses before reporting a design.

More: https://docs.optiland.org/optimization_guide.html and
https://docs.optiland.org/optimization_merit_constraints.html
