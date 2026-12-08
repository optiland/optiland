# Tolerancing

Every snippet in this file runs in order, top to bottom.

A `Tolerancing` object holds the optic, **operands** (metrics to watch),
**tolerances** (allowed deviations from nominal) and optional
**compensators** (parameters re-optimized for each trial, such as focus).

## Setting up

```python
from optiland.samples.objectives import CookeTriplet
from optiland.tolerancing import Tolerancing

lens = CookeTriplet()
tol = Tolerancing(lens)

tol.add_operand(
    "rms_spot_size",
    input_data={
        "optic": lens,
        "surface_number": -1,
        "Hx": 0,
        "Hy": 0,
        "wavelength": 0.55,
        "num_rays": 5,
    },
)
tol.add_operand("f2", input_data={"optic": lens})
```

An operand without `target` or bounds records its nominal value as the
target.

## Tolerances

`add_tolerance(type, limit)` adds a symmetric ±limit around nominal
(`minus=` and `plus=` for asymmetric ones). Types: `"radius"`, `"fringes"`,
`"irregularity"`, `"conic"`, `"thickness"`, `"surface_decenter"`,
`"surface_tilt"`, `"element_decenter"`, `"element_tilt"`, `"element_roll"`,
`"index"`, `"abbe"`.

```python
tol.add_tolerance("thickness", 0.05, surface_number=1)
tol.add_tolerance("surface_tilt", 0.02, surface_number=1, axis="x")  # degrees
tol.add_tolerance("index", 0.001, surface_number=1)

# One table applied to every matching surface or gap
tol.add_default_tolerances({"fringes": 2, "thickness": 0.05, "surface_tilt": 0.02})
```

Optiland ships no grade tables; use the user's or vendor's values.

## Compensators

```python
tol.add_compensator("thickness", surface_number=6)  # back focus
```

## Sensitivity and inverse sensitivity

`SensitivityAnalysis` scans perturbations added with `add_perturbation`
and a sampler; see
https://www.optiland.org/docs/gallery/tolerancing/sensitivity.html.
`InverseSensitivity` finds the tolerance that produces a given change in an
operand.

## Monte Carlo

```python
from optiland.tolerancing.monte_carlo import MonteCarlo

mc = MonteCarlo(tol)
mc.run(num_iterations=20, seed=1)
df = mc.get_results()  # pandas DataFrame, one row per trial
print(df.describe())
```

`run(..., workers=N)` runs trials in `N` processes (NumPy backend,
tolerances only). On Windows and macOS, call it under
`if __name__ == "__main__":`. Plots: `mc.view_histogram()`,
`mc.view_cdf()`, `mc.view_heatmap()`.

## ISO 10110 drawings

`optiland.iso10110.DrawingSpec` and `ISO10110Report` produce fabrication
drawings (PDF, DXF). `tol.add_tolerances_from_drawing(spec)` turns a drawing's
tolerances into tolerances for analysis. See
https://www.optiland.org/docs/examples/Tutorial_11a_ISO_10110_Drawings.html.
