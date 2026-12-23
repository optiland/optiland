---
name: optiland
description: Design, analyze, optimize and tolerance optical systems in Python with Optiland. Use when the user asks to build a lens or mirror system, compute first-order properties (EFL, f/#, pupils), aberrations, spot diagrams, wavefront, PSF or MTF, optimize or tolerance a design, import Zemax/CODE V/OSLO files, run non-sequential (illumination, stray-light) traces, or get gradients of optical metrics with PyTorch.
---

# Optiland

Optiland is an open-source Python library for optical design. A lens is an
`Optic`: an ordered list of surfaces plus an aperture, fields and wavelengths.
The same code runs on a NumPy backend (default) or a PyTorch backend
(autograd, GPU).

Documentation: https://docs.optiland.org/ (plain-text index for LLMs:
https://docs.optiland.org/llms.txt).

## Before writing code

- Check the installed version (`importlib.metadata.version("optiland")`). This
  skill tracks the current documentation; if a name below does not exist,
  the installed version is older. Read the docs rather than guess.
- Do not invent class, method or argument names. If unsure, run
  `help(obj)` or `inspect.signature(...)` on the installed package, or look
  up the API reference.
- Run plotting code headless when no display is available:
  `MPLBACKEND=Agg`. `draw3D()` opens a VTK window; do not call it in scripts,
  notebooks run by an agent, or CI.

## Core workflow

1. **Build or load** an `Optic` (see `references/building-systems.md`).
2. **Check it** with `optiland.diagnostics.check_system(lens)` before any
   analysis. It reports missing wavelengths, aperture, stop or fields, each
   with a fix.
3. **Analyze** it (see `references/analysis.md`).
4. **Optimize** it (see `references/optimization.md`).
5. **Tolerance** it (see `references/tolerancing.md`).

If the user gives requirements (focal length, F-number, field, MTF, size), write
them down as a `LensSpec` first and judge every version of the lens with it (see
`references/design.md`).

A complete minimal example:

```python
from optiland import optic
from optiland.analysis import SpotDiagram
from optiland.diagnostics import check_system

lens = optic.Optic()
lens.surfaces.add(
    index=0, radius=float("inf"), thickness=float("inf")
)  # object at infinity
lens.surfaces.add(index=1, radius=50.0, thickness=5.0, material="N-BK7", is_stop=True)
lens.surfaces.add(index=2, radius=-50.0, thickness=45.0)
lens.surfaces.add(index=3)  # image surface
lens.set_aperture(aperture_type="EPD", value=10.0)
lens.fields.set_type("angle")
lens.fields.add(y=0.0)
lens.fields.add(y=5.0)
lens.wavelengths.add(value=0.5876, is_primary=True)
lens.updater.image_solve()  # move the image surface to paraxial focus

report = check_system(lens)
assert report.ok, report

print("EFL [mm]:", lens.paraxial.f2())
print("f/#:", lens.paraxial.FNO())
spot = SpotDiagram(lens)
rms = spot.rms_spot_radius()  # nested list: [field][wavelength], in mm
print("RMS spot radius, on axis [mm]:", rms[0][0])
```

## Rules that prevent most mistakes

- **Surfaces, not elements.** A singlet is two surfaces. Surface 0 is the
  object, the last surface is the image. Add surfaces in index order,
  starting at 0.
- **The "after" rule.** A surface's `thickness` and `material` describe the
  space *after* it. The glass of an element goes on its front surface; the
  back surface keeps the default `"air"`.
- **Units.** Lengths in mm. Wavelengths in µm (0.5876, not 587.6).
  Field angles in degrees. Surface tilts `rx`, `ry`, `rz` in **radians**.
- **Signs.** Light travels along +z. A positive radius has its center of
  curvature to the right. After a mirror (`material="mirror"`) thicknesses
  change sign.
- **Exactly one stop** (`is_stop=True`), never on the object or image
  surface, **one aperture** (`set_aperture`), **at least one field** and
  **at least one wavelength with exactly one `is_primary=True`**.
- **Normalized coordinates.** `Hx`, `Hy` (field) and `Px`, `Py` (pupil) are
  in `[-1, 1]`; 1 is the maximum field or the pupil edge.
- **`surface_number=-1`** means the image surface in operands and analyses.
- **Optimization changes the optic in place.** `copy.deepcopy(lens)` first
  if the starting design must be kept.
- **Use `optiland.backend as be`** for array math that must work on both
  backends; switch backends *before* building the optic.

## Where to look next

| Task | Reference |
|---|---|
| Build systems: surfaces, aspheres, mirrors, tilts, materials, samples, file import/export | `references/building-systems.md` |
| First-order properties, aberrations, spot, ray fan, wavefront, PSF, MTF, ray tracing | `references/analysis.md` |
| Variables, operands, default merit, constraints, `minimize()`, global search | `references/optimization.md` |
| Requirements (`LensSpec`), pass or fail with margins, search for a lens, MCP tools | `references/design.md` |
| Sensitivity, Monte Carlo, compensators, ISO 10110 | `references/tolerancing.md` |
| PyTorch backend, GPU, gradients | `references/backends-and-gradients.md` |

Further documentation:

- Task index ("How do I …?"): https://docs.optiland.org/how_do_i.html
- Conventions (read when a result looks wrong):
  https://docs.optiland.org/conventions.html
- Cheat sheet: https://docs.optiland.org/cheat_sheet.html
- Non-sequential tracing (illumination, stray light, ghosts):
  https://docs.optiland.org/gallery/nonsequential/limitations_and_roadmap.html
- Coming from OpticStudio or CODE V (term mapping):
  https://docs.optiland.org/coming_from_other_tools.html

## Reporting results

- If there are requirements, say whether the lens meets them, and name each one
  it misses with its value and limit. A finished optimization is not a verdict.
- State the wavelength, field and units of every number you report.
- Say which approximation produced it: paraxial (`lens.paraxial`), third-order
  (`lens.aberrations`), geometric (spot, ray fan) or diffraction (PSF, MTF).
- If `check_system` reported warnings, mention them.
