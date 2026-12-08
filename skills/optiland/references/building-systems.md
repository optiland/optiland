# Building optical systems

Every snippet in this file runs in order, top to bottom.

## Surfaces

`lens.surfaces.add(index=..., ...)` appends or inserts a surface. Common
arguments:

| Argument | Meaning |
|---|---|
| `index` | Position in the surface list. 0 is the object. |
| `radius` | Radius of curvature in mm; `float("inf")` for flat (the default). |
| `thickness` | Distance to the next surface, in mm. |
| `material` | Medium *after* the surface (see Materials). Default `"air"`. |
| `is_stop` | Marks the aperture stop. |
| `surface_type` | `"standard"` (default), `"even_asphere"`, `"odd_asphere"`, `"biconic"`, `"toroidal"`, `"zernike"`, `"chebyshev"`, `"polynomial"`, `"forbes_qbfs"`, `"forbes_q2d"`, `"grating"`, `"nurbs"`, `"paraxial"`. |
| `conic` | Conic constant. |
| `coefficients` | Asphere or freeform coefficients (meaning depends on `surface_type`). |
| `dx`, `dy` | Decenter in mm. |
| `rx`, `ry`, `rz` | Tilt in **radians**. |
| `comment` | Free text label. |

Use either `thickness` positioning (relative) or absolute `x`, `y`, `z`
positioning for a whole system, not both.

```python
import numpy as np

from optiland import optic

lens = optic.Optic(name="Even asphere singlet")
lens.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
lens.surfaces.add(
    index=1,
    radius=20.0,
    thickness=7.0,
    material="N-SF11",
    is_stop=True,
    surface_type="even_asphere",
    conic=0.0,
    coefficients=[-2.248851e-4, -4.690412e-6, -6.404376e-8],
)
lens.surfaces.add(index=2, thickness=21.56201105)
lens.surfaces.add(index=3)

lens.set_aperture(aperture_type="EPD", value=20.0)
lens.fields.set_type("angle")
lens.fields.add(y=0.0)
lens.wavelengths.add(value=0.5876, is_primary=True)

lens.info()  # prints the surface table
```

## Aperture, fields and wavelengths

```python
# Aperture: "EPD" (mm), "imageFNO", "objectNA", or "float_by_stop_size"
lens.set_aperture(aperture_type="imageFNO", value=4.0)

# Fields: "angle" (degrees, object at infinity) or "object_height" (mm)
lens.fields.set_type("angle")
lens.fields.add(y=5.0)
lens.fields.add(y=10.0)

# Wavelengths in µm; exactly one primary
lens.wavelengths.add(value=0.4861)
lens.wavelengths.add(value=0.6563)
```

## Materials

`material=` accepts:

- a glass name: `"N-BK7"`, `"N-SF11"`;
- a `(name, catalog)` tuple to pick a catalog: `("F2", "schott")`;
- `"air"` or `"mirror"`;
- a material object from `optiland.materials`, e.g.
  `IdealMaterial(n=1.5)` (constant index) or `AbbeMaterial(n=1.6, abbe=40)`
  (model glass from index and Abbe number).

Wavelengths outside a glass's data range give unreliable indices;
`check_system` warns about this.

```python
from optiland.materials import AbbeMaterial, IdealMaterial

lens.updater.set_material(IdealMaterial(n=1.5), surface_number=1)
lens.updater.set_material(AbbeMaterial(n=1.6, abbe=40), surface_number=1)
```

## Mirrors and folded systems

`material="mirror"` makes a reflective surface. Thicknesses after a mirror
are negative (light travels back along -z).

```python
from optiland import optic

newtonian = optic.Optic()
newtonian.surfaces.add(index=0, radius=float("inf"), thickness=float("inf"))
newtonian.surfaces.add(
    index=1,
    radius=-200.0,
    conic=-1.0,
    thickness=-100.0,
    material="mirror",
    is_stop=True,
)
newtonian.surfaces.add(index=2)
newtonian.set_aperture(aperture_type="EPD", value=25.0)
newtonian.fields.set_type("angle")
newtonian.fields.add(y=0.0)
newtonian.wavelengths.add(value=0.55, is_primary=True)
print("EFL [mm]:", newtonian.paraxial.f2())  # -100 for a concave mirror
```

## Editing an existing system

```python
lens.updater.set_radius(25.0, surface_number=1)
lens.updater.set_thickness(6.0, surface_number=1)
lens.updater.set_conic(-0.5, surface_number=1)
lens.updater.image_solve()  # refocus: put the image surface at paraxial focus
print("Total track [mm]:", lens.total_track)
```

## Sample systems

Ready-made designs in `optiland.samples` (objectives, eyepieces, telescopes,
microscopes, infrared, lithography, simple). Good starting points and test
cases.

```python
from optiland.samples.objectives import CookeTriplet, DoubleGauss

triplet = CookeTriplet()
gauss = DoubleGauss()
print(triplet.paraxial.f2(), gauss.paraxial.FNO())
```

## Saving and loading

Optiland's own format is JSON. Zemax `.zmx`, CODE V `.seq` and OSLO `.len`
files can be read and written.

```python
import tempfile
from pathlib import Path

from optiland.fileio import load_optiland_file, save_optiland_file

path = Path(tempfile.mkdtemp()) / "triplet.json"
save_optiland_file(triplet, str(path))
reloaded = load_optiland_file(str(path))
print(reloaded.paraxial.f2())
```

Other readers and writers (same module): `load_zemax_file(path)`,
`save_zemax_file(optic, path)`, `load_codev_file(path)`,
`save_codev_file(optic, path)`, `load_oslo_file(path)`,
`save_oslo_file(optic, path)`. Imports can skip keywords that Optiland does
not model; read the warnings, then run `check_system` on the result.

## Drawing

```python
fig, ax = triplet.draw(num_rays=5)  # 2D layout, matplotlib
```

`draw3D()` opens an interactive VTK window. Use it only when the user is at
the screen and asks for it.

## More

- Multi-configuration and zoom systems: `optiland.multiconfig.MultiConfiguration`,
  https://www.optiland.org/docs/examples/Tutorial_4c_Zoom_Lenses_and_Multi_Configuration.html
- Tilts, decenters and fold mirrors:
  https://www.optiland.org/docs/examples/Tutorial_4a_Tilts_Decenters_and_Asymmetric_Systems.html
- Catalog (stock) lenses:
  https://www.optiland.org/docs/examples/Tutorial_4d_Lens_Catalogue_Integration.html
