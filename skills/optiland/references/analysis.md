# Analysis

Every snippet in this file runs in order, top to bottom. Each analysis class
takes the optic first and computes on construction; `.view()` plots the
result with matplotlib and returns `(fig, axes)`.

```python
from optiland.samples.objectives import CookeTriplet

lens = CookeTriplet()
```

## First-order (paraxial) properties

```python
p = lens.paraxial
print("EFL:", p.f2())  # effective focal length, mm
print("Back focal point location:", p.F2())
print("f/#:", p.FNO())
print("EPD:", p.EPD(), "EPL:", p.EPL())  # EPL relative to surface 1
print("XPD:", p.XPD(), "XPL:", p.XPL())  # XPL relative to the image surface
print("Magnification:", p.magnification())
print("Group EFL, surfaces 1-2:", p.f2_range(1, 2))
```

`f2_range(start, end)` treats the surfaces as a group in isolation; group
focal lengths do not add up to `f2()`.

## Third-order (Seidel) aberrations

```python
ab = lens.aberrations
print("Seidel sums S1..S5:", ab.seidels())
print("Spherical per surface:", ab.SC())
print("Axial colour per surface:", ab.TAchC())
```

## Ray tracing

```python
# A bundle of rays for one field and wavelength. Coordinates are at the image.
rays = lens.trace(Hx=0, Hy=1, wavelength=0.55, num_rays=16, distribution="hexapolar")
print(rays.x.shape, rays.y[:3])

# One ray from normalized field (Hx, Hy) and pupil (Px, Py) coordinates
ray = lens.trace_generic(Hx=0, Hy=1, Px=0, Py=1, wavelength=0.55)
print("Marginal ray height at image:", ray.y)
```

`num_rays` with `"hexapolar"` is the number of rings `N`, which traces
`1 + 3N(N+1)` rays. Other distributions: `"uniform"`, `"random"`,
`"line_x"`, `"line_y"`, `"ring"`, `"cross"`, and more.

## Geometric image quality

```python
from optiland.analysis import Distortion, FieldCurvature, RayFan, SpotDiagram

spot = SpotDiagram(lens)  # all fields and wavelengths
rms = spot.rms_spot_radius()  # [field][wavelength], mm
geo = spot.geometric_spot_radius()  # [field][wavelength], mm
print("RMS radius, full field, first wavelength:", rms[-1][0])

fan = RayFan(lens)
fig, axes = fan.view()

fig, axes = FieldCurvature(lens).view()
fig, axes = Distortion(lens).view()
```

Other analyses in `optiland.analysis`: `EncircledEnergy`,
`RmsSpotSizeVsField`, `RmsWavefrontErrorVsField`, `GridDistortion`,
`ThroughFocusSpotDiagram`, `LateralColor`, `ChromaticFocalShift`,
`LongitudinalAberration`, `RelativeIllumination`, `FootprintDiagram`,
`SeidelDiagram`, `YYbar`, `PupilAberration`, `IncoherentIrradiance`,
`JonesPupil`, `GhostAnalysis`, and more.

## Wavefront

`field` is a normalized `(Hx, Hy)` tuple. `wavelength` is a value in µm or
`"primary"`. OPD is in waves.

```python
from optiland.wavefront import OPD, ZernikeOPD

opd = OPD(lens, field=(0, 1), wavelength="primary")
print("RMS wavefront error [waves]:", opd.rms())

zern = ZernikeOPD(lens, field=(0, 0), wavelength="primary", num_terms=37)
print("First Fringe Zernike coefficients:", zern.coeffs[:9])
```

## PSF and MTF (diffraction)

```python
from optiland.mtf import FFTMTF, GeometricMTF
from optiland.psf import FFTPSF

psf = FFTPSF(lens, field=(0, 0), wavelength="primary", num_rays=64, grid_size=256)
print("Strehl ratio:", psf.strehl_ratio())

mtf = FFTMTF(lens, num_rays=64, grid_size=256)
fig, axes = mtf.view()

geo_mtf = GeometricMTF(lens)
```

`num_rays` sets pupil sampling and `grid_size` the FFT size. Too coarse a
pupil sampling for a system with large aberrations aliases the PSF; raise
`num_rays` (and `grid_size`) until the result stops changing. A
`HuygensPSF` / `HuygensMTF` is available for systems where the FFT
approximation is poor (large field angles, tilted image planes).

## Prescription report

```python
from optiland.prescription import Prescription

text = Prescription(lens)
```

Call `text.view()` for rich console output, or `text.save("rx.txt")` /
`text.save("rx.pdf")` (PDF needs `pip install optiland[prescription]`).
