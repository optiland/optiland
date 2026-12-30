![Tests](https://github.com/optiland/optiland/actions/workflows/ci.yml/badge.svg?label=Tests)
[![Docs](https://github.com/optiland/optiland/actions/workflows/docs.yml/badge.svg)](https://docs.optiland.org/)
[![codecov](https://codecov.io/github/optiland/optiland/graph/badge.svg?token=KAOE152K5O)](https://codecov.io/github/optiland/optiland)
[![Maintainability](https://qlty.sh/gh/optiland/projects/optiland/maintainability.svg)](https://qlty.sh/gh/optiland/projects/optiland)
[![PyPI](https://img.shields.io/pypi/v/optiland)](https://pypi.org/project/optiland/)
[![Python versions](https://img.shields.io/pypi/pyversions/optiland)](https://pypi.org/project/optiland/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![JOSS](https://joss.theoj.org/papers/10.21105/joss.11170/status.svg)](https://doi.org/10.21105/joss.11170)


<div align="center">
  <a href="https://docs.optiland.org/">
    <img src="https://github.com/optiland/optiland/raw/master/docs/images/optiland.svg" alt="Optiland">
  </a>
</div>

<p align="center">Open-source lens design and optical simulation in Python.</p>

<!-- HERO VIDEO: paste the github.com/user-attachments/assets/... URL on its own line here -->

<div align="center">
    <img src="https://github.com/optiland/optiland/raw/master/docs/images/gui.png" alt="Optiland GUI" style="max-width: 100%; height: auto;">
</div>

<p align="center"><em>The Optiland GUI showing a reverse telephoto system.</em></p>


## Introduction

**Optiland** is an open-source optical design package written in Python. You can use it to design, analyze and optimize everything from a single lens to a multi-element freeform telescope, and do it in a notebook or a script.

It covers sequential and nonsequential ray tracing, paraxial and aberration analysis, wavefront, PSF, and MTF calculations, local and global optimization, tolerancing, glass selection, and more. Because it is native Python, it drops straight into existing scientific workflows. You can run the same model on a NumPy backend for standard CPU work, or switch to PyTorch for GPU acceleration and end-to-end differentiability.

Optiland is developed in the open by optical engineers, researchers and students, and new contributors are always welcome (see [Get Involved](#get-involved)).

## What it does

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://www.optiland.org/docs/gallery/specialized_lenses/objective.html">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="https://github.com/optiland/optiland/raw/master/docs/images/readme/layout_dark.png">
          <img src="https://github.com/optiland/optiland/raw/master/docs/images/readme/layout_light.png" alt="2D layout of a multi-element objective with rays colored by field" width="100%">
        </picture>
      </a>
      <p align="center">Multi-element objective, rays colored by field.</p>
    </td>
    <td width="50%" valign="top">
      <a href="https://www.optiland.org/docs/examples/Tutorial_2a_Tracing_and_Analyzing_Rays.html">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="https://github.com/optiland/optiland/raw/master/docs/images/readme/telephoto_3d_dark.png">
          <img src="https://github.com/optiland/optiland/raw/master/docs/images/readme/telephoto_3d_light.png" alt="3D rendering of a reverse telephoto objective with traced rays" width="100%">
        </picture>
      </a>
      <p align="center">Reverse telephoto objective in the 3D (VTK) viewer.</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://www.optiland.org/docs/gallery/reflective/three_mirror_anastigmat.html">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="https://github.com/optiland/optiland/raw/master/docs/images/readme/telescope_dark.png">
          <img src="https://github.com/optiland/optiland/raw/master/docs/images/readme/telescope_light.png" alt="3D rendering of an off-axis three-mirror telescope with traced rays" width="100%">
        </picture>
      </a>
      <p align="center">Off-axis three-mirror telescope with freeform polynomial mirrors.</p>
    </td>
    <td width="50%" valign="top">
      <a href="https://www.optiland.org/docs/gallery/wavefront/fft_psf_2d.html">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="https://github.com/optiland/optiland/raw/master/docs/images/readme/psf_dark.png">
          <img src="https://github.com/optiland/optiland/raw/master/docs/images/readme/psf_light.png" alt="Diffraction rings of a point spread function on a logarithmic color scale" width="100%">
        </picture>
      </a>
      <p align="center">On-axis diffraction PSF of a Cooke triplet, log scale.</p>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://www.optiland.org/docs/gallery/analysis/through_focus_spot_diagram.html">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="https://github.com/optiland/optiland/raw/master/docs/images/readme/through_focus_dark.png">
          <img src="https://github.com/optiland/optiland/raw/master/docs/images/readme/through_focus_light.png" alt="Grid of spot diagrams for three fields at five focus positions" width="100%">
        </picture>
      </a>
      <p align="center">Through-focus spot diagrams of a Cooke triplet.</p>
    </td>
    <td width="50%" valign="top">
      <a href="https://www.optiland.org/docs/examples/Tutorial_11a_ISO_10110_Drawings.html">
        <picture>
          <source media="(prefers-color-scheme: dark)" srcset="https://github.com/optiland/optiland/raw/master/docs/images/readme/iso10110_dark.png">
          <img src="https://github.com/optiland/optiland/raw/master/docs/images/readme/iso10110_light.png" alt="Dimensioned lens cross-section from an ISO 10110 drawing" width="100%">
        </picture>
      </a>
      <p align="center">Cross-section from an ISO 10110 fabrication drawing.</p>
    </td>
  </tr>
</table>

- **Starting points:** generate ranked lens starting points from F/#, field and focal length with [protolens](https://github.com/optiland/protolens) (`optiland[design]`).
- **Design requirements:** state focal length, MTF, distortion and other limits once, and get a pass or fail verdict with margins for any lens.
- **Modeling:** spherical, conic, aspheric, freeform, grating and phase surfaces, refractive or reflective.
- **Ray tracing:** paraxial and real rays, with polarization and thin-film coatings.
- **Non-sequential (pre-release):** differentiable illumination, stray-light and ghost analysis.
- **Multi-sequence (beta):** ghost paths, reverse traces and sub-component views over the same surfaces.
- **Analysis:** spot diagrams, ray fans, wavefront maps, Zernike fits, PSF, MTF, distortion and more.
- **Optimization:** local and global optimizers, operand-based merit functions, autograd and GlassExpert for glass selection.
- **Tolerancing:** Monte Carlo and sensitivity analysis, with compensators.
- **Manufacturing:** ISO 10110 drawings as PDF, PNG or DXF.
- **Materials:** the refractiveindex.info database, plus your own dispersion models.
- **Interfaces:** Python API, desktop GUI, 2D (Matplotlib) and 3D (VTK) views.
- **File formats:** import and export Zemax (.zmx), CODE V (.seq) and OSLO (.len); save systems as JSON.
- **Backends:** NumPy with Numba, or PyTorch for GPUs (150M+ ray-surfaces/s) and differentiable pipelines.

The [complete feature list](https://www.optiland.org/docs/functionalities.html) has the details. Optiland moves quickly,
and features marked *beta* or *pre-release* may still change between versions.

## Get started in 5 minutes

```bash
pip install optiland
```

Build a singlet, then let the optimizer reshape it for a 50 mm focal length and a small spot:

```python
from optiland.optic import Optic
from optiland.optimization import OptimizationProblem, minimize

# Build system
lens = Optic()
lens.surfaces.add(index=0, thickness=float("inf"))  # object
lens.surfaces.add(index=1, radius=25.0, thickness=6.0, material="N-BK7", is_stop=True)
lens.surfaces.add(index=2, radius=-75.0, thickness=34.0)
lens.surfaces.add(index=3)  # image
lens.set_aperture(aperture_type="EPD", value=20)
lens.fields.set_type("angle")
lens.fields.add(y=0)
lens.fields.add(y=5)
lens.wavelengths.add(value=0.587, is_primary=True)

# Optimize
spot = {"optic": lens, "surface_number": -1, "Hx": 0, "Hy": 0, "wavelength": 0.587,
        "distribution": "hexapolar", "num_rays": 6}
problem = OptimizationProblem()
problem.add_variable(lens, "radius", surface_number=1)
problem.add_variable(lens, "radius", surface_number=2)
problem.add_variable(lens, "thickness", surface_number=2)
problem.add_operand("f2", target=50.0, input_data={"optic": lens})
problem.add_operand("rms_spot_size", target=0.0, weight=10, input_data=spot)
minimize(problem)

print(lens.paraxial.f2())           # focal length: 37.04 -> 49.98 mm
print(problem.operands[1].value)    # on-axis RMS spot: 0.543 -> 0.096 mm
lens.draw()                         # 2D layout with traced rays
```

<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://github.com/optiland/optiland/raw/master/docs/images/readme/singlet_dark.png">
    <img src="https://github.com/optiland/optiland/raw/master/docs/images/readme/singlet_light.png" alt="The optimized singlet drawn by Optiland" width="100%">
  </picture>
</div>

Stuck? `from optiland.diagnostics import check_system; print(check_system(lens))` reports what
is missing or inconsistent about a system, each finding with a runnable fix.

→ [Start Here](https://docs.optiland.org/start_here.html) · [Conventions](https://docs.optiland.org/conventions.html) · [How do I …?](https://docs.optiland.org/how_do_i.html) · [5-minute quickstart](https://docs.optiland.org/quickstart.html) · [Example Gallery](https://docs.optiland.org/gallery/introduction.html) · [Full Learning Guide](https://docs.optiland.org/learning_guide.html)


## Installation

Optiland supports Python 3.11 to 3.14.

```bash
pip install optiland            # core package (NumPy backend)
pip install optiland[gui]       # + the desktop GUI
pip install optiland[torch]     # + CPU-only PyTorch for the differentiable backend
pip install optiland[mcp]       # + experimental MCP server for AI assistants
pip install optiland[design]    # + generated lens starting points (protolens)
```

**GPU support.** Install Optiland, then a CUDA build of PyTorch that matches your driver. For example, for CUDA 12.6:

```bash
pip install optiland
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

The [PyTorch installation selector](https://pytorch.org/get-started/locally/) tells you the right command for your system. On Apple Silicon or a non-NVIDIA GPU, use the CPU-only install above.

Prefer not to install anything yet? [Try Optiland in your browser](https://docs.optiland.org/try_it.html). The [installation guide](https://docs.optiland.org/installation.html) covers conda, building from source and troubleshooting.

## Roadmap

Recent additions and upcoming priorities. Pull requests and issues in any of these areas are welcome.

### AI and agentic workflows
- [x] **Agent skill and llms.txt** for AI coding assistants ([#1291](https://github.com/optiland/optiland/issues/1291))
- [ ] **Command-line interface**, `python -m optiland` ([#1292](https://github.com/optiland/optiland/issues/1292), in progress)
- [x] **MCP server** for AI assistants, experimental ([#1307](https://github.com/optiland/optiland/issues/1307); [setup](https://www.optiland.org/docs/ai_assistants.html#mcp-server))
- [x] **Generated lens starting points** with [protolens](https://github.com/optiland/protolens) ([docs](https://www.optiland.org/docs/api/api_design.html))
- [ ] **Machine-readable analysis results** ([#1308](https://github.com/optiland/optiland/issues/1308))
- [ ] **Agent benchmark** of graded lens-design tasks

### Physics & Core Engine
- [x] **Non-Sequential Ray Tracing** (pre-release) — differentiable illumination, stray-light & ghost analysis, with coatings, required mirror reflectance, Beer–Lambert absorption, and self-diagnosing results. See the [Limitations & Roadmap](https://docs.optiland.org/gallery/nonsequential/limitations_and_roadmap.html) page (canonical) for the full capability envelope and these follow-ups:
  - [ ] Reparameterization for visibility gradients (silhouette/vignetting)
  - [ ] Optimization-system integration (Variable/operand wiring)
  - [ ] Path Replay Backpropagation (constant-memory gradients)
  - [ ] GUI integration
  - [ ] Volumetric scattering (beyond the Beer–Lambert absorption already implemented)
  - [ ] Polarization (Stokes through Fresnel)
  - [x] Dr.Jit GPU/CPU backend, as the separate package [optiland-drjit](https://github.com/optiland/optiland-drjit)
  - [ ] Mitsuba 3 / OptiX backend
- [x] **Multi-Sequence Ray Tracing** (beta) - ghost paths, reverse traces, and sub-component views as alternate traversal orders over the same surfaces. Per-sequence first-order analysis, a visualization overlay, and a ghost-enumeration helper are follow-ups.
- [x] **Scalar Physical Optics** (Gaussian beams, angular spectrum propagation)
  - [ ] Physical optics propagation through full systems (diffraction, beam clipping)
- [ ] **Multi-Path Sequential Ray Tracing** (branching arms / beamsplitters)
- [ ] **Additional Freeforms** (Superconic, etc.)

### Optimization & Algorithms
- [x] **Global Optimization** (differential evolution, dual annealing, SHGO, basin hopping)
  - [ ] Additional global strategies (genetic algorithms, etc.)
- [ ] **Generative starting-point generator** (flow-matching model that proposes initial designs from specs)
- [ ] **End-to-end computational imaging examples** (lens and reconstruction network)

### Engineering & Interoperability
- [x] **ISO 10110 Drawing Generator** (automated fabrication prints)
- [ ] **CAD Export** (STEP/IGES solid body generation)
- [ ] **Interferogram Analysis** (Experimental data import and phase unwrapping)
- [ ] **Cost Estimator** (Glass density & volume pricing heuristics)
- [x] **Automatically checked validation tables** ([#1309](https://github.com/optiland/optiland/issues/1309), reference data collected in [#710](https://github.com/optiland/optiland/issues/710))

Have an idea that is not listed? Open an issue and let's discuss it.


## Get Involved

Optiland is built by the community, for the community. We are actively looking for contributors, whether you are an optical engineer, a Python developer, or a student looking to learn.

**Where to start?**
We curate issues specifically for new contributors. Click the badges below to find a task:

[![Good First Issues](https://img.shields.io/github/issues/optiland/optiland/good%20first%20issue?color=7057ff&label=Good%20First%20Issues)](https://github.com/optiland/optiland/issues?q=is%3Aopen+is%3Aissue+label%3A%22good+first+issue%22)
*Perfect for your first PR. These are self-contained and well-defined.*

[![Help Wanted](https://img.shields.io/github/issues/optiland/optiland/help%20wanted?color=008672&label=Help%20Wanted)](https://github.com/optiland/optiland/issues?q=is%3Aopen+is%3Aissue+label%3A%22help+wanted%22)
*Slightly larger tasks where we need your expertise.*

[![Discussion](https://img.shields.io/github/discussions/optiland/optiland?color=0e8a16&label=Join%20the%20Discussion)](https://github.com/optiland/optiland/discussions)
*Have a feature idea? Want to show off a design? Talk to us here.*


## Contributing

We welcome contributions of all kinds - features, bugfixes, docs, and discussions.

To get started, please check out the [contributing guide](./CONTRIBUTING.md) for best practices and coordination tips.


## Citing Optiland

If you use Optiland in your work, please cite our [JOSS paper](https://doi.org/10.21105/joss.11170):

```bibtex
@article{Harrison2026,
  doi = {10.21105/joss.11170},
  url = {https://doi.org/10.21105/joss.11170},
  year = {2026},
  publisher = {The Open Journal},
  volume = {11},
  number = {127},
  pages = {11170},
  author = {Harrison, Kramer and Mendes, Manuel Fragata and Haasjes, Corné and Hein, Grégoire},
  title = {Optiland: Open-Source Optical Design Software in Python},
  journal = {Journal of Open Source Software}
}
```

GitHub's "Cite this repository" button uses [`CITATION.cff`](./CITATION.cff).


## License
Distributed under the MIT License. See [LICENSE](https://github.com/optiland/optiland/blob/master/LICENSE) for more information.


## Contact and Support

Please [open an issue](https://github.com/optiland/optiland/issues) for bugs, feature requests and documentation problems, and use
[GitHub Discussions](https://github.com/optiland/optiland/discussions) for questions. Keeping
these public means the next person can find the answer. We don't provide support by email.

Email is for collaboration proposals, consulting or contract work, and other professional inquiries:

Kramer Harrison – kdanielharrison@gmail.com

Optiland is volunteer-driven, and we are not looking for paid development work. Open Collective funds are limited, and any use of them is initiated by the maintainers. Thank you for understanding.
