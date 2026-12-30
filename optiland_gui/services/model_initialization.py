"""Pure document normalization shared by GUI initialization and owned file jobs."""

from __future__ import annotations

from typing import TYPE_CHECKING

from optiland.paraxial_path import UnsupportedParaxialGeometryError

if TYPE_CHECKING:
    from optiland.optic import Optic

DEFAULT_WAVELENGTH_UM = 0.550


def create_default_structure(optic: Optic) -> None:
    """Populate *optic* with a default 3-surface structure.

    Args:
        optic: The optic to initialise.
    """
    optic.surfaces.clear()
    optic.wavelengths.wavelengths.clear()
    optic.surfaces.add(
        index=0,
        surface_type="standard",
        radius=float("inf"),
        thickness=float("inf"),
        comment="Object",
        material="Air",
    )
    optic.surfaces.add(
        index=1,
        surface_type="standard",
        radius=float("inf"),
        thickness=20.0,
        comment="Stop",
        material="Air",
        is_stop=True,
    )
    optic.surfaces.add(
        index=2,
        surface_type="standard",
        radius=float("inf"),
        thickness=0.0,
        comment="Image",
        material="Air",
    )
    optic.wavelengths.add(DEFAULT_WAVELENGTH_UM, is_primary=True, unit="um")
    optic.fields.set_type("angle")
    optic.fields.add(y=0)
    optic.set_aperture("EPD", 10.0)


def ensure_valid_structure(optic):
    """Supply the minimal structure expected by existing GUI model services."""
    if optic.surfaces.num_surfaces < 2:
        optic.surfaces.clear()
        optic.surfaces.add(
            index=0,
            surface_type="standard",
            radius=float("inf"),
            thickness=10.0,
            comment="Object",
            material="Air",
        )
        optic.surfaces.add(
            index=1,
            surface_type="standard",
            radius=float("inf"),
            thickness=0.0,
            comment="Image",
            material="Air",
        )
    if optic.wavelengths.num_wavelengths == 0:
        optic.wavelengths.add(DEFAULT_WAVELENGTH_UM, is_primary=True, unit="um")
    elif not any(wavelength.is_primary for wavelength in optic.wavelengths):
        optic.wavelengths.wavelengths[0].is_primary = True
    if optic.aperture is None:
        optic.set_aperture("EPD", 10.0)


def update_keeping_folded_apertures(optic: Optic) -> None:
    """Run ``optic.updater.update()``; a folded lens keeps its semi-apertures.

    With a normalized surface (Zernike, Chebyshev, Forbes), ``update()`` ends
    with a paraxial pass that sizes semi-apertures and normalization radii.
    That pass rejects a folded or off-axis lens, so such a lens could not be
    edited, opened or restored. The pickups and solves still apply; one that
    needs a straight axis raises again here.
    """
    try:
        optic.updater.update()
    except UnsupportedParaxialGeometryError:
        optic.pickups.apply()
        optic.solves.apply()


def initialize_loaded_optic(optic):
    """Validate/normalize only the owned candidate before it can be published."""
    ensure_valid_structure(optic)
    update_keeping_folded_apertures(optic)
    return optic
