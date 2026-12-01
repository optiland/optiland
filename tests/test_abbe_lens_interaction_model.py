"""
Tests for the Abbe lens surface type in the custom Optiland package.

Run with:
    pytest tests/test_abbe_lens.py -v

Note: these tests require the custom Optiland version that includes the
`abbe_lens` surface type.
"""

from dataclasses import dataclass

import pytest

import optiland.backend as be
from optiland import optic
from optiland.coatings import SimpleCoating
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries import Plane
from optiland.interactions import ThinLensInteractionModel
from optiland.materials import IdealMaterial
from optiland.rays import RealRays
from optiland.surfaces import Surface
from optiland.utils import resolve_fields

@dataclass
class InputParams:
    """Parameters for the Abbe lens test setups.

    Replace with the project's real parameter definition if one exists.
    The defaults below are assumptions; in particular objective_NA is not
    passed explicitly by test_collimated and its default affects the aperture.
    """

    objective_f: float = 2.5
    magnification: float = 1.0
    immersion_IOR: float = 1.0
    second_lens_IOR: float = 1.0
    wavelength: float = 882e-3
    objective_NA: float = 0.05


def _compute_objective_diameter(params: InputParams) -> float:
    """
    Compute the diameter of the objective lens from its numerical aperture (NA),
    focal length, and the index of refraction of the immersion medium.
    """
    assert params.objective_NA <= params.immersion_IOR, (
        "Objective NA must be less than or equal to the immersion medium's "
        f"index of refraction. Current values: objective_NA = {params.objective_NA}, "
        f"immersion_IOR = {params.immersion_IOR}"
    )
    return (
        2
        * params.objective_f
        * be.tan(be.arcsin(params.objective_NA / params.immersion_IOR))
    )


def _extract_data_from_trace(trace: RealRays):
    """
    Return the positions, directions, and optical path lengths of the rays at
    the last surface, keeping only rays with non-zero intensity.
    """
    mask = trace.i > 0
    return (
        trace.x[mask],
        trace.y[mask],
        trace.z[mask],
        trace.L[mask],
        trace.M[mask],
        trace.N[mask],
        trace.opd[mask],
    )

@pytest.fixture
def surface(set_test_backend):
    cs = CoordinateSystem()
    focal_length = 42
    geometry = Plane(cs)
    material_pre = IdealMaterial(1, 0)
    material_post = IdealMaterial(1.5, 0)
    aperture = None
    coating = SimpleCoating(0.5, 0.5)
    bsdf = None
    interaction_model = ThinLensInteractionModel(
        parent_surface=None,
        focal_length=focal_length,
        is_reflective=True,
        coating=coating,
        bsdf=bsdf,
    )
    surf = Surface(
        previous_surface=None,
        geometry=geometry,
        material_post=material_post,
        is_stop=True,
        aperture=aperture,
        interaction_model=interaction_model,
        surface_type="abbe_lens",
    )
    interaction_model.parent_surface = surf
    return surf

def test_init(surface):
    assert surface.interaction_model.f == be.array(42)
    assert surface.geometry is not None
    assert surface.material_pre is not None
    assert surface.material_post is not None
    assert surface.aperture is None
    assert surface.interaction_model.coating is not None
    assert surface.interaction_model.bsdf is None
    assert surface.interaction_model.is_reflective is True
    assert surface.surface_type == "abbe_lens"


@pytest.mark.parametrize(
    "n1, n2, beam_angle_x, beam_angle_y",
    [
        (1.0, 1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0, 20.0),
        (1.2, 1.6, 0.0, 0.0),
        (1.2, 1.6, 0.0, 20.0),
    ],
)
def test_collimated(n1: float, n2: float, beam_angle_x: float, beam_angle_y: float):
    """
    Test the Abbe lens with a collimated source that focuses to a single point.

    The test checks that:
    - the rays converge to a single point on the screen 
    - the optical path lengths are equal for all rays at that point
    - the direction cosines of the rays sum to 1
    - the position of this point is equal to the predicted position
    
    """
    params = InputParams(
        objective_f=2.5,
        magnification=1.0,
        immersion_IOR=n1,
        second_lens_IOR=n2,
        wavelength=882e-3,
    )

    magnification = params.magnification
    wavelength = params.wavelength
    immersion_IOR = params.immersion_IOR
    behind_lens_IOR = params.second_lens_IOR
    f_objective = params.objective_f
    objective_diameter = _compute_objective_diameter(params)

    system = optic.Optic()
    system.wavelengths.add(wavelength)

    # Collimated beam with an angle
    system.fields.set_type(field_type="angle")
    system.fields.add(x=beam_angle_x, y=beam_angle_y)

    system.set_aperture(
        aperture_type="EPD",
        value=objective_diameter / magnification,
    )

    system.surfaces.add(
        index=0,
        radius=be.inf,
        thickness=be.inf,
        material=IdealMaterial(n=immersion_IOR),
    )
    system.surfaces.add(
        index=1,
        surface_type="abbe_lens",
        f=f_objective,
        thickness=f_objective,
        is_stop=True,
        material=IdealMaterial(n=behind_lens_IOR),
    )
    system.surfaces.add(
        index=2, radius=be.inf, material=IdealMaterial(n=behind_lens_IOR)
    )

    field = resolve_fields(system, "all")
    field = field[0].coord

    frwrd_trace = system.trace(
        Hx=field[0], Hy=field[1], wavelength=wavelength, retain_launch=True
    )

    rays_start = frwrd_trace._launch_state

    # Starting position at the front focal plane
    r0 = be.array(
        [
            rays_start.x
            - rays_start.L * (f_objective + rays_start.z) / be.abs(rays_start.N),
            rays_start.y
            - rays_start.M * (f_objective + rays_start.z) / be.abs(rays_start.N),
        ]
    )

    # Rays launch from a plane perpendicular to the optical axis, so the OPL
    # correction makes the OPL identical for all rays
    k0 = be.array([rays_start.L, rays_start.M])
    opl_correction = n1 * be.sum(k0 * r0, axis=0)
    frwrd_trace.opd = frwrd_trace.opd + opl_correction

    (
        trace_pos_x,
        trace_pos_y,
        trace_pos_z,
        trace_dir_x,
        trace_dir_y,
        trace_dir_z,
        trace_opl,
    ) = _extract_data_from_trace(frwrd_trace)

    error_threshold = 1e-6
    assert be.allclose(
        trace_opl, trace_opl[0], atol=error_threshold
    ), "Forward trace rays do not have equal pathlength."
    assert (
        be.allclose(be.std(trace_pos_x), 0, atol=error_threshold)
        and be.allclose(be.std(trace_pos_y), 0, atol=error_threshold)
        and be.allclose(be.std(trace_pos_z), 0, atol=error_threshold)
    ), "Forward trace rays do not converge to a single point on the screen."
    assert be.allclose(
        trace_dir_x**2 + trace_dir_y**2 + trace_dir_z**2,
        be.ones_like(trace_dir_x),
        atol=error_threshold,
    ), "Direction cosines do not sum to 1."
    assert be.allclose(
        trace_pos_x,
        n1 * f_objective * be.sin(be.deg2rad(beam_angle_x)),
        atol=error_threshold,
    ) and be.allclose(
        trace_pos_y,
        n1 * f_objective * be.sin(be.deg2rad(beam_angle_y)),
        atol=error_threshold,
    ), "Forward trace rays do not converge to the expected position on the screen."


@pytest.mark.parametrize(
    "n1, n2, height_x, height_y",
    [
        (1.0, 1.0, 0.0, 0.0),
        (1.6, 1.2, 0.0, 0.0),
        (1.0, 1.0, 0.0, 0.5),
        (1.6, 1.2, 0.0, 0.5),
    ],
)
def test_pointsource(n1: float, n2: float, height_x: float, height_y: float):
    """
    Test the pathlength of a point source at the object plane and a single Abbe lens.
    
    The test checks that:
    - the rays have the same direction after passing through the lens
    - the optical path lengths are equal for all rays at the wavefront of the beam
    - the direction cosines of the rays sum to 1
    - the direction of these rays are equal to the predicted directions
        
    """
    params = InputParams(
        objective_f=2.5,
        magnification=1.0,
        immersion_IOR=n1,
        second_lens_IOR=n2,
        wavelength=882e-3,
    )

    magnification = params.magnification
    wavelength = params.wavelength
    immersion_IOR = params.immersion_IOR
    behind_lens_IOR = params.second_lens_IOR
    f_objective = params.objective_f
    objective_diameter = _compute_objective_diameter(params)

    system = optic.Optic()
    system.wavelengths.add(wavelength)

    # Point source in object space
    system.fields.set_type(field_type="object_height")
    system.fields.add(x=height_x, y=height_y)

    system.set_aperture(
        aperture_type="EPD",
        value=objective_diameter / magnification,
    )

    system.surfaces.add(
        index=0,
        radius=be.inf,
        thickness=f_objective,
        material=IdealMaterial(n=immersion_IOR),
    )
    system.surfaces.add(
        index=1,
        surface_type="abbe_lens",
        f=f_objective,
        thickness=f_objective,
        is_stop=True,
        material=IdealMaterial(n=behind_lens_IOR),
    )
    system.surfaces.add(
        index=2, radius=be.inf, material=IdealMaterial(n=behind_lens_IOR)
    )

    field = resolve_fields(system, "all")
    field = field[0].coord

    frwrd_trace = system.trace(
        Hx=field[0], Hy=field[1], wavelength=wavelength, retain_launch=True
    )

    # The OPL is equal for all rays only if the screen is perpendicular to
    # the outgoing beam direction
    r = be.array(
        [
            frwrd_trace.x + f_objective * frwrd_trace.L / be.abs(frwrd_trace.N),
            frwrd_trace.y + f_objective * frwrd_trace.M / be.abs(frwrd_trace.N),
        ]
    )
    k = be.array([frwrd_trace.L, frwrd_trace.M])
    opl_correction2 = behind_lens_IOR * be.sum(k * r, axis=0)
    frwrd_trace.opd = frwrd_trace.opd - opl_correction2

    (
        _,
        _,
        _,
        trace_dir_x,
        trace_dir_y,
        trace_dir_z,
        trace_opl,
    ) = _extract_data_from_trace(frwrd_trace)

    error_threshold = 1e-6
    assert be.allclose(
        trace_opl, trace_opl[0], atol=error_threshold
    ), "Forward trace rays do not have equal pathlength."
    assert (
        be.allclose(be.std(trace_dir_x), 0, atol=error_threshold)
        and be.allclose(be.std(trace_dir_y), 0, atol=error_threshold)
        and be.allclose(be.std(trace_dir_z), 0, atol=error_threshold)
    ), "Forward trace rays do not have the same direction."
    assert be.allclose(
        trace_dir_x, -height_x / (behind_lens_IOR * f_objective), atol=error_threshold
    ) and be.allclose(
        trace_dir_y, -height_y / (behind_lens_IOR * f_objective), atol=error_threshold
    ), "Forward trace rays do not have the expected direction."
    assert be.allclose(
        trace_dir_x**2 + trace_dir_y**2 + trace_dir_z**2,
        be.ones_like(trace_dir_x),
        atol=error_threshold,
    ), "Direction cosines do not sum to 1."


@pytest.mark.parametrize(
    "n1, n2",
    [
        (1.0, 1.0),
        (1.0, 1.5),
        (1.5, 1.0),
    ],
)
def test_lens_law_positive(n1: float, n2: float):
    """
    Test the lens equation for a single Abbe lens with a point source.
    
    The test checks that:
    - the rays converge to a single point on the distance from the lens equation
    - the optical path lengths are equal for all rays at that point
    - the direction cosines of the rays sum to 1
    """
    params = InputParams(
        objective_f=3,
        magnification=1.0,
        immersion_IOR=n1,
        second_lens_IOR=n2,
        wavelength=882e-3,
        objective_NA=0.05,
    )

    magnification = params.magnification
    wavelength = params.wavelength
    immersion_IOR = params.immersion_IOR
    second_lens_IOR = params.second_lens_IOR
    f_objective = params.objective_f
    objective_diameter = _compute_objective_diameter(params)

    # Object and predicted image distances
    s1 = 2.6 * f_objective
    s2 = f_objective + (n1 * n2 * f_objective**2) / (s1 - f_objective)

    system = optic.Optic()
    system.wavelengths.add(wavelength)

    height_x, height_y = 0.0, 0.5
    system.fields.set_type(field_type="object_height")
    system.fields.add(x=height_x, y=height_y)

    system.set_aperture(
        aperture_type="EPD",
        value=objective_diameter / magnification,
    )

    system.surfaces.add(
        index=0,
        radius=be.inf,
        thickness=s1,
        material=IdealMaterial(n=immersion_IOR),
    )
    system.surfaces.add(
        index=1,
        surface_type="abbe_lens",
        f=f_objective,
        thickness=s2,
        is_stop=True,
        material=IdealMaterial(n=second_lens_IOR),
    )
    system.surfaces.add(
        index=2, radius=be.inf, material=IdealMaterial(n=second_lens_IOR)
    )

    field = resolve_fields(system, "all")
    field = field[0].coord

    frwrd_trace = system.trace(Hx=field[0], Hy=field[1], wavelength=wavelength)
    (
        trace_pos_x,
        trace_pos_y,
        trace_pos_z,
        trace_dir_x,
        trace_dir_y,
        trace_dir_z,
        trace_opl,
    ) = _extract_data_from_trace(frwrd_trace)

    # The infinity-corrected lens is not perfect, so the position and OPL
    # tolerances are looser than the direction-cosine tolerance
    error_threshold_opl = 1e-2
    error_threshold_pos = 1e-3
    error_threshold_norm = 1e-6

    assert be.allclose(
        trace_opl,
        be.ones_like(trace_opl) * trace_opl[0],
        atol=error_threshold_opl,
        rtol=0,
    ), "Forward trace rays do not have equal pathlength."
    assert (
        be.allclose(
            trace_pos_x,
            be.ones_like(trace_pos_x) * trace_pos_x[0],
            atol=error_threshold_pos,
            rtol=0,
        )
        and be.allclose(
            trace_pos_y,
            be.ones_like(trace_pos_y) * trace_pos_y[0],
            atol=error_threshold_pos,
            rtol=0,
        )
        and be.allclose(
            trace_pos_z,
            be.ones_like(trace_pos_z) * trace_pos_z[0],
            atol=error_threshold_pos,
            rtol=0,
        )
    ), "Forward trace rays do not converge to a single point on the screen."
    assert be.allclose(
        trace_dir_x**2 + trace_dir_y**2 + trace_dir_z**2,
        be.ones_like(trace_dir_x),
        atol=error_threshold_norm,
        rtol=0,
    ), "Direction cosines do not sum to 1."


@pytest.mark.parametrize(
    "n1, n2, angle_x, angle_y",
    [
        (1.0, 1.0, 0.0, 0.0),
        (1.2, 0.9, 0.0, 0.0),
        (0.9, 1.2, 0.0, 0.0),
        (1.0, 1.0, 0.0, 10.0),
        (0.9, 1.2, 0.0, 10.0),
        (1.2, 0.9, 0.0, 10.0),
    ],
)
def test_4f_system(n1: float, n2: float, angle_x: float, angle_y: float):
    """
    Test the 4f system with two Abbe lenses and an incident collimated beam.
    
    The test checks that:
    - the rays have the expected (magnified) direction after passing through the 4f system
    - the position of the outgoing rays are magnified by the magnification factor
    - the optical path lengths are equal for all rays at the wavefront of the beam
    - the direction cosines of the rays sum to 1
    """
    params = InputParams(
        objective_f=3,
        magnification=1.0,
        immersion_IOR=n1,
        second_lens_IOR=n2,
        wavelength=882e-3,
        objective_NA=0.05,
    )

    wavelength = params.wavelength
    immersion_IOR = params.immersion_IOR
    second_lens_IOR = params.second_lens_IOR

    # Focal lengths of the two lenses and the resulting magnification
    f1 = 0.5
    f2 = 0.25
    mag = -f1 / f2

    system = optic.Optic()
    system.wavelengths.add(wavelength)
    system.fields.set_type(field_type="angle")
    system.fields.add(x=angle_x, y=angle_y)

    system.set_aperture(aperture_type="EPD", value=0.01)

    system.surfaces.add(
        index=0,
        thickness=be.inf,
        material=IdealMaterial(n=immersion_IOR),
    )
    system.surfaces.add(
        index=1,
        surface_type="abbe_lens",
        f=f1,
        thickness=f1 + f2,
        is_stop=True,
        material=IdealMaterial(n=second_lens_IOR),
    )
    system.surfaces.add(
        index=2,
        surface_type="abbe_lens",
        f=f2,
        thickness=f2,
        material=IdealMaterial(n=immersion_IOR),
    )
    system.surfaces.add(index=3, radius=be.inf, material=IdealMaterial(n=immersion_IOR))

    field = resolve_fields(system, "all")
    field = field[0].coord

    frwrd_trace = system.trace(
        Hx=field[0], Hy=field[1], wavelength=wavelength, retain_launch=True
    )

    (
        trace_pos_x,
        trace_pos_y,
        _,
        trace_dir_x,
        trace_dir_y,
        trace_dir_z,
        trace_opl,
    ) = _extract_data_from_trace(frwrd_trace)

    rays_start = frwrd_trace._launch_state

    # Ray positions at the front focal plane of the first lens
    surface_1_x = rays_start.x - (f1 + rays_start.z) * rays_start.L / be.abs(
        rays_start.N
    )
    surface_1_y = rays_start.y - (f1 + rays_start.z) * rays_start.M / be.abs(
        rays_start.N
    )

    surface_1_mask = frwrd_trace.i > 0
    surface_1_x = surface_1_x[surface_1_mask]
    surface_1_y = surface_1_y[surface_1_mask]

    error_threshold = 1e-6
    assert be.allclose(
        trace_dir_y,
        (mag * be.sin(be.deg2rad(angle_y))) * be.ones_like(trace_dir_y),
        atol=error_threshold,
    ) and be.allclose(
        trace_dir_x,
        (mag * be.sin(be.deg2rad(angle_x))) * be.ones_like(trace_dir_x),
        atol=error_threshold,
    ), "The direction of the rays is not the expected value."
    assert be.allclose(
        surface_1_x, mag * trace_pos_x, atol=error_threshold
    ) and be.allclose(
        surface_1_y, mag * trace_pos_y, atol=error_threshold
    ), "The ray position is not correctly scaled by the magnification of the 4f system."
    assert be.allclose(
        be.std(trace_opl), 0, atol=error_threshold
    ), "Forward trace rays do not have equal pathlength."
    assert be.allclose(
        trace_dir_x**2 + trace_dir_y**2 + trace_dir_z**2,
        be.ones_like(trace_dir_x),
        atol=error_threshold,
    ), "Direction cosines do not sum to 1."

@pytest.mark.parametrize(
    "n1, n2",
    [
        (1.0, 1.0),
        (1.2, 0.9),
        (0.9, 1.2),
    ],
)

def test_bidirectional_trace(n1: float, n2: float):
    """
    Test that the Abbe lens interaction model is bidirectional.
    Rays move from a point source through the lens, reflect off a mirror, 
    and then return through the lens to the original object plane.
    
    The test checks that:
    - the rays traced forward and then backward through the lens return to their original state
    - the optical path lengths are equal for all rays and match the expected value
    """
    params = InputParams(
        objective_f=3,
        magnification=1.0,
        immersion_IOR=n1,
        second_lens_IOR=n2,
        wavelength=882e-3,
        objective_NA=0.5,
    )

    # Extract parameters from the InputParams dataclass
    wavelength = params.wavelength
    f = params.objective_f

    system = optic.Optic()

    # Initialize light parameters
    system.wavelengths.add(wavelength)
    system.fields.set_type(field_type="object_height")
    system.fields.add(y=0)

    system.set_aperture(
        aperture_type="EPD", value=23
    )  # Set the aperture to the entrance pupil diameter

    # Build the optical setup with surfaces
    system.surfaces.add(
        index=0,
        thickness=f,
        material=IdealMaterial(n=n1),
    )  # Starting point

    system.surfaces.add(
        index=1,
        surface_type="abbe_lens",
        f=f,
        thickness=f,
        is_stop=True,
        material=IdealMaterial(n=n2),
    )  # Pass through lens

    system.surfaces.add(
        index=2,
        thickness=-f,
        radius=-be.inf,
        material="mirror",
        is_stop=False,
    )  # Reflected by mirror

    system.surfaces.add(
        index=3,
        surface_type="abbe_lens",
        f=f,
        thickness=-f,
        is_stop=True,
        material=IdealMaterial(n=n1),
    )  # Pass through lens again

    # Final surface
    system.surfaces.add(index=4, radius=be.inf, material=IdealMaterial(n=n1))

    # Determine the field coordinates for the rays at the object plane (source)
    field = resolve_fields(system, "all")
    field = field[0].coord

    # Trace the two sequences
    frwrd_trace = system.trace(
        Hx=field[0], Hy=field[1], wavelength=wavelength, retain_launch=True
    )

    # Get original rays
    trace_start = frwrd_trace._launch_state

    # Only take valid rays
    (
        trace_pos_x,
        trace_pos_y,
        _,
        trace_dir_x,
        trace_dir_y,
        trace_dir_z,
        trace_opl,
    ) = _extract_data_from_trace(frwrd_trace)

    # Apply the same mask to the starting state of the rays
    launch_mask = frwrd_trace.i > 0
    start_pos_x = trace_start.x[launch_mask]
    start_pos_y = trace_start.y[launch_mask]
    start_dir_x = trace_start.L[launch_mask]
    start_dir_y = trace_start.M[launch_mask]
    start_dir_z = trace_start.N[launch_mask]

    # Rays must have the same position and direction after the forward and backward trace
    error_threshold = 1e-6
    expected_opl = 2 * (n1 + n2) * f * be.ones_like(trace_opl)

    # Assess that the returned rays match the original rays in position, direction and OPL
    assert be.allclose(trace_pos_x, start_pos_x, atol=error_threshold)
    assert be.allclose(trace_pos_y, start_pos_y, atol=error_threshold)
    assert be.allclose(trace_dir_x, -start_dir_x, atol=error_threshold)
    assert be.allclose(trace_dir_y, -start_dir_y, atol=error_threshold)
    assert be.allclose(trace_dir_z, -start_dir_z, atol=error_threshold)
    assert be.allclose(trace_opl, expected_opl, atol=error_threshold)
    