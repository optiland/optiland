"""
Tests for the Abbe lens surface type in the custom Optiland package.

Run with:
    pytest tests/test_abbe_lens.py -v

Note: these tests require the custom Optiland version that includes the
`abbe_lens` surface type.
"""

import pytest

import optiland.backend as be
from optiland import optic
from optiland.coatings import SimpleCoating
from optiland.coordinate_system import CoordinateSystem
from optiland.geometries import Plane
from optiland.interactions import AbbeLensInteractionModel
from optiland.materials import IdealMaterial
from optiland.rays import ParaxialRays, RealRays 
from optiland.surfaces import Surface
from optiland.utils import resolve_fields
from optiland import optimization

def _compute_objective_diameter(objective_f, objective_NA, immersion_IOR):
    """
    Compute the diameter of the objective lens from its numerical aperture (NA),
    focal length, and the index of refraction of the immersion medium.
    """
    assert objective_NA <= immersion_IOR, (
        "Objective NA must be less than or equal to the immersion medium's "
        f"index of refraction. Current values: objective_NA = {objective_NA}, "
        f"immersion_IOR = {immersion_IOR}"
    )
    return (
        2
        * objective_f
        * be.tan(be.arcsin(objective_NA / immersion_IOR))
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
    interaction_model = AbbeLensInteractionModel(
        parent_surface=None,
        focal_length=focal_length,
        is_reflective=False,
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
    be.allclose(surface.interaction_model.f, 42)
    assert surface.geometry is not None
    assert surface.material_pre is not None
    assert surface.material_post is not None
    assert surface.aperture is None
    assert surface.interaction_model.coating is not None
    assert surface.interaction_model.bsdf is None
    assert surface.interaction_model.is_reflective is False
    assert surface.surface_type == "abbe_lens"

def test_flip(surface):
    f_initial = be.copy(surface.interaction_model.f)
    surface.interaction_model.flip()
    assert be.allclose(surface.interaction_model.f, f_initial)

def test_to_dict(surface):
    data = surface.interaction_model.to_dict()
    assert "focal_length" in data
    assert be.allclose(data["focal_length"], 42)

def test_from_dict(surface):
    data = surface.interaction_model.to_dict()
    data["material_pre"] = None
    assert surface.interaction_model.from_dict(data, None)

def test_init_rejects_reflective(set_test_backend):
    with pytest.raises(ValueError, match="transmissive only"):
        AbbeLensInteractionModel(
            parent_surface=None,
            focal_length=42,
            is_reflective=True,
        )


@pytest.mark.parametrize("focal_length", [0, -1.0])
def test_init_rejects_non_positive_focal_length(focal_length, set_test_backend):
    with pytest.raises(ValueError, match="must be positive"):
        AbbeLensInteractionModel(
            parent_surface=None,
            focal_length=focal_length,
            is_reflective=False,
        )

def test_trace_paraxial_rays(surface):
    y = be.array([1])
    u = be.array([0])
    z = be.array([-10])
    w = be.array([1])
    rays = ParaxialRays(y, u, z, w)
    traced_rays = surface.trace(rays)
    assert isinstance(traced_rays, ParaxialRays)

def test_trace_real_rays(surface):
    x = be.random_uniform(size=10)
    rays = RealRays(x, x, x, x, x, x, x, x)
    traced_rays = surface.trace(rays)
    assert isinstance(traced_rays, RealRays)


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
    objective_f = 2.5
    magnification = 1.0
    immersion_IOR = n1
    behind_lens_IOR = n2
    wavelength = 882e-3
    objective_NA = 0.05
    f_objective = objective_f
    objective_diameter = _compute_objective_diameter(
        objective_f, objective_NA, immersion_IOR
    )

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
    objective_f = 2.5
    magnification = 1.0
    immersion_IOR = n1
    behind_lens_IOR = n2
    wavelength = 882e-3
    objective_NA = 0.05
    f_objective = objective_f
    objective_diameter = _compute_objective_diameter(
        objective_f, objective_NA, immersion_IOR
    )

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

    Note:
    The equation for the image distance s2 is derived for a ray starting at a distance s1
    on the optical axis (x1=0). Using ray matrices and the paraxial approximation, the image 
    height x4 can be expressed in terms of f, s1, s2, n1, n2 and then equated to zero to 
    find the image distance s2.
    """
    objective_f = 3
    magnification = 1.0
    immersion_IOR = n1
    second_lens_IOR = n2
    wavelength = 882e-3
    objective_NA = 0.05
    f_objective = objective_f
    objective_diameter = _compute_objective_diameter(
        objective_f, objective_NA, immersion_IOR
    )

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
    wavelength = 882e-3
    immersion_IOR = n1
    second_lens_IOR = n2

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
    wavelength = 882e-3
    f = 3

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

OBJECTIVE_F = 20.0  # Focal length of the objective lens in mm
DEFOCUS_DISTANCE = -10.0  # Initial point source defocus in mm


def _create_optical_system(
    n1: float, n2: float, f: float, defocus_distance: float = 0.0
) -> optic.Optic:
    """Create an optical system with an Abbe lens and an on-axis point source.

    Parameters:
        n1: The refractive index of the medium before the lens.
        n2: The refractive index of the medium after the lens.
        f: The focal length of the lens in mm.
        defocus_distance: The defocus distance of the point source in mm.
    """
    wavelength = 882e-3  # Wavelength in micrometers
    objective_NA = 0.82  # Numerical aperture of the objective lens

    system = optic.Optic()

    system.wavelengths.add(wavelength)
    system.fields.set_type(field_type="object_height")
    system.fields.add(y=-5)

    aperture_radius = f * be.tan(be.arcsin(objective_NA / n1))

    system.set_aperture(
        aperture_type="float_by_stop_size",
        value=2 * aperture_radius * n1 * n2 / (n1 + n2),
    )
    # A stop in the back focal plane would put the entrance pupil at infinity.
    # This one is imaged to a pupil of radius aperture_radius, f * n1 / n2
    # behind the lens.
    stop_distance = f * (1 - n1 * n2**2 / (n1 + n2))

    system.surfaces.add(
        index=0,
        radius=be.inf,
        thickness=f + defocus_distance,
        material=IdealMaterial(n=n1),
    )

    system.surfaces.add(
        index=1,
        surface_type="abbe_lens",
        f=f,
        thickness=stop_distance,
        material=IdealMaterial(n=n2),
    )
    system.surfaces.add(
        index=2,
        thickness=f - stop_distance,
        material=IdealMaterial(n=n2),
        is_stop=True,
    )

    # Screen surface at the back focal plane
    system.surfaces.add(
        index=3,
        radius=be.inf,
        material=IdealMaterial(n=n2),
        thickness=0,
        surface_type="standard",
    )
    system.surfaces.add(index=4, radius=be.inf, material=IdealMaterial(n=n2))

    system.surfaces.surfaces[1].set_semi_aperture(r_max=aperture_radius)

    return system


def _compute_perp_ray_directions(
    system: optic.Optic, optimize_for_0N: bool, n_pupil: int = 225
):
    """Mean of the squared perpendicular ray direction cosines (L^2 + M^2) for
    rays traced from an on-axis source through the system.

    Parameters:
        system: The optical system to be evaluated.
        optimize_for_0N: If True, the merit drives N -> 0; otherwise N -> 1.
        n_pupil: The number of points along each axis of the pupil grid.
    """
    p = be.linspace(-1.0, 1.0, n_pupil)
    Px, Py = be.meshgrid(p, p)
    mask = Px**2 + Py**2 <= 1.0
    rays = system.trace_generic(
        Hx=0.0,
        Hy=0.0,
        Px=Px[mask],
        Py=Py[mask],
        wavelength=system.wavelengths.primary_wavelength.value,
    )

    # Ignore extinguished rays
    valid = rays.i > 0
    mean_squared_direction = be.mean((rays.L**2 + rays.M**2)[valid])

    return 1 - mean_squared_direction if optimize_for_0N else mean_squared_direction


def _initialize_custom_optimization(system: optic.Optic, optimize_for_0N: bool = False):
    """Set up the optimization problem, optimizer and merit value history.

    Parameters:
        system: The optical system to be optimized.
        optimize_for_0N: If True, the merit drives N -> 0; otherwise N -> 1.
    """
    merit_history = []

    def _track_merit(optic, optimize_for_0N):
        merit = _compute_perp_ray_directions(optic, optimize_for_0N)
        value = merit.detach() if hasattr(merit, "detach") else merit
        value = value.cpu() if hasattr(value, "cpu") else value
        merit_history.append(float(value.item() if hasattr(value, "item") else value))
        return merit

    optimization.operand.operand_registry.register(
        "ray_directions", _track_merit, overwrite=True
    )

    problem = optimization.OptimizationProblem()
    problem.add_variable(system, "thickness", surface_number=0)
    problem.add_operand(
        "ray_directions",
        target=0.0,
        weight=1.0,
        input_data={"optic": system, "optimize_for_0N": optimize_for_0N},
    )

    optimizer = optimization.OptimizerGeneric(problem)

    return optimizer, problem, merit_history


class TestAbbeLensOptimization:
    @pytest.mark.parametrize(
        "n1, n2",
        [(1.3, 1.0), (1.0, 0.3)],
    )
    def test_optimize_to_collimated_beam(
        self, n1: float, n2: float, set_test_backend
    ) -> None:
        """Optimizing the source position yields a collimated beam, with the
        source at the focal plane of the Abbe lens.
        """
        system = _create_optical_system(
            n1, n2, OBJECTIVE_F, defocus_distance=DEFOCUS_DISTANCE
        )

        optimizer, problem, merit_history = _initialize_custom_optimization(
            system, optimize_for_0N=False
        )
        optimizer.optimize(maxiter=200, tol=1e-9)

        # The point source should end up at the focal plane of the lens
        assert be.allclose(
            system.surfaces.surfaces[0].thickness,
            OBJECTIVE_F,
            rtol=1e-3,
            atol=1e-6,
        )

        # The merit function should have reached zero
        assert be.allclose(merit_history[-1], 0.0, rtol=0, atol=1e-8)

        # The rays should have z-direction cosines close to 1
        ray_z_directions = system.surfaces.surfaces[-1].N
        assert be.allclose(ray_z_directions, 1.0, rtol=1e-3, atol=1e-6)

    def test_optimize_to_perpendicular_rays(self, set_test_backend) -> None:
        """Optimizing the source position drives the rays perpendicular to the
        optical axis, which moves the source far away and leads to total
        internal reflection.
        """
        n1, n2 = 1.0, 0.3

        system = _create_optical_system(
            n1, n2, OBJECTIVE_F, defocus_distance=DEFOCUS_DISTANCE
        )

        optimizer, problem, merit_history = _initialize_custom_optimization(
            system, optimize_for_0N=True
        )
        optimizer.optimize(maxiter=200, tol=1e-9)

        # The point source should end up far away from the lens
        assert system.surfaces.surfaces[0].thickness < -60 * be.ones_like(
            system.surfaces.surfaces[0].thickness
        )

        # The merit function should not reach zero in this case
        assert merit_history[-1] > 0.1

        # The optimum lies on the edge of total internal reflection, where the
        # merit jumps. The merit is evaluated on both sides, because the values
        # of the last line search depend on the platform and the SciPy version.
        distance = float(be.to_numpy(system.surfaces.surfaces[0].thickness).item())
        merits = []
        for shift in (-0.01, 0.01):
            system.updater.set_thickness(distance + shift, 0)
            merits.append(float(_compute_perp_ray_directions(system, True)))
        assert merits[0] < 0.25
        assert merits[1] > 0.95


def _single_abbe_lens(n1: float, n2: float, f: float = 20.0) -> optic.Optic:
    """One Abbe lens between media of index n1 and n2, for an object at infinity."""
    system = optic.Optic()
    system.surfaces.add(
        index=0, thickness=float("inf"), material=IdealMaterial(n1)
    )
    system.surfaces.add(
        index=1,
        surface_type="abbe_lens",
        f=f,
        thickness=f,
        material=IdealMaterial(n2),
        is_stop=True,
    )
    system.surfaces.add(index=2, material=IdealMaterial(n2))
    system.set_aperture("EPD", 0.02)
    system.fields.set_type("angle")
    system.fields.add(y=0.0)
    system.wavelengths.add(0.55, is_primary=True)
    return system


@pytest.mark.parametrize("n1, n2", [(1.0, 1.0), (1.0, 1.5), (1.33, 1.0), (1.33, 1.5)])
class TestAbbeLensFirstOrder:
    def test_focal_lengths(self, n1: float, n2: float, set_test_backend) -> None:
        """The focal planes lie at a distance f in any medium."""
        paraxial = _single_abbe_lens(n1, n2).paraxial
        assert be.allclose(paraxial.f2(), be.array(20.0 * n2))
        assert be.allclose(paraxial.f1(), be.array(-20.0 * n1))
        assert be.allclose(paraxial.F1(), be.array(-20.0))
        assert be.allclose(paraxial.F2(), be.array(0.0), atol=1e-9)

    def test_f2_matches_a_real_ray(self, n1: float, n2: float, set_test_backend):
        system = _single_abbe_lens(n1, n2)
        rays = system.trace_generic(0.0, 0.0, 0.0, 1.0, 0.55)
        f2 = -0.01 * rays.N[0] / rays.M[0]
        assert be.allclose(system.paraxial.f2(), f2, rtol=1e-6)

    def test_matrix_matches_trace(self, n1: float, n2: float, set_test_backend):
        paraxial = _single_abbe_lens(n1, n2).paraxial
        matrix = paraxial.ray_transfer_matrix(1, 1)
        for column, (y0, u0) in enumerate([(1.0, 0.0), (0.0, 1.0)]):
            y, u = paraxial.trace_generic(y0, u0, 0.0, 0.55, skip=1)
            assert be.allclose(matrix[0, column], y[0, 0])
            assert be.allclose(matrix[1, column], u[0, 0])
        determinant = matrix[0, 0] * matrix[1, 1] - matrix[0, 1] * matrix[1, 0]
        assert be.allclose(determinant, be.array(n1 / n2))

    def test_f2_after_save_and_load(self, n1: float, n2: float, set_test_backend):
        system = _single_abbe_lens(n1, n2)
        loaded = optic.Optic.from_dict(system.to_dict())
        assert be.allclose(loaded.paraxial.f2(), system.paraxial.f2())


@pytest.mark.parametrize("rx", [0.0, be.pi])
@pytest.mark.parametrize("mirror", [False, True])
def test_paraxial_focus_matches_real_ray(rx: float, mirror: bool, set_test_backend):
    """The lens focuses along the direction of travel, however it is oriented."""
    system = optic.Optic()
    system.surfaces.add(index=0, z=-float("inf"))
    if mirror:
        system.surfaces.add(index=1, z=0, material="mirror", is_stop=True)
    else:
        system.surfaces.add(index=1, z=-60, is_stop=True)
    system.surfaces.add(index=2, surface_type="abbe_lens", f=20.0, z=-30, rx=rx)
    system.surfaces.add(index=3, z=-50 if mirror else -10)
    system.set_aperture("EPD", 0.02)
    system.fields.set_type("angle")
    system.fields.add(y=0.0)
    system.wavelengths.add(0.55, is_primary=True)

    rays = system.trace_generic(0.0, 0.0, 0.0, 1.0, 0.55)
    y, u = system.paraxial.trace_generic(0.01, 0.0, -61.0, 0.55)
    assert be.allclose(y[-1, 0], rays.y[0], atol=1e-9)
    assert be.allclose(u[-1, 0], rays.M[0] / rays.N[0], rtol=1e-6)
    matrix = system.paraxial.ray_transfer_matrix(1, 3)
    assert be.allclose(matrix[0, 0], be.array(0.0), atol=1e-9)
