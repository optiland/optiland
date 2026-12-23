"""Variable and operand types the optimization GUI offers, with their parameters."""

from __future__ import annotations

OPERAND_CATEGORIES: dict[str, list[str]] = {
    "Paraxial": [
        "f1",
        "f2",
        "F1",
        "F2",
        "P1",
        "P2",
        "N1",
        "N2",
        "EPD",
        "EPL",
        "XPD",
        "XPL",
        "magnification",
        "total_track",
    ],
    "Aberration": [
        "seidel",
        "TSC",
        "SC",
        "CC",
        "TCC",
        "TAC",
        "AC",
        "TPC",
        "PC",
        "DC",
        "TAchC",
        "LchC",
        "TchC",
        "TSC_sum",
        "SC_sum",
        "CC_sum",
        "TCC_sum",
        "TAC_sum",
        "AC_sum",
        "TPC_sum",
        "PC_sum",
        "DC_sum",
        "TAchC_sum",
        "LchC_sum",
        "TchC_sum",
    ],
    "Ray": [
        "real_x_intercept",
        "real_y_intercept",
        "real_z_intercept",
        "real_x_intercept_lcs",
        "real_y_intercept_lcs",
        "real_z_intercept_lcs",
        "clearance",
        "real_L",
        "real_M",
        "real_N",
        "rms_spot_size",
        "OPD_difference",
        "AOI",
    ],
    "Lens": ["edge_thickness"],
}

COMMON_VARIABLE_TYPES: list[tuple[str, str]] = [
    ("Radius", "radius"),
    ("Thickness", "thickness"),
    ("Conic", "conic"),
    ("Asphere Coeff", "asphere_coeff"),
    ("Index", "index"),
    ("Tilt", "tilt"),
    ("Decenter", "decenter"),
]

# Required extra keys (beyond 'optic') per operand type.
# Deprecated: use OPERAND_METADATA instead.
REQUIRED_KEYS: dict[str, list[str]] = {
    "clearance": ["surface_number"],
    "edge_thickness": ["surface_number"],
    "real_x_intercept": ["surface_number"],
    "real_y_intercept": ["surface_number"],
    "real_z_intercept": ["surface_number"],
    "real_x_intercept_lcs": ["surface_number"],
    "real_y_intercept_lcs": ["surface_number"],
    "real_z_intercept_lcs": ["surface_number"],
    "real_L": ["surface_number"],
    "real_M": ["surface_number"],
    "real_N": ["surface_number"],
    "AOI": ["surface_number"],
    "seidel": ["seidel_number", "surface_number"],
}

# Default extra input_data (JSON string, optic excluded) per operand type.
# Deprecated: use OPERAND_METADATA instead.
DEFAULT_INPUT_DATA: dict[str, str] = {
    **dict.fromkeys(
        (
            "clearance",
            "edge_thickness",
            "real_x_intercept",
            "real_y_intercept",
            "real_z_intercept",
            "real_x_intercept_lcs",
            "real_y_intercept_lcs",
            "real_z_intercept_lcs",
            "real_L",
            "real_M",
            "real_N",
            "AOI",
        ),
        '{"surface_number": 1}',
    ),
    "seidel": '{"seidel_number": 0, "surface_number": 1}',
}

# Graphical configuration metadata for variables.
# Maps variable type -> dict of parameter name -> metadata.
VARIABLE_METADATA: dict[str, dict] = {
    "radius": {},
    "thickness": {},
    "conic": {},
    "asphere_coeff": {
        "coeff_number": {"type": "int", "default": 0, "min": 0, "max": 20}
    },
    "index": {"wavelength": {"type": "wavelength", "default": "primary"}},
    "tilt": {"axis": {"type": "choice", "options": ["x", "y"], "default": "x"}},
    "decenter": {"axis": {"type": "choice", "options": ["x", "y"], "default": "x"}},
    "polynomial_coeff": {"coeff_index": {"type": "int", "default": 0}},
    "chebyshev_coeff": {"coeff_index": {"type": "int", "default": 0}},
    "zernike_coeff": {"coeff_index": {"type": "int", "default": 0}},
    "reciprocal_radius": {},
    "forbes_qbfs_coeff": {"coeff_number": {"type": "int", "default": 0}},
    "forbes_qnormalslope_coeff": {"coeff_number": {"type": "int", "default": 0}},
    "forbes_q2d_coeff": {"coeff_number": {"type": "int", "default": 0}},
    "norm_radius": {},
    "nurbs_control_point": {"coeff_index": {"type": "int", "default": 0}},
    "nurbs_weight": {"coeff_index": {"type": "int", "default": 0}},
}


def _operand_metadata() -> dict[str, dict]:
    """Return the parameter metadata of every operand type that has parameters."""
    # Common parameter groups
    std_ray = {
        "surface_number": {"type": "int", "default": 1},
        "Hx": {"type": "float", "default": 0.0},
        "Hy": {"type": "float", "default": 0.0},
        "Px": {"type": "float", "default": 0.0},
        "Py": {"type": "float", "default": 0.0},
        "wavelength": {"type": "wavelength", "default": "primary"},
    }
    dist_ray = {
        "surface_number": {"type": "int", "default": 1},
        "Hx": {"type": "float", "default": 0.0},
        "Hy": {"type": "float", "default": 0.0},
        "num_rays": {"type": "int", "default": 6},
        "wavelength": {"type": "wavelength", "default": "primary"},
        "distribution": {
            "type": "choice",
            "options": ["hexapolar", "grid", "uniform", "random"],
            "default": "hexapolar",
        },
    }

    meta: dict[str, dict] = {}

    # Aberrations
    for op in [
        "TSC",
        "SC",
        "CC",
        "TCC",
        "TAC",
        "AC",
        "TPC",
        "PC",
        "DC",
        "TAchC",
        "LchC",
        "TchC",
    ]:
        meta[op] = {"surface_number": {"type": "int", "default": 1}}

    meta["seidel"] = {
        "seidel_number": {"type": "int", "default": 1, "min": 1, "max": 5},
        "surface_number": {"type": "int", "default": 1},
    }

    # Ray Intercepts and Cosines
    for op in [
        "real_x_intercept",
        "real_y_intercept",
        "real_z_intercept",
        "real_x_intercept_lcs",
        "real_y_intercept_lcs",
        "real_z_intercept_lcs",
        "real_L",
        "real_M",
        "real_N",
        "AOI",
    ]:
        meta[op] = std_ray.copy()

    # Others
    meta["rms_spot_size"] = dist_ray.copy()
    meta["OPD_difference"] = {
        "Hx": {"type": "float", "default": 0.0},
        "Hy": {"type": "float", "default": 0.0},
        "num_rays": {"type": "int", "default": 6},
        "wavelength": {"type": "wavelength", "default": "primary"},
        "distribution": {
            "type": "choice",
            "options": ["gaussian_quad", "hexapolar", "grid"],
            "default": "gaussian_quad",
        },
    }

    meta["edge_thickness"] = {"surface_number": {"type": "int", "default": 1}}

    # Clearance is special
    meta["clearance"] = {
        "line_ray_surface_idx": {"type": "int", "default": 1},
        "line_ray_field_coords": {"type": "tuple", "default": [0.0, 0.0]},
        "line_ray_pupil_coords": {"type": "tuple", "default": [0.0, 0.0]},
        "point_ray_surface_idx": {"type": "int", "default": 1},
        "point_ray_field_coords": {"type": "tuple", "default": [0.0, 0.0]},
        "point_ray_pupil_coords": {"type": "tuple", "default": [0.0, 0.0]},
        "wavelength": {"type": "wavelength", "default": "primary"},
    }
    return meta


# Graphical configuration metadata for operands.
# Maps operand type -> dict of parameter name -> metadata.
OPERAND_METADATA: dict[str, dict] = _operand_metadata()
