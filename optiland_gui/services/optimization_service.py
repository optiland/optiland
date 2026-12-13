"""Full OptimizationService for the Optiland GUI.

Manages variable/operand lists, builds ``OptimizationProblem`` objects, and
runs the optimizer in the shared isolated calculation process.
"""

from __future__ import annotations

import copy
import json
import logging
import pickle
from typing import TYPE_CHECKING

from PySide6.QtCore import QObject, Signal, Slot

from .job_records import JobRequest, JobResult, OpticSnapshot

if TYPE_CHECKING:
    from collections.abc import Callable

    from optiland.optic import Optic

logger = logging.getLogger(__name__)


def _remap_inputs(values: dict, mapping: dict[int, int | None]) -> bool:
    """Remap the surface numbers of a definition in place.

    Returns:
        False if a referenced surface was deleted.
    """
    for key, old in list(values.items()):
        is_surface = key == "surface_number" or key.endswith("_surface_idx")
        if is_surface and old in mapping:
            if mapping[old] is None:
                return False
            values[key] = mapping[old]
    return True


class CandidatePreview:
    """GUI-owned copy of the optic that follows a run's variable vector.

    The run itself works on its own copy in the calculation process and
    streams the scaled variable vector ``x``. This class applies each ``x`` to
    a second copy, owned by the GUI thread, through the run's variable list.
    The live document is never touched. Only variable values are written;
    pickups and solves are resolved in the final candidate.

    Args:
        snapshot: The run's starting design.
        variables: The run's variable definitions.
    """

    def __init__(self, snapshot: OpticSnapshot, variables: list[dict]) -> None:
        from optiland.optimization.variable.variable import Variable

        from .optimization_jobs import variable_arguments

        self.optic = snapshot.restore()
        self._variables = [
            Variable(
                self.optic,
                definition["type"],
                **variable_arguments(self.optic, definition),
            )
            for definition in variables
        ]

    def apply(self, x: list[float]) -> list[float]:
        """Write a scaled variable vector to the copy.

        Args:
            x: Scaled values, one per variable, in definition order.

        Returns:
            The resulting physical variable values.
        """
        for variable, value in zip(self._variables, x, strict=True):
            variable.update(value)
        return [float(variable.variable.get_value()) for variable in self._variables]


class OptimizationService(QObject):
    """Manages definitions and accepts owned candidates on the GUI thread.

    Args:
        connector: The :class:`~optiland_gui.optiland_connector.OptilandConnector`
            instance that owns this service.
    """

    progressChanged = Signal(dict)
    #: ``(iteration, merit, x)`` of the run, at most 10 per second.
    stepChanged = Signal(int, float, list)
    completed = Signal(str)
    failed = Signal(str)
    stateChanged = Signal(str)
    candidateAvailable = Signal(bool)
    #: Outcome of the latest run for the result bar: ``{"state": "none" |
    #: "applied" | "retained", "initial_merit", "final_merit", "stale"}``.
    outcomeChanged = Signal(dict)
    #: The definitions were replaced by a file load, undo or surface remap.
    definitionsRestored = Signal()

    #: Section of the GUI state saved with the lens.
    name = "optimization"
    schema = 1

    # ------------------------------------------------------------------
    # Catalog constants
    # ------------------------------------------------------------------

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
    _REQUIRED_KEYS: dict[str, list[str]] = {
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
    _DEFAULT_INPUT_DATA: dict[str, str] = {
        "clearance": '{"surface_number": 1}',
        "edge_thickness": '{"surface_number": 1}',
        "real_x_intercept": '{"surface_number": 1}',
        "real_y_intercept": '{"surface_number": 1}',
        "real_z_intercept": '{"surface_number": 1}',
        "real_x_intercept_lcs": '{"surface_number": 1}',
        "real_y_intercept_lcs": '{"surface_number": 1}',
        "real_z_intercept_lcs": '{"surface_number": 1}',
        "real_L": '{"surface_number": 1}',
        "real_M": '{"surface_number": 1}',
        "real_N": '{"surface_number": 1}',
        "AOI": '{"surface_number": 1}',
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

    # Graphical configuration metadata for operands.
    # Maps operand type -> dict of parameter name -> metadata.
    OPERAND_METADATA: dict[str, dict] = {}  # Populated below

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(self, connector: object) -> None:
        super().__init__(connector if isinstance(connector, QObject) else None)
        self._connector = connector
        self._variables: list[dict] = []
        self._operands: list[dict] = []
        self._optimizer: dict = {"optimizer": None, "settings": {}}
        #: Returns the panel's current algorithm and settings.
        self.optimizer_state_provider: Callable[[], dict] | None = None
        self._request = None
        self._stopping = False
        self._candidate = None
        self._candidate_edit_token = None
        self._applied_edit_token = None
        self._preview: CandidatePreview | None = None
        self._callbacks = (None, None, None)
        #: ``frequency`` is the live-layout refresh rate in frames per second.
        self.preview_options = {"enabled": False, "frequency": 3}
        #: Returns the System Viewer's ``num_rays``/``distribution``, so the
        #: live preview draws the same ray set as the layout.
        self.layout_options_provider: Callable[[], dict] | None = None
        jobs = connector.calculation_jobs
        jobs.progress.connect(self._on_progress)
        jobs.finished.connect(self._on_finished)
        jobs.state_changed.connect(self._on_state_changed)
        self._init_operand_metadata()
        self._init_optimizer_metadata()

    def _init_operand_metadata(self) -> None:
        """Initialize the OPERAND_METADATA dictionary."""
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

        meta = self.OPERAND_METADATA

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

    def _init_optimizer_metadata(self) -> None:
        """Populate the OPTIMIZER_METADATA dictionary."""
        from optiland.optimization.optimizer.scipy import (
            SHGO,
            BasinHopping,
            DifferentialEvolution,
            DualAnnealing,
            LeastSquares,
            OptimizerGeneric,
            OrthogonalDescent,
        )

        from .optimization_jobs import DampedLeastSquares

        meta = self.OPTIMIZER_METADATA

        meta[DampedLeastSquares] = {
            "maxiter": {"type": "int", "default": 1000},
            "tol": {"type": "float", "default": 1e-3, "decimals": 6},
            "scheme": {
                "type": "choice",
                "options": ["forward", "central"],
                "default": "forward",
            },
        }

        meta[OptimizerGeneric] = {
            "method": {
                "type": "choice",
                "options": [
                    "Default",
                    "Nelder-Mead",
                    "Powell",
                    "CG",
                    "BFGS",
                    "L-BFGS-B",
                    "TNC",
                    "COBYLA",
                    "SLSQP",
                    "trust-constr",
                ],
                "default": "Default",
            },
            "maxiter": {"type": "int", "default": 1000},
            "tol": {"type": "float", "default": 1e-3, "decimals": 6},
            "disp": {"type": "bool", "default": True},
        }

        meta[LeastSquares] = {
            "maxiter": {"type": "int", "default": 1000},
            "tol": {"type": "float", "default": 1e-3, "decimals": 6},
            "method_choice": {
                "type": "choice",
                "options": ["lm", "trf", "dogbox"],
                "default": "lm",
            },
            "disp": {"type": "bool", "default": True},
        }

        meta[OrthogonalDescent] = {
            "max_iter": {"type": "int", "default": 100},
            "tol": {"type": "float", "default": 1e-4, "decimals": 6},
        }

        # Global optimizers generally share these
        global_params = {
            "maxiter": {"type": "int", "default": 1000},
            "disp": {"type": "bool", "default": True},
        }
        for cls in [DualAnnealing, DifferentialEvolution, SHGO, BasinHopping]:
            meta[cls] = global_params.copy()

    def get_optimizer_metadata(self, optimizer_cls: type) -> dict:
        """Return optimization parameter metadata for an optimizer class."""
        return self.OPTIMIZER_METADATA.get(optimizer_cls, {})

    # ------------------------------------------------------------------
    # Variable management
    # ------------------------------------------------------------------

    def add_variable(self, var_dict: dict) -> None:
        """Append a variable descriptor.

        Args:
            var_dict: Required keys: ``surface_number`` (int), ``type`` (str).
                Optional keys: ``min_val`` (float|None), ``max_val``
                (float|None), ``coeff_number`` (int|None).
        """
        self._variables.append(dict(var_dict))

    def remove_variable(self, index: int) -> None:
        """Remove a variable by its list index.

        Args:
            index: Zero-based index.
        """
        if 0 <= index < len(self._variables):
            self._variables.pop(index)

    def get_variables(self) -> list[dict]:
        """Return a shallow copy of the variable list."""
        return list(self._variables)

    def set_variable(self, index: int, var_dict: dict) -> None:
        """Replace a variable at *index* with *var_dict*."""
        if 0 <= index < len(self._variables):
            self._variables[index] = dict(var_dict)

    def get_variable_metadata(self, var_type: str) -> dict:
        """Return graphical configuration metadata for a variable type.

        Args:
            var_type: Variable type key.

        Returns:
            Dict of parameter metadata (defaulting to surface_number only).
        """
        return self.VARIABLE_METADATA.get(
            var_type, {"surface_number": {"type": "int", "default": 1}}
        )

    def clear_variables(self) -> None:
        """Remove all registered variables."""
        self._variables.clear()

    def get_variable_current_value(self, var_dict: dict) -> float | None:
        """Read the current physical value for a variable from the live optic.

        Args:
            var_dict: A variable descriptor dict.

        Returns:
            The current float value, or ``None`` if retrieval fails.
        """
        optic = self._connector._optic
        if optic is None:
            return None
        try:
            from optiland.optimization.variable.variable import Variable as _Var

            from .optimization_jobs import variable_arguments

            v = _Var(
                optic,
                var_dict["type"],
                **variable_arguments(optic, var_dict),
            )
            return float(v.variable.get_value())
        except Exception:
            return None

    # ------------------------------------------------------------------
    # Operand management
    # ------------------------------------------------------------------

    def add_operand(self, op_dict: dict) -> None:
        """Append an operand descriptor.

        Args:
            op_dict: Required keys: ``type`` (str), ``category`` (str).
                Optional keys: ``target`` (float|None), ``min_val``
                (float|None), ``max_val`` (float|None), ``weight`` (float),
                ``input_data_str`` (str — JSON without optic).
        """
        self._operands.append(dict(op_dict))

    def remove_operand(self, index: int) -> None:
        """Remove an operand by its list index.

        Args:
            index: Zero-based index.
        """
        if 0 <= index < len(self._operands):
            self._operands.pop(index)

    def get_operands(self) -> list[dict]:
        """Return a shallow copy of the operand list."""
        return list(self._operands)

    def set_operand(self, index: int, op_dict: dict) -> None:
        """Replace an operand at *index* with *op_dict*."""
        if 0 <= index < len(self._operands):
            self._operands[index] = dict(op_dict)

    # ------------------------------------------------------------------
    # GUI state section
    # ------------------------------------------------------------------

    def optimizer_state(self) -> dict:
        """Return ``{"optimizer": class name or None, "settings": {...}}``."""
        if self.optimizer_state_provider is not None:
            try:
                return self.optimizer_state_provider()
            except RuntimeError as exc:  # the panel's widgets are gone
                logger.debug("OptimizationService: no optimizer state: %s", exc)
        return copy.deepcopy(self._optimizer)

    @property
    def restored_optimizer(self) -> dict:
        """The optimizer choice of the last restored state."""
        return copy.deepcopy(self._optimizer)

    def capture(self) -> dict:
        """Return the definitions and optimizer choice for saving and undo."""
        return {
            "variables": copy.deepcopy(self._variables),
            "operands": copy.deepcopy(self._operands),
            **self.optimizer_state(),
        }

    def restore(self, data: dict | None) -> None:
        """Replace the definitions with a captured state.

        Args:
            data: Output of ``capture``; None empties the section.

        Raises:
            ValueError: If the data is malformed. Nothing is changed then.
        """
        data = {} if data is None else data
        variables = data.get("variables", [])
        operands = data.get("operands", [])
        optimizer = data.get("optimizer")
        settings = data.get("settings", {})
        if not (
            isinstance(variables, list)
            and all(
                isinstance(v, dict)
                and isinstance(v.get("type"), str)
                and isinstance(v.get("surface_number"), int)
                for v in variables
            )
            and isinstance(operands, list)
            and all(
                isinstance(o, dict) and isinstance(o.get("type"), str) for o in operands
            )
            and isinstance(optimizer, str | None)
            and isinstance(settings, dict)
        ):
            raise ValueError("Malformed optimization setup.")
        before = self.capture()
        # JSON turns tuple arguments (coeff_tuple, coeff_index) into lists.
        self._variables = [
            {
                key: tuple(value) if isinstance(value, list) else copy.deepcopy(value)
                for key, value in variable.items()
            }
            for variable in variables
        ]
        self._operands = copy.deepcopy(operands)
        self._optimizer = {"optimizer": optimizer, "settings": dict(settings)}
        after = {"variables": self._variables, "operands": operands, **self._optimizer}
        if before != after:
            self.definitionsRestored.emit()

    def remap_surfaces(self, mapping: dict[int, int | None]) -> list[str]:
        """Follow surfaces; drop definitions that lose a surface.

        Args:
            mapping: Old surface number to new number, or None if deleted.

        Returns:
            What was removed, such as ``["2 optimization variables"]``.
        """
        variables, operands, changed = [], [], False
        for variable in self._variables:
            values = dict(variable)
            if _remap_inputs(values, mapping):
                changed |= values != variable
                variables.append(values)
        for operand in self._operands:
            entry = dict(operand)
            inputs = entry.get("input_data")
            as_text = not isinstance(inputs, dict)
            if as_text:
                try:
                    inputs = json.loads(entry.get("input_data_str") or "{}")
                except json.JSONDecodeError:
                    inputs = None
            if isinstance(inputs, dict):
                remapped = dict(inputs)
                if not _remap_inputs(remapped, mapping):
                    continue
                if remapped != inputs:
                    changed = True
                    if as_text:
                        entry["input_data_str"] = json.dumps(remapped)
                    else:
                        entry["input_data"] = remapped
            operands.append(entry)

        removals = []
        for count, noun in (
            (len(self._variables) - len(variables), "optimization variable"),
            (len(self._operands) - len(operands), "operand"),
        ):
            if count:
                removals.append(f"{count} {noun}{'s' if count > 1 else ''}")
        self._variables, self._operands = variables, operands
        if changed or removals:
            # Listeners reapply the optimizer choice: hand them the current one.
            self._optimizer = self.optimizer_state()
            self.definitionsRestored.emit()
        return removals

    def _resolve_wavelength(self, wave_val: str | float) -> float | str:
        """Resolve 'primary' to the actual wavelength float."""
        if wave_val == "primary":
            optic = self._connector._optic
            if optic is not None:
                return float(optic.primary_wavelength)
        return wave_val

    def get_operand_current_value(self, op_dict: dict) -> float | None:
        """Read the current physical value for an operand from the live optic."""
        optic = self._connector._optic
        if optic is None:
            return None
        try:
            from optiland.optimization.operand.operand import Operand

            input_data_val = op_dict.get("input_data")
            if isinstance(input_data_val, dict):
                extra_data = dict(input_data_val)
            else:
                try:
                    extra_data = json.loads(op_dict.get("input_data_str") or "{}")
                except json.JSONDecodeError:
                    extra_data = {}

            op_dict.get("category", "General")
            op_meta = self.OPERAND_METADATA.get(op_dict["type"], {})
            if (
                "wavelength" in op_meta
                and extra_data.get("wavelength", "primary") == "primary"
            ):
                extra_data["wavelength"] = self._resolve_wavelength("primary")

            input_data = {"optic": optic, **extra_data}
            op_inst = Operand(operand_type=op_dict["type"], input_data=input_data)
            return float(op_inst.value)
        except Exception:
            return None

    def get_operand_metadata(self, op_type: str) -> dict:
        """Return graphical configuration metadata for an operand type.

        Args:
            op_type: Operand type key.

        Returns:
            Dict of parameter metadata (empty if none required).
        """
        return self.OPERAND_METADATA.get(op_type, {})

    def clear_operands(self) -> None:
        """Remove all registered operands."""
        self._operands.clear()

    def get_default_input_data_str(self, op_type: str) -> str:
        """Return the default extra-parameter JSON string for an operand type.

        Args:
            op_type: Operand type key.

        Returns:
            A JSON string (optic excluded); defaults to ``"{}"``.
        """
        return self._DEFAULT_INPUT_DATA.get(op_type, "{}")

    def validate_operand_input_data(
        self, op_type: str, input_data_str_or_dict: str | dict | None
    ) -> str | None:
        """Check that *input_data* contains all required keys for *op_type*.

        Args:
            op_type: The operand type key.
            input_data_str_or_dict: JSON string or dict of extra parameters.

        Returns:
            An error message string if validation fails, or ``None`` if valid.
        """
        required = self._REQUIRED_KEYS.get(op_type, [])
        if not required:
            return None

        if isinstance(input_data_str_or_dict, dict):
            data = input_data_str_or_dict
        else:
            try:
                data = json.loads(input_data_str_or_dict or "{}")
            except json.JSONDecodeError:
                return f"Invalid JSON in parameters for '{op_type}'"

        missing = [k for k in required if k not in data]
        if missing:
            return f"'{op_type}' requires parameter(s): {', '.join(missing)}"
        return None

    # ------------------------------------------------------------------
    # Problem construction
    # ------------------------------------------------------------------

    def build_problem(self, optic: object) -> object:
        """Build an :class:`~optiland.optimization.OptimizationProblem`.

        Injects the live optic into each operand's ``input_data`` before adding
        to the problem.

        Args:
            optic: The :class:`~optiland.optic.Optic` instance to optimise.

        Returns:
            A configured ``OptimizationProblem``.
        """
        from optiland.optimization import OptimizationProblem

        problem = OptimizationProblem()

        for vd in self._variables:
            extra: dict = {}
            if vd.get("coeff_number") is not None:
                extra["coeff_number"] = vd["coeff_number"]
            try:
                problem.add_variable(
                    optic,
                    vd["type"],
                    surface_number=vd["surface_number"],
                    min_val=vd.get("min_val"),
                    max_val=vd.get("max_val"),
                    **extra,
                )
            except Exception as exc:
                logger.warning(
                    "OptimizationService: skipping variable %s surface %s: %s",
                    vd.get("type"),
                    vd.get("surface_number"),
                    exc,
                )

        for od in self._operands:
            input_data_val = od.get("input_data")
            if isinstance(input_data_val, dict):
                extra_data = dict(input_data_val)
            else:
                try:
                    extra_data = json.loads(od.get("input_data_str") or "{}")
                except json.JSONDecodeError:
                    extra_data = {}

            # Resolve 'primary' wavelength if it's explicitly 'primary' or
            # if it's missing but the operand expects it (defaulting to primary).
            od.get("category", "General")
            op_meta = self.OPERAND_METADATA.get(od["type"], {})
            if (
                "wavelength" in op_meta
                and extra_data.get("wavelength", "primary") == "primary"
            ):
                extra_data["wavelength"] = self._resolve_wavelength("primary")

            input_data = {"optic": optic, **extra_data}
            try:
                problem.add_operand(
                    operand_type=od["type"],
                    target=od.get("target"),
                    min_val=od.get("min_val"),
                    max_val=od.get("max_val"),
                    weight=od.get("weight", 1.0),
                    input_data=input_data,
                )
            except Exception as exc:
                logger.warning(
                    "OptimizationService: skipping operand %s: %s",
                    od.get("type"),
                    exc,
                )
                tm = getattr(self._connector, "toast_manager", None)
                if tm:
                    tm.notify(f"Operand '{od.get('type')}' skipped: {exc}", "warning")

        return problem

    # ------------------------------------------------------------------
    # Optimizer catalog
    # ------------------------------------------------------------------

    # bounds_mode values: "none" | "required" | "rejected"
    # "required" = all variables must have bounds set
    # "rejected" = no variables may have bounds set
    # "none"     = bounds are optional / ignored
    _BOUNDS_REQUIREMENTS: dict[str, str] = {}  # populated by get_optimizer_groups()

    @staticmethod
    def _build_scipy_method_cls(method: str, base_cls: type) -> type:
        """Create a ScipyMethod subclass locked to *method*."""

        class ScipyMethod(base_cls):  # type: ignore[valid-type]
            def optimize(self, maxiter=1000, disp=True, tol=1e-3, callback=None):
                return super().optimize(
                    method=None if method == "Default" else method,
                    maxiter=maxiter,
                    disp=disp,
                    tol=tol,
                    callback=callback,
                )

        ScipyMethod.__name__ = f"ScipyMethod_{method.replace('-', '_')}"
        return ScipyMethod

    @staticmethod
    def get_optimizer_groups() -> dict[str, list[tuple[str, type, str]]]:
        """Return optimisers organised into ``"Local"`` and ``"Global"`` groups.

        Each entry is a ``(display_name, cls, bounds_mode)`` tuple where
        ``bounds_mode`` is one of ``"none"``, ``"required"``, or ``"rejected"``.

        Returns:
            Ordered dict mapping group name → list of (name, class, bounds_mode).
        """
        from optiland.optimization.optimizer.scipy import (
            SHGO,
            BasinHopping,
            DifferentialEvolution,
            DualAnnealing,
            LeastSquares,
            OptimizerGeneric,
            OrthogonalDescent,
        )

        from .optimization_jobs import DampedLeastSquares

        # The first entry is the panel's default selection.
        local: list[tuple[str, type, str]] = [
            ("Damped Least Squares (native)", DampedLeastSquares, "none"),
            ("Generic (scipy.minimize)", OptimizerGeneric, "none"),
            ("Least Squares", LeastSquares, "none"),
            ("Orthogonal Descent", OrthogonalDescent, "none"),
        ]

        global_: list[tuple[str, type, str]] = [
            ("Dual Annealing [bounds req.]", DualAnnealing, "required"),
            ("Differential Evolution [bounds req.]", DifferentialEvolution, "required"),
            ("SHGO [bounds req.]", SHGO, "required"),
            ("Basin Hopping [no bounds]", BasinHopping, "rejected"),
        ]

        return {"Local": local, "Global": global_}

    # Configuration metadata for optimizers: parameters for .optimize()
    OPTIMIZER_METADATA: dict[type, dict] = {}  # Populated in __init__

    @staticmethod
    def get_optimizer_catalog() -> list[tuple[str, type]]:
        """Return all optimisers as a flat ``(display_name, cls)`` list.

        Returns:
            A list of ``(name, class)`` pairs for all available optimisers.
        """
        catalog: list[tuple[str, type]] = []
        for entries in OptimizationService.get_optimizer_groups().values():
            for name, cls, _ in entries:
                catalog.append((name, cls))
        return catalog

    def validate_bounds_for_optimizer(self, optimizer_cls: type) -> str | None:
        """Check that variable bounds match *optimizer_cls* requirements.

        Args:
            optimizer_cls: The optimizer class to validate against.

        Returns:
            An error message string if validation fails, or ``None`` if valid.
        """
        # Look up bounds_mode from the groups catalog
        bounds_mode = "none"
        for entries in self.get_optimizer_groups().values():
            for _name, cls, mode in entries:
                if cls is optimizer_cls:
                    bounds_mode = mode
                    break

        if bounds_mode == "none":
            return None

        has_all_bounds = all(
            v.get("min_val") is not None and v.get("max_val") is not None
            for v in self._variables
        )
        has_any_bounds = any(
            v.get("min_val") is not None or v.get("max_val") is not None
            for v in self._variables
        )

        if bounds_mode == "required" and not has_all_bounds:
            return (
                f"{optimizer_cls.__name__} requires bounds on all variables. "
                "Set Min/Max for each variable."
            )
        if bounds_mode == "rejected" and has_any_bounds:
            return (
                f"{optimizer_cls.__name__} does not accept bounds. "
                "Remove Min/Max from all variables."
            )
        return None

    # ------------------------------------------------------------------
    # Owned process execution
    # ------------------------------------------------------------------

    @property
    def is_running(self) -> bool:
        """``True`` while an optimisation run is in progress."""
        return self._request is not None

    def run(
        self,
        optimizer_cls: type,
        optimizer_kwargs: dict,
        on_progress: object | None = None,
        on_finished: object | None = None,
        on_error: object | None = None,
    ) -> None:
        """Queue a frozen candidate; callbacks are invoked by GUI-owned slots.

        Args:
            optimizer_cls: Optimizer class (e.g., ``LeastSquares``).
            optimizer_kwargs: Forwarded to ``optimizer.optimize()``.
            on_progress: Optional ``(iteration_count: int) -> None`` callback.
            on_finished: Optional ``(summary: str) -> None`` callback.
            on_error: Optional ``(message: str) -> None`` callback.
        """
        if self.is_running:
            return

        self._callbacks = (on_progress, on_finished, on_error)
        optic = self._connector._optic
        if optic is None:
            self._emit_error("Open an optical system before running optimization.")
            return

        self._stopping = False
        self._candidate = None
        self._applied_edit_token = None
        self.candidateAvailable.emit(False)
        self.outcomeChanged.emit({"state": "none"})
        try:
            if "<locals>" in optimizer_cls.__qualname__:
                raise ValueError(
                    "Optimizer classes must be importable by the calculation process."
                )
            snapshot = OpticSnapshot.capture(optic)
            self._preview = None
            try:
                self._preview = CandidatePreview(snapshot, self._variables)
            except Exception as exc:
                # The run validates the same definitions and reports the error.
                logger.debug("OptimizationService: no candidate preview: %s", exc)
            self._request = self._connector.calculation_jobs.submit(
                "optimization",
                "optiland_gui.services.optimization_jobs:optimize",
                snapshot,
                {
                    "variables": self._variables,
                    "operands": self._operands,
                    "operand_metadata": self.OPERAND_METADATA,
                    "optimizer": (
                        f"{optimizer_cls.__module__}:{optimizer_cls.__qualname__}"
                    ),
                    "optimizer_kwargs": optimizer_kwargs,
                    "preview": self._preview_parameters(),
                },
                cancel_on_document_change=False,
                context={"edit_token": self._connector.document_state.edit_token},
            )
            self.stateChanged.emit("queued")
        except Exception as exc:
            self._emit_error(str(exc))

    def _preview_parameters(self) -> dict:
        """Preview options plus the viewer's current layout ray settings."""
        layout = {}
        if self.layout_options_provider is not None:
            try:
                layout = dict(self.layout_options_provider())
            except Exception as exc:
                logger.debug("OptimizationService: no layout options: %s", exc)
        wanted = {k: layout[k] for k in ("num_rays", "distribution") if k in layout}
        return {**wanted, **self.preview_options}

    def stop(self) -> None:
        """Request cancellation of an in-progress run."""
        if self._request is not None:
            self._stopping = True
            self.stateChanged.emit("cancelling")
            self._connector.calculation_jobs.cancel_target("optimization")

    @Slot(object, str)
    def _on_state_changed(self, request: JobRequest, state: str) -> None:
        if self._request is not None and request.job_id == self._request.job_id:
            self.stateChanged.emit(state)

    @Slot(object, dict)
    def _on_progress(self, request: JobRequest, message: dict) -> None:
        if (
            self._stopping
            or self._request is None
            or request.job_id != self._request.job_id
        ):
            return
        details = message.get("details") or {}
        if "x" in details and self._preview is not None:
            details = {**details, "variables": self._preview.apply(details["x"])}
            self.stepChanged.emit(
                details["iteration"], details["merit"], list(details["x"])
            )
        self.progressChanged.emit(
            {
                "stage": message["stage"],
                **details,
                "definitions_current": self._definitions_match(request),
            }
        )
        callback = self._callbacks[0]
        if callback is not None and "callbacks" in details:
            callback(details["callbacks"])

    def _emit_error(self, message: str) -> None:
        callback = self._callbacks[2]
        self._callbacks = (None, None, None)
        self._request = None
        self._preview = None
        self.failed.emit(message)
        if callback is not None:
            callback(message)

    @Slot(object)
    def _on_finished(self, result: JobResult) -> None:
        if self._request is None or result.request.job_id != self._request.job_id:
            return
        # Keep ownership through document/candidate notifications. A listener
        # must not start another run before this run's callbacks are detached.
        request = self._request
        if result.status == "failed" and not self._stopping:
            self._emit_error(result.error)
            return
        if result.status == "cancelled" or self._stopping:
            summary = "Optimization cancelled. The document was not changed."
        else:
            data = result.data
            current = (
                self._connector.calculation_jobs.is_current(request)
                and request.context["edit_token"]
                == self._connector.document_state.edit_token
                and self._definitions_match(request)
            )
            if current and data["converged"]:
                try:
                    candidate = data["candidate"].restore()
                except Exception as exc:
                    self._emit_error(
                        f"Could not restore the optimized candidate: {exc}"
                    )
                    return
                self._commit(candidate, pickle.loads(request.snapshot.data))
                self._applied_edit_token = self._connector.document_state.edit_token
                self.outcomeChanged.emit(self._outcome("applied", data))
                outcome = "Optimization converged and was applied."
            else:
                self._candidate = data
                self._candidate_edit_token = request.context["edit_token"]
                self.candidateAvailable.emit(True)
                self.outcomeChanged.emit(self._outcome("retained", data))
                outcome = (
                    "Document or optimization definitions changed; "
                    "candidate retained for separate review."
                    if not current
                    else "Optimization stopped without convergence; "
                    "candidate retained for review."
                )
            iterations = data["iterations"]
            if iterations is None:
                iterations = "not reported"
            summary = (
                f"{outcome}\nInitial merit: {data['initial_merit']:.6f}\n"
                f"Final merit: {data['final_merit']:.6f}\n"
                f"Evaluations: {data['evaluations']}; iterations: {iterations}\n"
                f"Elapsed: {data['elapsed']:.2f} s\n{data['message']}"
            )
        callback = self._callbacks[1]
        self._callbacks = (None, None, None)
        self._request = None
        self._preview = None
        self.completed.emit(summary)
        if callback is not None:
            callback(summary)

    def _commit(self, candidate: Optic, previous: dict) -> None:
        self._connector._optic = candidate
        self._connector._undo_redo_manager.add_state(previous)
        self._connector.set_modified(True)
        self._connector.notify_change("replacement")

    def _outcome(self, state: str, data: dict) -> dict:
        return {
            "state": state,
            "initial_merit": data["initial_merit"],
            "final_merit": data["final_merit"],
            "stale": self.candidate_is_stale,
        }

    def _definitions_match(self, request: JobRequest) -> bool:
        return (
            self._variables == request.parameters["variables"]
            and self._operands == request.parameters["operands"]
        )

    @property
    def has_candidate(self) -> bool:
        """``True`` while a finished run's candidate awaits Apply or Discard."""
        return self._candidate is not None

    @property
    def candidate_is_stale(self) -> bool:
        """``True`` if the document was edited since the retained run started."""
        return (
            self._candidate is not None
            and self._connector.document_state.edit_token != self._candidate_edit_token
        )

    @property
    def can_undo_applied(self) -> bool:
        """``True`` while the last applied result is still the newest edit."""
        return (
            self._applied_edit_token is not None
            and self._connector.document_state.edit_token == self._applied_edit_token
            and self._connector._undo_redo_manager.can_undo()
        )

    def apply_candidate(self) -> bool:
        """Apply the retained candidate to the document as one undoable step.

        Returns:
            ``True`` if a candidate was applied, ``False`` if none is retained
            or it could not be restored (it then stays retained).
        """
        if self._candidate is None or self.is_running:
            return False
        data = self._candidate
        try:
            candidate = data["candidate"].restore()
            previous = self._connector._capture_optic_state()
        except Exception as exc:
            logger.warning("OptimizationService: cannot apply candidate: %s", exc)
            return False
        self._candidate = None
        self.candidateAvailable.emit(False)
        self._commit(candidate, previous)
        self._applied_edit_token = self._connector.document_state.edit_token
        self.outcomeChanged.emit(self._outcome("applied", data))
        return True

    def discard_candidate(self) -> None:
        """Drop the retained candidate without touching the document."""
        if self._candidate is None:
            return
        self._candidate = None
        self.candidateAvailable.emit(False)
        self.outcomeChanged.emit({"state": "none"})

    def take_candidate(self) -> dict | None:
        """Detach the retained candidate for an explicit separate-document review."""
        candidate, self._candidate = self._candidate, None
        self.candidateAvailable.emit(False)
        if candidate is not None:
            self.outcomeChanged.emit({"state": "none"})
        return candidate
