"""A connector with a lens that has three configurations, for several tests."""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

from optiland.samples.objectives import CookeTriplet
from optiland_gui.configurations.model import ParameterKey
from optiland_gui.optiland_connector import OptilandConnector
from tests.gui.test_calculation_jobs import wait_for

if TYPE_CHECKING:
    from optiland.optic import Optic

GAP2 = ParameterKey("surface", "thickness", 2)
GAP4 = ParameterKey("surface", "thickness", 4)
RADIUS = ParameterKey("surface", "radius", 1)
APERTURE = ParameterKey("system", "aperture")
MAX_FIELD = ParameterKey("system", "max_field")


def goal(kind: str = "f2", target: float = 50.0, **inputs) -> dict:
    """Return an operand definition."""
    return {
        "type": kind,
        "category": "Paraxial",
        "target": target,
        "min_val": None,
        "max_val": None,
        "weight": 1.0,
        "input_data": inputs,
    }


def variable(kind: str, surface: int, low=None, high=None) -> dict:
    """Return a variable definition."""
    return {"type": kind, "surface_number": surface, "min_val": low, "max_val": high}


class Bench:
    """The connector, its services and the toasts that they showed."""

    def __init__(self, optic: Optic | None = None) -> None:
        self.toasts: list[tuple[str, str]] = []
        self.connector = OptilandConnector()
        self.connector.toast_manager = self
        self.connector.load_optic_from_object(optic or CookeTriplet())
        self.document = self.connector.document
        self.optimization = self.connector.optimization_service
        self.service = self.connector.configurations
        self.cells = self.service.cells

    def notify(self, message: str, severity: str, **details) -> None:
        self.toasts.append((message, details.get("sub_message") or ""))

    @property
    def table(self):
        return self.service.configurations

    @property
    def ids(self) -> list[str]:
        return [c.id for c in self.table.configurations]

    @property
    def names(self) -> list[str]:
        return [c.name for c in self.table.configurations]

    def add_two(self, *keys: ParameterKey) -> list[str]:
        """Make Wide, Mid and Tele with rows for the keys; Wide stays active."""
        for name in ("Mid", "Tele"):
            self.service.update(self.service.add(), name=name)
        self.service.update(self.ids[0], name="Wide")
        for key in keys:
            assert self.cells.add_row(key)
        return self.ids

    def value(self, key: ParameterKey, configuration_id: str | None = None) -> float:
        """Return the value of a configuration, the active one if None."""
        return self.service.column(configuration_id or self.table.active_id)[key].value

    def everything(self) -> dict:
        """Return lens and setup, as an undo step records them."""
        return self.service.state()


@contextmanager
def open_bench(qapp, optic: Optic | None = None):
    """Yield a bench and stop its worker afterwards."""
    bench = Bench(optic)
    try:
        yield bench
    finally:
        jobs = bench.connector.calculation_jobs
        jobs.shutdown()
        wait_for(qapp, lambda: jobs._process is None)
