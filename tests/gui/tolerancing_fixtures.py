"""Small tolerancing problem shared by the handler, service and panel tests."""

from __future__ import annotations

import threading

import optiland.backend as be
from optiland.optic import Optic
from optiland_gui.services.tolerancing_model import (
    Criterion,
    MonteCarloSettings,
    ToleranceRow,
    ToleranceSetup,
)


def singlet() -> Optic:
    optic = Optic()
    optic.surfaces.add(index=0, radius=be.inf, thickness=be.inf)
    optic.surfaces.add(index=1, radius=50.0, thickness=5.0, material="N-BK7")
    optic.surfaces.add(index=2, radius=-50.0, thickness=47.0, is_stop=True)
    optic.surfaces.add(index=3)
    optic.set_aperture(aperture_type="EPD", value=10.0)
    optic.fields.set_type("angle")
    optic.fields.add(y=0.0)
    optic.wavelengths.add(value=0.55, is_primary=True)
    return optic


def setup(trials: int = 12, seed: int | None = 7, workers: int = 1) -> ToleranceSetup:
    rows = [
        ToleranceRow("r1", "radius", {"surface_number": 1}, -0.5, 0.5),
        ToleranceRow("t1", "thickness", {"surface_number": 1}, -0.1, 0.2),
        # same label as r1: results must still be kept apart
        ToleranceRow("r1b", "radius", {"surface_number": 1}, -0.1, 0.1),
    ]
    spot = {
        "surface_number": -1,
        "Hx": 0.0,
        "Hy": 0.0,
        "num_rays": 3,
        "wavelength": "primary",
        "distribution": "hexapolar",
    }
    criteria = [
        Criterion("efl", "f2", {}, "EFL", "<=", 50.0, budget=0.5),
        Criterion("spot", "rms_spot_size", spot, "RMS spot"),
    ]
    return ToleranceSetup(
        rows=rows,
        criteria=criteria,
        mc=MonteCarloSettings(trials=trials, seed=seed, workers=workers),
    )


class Recorder:
    """A ``progress`` callable that keeps every message."""

    def __init__(self) -> None:
        """Start empty."""
        self.messages: list[dict] = []
        self.cancelled = threading.Event()

    def __call__(self, stage, completed=None, total=None, *, details=None) -> None:
        """Keep one message."""
        self.messages.append(
            {
                "stage": stage,
                "completed": completed,
                "total": total,
                "details": details,
            }
        )

    def rows(self) -> list[dict]:
        """Return every streamed row."""
        return [
            row for m in self.messages for row in (m["details"] or {}).get("rows", [])
        ]
