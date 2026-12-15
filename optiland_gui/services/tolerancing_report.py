"""Self-contained tolerancing report as HTML, or PDF.

:func:`collect_report` copies what a report needs on the GUI thread.
:func:`render_html` and :func:`write_report` use only that copy and the
object API of matplotlib, so they can run on another thread.
"""

from __future__ import annotations

import base64
import html
import io
import math
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from optiland_gui.services.tolerance_tables import TYPE_LABELS, target_label
from optiland_gui.services.tolerancing_service import meets, wilson_interval
from optiland_gui.services.tolerancing_units import family_of, to_display, unit_for

if TYPE_CHECKING:
    from collections.abc import Sequence

#: Tolerances shown per tornado chart.
TOP_TOLERANCES = 20
_IMAGE_WIDTH = 640
_INK, _GRID = "#1F2328", "#D9DEE3"
_MINUS, _PLUS, _LINE, _LIMIT = "#137F73", "#7A48B0", "#0B66A8", "#B26A00"
_STYLE = """
body { font-family: sans-serif; color: #1F2328; background: #FFFFFF; }
table { border-collapse: collapse; margin-bottom: 8px; }
th, td { border: 1px solid #C8CED5; padding: 3px 8px; text-align: left; }
th { background: #EEF1F4; }
.warning { color: #9A5B00; }
"""


def collect_report(service: Any, lens_name: str = "") -> dict:
    """Copy everything a report shows out of the service.

    Args:
        service: The tolerancing service.
        lens_name: Name of the lens.

    Returns:
        Plain data that is safe to render on another thread.
    """
    setup = service.setup
    report: dict = {
        "lens": lens_name or "Untitled lens",
        "version": _optiland_version(),
        "created": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "tolerances": [_tolerance_line(row, setup.display_units) for row in setup.rows],
        "criteria": [_criterion_line(c) for c in setup.criteria],
        "compensators": _compensator_lines(setup),
        "sensitivity": None,
        "monte_carlo": None,
    }

    data = service.last_sensitivity
    if data is not None:
        report["sensitivity"] = {
            "stale": service.is_result_stale(data),
            "criteria": _sensitivity_sections(data),
        }

    data = service.last_monte_carlo
    if data is not None:
        report["monte_carlo"] = _monte_carlo(data, setup, service.is_result_stale(data))
    return report


def _criterion_line(criterion: Any) -> list[str]:
    """Return the table cells of one criterion."""
    limit = "-"
    if criterion.limit_op and criterion.limit is not None:
        limit = f"{criterion.limit_op} {criterion.limit:g}"
    budget = "-" if criterion.budget is None else f"{criterion.budget:g}"
    return [
        criterion.label or criterion.operand_type,
        criterion.operand_type,
        limit,
        budget,
        "yes" if criterion.enabled else "no",
    ]


def _compensator_lines(setup: Any) -> list[str]:
    """Return the names of quick focus and the enabled compensators."""
    lines = ["Quick focus (image distance)"] if setup.quick_focus else []
    lines += [
        f"{c.variable_type} {target_label(c.kwargs)}".strip()
        for c in setup.compensators
        if c.enabled
    ]
    return lines


def _sensitivity_sections(data: Any) -> list[dict]:
    """Return the tornado data of every criterion that has a nominal value."""
    sections = []
    for entry in data.meta["criteria"]:
        uid = entry["uid"]
        nominal = data.nominal.get(uid)
        if nominal is None:
            continue
        sides = {(r["uid"], r["side"]): r["criteria"][uid] for r in data.rows}
        bars = [
            (
                t["label"],
                sides[t["uid"], "minus"] - nominal,
                sides[t["uid"], "plus"] - nominal,
            )
            for t in data.meta["tolerances"]
        ]
        bars.sort(key=_magnitude, reverse=True)
        sections.append(
            {
                "label": entry["label"],
                "nominal": nominal,
                "rss": data.rss[uid],
                "bars": bars[:TOP_TOLERANCES],
                "total": len(bars),
            }
        )
    return sections


def _optiland_version() -> str:
    try:
        return version("optiland")
    except PackageNotFoundError:  # run from a source tree
        return "(source tree)"


def _magnitude(bar: tuple[str, float, float]) -> float:
    largest = max(abs(bar[1]), abs(bar[2]))
    return math.inf if math.isnan(bar[1]) or math.isnan(bar[2]) else largest


def _tolerance_line(row: Any, display_units: dict) -> list[str]:
    family = family_of(row.type) or "conic"
    unit = unit_for(family, display_units.get(family))
    if unit.of_nominal:
        unit = unit_for(family)
    low = to_display(row.minus, family, unit.key)
    high = to_display(row.plus, family, unit.key)
    return [
        TYPE_LABELS.get(row.type, row.type),
        target_label(row.target),
        f"{low:+.4g}",
        f"{high:+.4g}",
        unit.label,
        row.distribution,
        f"{row.source} {row.source_name}".strip(),
        "yes" if row.enabled else "no",
    ]


def _yield_rows(
    records: list[dict], judged: list[dict], limits: dict, passes: dict
) -> list[list[str]]:
    """Return the yield table: all criteria together, then each judged one.

    Args:
        records: The Monte Carlo trial records.
        judged: Criterion entries that have a yield limit.
        limits: Criterion uid to ``(operator, limit)``.
        passes: Criterion uid to one pass flag per record.
    """
    if not (judged and records):
        return []
    combined = sum(all(column) for column in zip(*passes.values(), strict=True))
    counts = [("All criteria", "", combined)]
    counts += [
        (e["label"], "{} {:g}".format(*limits[e["uid"]]), sum(passes[e["uid"]]))
        for e in judged
    ]
    yields = []
    for label, limit, passed in counts:
        low, high = wilson_interval(passed, len(records))
        yields.append(
            [
                label,
                limit,
                f"{passed} / {len(records)}",
                f"{100 * passed / len(records):.1f}%",
                f"{100 * low:.1f} to {100 * high:.1f}%",
            ]
        )
    return yields


def _monte_carlo(data: Any, setup: Any, stale: bool) -> dict:
    records = list(data.records)
    criteria = {c.uid: c for c in setup.criteria}
    limits = {
        uid: (c.limit_op, c.limit)
        for uid, c in criteria.items()
        if c.limit_op and c.limit is not None
    }
    usable = [r for r in records if not r["failed"]]
    judged = [e for e in data.meta["criteria"] if e["uid"] in limits]
    passes = {
        e["uid"]: [
            not r["failed"] and meets(r["criteria"][e["uid"]], *limits[e["uid"]])
            for r in records
        ]
        for e in judged
    }
    yields = _yield_rows(records, judged, limits, passes)
    return {
        "stale": stale,
        "seed": data.seed,
        "total": data.total,
        "done": len(records),
        "failed": len(records) - len(usable),
        "complete": data.complete,
        "yields": yields,
        "criteria": [
            {
                "label": e["label"],
                "limit": limits.get(e["uid"], (None, None))[1],
                "nominal": data.nominal.get(e["uid"]),
                "values": [r["criteria"][e["uid"]] for r in usable],
            }
            for e in data.meta["criteria"]
        ],
        "compensators": [
            {
                "label": c["label"],
                "values": [
                    r["compensators"][c["key"]]
                    for r in usable
                    if c["key"] in r["compensators"]
                ],
            }
            for c in data.meta["compensators"]
        ],
    }


# -- figures --------------------------------------------------------------


def _figure(height: float, columns: int = 1) -> tuple[Figure, list]:
    figure = Figure(figsize=(8, height), dpi=110, facecolor="white")
    FigureCanvasAgg(figure)
    axes = [figure.add_subplot(1, columns, k + 1) for k in range(columns)]
    for axis in axes:
        axis.set_facecolor("white")
        axis.tick_params(colors=_INK, labelcolor=_INK, labelsize=8)
        for spine in axis.spines.values():
            spine.set_edgecolor(_INK)
        axis.grid(True, color=_GRID, linewidth=0.6)
        axis.set_axisbelow(True)
    return figure, axes


def _image(figure: Figure, alt: str) -> str:
    figure.tight_layout()
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", facecolor="white")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return (
        f'<p><img src="data:image/png;base64,{encoded}" width="{_IMAGE_WIDTH}" '
        f'alt="{html.escape(alt)}"></p>'
    )


def _tornado(section: dict) -> str:
    bars = section["bars"]
    figure, (axis,) = _figure(1.2 + 0.24 * len(bars))
    places = np.arange(len(bars))
    for index, (color, name) in enumerate(((_MINUS, "minus"), (_PLUS, "plus")), 1):
        values = [b[index] if math.isfinite(b[index]) else 0.0 for b in bars]
        axis.barh(places + (index - 1.5) * 0.35, values, 0.35, color=color, label=name)
    axis.set_yticks(places, [b[0] for b in bars])
    axis.invert_yaxis()
    axis.axvline(0, color=_INK, linewidth=0.8)
    axis.set_xlabel("Change from nominal", color=_INK, fontsize=8)
    axis.legend(fontsize=8, facecolor="white", labelcolor=_INK)
    return _image(figure, f"Tornado chart of {section['label']}")


def _distribution(entry: dict) -> str:
    values = np.sort(np.asarray(entry["values"], dtype=float))
    values = values[np.isfinite(values)]
    if not values.size:
        return "<p>No trials to plot.</p>"
    figure, (histogram, cdf) = _figure(2.8, 2)
    histogram.hist(values, bins=30, color=_LINE)
    histogram.set_title("Histogram", color=_INK, fontsize=9)
    cdf.plot(values, np.arange(1, values.size + 1) / values.size, color=_LINE)
    cdf.set_title("Cumulative fraction", color=_INK, fontsize=9)
    if entry.get("limit") is not None:
        for axis in (histogram, cdf):
            axis.axvline(entry["limit"], color=_LIMIT, linestyle="--")
    return _image(figure, f"Distribution of {entry['label']}")


# -- HTML -----------------------------------------------------------------


def _table(head: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    if not rows:
        return "<p>None.</p>"
    lines = ['<table border="1" cellspacing="0" cellpadding="3">', "<tr>"]
    lines += [f"<th>{html.escape(str(cell))}</th>" for cell in head]
    lines.append("</tr>")
    for row in rows:
        cells = "".join(f"<td>{html.escape(str(cell))}</td>" for cell in row)
        lines.append(f"<tr>{cells}</tr>")
    lines.append("</table>")
    return "".join(lines)


def _statistics(entries: list[dict]) -> str:
    rows = []
    for entry in entries:
        values = np.asarray(entry["values"], dtype=float)
        values = values[np.isfinite(values)]
        if not values.size:
            continue
        rows.append(
            [entry["label"]]
            + [
                f"{number:.6g}"
                for number in (
                    values.mean(),
                    values.std(),
                    values.min(),
                    *np.percentile(values, [50, 90, 98]),
                    values.max(),
                )
            ]
        )
    return _table(["Quantity", "Mean", "Std", "Min", "50%", "90%", "98%", "Max"], rows)


_STALE_NOTICE = (
    '<p class="warning">The lens or setup changed after this run: these '
    "results are out of date.</p>"
)


def _sensitivity_html(sensitivity: dict) -> list[str]:
    """Return the HTML parts of the sensitivity section."""
    parts = ["<h2>Sensitivity</h2>"]
    if sensitivity["stale"]:
        parts.append(_STALE_NOTICE)
    for section in sensitivity["criteria"]:
        parts.append(f"<h3>{html.escape(section['label'])}</h3>")
        parts.append(
            f"<p>Nominal {section['nominal']:.6g} &middot; RSS predicted change "
            f"{section['rss']:.4g}. Showing {len(section['bars'])} of "
            f"{section['total']} tolerances.</p>"
        )
        parts.append(_tornado(section))
    return parts


def _monte_carlo_html(mc: dict) -> list[str]:
    """Return the HTML parts of the Monte Carlo section."""
    parts = ["<h2>Monte Carlo</h2>"]
    if mc["stale"]:
        parts.append(_STALE_NOTICE)
    summary = (
        f"Seed {mc['seed']} &middot; {mc['done']} of {mc['total']} trials &middot; "
        f"{mc['failed']} failed (counted as fail for yield, excluded from "
        "statistics)."
    )
    if not mc["complete"]:
        summary += " Partial result."
    parts.append(f"<p>{summary}</p><h3>Yield</h3>")
    parts.append(
        _table(
            ["Criterion", "Limit", "Passed", "Yield", "95% CI (Wilson)"],
            mc["yields"],
        )
        if mc["yields"]
        else "<p>No criterion has a yield limit.</p>"
    )
    parts.append("<h3>Criteria statistics</h3>")
    parts.append(_statistics(mc["criteria"]))
    for entry in mc["criteria"]:
        parts.append(f"<h3>{html.escape(entry['label'])}</h3>")
        parts.append(_distribution(entry))
    parts.append("<h3>Compensator statistics</h3>")
    parts.append(_statistics(mc["compensators"]))
    return parts


def render_html(report: dict) -> str:
    """Return the report as one HTML document with embedded images.

    Args:
        report: From :func:`collect_report`.
    """
    parts = [
        "<!DOCTYPE html><html><head><meta charset='utf-8'>",
        f"<title>Tolerance report</title><style>{_STYLE}</style></head><body>",
        f"<h1>Tolerance report: {html.escape(report['lens'])}</h1>",
        f"<p>Optiland {html.escape(report['version'])} &middot; "
        f"{report['created']}</p>",
        "<h2>Tolerances</h2>",
        _table(
            ["Type", "Target", "Minus", "Plus", "Unit", "Distribution", "Source", "On"],
            report["tolerances"],
        ),
        "<h2>Criteria</h2>",
        _table(
            ["Criterion", "Operand", "Yield limit", "Inverse budget", "On"],
            report["criteria"],
        ),
        "<h2>Compensators</h2>",
        _table(["Compensator"], [[name] for name in report["compensators"]]),
    ]
    if report["sensitivity"] is not None:
        parts += _sensitivity_html(report["sensitivity"])
    if report["monte_carlo"] is not None:
        parts += _monte_carlo_html(report["monte_carlo"])
    parts.append("</body></html>")
    return "".join(parts)


def write_report(report: dict, path: str) -> None:
    """Write the report; a ``.pdf`` path gives a PDF, anything else HTML.

    Args:
        report: From :func:`collect_report`.
        path: Destination file.

    Raises:
        OSError: If the file cannot be written.
    """
    document = render_html(report)
    if Path(path).suffix.lower() == ".pdf":
        _write_pdf(document, path)
    else:
        Path(path).write_text(document, encoding="utf-8")


def _write_pdf(document: str, path: str) -> None:
    from PySide6.QtCore import QMarginsF
    from PySide6.QtGui import QPageLayout, QPageSize, QPdfWriter, QTextDocument

    # fail with a reason: QPdfWriter only logs when it cannot open the file
    with open(path, "wb"):
        pass
    writer = QPdfWriter(path)
    writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
    writer.setPageMargins(QMarginsF(12, 12, 12, 12), QPageLayout.Unit.Millimeter)
    writer.setResolution(96)  # image widths are in pixels
    text = QTextDocument()
    text.setHtml(document)
    text.print_(writer)
