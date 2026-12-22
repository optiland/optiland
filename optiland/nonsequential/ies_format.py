"""Reading and writing IES LM-63 photometric files.

The standard itself is not public. The layout used here comes from public
descriptions of it:

- the reader and its comments in Radiance (``src/cv/ies2rad.c``, LBNL): the
  version lines, the 13 header values, separators, and what the value after the
  ballast factor means in each version;
- the ``eulumdat`` crate (``ies.rs`` on docs.rs): the angle ranges, the file
  generation types of LM-63-2019 and absolute photometry;
- "About IES Standard File Format" (Autodesk): nadir is vertical angle 0, and
  the last horizontal angle gives the symmetry;
- "Photometric File Type C" (AGi32): horizontal angles run counterclockwise in
  a plan view.

Anything these sources do not settle is rejected, not guessed.

Kramer Harrison, 2026
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_VERSION_LINES = {
    "IESNA91": 1991,
    "IESNA:LM-63-1995": 1995,
    "IESNA:LM-63-2002": 2002,
    "IES:LM-63-2019": 2019,
}
_MM_PER_UNIT = {1: 304.8, 2: 1000.0}  # feet, metres
_PHOTOMETRIC_TYPES = {1: "C", 2: "B", 3: "A"}
_VERTICAL_RANGES = ((0.0, 90.0), (90.0, 180.0), (0.0, 180.0))
_HORIZONTAL_ENDS = (0.0, 90.0, 180.0, 360.0)
_ANGLE_TOLERANCE_DEG = 1e-6
_VALUES_PER_LINE = 10
_COMPUTER_SIMULATION = "1.00010"  # LM-63-2019 file generation type


@dataclass(frozen=True)
class IESPhotometry:
    """The contents of an LM-63 file with Type C photometry.

    Attributes:
        version: Year of the LM-63 edition that the file follows.
        vertical_deg: Vertical angles [deg], shape (n_v,); 0 is nadir.
        horizontal_deg: Horizontal angles [deg] as in the file, shape (n_h,).
            The last one is 0, 90, 180 or 360 and gives the symmetry.
        candela: Luminous intensity [cd], shape (n_v, n_h), with the multiplier
            and the ballast factors applied.
        opening_mm: Width, length and height of the luminous opening [mm]. A
            negative value marks a round shape. The public descriptions
            disagree on which photometric plane the length lies in, so nothing
            is derived from it.
        input_watts: Electrical input power [W].
        keywords: Text of each ``[KEYWORD]``.
    """

    version: int
    vertical_deg: np.ndarray
    horizontal_deg: np.ndarray
    candela: np.ndarray
    opening_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    input_watts: float = 0.0
    keywords: dict[str, str] = field(default_factory=dict)

    def expanded(self) -> tuple[np.ndarray, np.ndarray]:
        """Undo the horizontal symmetry.

        Returns:
            Horizontal angles [deg] from 0 to 360, and the candela values on
            them, shape (n_v, len(angles)).
        """
        angles, candela = self.horizontal_deg, self.candela
        if angles.size == 1:
            return np.array([0.0, 360.0]), np.repeat(candela, 2, axis=1)
        for end in (90.0, 180.0):
            if angles[-1] == end:
                angles = np.concatenate([angles, 2.0 * end - angles[-2::-1]])
                candela = np.concatenate([candela, candela[:, -2::-1]], axis=1)
        return angles, candela


class _Values:
    """The numbers after ``TILT=NONE``, read in order as a flat stream."""

    def __init__(self, path: Path, lines: Sequence[str], first_line: int) -> None:
        self._path = path
        self._tokens = [
            (token, number)
            for number, line in enumerate(lines, start=first_line)
            for token in re.split(r"[\s,]+", line)
            if token
        ]
        self._next = 0

    def number(self, name: str) -> float:
        """Read one finite number; ``name`` is the field, for the message."""
        if self._next == len(self._tokens):
            raise ValueError(f"{self._path}: the file ends before {name}.")
        token, line = self._tokens[self._next]
        self._next += 1
        try:
            value = float(token)
        except ValueError:
            value = np.nan
        if not np.isfinite(value):
            raise ValueError(
                f"{self._path}, line {line}: {name} must be a number, got {token!r}."
            )
        return value

    def integer(self, name: str) -> int:
        """Read one whole number."""
        value = self.number(name)
        if value != int(value):
            self.fail(f"{name} must be a whole number, got {value:g}.")
        return int(value)

    def array(self, name: str, count: int) -> np.ndarray:
        """Read ``count`` numbers."""
        return np.array(
            [self.number(f"{name} {i + 1} of {count}") for i in range(count)]
        )

    def fail(self, message: str) -> None:
        """Raise an error that names the line of the last value read."""
        _, line = self._tokens[self._next - 1]
        raise ValueError(f"{self._path}, line {line}: {message}")

    def finish(self) -> None:
        """Check that nothing is left."""
        if self._next < len(self._tokens):
            token, line = self._tokens[self._next]
            raise ValueError(
                f"{self._path}, line {line}: unexpected {token!r} after the last "
                "candela value; the angle counts do not match the data."
            )


def _read_header(path: Path, lines: Sequence[str]) -> tuple[int, dict[str, str], int]:
    """Return the version, the keywords and the index of the ``TILT=`` line."""
    tilt = next(
        (i for i, line in enumerate(lines) if line.strip().startswith("TILT=")), None
    )
    if tilt is None:
        raise ValueError(f"{path}: no 'TILT=' line; this is not an LM-63 file.")
    if lines[tilt].strip().replace(" ", "") != "TILT=NONE":
        raise ValueError(
            f"{path}, line {tilt + 1}: {lines[tilt].strip()!r} is not supported; "
            "only TILT=NONE is."
        )
    header = [line.strip() for line in lines[:tilt]]
    first = next((line for line in header if line), "")
    # An LM-63-1986 file has no version line: its first line can be any text.
    version = _VERSION_LINES.get(first, 1986)
    if version == 1986 and re.match(r"IES(NA)?\s*(:|\d|LM)", first):
        raise ValueError(f"{path}: unknown LM-63 version line {first!r}.")

    keywords: dict[str, str] = {}
    last = None
    if version > 1986:
        for line in header:
            match = re.match(r"\[(\w+)\]\s*(.*)", line)
            if match is None:
                continue
            key, text = match[1].upper(), match[2]
            if key == "MORE" and last is not None:
                keywords[last] += f"\n{text}"
            else:
                keywords[key] = f"{keywords[key]}\n{text}" if key in keywords else text
                last = key
    return version, keywords, tilt


def _read_scale(values: _Values, version: int, multiplier: float) -> float:
    """Read both ballast values; return the factor to apply to the candela."""
    ballast = values.number("ballast factor")
    if ballast <= 0.0:
        values.fail(f"the ballast factor must be positive, got {ballast:g}.")
    if version >= 2019:
        # This position now tells how the file was made. It is not a factor.
        values.number("file generation type")
        return multiplier * ballast
    if version >= 1995:
        reserved = values.number("value reserved for future use")
        if reserved != 1.0:
            values.fail(
                f"the value after the ballast factor must be 1 in LM-63-{version}, "
                f"got {reserved:g}."
            )
        return multiplier * ballast
    lamp = values.number("ballast-lamp photometric factor")
    if lamp <= 0.0:
        values.fail(
            f"the ballast-lamp photometric factor must be positive, got {lamp:g}."
        )
    return multiplier * ballast * lamp


def _read_angles(values: _Values, name: str, count: int) -> np.ndarray:
    angles = values.array(f"{name} angle", count)
    if np.any(np.diff(angles) <= 0.0):
        values.fail(f"the {name} angles must increase.")
    return angles


def _snap_ends(angles: np.ndarray, first: float, last: float) -> np.ndarray | None:
    """Set the end angles to exact values, or return ``None`` if they differ."""
    if max(abs(angles[0] - first), abs(angles[-1] - last)) > _ANGLE_TOLERANCE_DEG:
        return None
    angles = angles.copy()
    angles[0], angles[-1] = first, last
    return angles


def _check_vertical(values: _Values, angles: np.ndarray) -> np.ndarray:
    for first, last in _VERTICAL_RANGES:
        snapped = _snap_ends(angles, first, last)
        if snapped is not None:
            return snapped
    values.fail(
        "the vertical angles of Type C photometry must span 0 to 90, 90 to 180 "
        f"or 0 to 180 deg, got {angles[0]:g} to {angles[-1]:g}."
    )
    raise AssertionError  # fail() always raises


def _check_horizontal(values: _Values, angles: np.ndarray) -> np.ndarray:
    for last in _HORIZONTAL_ENDS:
        snapped = _snap_ends(angles, 0.0, last)
        if snapped is not None:
            return snapped
    values.fail(
        "the horizontal angles must be a single 0, or span 0 to 90, 0 to 180 or "
        f"0 to 360 deg, got {angles[0]:g} to {angles[-1]:g}."
    )
    raise AssertionError  # fail() always raises


def read_ies(path: str | Path) -> IESPhotometry:
    """Read an LM-63 file, editions 1986 to 2019.

    Args:
        path: File to read.

    Returns:
        The photometry, with every factor of the file applied.

    Raises:
        ValueError: If the file is malformed, or uses Type A or B photometry,
            lamp tilt data, or an angle range that is not supported. The message
            names the line or the field.
    """
    path = Path(path)
    lines = path.read_text(encoding="latin-1").splitlines()
    version, keywords, tilt = _read_header(path, lines)
    values = _Values(path, lines[tilt + 1 :], tilt + 2)

    # The candela values already describe the whole luminaire, so the lamp count
    # and lumens per lamp (-1 for absolute photometry) do not scale them.
    if values.number("number of lamps") <= 0.0:
        values.fail("the number of lamps must be positive.")
    values.number("lumens per lamp")
    multiplier = values.number("candela multiplier")
    if multiplier <= 0.0:
        values.fail(f"the candela multiplier must be positive, got {multiplier:g}.")
    num_vertical = values.integer("number of vertical angles")
    if num_vertical < 2:
        values.fail("at least 2 vertical angles are needed.")
    num_horizontal = values.integer("number of horizontal angles")
    if num_horizontal < 1:
        values.fail("at least 1 horizontal angle is needed.")
    photometric = values.integer("photometric type")
    if photometric != 1:
        name = _PHOTOMETRIC_TYPES.get(photometric, "unknown")
        values.fail(
            f"photometric type {photometric} (Type {name}) is not supported; only "
            "1 (Type C) is."
        )
    units = values.integer("units type")
    if units not in _MM_PER_UNIT:
        values.fail(f"the units type must be 1 (feet) or 2 (metres), got {units}.")
    opening = values.array("luminous opening dimension", 3) * _MM_PER_UNIT[units]
    scale = _read_scale(values, version, multiplier)
    input_watts = values.number("input watts")

    vertical = _read_angles(values, "vertical", num_vertical)
    vertical = _check_vertical(values, vertical)
    horizontal = _read_angles(values, "horizontal", num_horizontal)
    horizontal = _check_horizontal(values, horizontal)
    candela = values.array("candela value", num_horizontal * num_vertical)
    if np.any(candela < 0.0):
        values.fail("candela values must not be negative.")
    values.finish()
    return IESPhotometry(
        version=version,
        vertical_deg=vertical,
        horizontal_deg=horizontal,
        candela=scale * candela.reshape(num_horizontal, num_vertical).T,
        opening_mm=tuple(opening.tolist()),
        input_watts=input_watts,
        keywords=keywords,
    )


def _number_lines(values: np.ndarray) -> list[str]:
    """Format numbers with a limited count per line."""
    tokens = [f"{value:.7g}" for value in values]
    return [
        " ".join(tokens[i : i + _VALUES_PER_LINE])
        for i in range(0, len(tokens), _VALUES_PER_LINE)
    ]


def write_ies(
    path: str | Path,
    vertical_deg: np.ndarray,
    horizontal_deg: np.ndarray,
    candela: np.ndarray,
    keywords: Mapping[str, str],
) -> None:
    """Write absolute Type C photometry of a simulation as LM-63-2019.

    Args:
        path: File to write.
        vertical_deg: Vertical angles [deg], shape (n_v,).
        horizontal_deg: Horizontal angles [deg], shape (n_h,).
        candela: Luminous intensity [cd], shape (n_v, n_h).
        keywords: Text of each keyword, one line each.
    """
    lines = ["IES:LM-63-2019"]
    lines += [f"[{key}] {text}" for key, text in keywords.items()]
    lines += [
        "TILT=NONE",
        # One lamp, absolute photometry (-1), multiplier 1, Type C, metres, and a
        # point-like luminous opening.
        f"1 -1 1 {len(vertical_deg)} {len(horizontal_deg)} 1 2 0 0 0",
        f"1 {_COMPUTER_SIMULATION} 0",
        *_number_lines(vertical_deg),
        *_number_lines(horizontal_deg),
    ]
    for column in np.asarray(candela).T:
        lines += _number_lines(column)
    Path(path).write_text("\n".join(lines) + "\n", encoding="ascii", newline="\r\n")
