"""Footer (post-END) record handling for the OSLO parser."""

from __future__ import annotations

from typing import Any

from optiland.fileio.oslo.reader._validation import validate_numbers
from optiland.fileio.oslo.reader.configurations import read_configuration_record


class _FooterReaderMixin:
    """Reads declarative field and configuration records that follow END.

    The host class supplies the parser state used here (``data_model``,
    ``_ignore_footer``, ``_configuration_table``, ``_seen_cfg``,
    ``_field_table``) and ``_unsupported``.
    """

    data_model: Any
    _ignore_footer: bool
    _configuration_table: bool
    _seen_cfg: bool
    _field_table: bool

    def _read_footer(self, tokens: list[str]) -> None:
        """Read declarative field data without executing analysis or CCL blocks."""
        if self._ignore_footer:
            return
        if self._configuration_table:
            self._read_configuration_row(tokens)
            return
        handlers = {
            "CFG": self._footer_cfg,
            "CFWT": self._footer_record,
            "CFAC": self._footer_record,
            "LEN": self._footer_len,
            "RST": self._footer_rst,
            "END": self._footer_end,
            "F": self._footer_field,
        }
        handler = handlers.get(tokens[0])
        if handler is not None:
            handler(tokens)

    def _read_configuration_row(self, tokens: list[str]) -> None:
        """Read one record inside a CFG NEW table."""
        cmd = tokens[0]
        if cmd == "CFG":
            raise ValueError("nested CFG table")
        if cmd == "END":
            if len(tokens) != 1:
                raise ValueError("configuration END takes no arguments")
            self._configuration_table = False
        elif not read_configuration_record(self.data_model, tokens):
            self._unsupported(cmd, "configuration override is not mapped", stacklevel=5)

    def _footer_cfg(self, tokens: list[str]) -> None:
        """Open a declarative CFG NEW table; ignore any other CFG form."""
        if [t.upper() for t in tokens] != ["CFG", "NEW"]:
            self._ignore_footer = True
            self._unsupported(
                tokens[0], "only declarative CFG NEW is imported", stacklevel=5
            )
            return
        if self._seen_cfg:
            raise ValueError("multiple CFG tables are not supported")
        self._seen_cfg = self._configuration_table = True
        self._field_table = False

    def _footer_record(self, tokens: list[str]) -> None:
        """Read a CFWT or CFAC configuration record."""
        read_configuration_record(self.data_model, tokens)

    def _footer_len(self, tokens: list[str]) -> None:
        """Stop reading at an additional LEN prescription."""
        self._ignore_footer = True
        self._unsupported(
            tokens[0], "additional configurations are not imported", stacklevel=5
        )

    def _footer_rst(self, tokens: list[str]) -> None:
        """Start or stop collecting the field table."""
        self._field_table = len(tokens) == 2 and tokens[1].upper() == "NEW"
        if self._field_table:
            self.data_model.fields["points"] = {}

    def _footer_end(self, tokens: list[str]) -> None:
        """Close the field table."""
        self._field_table = False

    def _footer_field(self, tokens: list[str]) -> None:
        """Read one F row of the field table."""
        if not self._field_table:
            return
        validate_numbers(tokens)
        if len(tokens) not in {12, 14}:
            raise ValueError("F requires an index and ten field-table values")
        index = int(tokens[1])
        values = [float(v) for v in tokens[2:]]
        if index < 1 or values[9] < 0:
            raise ValueError("F requires a positive index and nonnegative weight")
        if any(values[2:5]) or any(values[10:]):
            self._unsupported(
                "F",
                "field depth, reference-ray aiming or extended flags are not mapped",
                stacklevel=5,
            )
        _, ymax, _, xmax = self._field_pupil_bounds(values[5:9])
        self.data_model.fields["points"][index] = {
            "y": values[0],
            "x": values[1],
            "weight": values[9],
            "vy": 1 - ymax,
            "vx": 1 - xmax,
        }

    def _field_pupil_bounds(self, bounds: list[float]) -> tuple[float, ...]:
        """Validate F pupil bounds, falling back to symmetric ones if needed."""
        ymin, ymax, xmin, xmax = bounds
        if not (ymin < ymax and xmin < xmax):
            raise ValueError("F pupil bounds must be increasing")
        if ymin != -ymax or xmin != -xmax:
            self._unsupported(
                "F", "asymmetric field pupil bounds are not mapped", stacklevel=6
            )
            return -1, 1, -1, 1
        return ymin, ymax, xmin, xmax
