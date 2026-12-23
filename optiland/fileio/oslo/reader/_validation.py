"""Argument validation and statement splitting for OSLO command lines."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

# Commands that take exactly one argument.
_SCALAR_COMMANDS = frozenset(
    {
        "EBR",
        "FNO",
        "NAO",
        "NAP",
        "PUK",
        "UNI",
        "ANG",
        "OBH",
        "GIH",
        "RD",
        "RDF",
        "CV",
        "CVF",
        "TH",
        "THF",
        "CC",
        "CVX",
        "RDX",
        "AD",
        "AE",
        "AF",
        "AG",
        "DCX",
        "DCY",
        "DCZ",
        "TLA",
        "TLB",
        "TLC",
        "DT",
        "GC",
        "TOX",
        "TOY",
        "TOZ",
        "APN",
        "PFL",
        "PFM",
        "GSP",
        "GOR",
        "TCE",
        "PY",
        "PYC",
        "PU",
        "PUC",
        "EC",
        "GTO",
        "TELE",
        "APCK",
    }
)

# Commands that take no arguments.
_NO_ARGUMENT_COMMANDS = frozenset(
    {
        "AIR",
        "AIF",
        "RFL",
        "RFH",
        "AST",
        "BEN",
        "NXT",
        "ATD",
        "CXD",
        "APD",
        "GCD",
        "RCD",
        "BED",
        "PFD",
        "TDD",
        "CSD",
        "TSD",
        "JSD",
    }
)


def validate_numbers(tokens: list[str]) -> None:
    """Reject nonfinite numeric arguments such as nan and inf."""
    for token in tokens[1:]:
        try:
            value = float(token)
        except ValueError:
            continue
        if not math.isfinite(value):
            raise ValueError(f"{tokens[0]} requires finite numeric input")


def _check_return(tokens: list[str]) -> None:
    """Check the RCO argument count."""
    if len(tokens) not in {1, 2}:
        raise ValueError("RCO takes at most one surface reference")


def _check_asphere(tokens: list[str]) -> None:
    """Check the ASP type and coefficient count."""
    if len(tokens) not in {2, 3}:
        raise ValueError("ASP expects a type and optional coefficient count")
    if len(tokens) == 3 and not 0 <= int(tokens[2]) <= 256:
        raise ValueError("ASP coefficient count must be between 0 and 256")


def _check_positive(tokens: list[str]) -> None:
    """Require a positive aperture value."""
    if float(tokens[1]) <= 0:
        raise ValueError(f"{tokens[0]} must be positive")


def _check_decenter_order(tokens: list[str]) -> None:
    """Require DT to be -1 or 1."""
    if float(tokens[1]) not in {-1, 1}:
        raise ValueError("DT must be -1 or 1")


def _check_integer(tokens: list[str]) -> None:
    """Require an integer argument."""
    if not float(tokens[1]).is_integer():
        raise ValueError(f"{tokens[0]} requires an integer")


def _check_glass(tokens: list[str]) -> None:
    """Require a glass name or index data."""
    if len(tokens) < 2 or (tokens[1].upper() == "MOD" and len(tokens) < 3):
        raise ValueError("GLA requires a glass name or index data")


_COMMAND_CHECKS: dict[str, Callable[[list[str]], None]] = {
    "RCO": _check_return,
    "ASP": _check_asphere,
    "EBR": _check_positive,
    "FNO": _check_positive,
    "NAO": _check_positive,
    "NAP": _check_positive,
    "DT": _check_decenter_order,
    "GC": _check_integer,
    "GOR": _check_integer,
    "GLA": _check_glass,
    "GLF": _check_glass,
}


def validate_command(tokens: list[str]) -> None:
    """Validate the argument count and range of a recognised OSLO command."""
    cmd = tokens[0]
    if cmd in _SCALAR_COMMANDS and len(tokens) != 2:
        raise ValueError(f"{cmd} requires exactly one argument")
    if cmd in _NO_ARGUMENT_COMMANDS and len(tokens) != 1:
        raise ValueError(f"{cmd} does not take arguments")
    check = _COMMAND_CHECKS.get(cmd)
    if check is not None:
        check(tokens)


def split_statements(line: str) -> list[str]:
    """Split commands and comments outside quoted, backslash-escaped text."""
    statements = []
    start = 0
    quoted = escaped = False
    for i, char in enumerate(line):
        if escaped:
            escaped = False
            continue
        if char == "\\" and quoted:
            escaped = True
        elif char == '"':
            quoted = not quoted
        elif not quoted:
            if line[i : i + 2] == "//":
                line = line[:i]
                break
            if char == ";":
                statements.append(line[start:i])
                start = i + 1
    if quoted:
        raise ValueError("unterminated quoted string")
    statements.append(line[start:])
    return statements
