"""Private binary Zemax lens catalog (``.zmf``) reader and payload decoder.

Implements version-1001 binary record parsing and payload decoding based on the
original ``.zmf`` format work by Robert Jördens in ``quartiq/rayopt``
(``rayopt/zemax.py``).
"""

from __future__ import annotations

import io
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import os

_HEADER_STRUCT = struct.Struct("<I")
_ENTRY_STRUCT = struct.Struct("<100sIIIIIIIdd")
_SUPPORTED_VERSIONS = frozenset({1001})
_SHAPES: tuple[str, ...] = ("unknown", "equi", "bi", "plano", "meniscus")
_ASCII_MAGIC = (b"VERS", b"UNIT", b"MODE", b"NAME")
_UTF16_MAGIC = tuple(m.decode("ascii").encode("utf-16-le") for m in _ASCII_MAGIC)


@dataclass(frozen=True)
class ZmfEntry:
    """Single stock lens record parsed from a Zemax ``.zmf`` catalog."""

    name: str
    num_elements: int
    shape: str
    is_aspheric: bool
    efl: float
    diameter: float
    payload: bytes
    version: int = 1001


def _is_plaintext_zmx(data: bytes) -> bool:
    """Return True if *data* already starts with an unobfuscated ``.zmx`` header."""
    if data.startswith(b"\xff\xfe"):
        body = data[2:]
        return any(body.startswith(magic) for magic in _UTF16_MAGIC)
    head = data.removeprefix(b"\xef\xbb\xbf").lstrip()
    return any(head.startswith(magic) for magic in _ASCII_MAGIC)


def deobfuscate_zmf_payload(data: bytes, efl: float, diameter: float) -> bytes:
    """Decode an embedded ``.zmx`` payload from a Zemax ``.zmf`` record.

    Plaintext payloads are returned unchanged; obfuscated payloads are XOR-
    decoded using the version-1001 ``.zmf`` key schedule seeded by the record
    ``(efl, diameter)`` values.
    """
    if not data or _is_plaintext_zmx(data):
        return data
    efl_val, dia_val = float(efl), float(diameter)
    if not (math.isfinite(efl_val) and math.isfinite(dia_val)):
        raise ValueError(
            f"ZMF seed values must be finite, got ({efl!r}, {diameter!r})."
        )
    phase = math.cos(6.0 * efl_val + 3.0 * dia_val)
    phase = math.cos(math.radians(655.0) * phase) + phase
    out = bytearray(len(data))
    for idx, byte in enumerate(data):
        sample = 13.2 * (phase + math.sin(17.0 * (idx + 3))) * (idx + 1)
        key_byte = int(f"{sample:.8e}"[4:7]) & 0xFF
        out[idx] = byte ^ key_byte
    return bytes(out)


def read_zmf_bytes(
    data: bytes,
    *,
    source_name: str = "<memory>",
    decode_payloads: bool = True,
) -> list[ZmfEntry]:
    """Read all lens records from in-memory Zemax ``.zmf`` bytes.

    Args:
        data: Raw bytes of a ``.zmf`` catalog archive.
        source_name: Label used in error messages.
        decode_payloads: If True (default), XOR-decode each payload eagerly.
            Set False to keep raw payloads for lazy per-lens decoding.

    Returns:
        List of parsed :class:`ZmfEntry` objects.

    Raises:
        ValueError: If the header is truncated, the version is unsupported, or
            any record or payload is truncated.
    """
    entries: list[ZmfEntry] = []
    with io.BytesIO(data) as fh:
        raw_head = fh.read(_HEADER_STRUCT.size)
        if len(raw_head) != _HEADER_STRUCT.size:
            raise ValueError(f"Truncated ZMF header in {source_name}")
        (version,) = _HEADER_STRUCT.unpack(raw_head)
        if version not in _SUPPORTED_VERSIONS:
            raise ValueError(
                f"Unsupported ZMF version {version} in {source_name}; "
                f"expected one of {sorted(_SUPPORTED_VERSIONS)}"
            )

        while raw_rec := fh.read(_ENTRY_STRUCT.size):
            if len(raw_rec) != _ENTRY_STRUCT.size:
                raise ValueError(
                    f"Truncated ZMF entry header in {source_name} "
                    f"(got {len(raw_rec)} of {_ENTRY_STRUCT.size} bytes)"
                )
            rec = _ENTRY_STRUCT.unpack(raw_rec)
            name = (
                rec[0].split(b"\x00", 1)[0].decode("latin1", errors="replace").strip()
            )
            shape_idx = int(rec[3])
            shape = _SHAPES[shape_idx] if 0 <= shape_idx < len(_SHAPES) else "unknown"
            payload_len = int(rec[7])
            efl, diameter = float(rec[8]), float(rec[9])

            raw_payload = fh.read(payload_len)
            if len(raw_payload) != payload_len:
                raise ValueError(
                    f"Truncated ZMF payload for '{name}' in {source_name} "
                    f"(got {len(raw_payload)} of {payload_len} bytes)"
                )
            payload = (
                deobfuscate_zmf_payload(raw_payload, efl, diameter)
                if decode_payloads
                else raw_payload
            )
            entries.append(
                ZmfEntry(
                    name=name,
                    num_elements=int(rec[2]),
                    shape=shape,
                    is_aspheric=bool(rec[4]),
                    efl=efl,
                    diameter=diameter,
                    payload=payload,
                    version=int(rec[1]),
                )
            )
    return entries


def read_zmf_entries(
    path: str | os.PathLike[str],
    *,
    decode_payloads: bool = True,
) -> list[ZmfEntry]:
    """Read all lens records from a binary Zemax ``.zmf`` catalog file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"ZMF catalog file not found: {file_path}")
    return read_zmf_bytes(
        file_path.read_bytes(),
        source_name=str(file_path),
        decode_payloads=decode_payloads,
    )
