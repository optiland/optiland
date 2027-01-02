"""Tests for commercial stock lens catalog loading (.zmf/.zip/dir/files) and search."""

from __future__ import annotations

import math
import struct
import zipfile
from typing import TYPE_CHECKING

import pytest

import optiland.fileio as fileio
import optiland.fileio.catalog as catalog_mod
from optiland.fileio import (
    LensCatalog,
    LensCatalogEntry,
    LensFilter,
    load_lens_catalog,
    save_codev_file,
    save_optiland_file,
    save_oslo_file,
    save_zemax_file,
)
from optiland.fileio._zmf import (
    deobfuscate_zmf_payload,
    read_zmf_bytes,
    read_zmf_entries,
)
from optiland.optic import Optic
from tests.utils import assert_allclose

if TYPE_CHECKING:
    from pathlib import Path

_HEADER_STRUCT = struct.Struct("<I")
_ENTRY_STRUCT = struct.Struct("<100sIIIIIIIdd")


def _encode_zmf_payload(data: bytes, efl: float, diameter: float) -> bytes:
    """Test-only symmetric XOR encoder for building synthetic ``.zmf`` fixtures."""
    phase = math.cos(6.0 * efl + 3.0 * diameter)
    phase = math.cos(math.radians(655.0) * phase) + phase
    out = bytearray(len(data))
    for idx, byte in enumerate(data):
        sample = 13.2 * (phase + math.sin(17.0 * (idx + 3))) * (idx + 1)
        out[idx] = byte ^ (int(f"{sample:.8e}"[4:7]) & 0xFF)
    return bytes(out)


def _make_singlet(
    *,
    name: str = "TestSinglet",
    r1: float = 50.0,
    r2: float = -50.0,
    ct: float = 5.0,
    bfl: float = 45.0,
    material: str = "N-BK7",
    epd: float = 20.0,
) -> Optic:
    lens = Optic(name=name)
    lens.surfaces.add(index=0, thickness=float("inf"))
    lens.surfaces.add(
        index=1, radius=r1, thickness=ct, material=material, is_stop=True, comment="F1"
    )
    lens.surfaces.add(index=2, radius=r2, thickness=bfl, comment="F2")
    lens.surfaces.add(index=3)
    lens.set_aperture(aperture_type="EPD", value=epd)
    lens.fields.set_type(field_type="angle")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(value=0.5876, is_primary=True)
    return lens


def _make_doublet(name: str = "TestDoublet") -> Optic:
    lens = Optic(name=name)
    lens.surfaces.add(index=0, thickness=float("inf"))
    lens.surfaces.add(
        index=1, radius=61.47, thickness=6.0, material="N-BK7", is_stop=True
    )
    lens.surfaces.add(index=2, radius=-44.64, thickness=2.5, material="N-SF5")
    lens.surfaces.add(index=3, radius=-129.94, thickness=96.0)
    lens.surfaces.add(index=4)
    lens.set_aperture(aperture_type="EPD", value=25.4)
    lens.fields.set_type(field_type="angle")
    lens.fields.add(y=0.0)
    lens.wavelengths.add(value=0.5876, is_primary=True)
    return lens


def _make_zmx_bytes(tmp_path: Path, optic: Optic, stem: str) -> bytes:
    zmx_path = tmp_path / f"{stem}.zmx"
    save_zemax_file(optic, str(zmx_path))
    return zmx_path.read_bytes()


def _write_synthetic_zmf(
    path: Path,
    records: list[tuple[str, int, int, int, float, float, bytes, bool]],
    *,
    version: int = 1001,
) -> Path:
    """Write a synthetic Zemax .zmf archive.

    Each tuple is ``(name, num_elements, shape_idx, is_aspheric, efl, dia,
    raw_zmx, obfuscate)``.
    """
    chunks = [_HEADER_STRUCT.pack(version)]
    for name, num_el, shape_idx, asph, efl, dia, raw_zmx, do_obf in records:
        payload = _encode_zmf_payload(raw_zmx, efl, dia) if do_obf else raw_zmx
        name_bytes = name.encode("latin1")[:100].ljust(100, b"\x00")
        rec = _ENTRY_STRUCT.pack(
            name_bytes, 1001, num_el, shape_idx, asph, 0, 0, len(payload), efl, dia
        )
        chunks.append(rec)
        chunks.append(payload)
    path.write_bytes(b"".join(chunks))
    return path


def test_zmf_decoding_is_private():
    private_names = (
        "ZmfEntry",
        "deobfuscate_zmf_payload",
        "obfuscate_zmf_payload",
        "read_zmf_bytes",
        "read_zmf_entries",
    )
    for name in private_names:
        assert not hasattr(fileio, name)
        assert not hasattr(catalog_mod, name)


def test_zmf_codec_positive_negative_and_plaintext(tmp_path: Path):
    s_bytes = _make_zmx_bytes(tmp_path, _make_singlet(name="LA1131"), "la1131")

    for efl_seed in (100.0, -50.0):
        encoded = _encode_zmf_payload(s_bytes, efl_seed, 25.4)
        assert encoded != s_bytes
        assert deobfuscate_zmf_payload(encoded, efl_seed, 25.4) == s_bytes

    assert deobfuscate_zmf_payload(s_bytes, 100.0, 25.4) == s_bytes
    utf16_payload = b"\xff\xfe" + "VERS 1001\n".encode("utf-16-le")
    assert deobfuscate_zmf_payload(utf16_payload, 100.0, 25.4) == utf16_payload


def test_zmf_load_and_trace(tmp_path: Path, set_test_backend):
    singlet = _make_singlet(name="LA1131", r1=51.5, r2=float("inf"), ct=3.6, bfl=97.6)
    doublet = _make_doublet(name="AC254-100")
    s_bytes = _make_zmx_bytes(tmp_path, singlet, "la1131")
    d_bytes = _make_zmx_bytes(tmp_path, doublet, "ac254")

    zmf_path = _write_synthetic_zmf(
        tmp_path / "THORLABS.ZMF",
        [
            ("LA1131", 1, 3, 0, 100.0, 25.4, s_bytes, True),
            ("AC254-100", 2, 0, 0, 100.0, 25.4, d_bytes, False),
        ],
    )
    entries = read_zmf_entries(zmf_path)
    assert len(entries) == 2
    assert (entries[0].name, entries[0].shape, entries[0].num_elements) == (
        "LA1131",
        "plano",
        1,
    )
    assert entries[0].version == 1001 and not entries[0].is_aspheric
    assert entries[0].payload == s_bytes
    assert entries[1].payload == d_bytes

    catalog = load_lens_catalog(zmf_path)
    assert isinstance(catalog, LensCatalog)
    assert isinstance(catalog[0], LensCatalogEntry)
    assert len(catalog) == 2
    assert "la1131" in catalog
    assert catalog[0] in catalog
    assert "MISSING" not in catalog

    loaded = catalog.load_optic("LA1131")
    assert_allclose(loaded.paraxial.f2(), singlet.paraxial.f2(), rtol=1e-5, atol=1e-4)
    loaded_d = catalog.load_optic(catalog[1])
    assert_allclose(loaded_d.paraxial.f2(), doublet.paraxial.f2(), rtol=1e-5, atol=1e-4)

    rays = loaded.trace(Hx=0.0, Hy=0.0, wavelength=0.5876, num_rays=5)
    assert rays.x is not None


def test_zmf_errors(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        read_zmf_entries(tmp_path / "missing.zmf")

    bad_head = tmp_path / "bad_head.zmf"
    bad_head.write_bytes(b"\x01\x02")
    with pytest.raises(ValueError, match="Truncated ZMF header"):
        read_zmf_entries(bad_head)

    bad_ver = tmp_path / "bad_ver.zmf"
    bad_ver.write_bytes(_HEADER_STRUCT.pack(999))
    with pytest.raises(ValueError, match="Unsupported ZMF version"):
        read_zmf_entries(bad_ver)

    bad_rec = tmp_path / "bad_rec.zmf"
    bad_rec.write_bytes(_HEADER_STRUCT.pack(1001) + b"short")
    with pytest.raises(ValueError, match="Truncated ZMF entry header"):
        read_zmf_entries(bad_rec)

    truncated = tmp_path / "truncated.zmf"
    rec = _ENTRY_STRUCT.pack(
        b"SHORT".ljust(100, b"\x00"), 1001, 1, 3, 0, 0, 0, 50, 100.0, 25.0
    )
    truncated.write_bytes(_HEADER_STRUCT.pack(1001) + rec + b"abc")
    with pytest.raises(ValueError, match="Truncated ZMF payload"):
        read_zmf_entries(truncated)

    with pytest.raises(ValueError, match="finite"):
        deobfuscate_zmf_payload(b"\x00\x01\x02\x03", float("nan"), 25.0)


def test_zmf_lazy_decoding_and_zip_bundle(tmp_path: Path, set_test_backend):
    singlet = _make_singlet(name="LA1131", r1=51.5, r2=float("inf"), ct=3.6, bfl=97.6)
    doublet = _make_doublet(name="AC254-100")
    s_bytes = _make_zmx_bytes(tmp_path, singlet, "la1131")
    d_bytes = _make_zmx_bytes(tmp_path, doublet, "ac254")

    zmf_path = _write_synthetic_zmf(
        tmp_path / "THORLABS.ZMF",
        [
            ("LA1131", 1, 3, 0, 100.0, 25.4, s_bytes, True),
            ("AC254-100", 2, 0, 0, 100.0, 25.4, d_bytes, False),
        ],
    )
    raw_zmf = zmf_path.read_bytes()
    assert read_zmf_bytes(raw_zmf, decode_payloads=False)[0].payload != s_bytes
    assert read_zmf_bytes(raw_zmf, decode_payloads=True)[0].payload == s_bytes

    zip_path = tmp_path / "vendor_bundle.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.write(zmf_path, arcname="catalogs/THORLABS.ZMF")
        zf.writestr("standalone/singlet.zmx", s_bytes)
        zf.writestr("settings.json", '{"theme": "dark"}')
        zf.writestr("__MACOSX/._THORLABS.ZMF", b"junk")

    zip_cat = load_lens_catalog(zip_path)
    assert len(zip_cat) == 3
    assert "settings" not in zip_cat
    assert zip_cat["LA1131"].vendor == "THORLABS"
    assert zip_cat["singlet"].vendor == "vendor_bundle"
    assert_allclose(
        zip_cat.load_optic("LA1131").paraxial.f2(),
        singlet.paraxial.f2(),
        rtol=1e-5,
        atol=1e-4,
    )
    assert_allclose(
        zip_cat.load_optic("singlet").paraxial.f2(),
        singlet.paraxial.f2(),
        rtol=1e-5,
        atol=1e-4,
    )

    big_records = [
        (f"LENS_{i:04d}", 1, 3, 0, 50.0 + i, 25.4, s_bytes, True) for i in range(500)
    ]
    big_cat = load_lens_catalog(_write_synthetic_zmf(tmp_path / "BIG.ZMF", big_records))
    assert len(big_cat) == 500
    assert_allclose(
        big_cat.load_optic("LENS_0250").paraxial.f2(),
        singlet.paraxial.f2(),
        rtol=1e-5,
        atol=1e-4,
    )


def test_single_files_and_formats(tmp_path: Path, set_test_backend):
    s1 = _make_singlet(name="Singlet50", r1=25.0, r2=-25.0, ct=4.0, bfl=24.0)
    s2 = _make_doublet(name="Doublet100")

    zmx_path = tmp_path / "singlet50.zmx"
    save_zemax_file(s1, str(zmx_path))
    json_path = tmp_path / "doublet100.json"
    save_optiland_file(s2, str(json_path))
    seq_path = tmp_path / "singlet_cv.seq"
    save_codev_file(s1, str(seq_path))
    len_path = tmp_path / "singlet_oslo.len"
    save_oslo_file(s1, str(len_path))

    zmx_cat = load_lens_catalog(zmx_path)
    assert len(zmx_cat) == 1
    assert zmx_cat[0].materials == ("N-BK7",)
    assert zmx_cat[0].num_elements == 1
    assert zmx_cat[0].diameter == pytest.approx(20.0)
    assert_allclose(
        zmx_cat.load_optic("singlet50").paraxial.f2(),
        s1.paraxial.f2(),
        rtol=1e-5,
        atol=1e-4,
    )

    for path, ref in ((json_path, s2), (seq_path, s1), (len_path, s1)):
        cat = load_lens_catalog(path)
        assert len(cat) == 1
        assert_allclose(
            cat.load_optic(cat[0]).paraxial.f2(),
            ref.paraxial.f2(),
            rtol=1e-5,
            atol=1e-4,
        )

    with pytest.raises(FileNotFoundError):
        load_lens_catalog(tmp_path / "nope.zip")

    bad_ext = tmp_path / "bad.txt"
    bad_ext.write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported lens catalog format"):
        load_lens_catalog(bad_ext)

    not_optic = tmp_path / "settings.json"
    not_optic.write_text('{"theme": "dark"}', encoding="utf-8")
    with pytest.raises(ValueError, match="not an Optiland optic JSON"):
        load_lens_catalog(not_optic)


def test_directory_scan_recursion_and_bad_files(tmp_path: Path, set_test_backend):
    s1 = _make_singlet(name="Singlet50", r1=25.0, r2=-25.0, ct=4.0, bfl=24.0)
    s2 = _make_doublet(name="Doublet100")

    save_zemax_file(s1, str(tmp_path / "singlet50.zmx"))
    sub_dir = tmp_path / "vendor"
    sub_dir.mkdir()
    save_optiland_file(s2, str(sub_dir / "doublet100.json"))

    # Non-lens JSON and corrupt archives must not abort a directory scan.
    (tmp_path / "settings.json").write_text('{"foo": 1}', encoding="utf-8")
    (tmp_path / "broken.zip").write_bytes(b"not a zip archive")
    (tmp_path / "broken.zmf").write_bytes(b"\x01\x02")

    with pytest.warns(UserWarning, match="Skipping unreadable catalog file"):
        rec_cat = load_lens_catalog(tmp_path, recursive=True)
    assert {e.name for e in rec_cat} == {"singlet50", "doublet100"}

    with pytest.warns(UserWarning, match="Skipping unreadable catalog file"):
        flat_cat = load_lens_catalog(tmp_path, recursive=False)
    assert {e.name for e in flat_cat} == {"singlet50"}


def test_zip_with_corrupt_member_keeps_good_lenses(tmp_path: Path, set_test_backend):
    s1 = _make_singlet(name="GoodSinglet", r1=40.0, r2=-40.0, ct=4.0, bfl=38.0)
    zmx_bytes = _make_zmx_bytes(tmp_path, s1, "good_singlet")
    zip_path = tmp_path / "mixed.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("good_singlet.zmx", zmx_bytes)
        zf.writestr("corrupt.zmf", b"\x01\x02")

    with pytest.warns(UserWarning, match="Skipping unreadable archive member"):
        zip_cat = load_lens_catalog(zip_path)
    assert [e.name for e in zip_cat] == ["good_singlet"]
    assert_allclose(
        zip_cat.load_optic("good_singlet").paraxial.f2(),
        s1.paraxial.f2(),
        rtol=1e-5,
        atol=1e-4,
    )

    # Also verify a folder scan keeps the good lens inside mixed.zip.
    folder = tmp_path / "folder"
    folder.mkdir()
    (folder / "mixed.zip").write_bytes(zip_path.read_bytes())
    with pytest.warns(UserWarning, match="Skipping unreadable archive member"):
        folder_cat = load_lens_catalog(folder)
    assert [e.name for e in folder_cat] == ["good_singlet"]

    # Corrupt deflate payload (raises zlib.error) must also skip only that member.
    damaged_zip = tmp_path / "damaged_deflate.zip"
    with zipfile.ZipFile(damaged_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("good_singlet.zmx", zmx_bytes)
        zf.writestr("bad_deflate.zmx", zmx_bytes * 4)
    with zipfile.ZipFile(damaged_zip, "r") as zf:
        bad_info = zf.getinfo("bad_deflate.zmx")
        data_offset = bad_info.header_offset + 30 + len(bad_info.filename)
    raw = bytearray(damaged_zip.read_bytes())
    for idx in range(data_offset, min(data_offset + 16, len(raw))):
        raw[idx] ^= 0xFF
    damaged_zip.write_bytes(bytes(raw))

    with pytest.warns(UserWarning, match="Skipping unreadable archive member"):
        damaged_cat = load_lens_catalog(damaged_zip)
    assert [e.name for e in damaged_cat] == ["good_singlet"]


def test_search_filters_and_indexing(tmp_path: Path):
    zmx_bytes = _make_zmx_bytes(tmp_path, _make_singlet(), "base")
    json_path = tmp_path / "doublet.json"
    save_optiland_file(_make_doublet(), str(json_path))

    zmf_path = _write_synthetic_zmf(
        tmp_path / "MIX.ZMF",
        [
            ("A_PLANO_50", 1, 3, 0, 50.0, 12.7, zmx_bytes, True),
            ("B_BI_100", 2, 2, 1, 100.0, 25.4, zmx_bytes, True),
            ("C_MEN_200", 1, 4, 0, 200.0, 50.8, zmx_bytes, True),
        ],
    )
    mix = load_lens_catalog(zmf_path, vendor="Edmund")
    assert [e.name for e in mix.search("plano")] == ["A_PLANO_50"]
    assert [e.name for e in mix.search(LensFilter(efl_range=(60.0, 150.0)))] == [
        "B_BI_100"
    ]
    assert [e.name for e in mix.search(LensFilter(diameter_range=(30.0, None)))] == [
        "C_MEN_200"
    ]
    assert [e.name for e in mix.search(LensFilter(num_elements=2))] == ["B_BI_100"]
    assert [e.name for e in mix.search(LensFilter(shape="meniscus"))] == ["C_MEN_200"]
    assert [e.name for e in mix.search(LensFilter(is_aspheric=True))] == ["B_BI_100"]
    assert [e.name for e in mix.search(LensFilter(is_aspheric=False))] == [
        "A_PLANO_50",
        "C_MEN_200",
    ]
    assert len(mix.search(LensFilter(vendor="edmund"))) == 3
    assert mix.search(LensFilter(vendor="other")) == []

    # Unknown is_aspheric (None on .json entries) must not match False.
    json_cat = load_lens_catalog(json_path)
    assert json_cat[0].is_aspheric is None
    assert json_cat.search(LensFilter(is_aspheric=False)) == []

    # Duplicate lowercase names preserve the first entry; invalid keys raise.
    dup_a = LensCatalogEntry("LensA", "V1", "zmx", str(tmp_path / "base.zmx"))
    dup_b = LensCatalogEntry("lensa", "V2", "zmx", str(tmp_path / "base.zmx"))
    dup_cat = LensCatalog("dup", "mem", [dup_a, dup_b])
    assert dup_cat["LENSA"].vendor == "V1"
    with pytest.raises(KeyError, match="not found"):
        _ = dup_cat["nonexistent"]
    with pytest.raises(TypeError, match="int or str"):
        _ = dup_cat[True]  # type: ignore[index]


def test_zmx_metadata_peek_aspheric_toroidal_and_utf16(tmp_path: Path):
    asph_zmx = (
        "VERS 1001\n"
        "NOTE 0 Aspheric condenser\n"
        "ENPD 25.0\n"
        "SURF 1\n"
        "TYPE EVENASPH\n"
        "GLAS N-BK7 0 0 1.5168 64.17\n"
        "CONI -1.0\n"
        "SURF 2\n"
        "GLAS AIR\n"
    )
    asph_path = tmp_path / "asph_utf16.zmx"
    asph_path.write_bytes(asph_zmx.encode("utf-16"))

    cat = load_lens_catalog(asph_path, vendor="Thorlabs")
    entry = cat[0]
    assert entry.description == "Aspheric condenser"
    assert entry.diameter == pytest.approx(25.0)
    assert entry.materials == ("N-BK7",)
    assert entry.num_elements == 1
    assert entry.is_aspheric is True
    assert cat.search("N-BK7") == [entry]
    assert cat.search("condenser") == [entry]

    # Toroidal / cylindrical surfaces are not flagged aspheric (matching .zmf headers).
    toro_zmx = (
        "VERS 1001\n"
        "ENPD 24.0\n"
        "SURF 1\n"
        "TYPE TOROIDAL\n"
        "CONI -1.0\n"
        "GLAS N-BK7 0 0 1.5168 64.17\n"
    )
    toro_path = tmp_path / "cyl.zmx"
    toro_path.write_text(toro_zmx, encoding="utf-8")
    assert load_lens_catalog(toro_path)[0].is_aspheric is False
