"""Wave-1 tests for binary .mdl header fast-path (104..152), 3-tier resolution & disk cache (D-160)."""

from __future__ import annotations

from pathlib import Path
import struct
import zipfile

import pytest

from source.game_paths import find_empires_game_dir
from source.vmf_scene.asset_bounds import ModelBoundsResolver, read_mdl_header_bounds


def _make_fake_mdl(
    hull_min=(0.0, 0.0, 0.0),
    hull_max=(0.0, 0.0, 0.0),
    view_min=(0.0, 0.0, 0.0),
    view_max=(0.0, 0.0, 0.0),
    version: int = 48,
) -> bytes:
    buf = bytearray(256)
    buf[0:4] = b"IDST"
    struct.pack_into("<i", buf, 4, version)
    struct.pack_into("<12f", buf, 104, *hull_min, *hull_max, *view_min, *view_max)
    return bytes(buf)


def _make_fake_vvd(points: list[tuple[float, float, float]]) -> bytes:
    # Minimal valid VVD v4 with N LOD0 vertices (stride 48 bytes; pos at offset 16..28)
    n = len(points)
    header = bytearray(64)
    header[0:4] = b"IDSV"
    struct.pack_into("<i", header, 4, 4)   # version
    struct.pack_into("<i", header, 12, 1)  # num_lods
    struct.pack_into("<i", header, 16, n)  # lod0 verts
    struct.pack_into("<3i", header, 48, 0, 0, 64)  # num_fixups=0, vert_start=64
    verts = bytearray(n * 48)
    for i, (x, y, z) in enumerate(points):
        struct.pack_into("<3f", verts, i * 48 + 16, x, y, z)
    return bytes(header + verts)


def test_read_mdl_header_hull_and_view_bb_fallback():
    mdl_hull = _make_fake_mdl(hull_min=(-10, -20, 0), hull_max=(10, 20, 50))
    res = read_mdl_header_bounds(mdl_hull)
    assert res is not None
    bmin, bmax, src = res
    assert src == "mdl_hull"
    assert bmin == (-10.0, -20.0, 0.0)
    assert bmax == (10.0, 20.0, 50.0)

    # Empty/degenerate hull (0,0,0) -> automatic fallback to view_bbmin/view_bbmax (bytes 128..152)
    mdl_view = _make_fake_mdl(
        hull_min=(0, 0, 0),
        hull_max=(0, 0, 0),
        view_min=(-40, -30, -5),
        view_max=(40, 30, 80),
    )
    res_v = read_mdl_header_bounds(mdl_view)
    assert res_v is not None
    assert res_v[2] == "mdl_view_bb"
    assert res_v[0] == (-40.0, -30.0, -5.0)
    assert res_v[1] == (40.0, 30.0, 80.0)

    # Both empty -> None so caller falls back to VVD vertices
    mdl_empty = _make_fake_mdl()
    assert read_mdl_header_bounds(mdl_empty) is None


def test_resolver_tier_priority_vvd_fallback_and_disk_cache(tmp_path: Path):
    # Tier 1: unpacked map asset folder beside VMF
    vmf_path = tmp_path / "emp_custom_d.vmf"
    vmf_path.write_text("", encoding="utf-8")
    asset_dir = tmp_path / "emp_custom_assets"
    (asset_dir / "models" / "custom").mkdir(parents=True)

    # Model A: valid hull in map folder
    (asset_dir / "models" / "custom" / "crate.mdl").write_bytes(
        _make_fake_mdl(hull_min=(-16, -16, 0), hull_max=(16, 16, 32))
    )
    # Model B: empty header hull & view_bb, falls back to VVD LOD0 vertices
    (asset_dir / "models" / "custom" / "rock.mdl").write_bytes(_make_fake_mdl())
    (asset_dir / "models" / "custom" / "rock.vvd").write_bytes(
        _make_fake_vvd([(-50.0, -40.0, -10.0), (60.0, 45.0, 90.0), (0.0, 0.0, 20.0)])
    )

    cache_file = tmp_path / "bounds_cache.json"
    resolver = ModelBoundsResolver(
        vmf_path=vmf_path,
        game_dir=tmp_path / "no_game_dir",
        cache_path=cache_file,
        use_disk_cache=True,
    )
    r_crate = resolver.resolve("models/custom/crate.mdl")
    assert not r_crate.is_fallback
    assert r_crate.source == "mdl_hull"
    assert r_crate.origin_tier == "map_folder"
    assert r_crate.bounds_max == (16.0, 16.0, 32.0)

    r_rock = resolver.resolve("models/custom/rock.mdl")
    assert not r_rock.is_fallback
    assert r_rock.source == "vvd_vertices"
    assert r_rock.origin_tier == "map_folder"
    assert r_rock.bounds_min == (-50.0, -40.0, -10.0)
    assert r_rock.bounds_max == (60.0, 45.0, 90.0)

    r_missing = resolver.resolve("models/custom/does_not_exist.mdl")
    assert r_missing.is_fallback
    assert r_missing.source == "fallback"
    assert r_missing.origin_tier == "missing"

    resolver.close()
    assert cache_file.is_file()

    # Second resolver instance hits the local disk cache
    resolver2 = ModelBoundsResolver(
        vmf_path=vmf_path,
        game_dir=tmp_path / "no_game_dir",
        cache_path=cache_file,
        use_disk_cache=True,
    )
    r_cached = resolver2.resolve("models/custom/crate.mdl")
    assert r_cached.origin_tier == "cache"
    assert r_cached.bounds_min == (-16.0, -16.0, 0.0)
    assert not r_cached.is_fallback
    resolver2.close()


def test_resolver_reads_real_empires_vpk_and_bsp_pakfile_tier(tmp_path: Path):
    gd = find_empires_game_dir()
    if gd is None:
        pytest.skip("Local Empires game dir not installed")
    resolver = ModelBoundsResolver(game_dir=gd, use_disk_cache=False)
    res = resolver.resolve("models/Imperial/Buildings/Refinery/imp_refinery.mdl")
    assert not res.is_fallback
    assert res.source == "mdl_hull"
    assert res.origin_tier == "game_dir"
    assert res.bounds_max[0] > 200.0 and res.bounds_min[0] < -200.0
    resolver.close()
