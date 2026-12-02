"""Tests for D-160b True-to-Game VMF 3D preview asset loading."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from source.game_paths import find_empires_game_dir
from source.vmf_scene import build_vmf_preview_package, load_vmf_scene
from source.vmf_scene.vmf_preview_assets import (
    _is_transparent_overlay_material,
    _normalize_skybox_faces,
)

_TROPIC_VMF = Path("temp/emp_tropicvendetta_rc4_d.vmf")
_MOUNTAIN_VMF = Path("temp/emp_s_mountain_pass_a1_v7b_global_smooth_cliff_feet.vmf")


def test_normalize_skybox_faces_handles_half_height_hl2_and_tiny_dn() -> None:
    """HL2 skyboxes store side faces at 512x256 and dn at 4x4; normalize to uniform squares."""
    decoded = {
        "up": np.full((512, 512, 3), 120, dtype=np.uint8),
        "dn": np.full((4, 4, 3), 180, dtype=np.uint8),
        "rt": np.full((256, 512, 3), 90, dtype=np.uint8),
        "lf": np.full((256, 512, 3), 95, dtype=np.uint8),
        "bk": np.full((256, 512, 3), 100, dtype=np.uint8),
        "ft": np.full((256, 512, 3), 105, dtype=np.uint8),
    }
    norm = _normalize_skybox_faces(decoded)
    assert set(norm.keys()) == {"up", "dn", "rt", "lf", "bk", "ft"}
    for suffix, arr in norm.items():
        assert arr.shape == (512, 512, 3), f"{suffix} has wrong shape {arr.shape}"
        assert arr.dtype == np.uint8
    # Lower hemisphere of side face transitions smoothly from horizon (105) toward dn (180)
    assert int(norm["ft"][0, 0, 0]) == 105
    assert int(norm["ft"][255, 0, 0]) == 105
    assert int(norm["ft"][-1, 0, 0]) == 180


def test_is_transparent_overlay_material_skips_additive_and_shore_waves() -> None:
    additive_vmt = '"UnlitTwoTexture"\n{\n  "$basetexture" "desert/shore2"\n  "$additive" 1\n}\n'
    opaque_vmt = '"LightmappedGeneric"\n{\n  "$basetexture" "common/concrete/concretewall05b"\n}\n'
    assert _is_transparent_overlay_material("desert/shore_wave_001", additive_vmt)
    assert _is_transparent_overlay_material("custom/my_shore_wave", None)
    assert _is_transparent_overlay_material("decals/scorch", None)
    assert not _is_transparent_overlay_material("common/concrete/concretewall05b", opaque_vmt)
    assert not _is_transparent_overlay_material("johnshandy/world/grass2sand", None)


@pytest.mark.skipif(not _TROPIC_VMF.is_file(), reason="Real Empires test VMF not present")
def test_tropicvendetta_preview_package_skips_wave_strips_and_cap_triggers() -> None:
    game_dir = find_empires_game_dir()
    backend = load_vmf_scene(_TROPIC_VMF, game_dir=game_dir)
    pkg = build_vmf_preview_package(backend, game_dir=game_dir, max_texture_px=256)
    assert pkg is not None
    batch_names = {b.material_name for b in pkg.material_batches}
    # Additive shoreline foam strips must not be drawn as dark opaque solid batches
    assert "desert/shore_wave_001" not in batch_names
    assert "desert/shore_wave_001b" not in batch_names
    assert "desert/shore_wave_002" not in batch_names
    # Reflective tropical water geometry extracted
    assert pkg.water is not None
    assert pkg.water.vertex_count > 0
    assert pkg.water.tropical is True
    # Invisible brush trigger emp_cap_point and model-less emp_resource_point excluded from solid fallback boxes
    assert all(obj.classname != "emp_cap_point" for obj in pkg.fallback_objects)
    assert all(
        not (obj.kind == "resource" and not obj.model)
        for obj in pkg.fallback_objects
    )
    if game_dir is not None and game_dir.is_dir():
        assert pkg.skybox is not None
        assert pkg.skybox.pos_x.shape == pkg.skybox.pos_y.shape == pkg.skybox.neg_y.shape
        assert pkg.resolved_prop_count >= 150


@pytest.mark.skipif(not _MOUNTAIN_VMF.is_file(), reason="Real Mountain Pass test VMF not present")
def test_mountain_pass_preview_package_normalizes_hl2_sky_and_synthesizes_slope_alpha() -> None:
    game_dir = find_empires_game_dir()
    backend = load_vmf_scene(_MOUNTAIN_VMF, game_dir=game_dir)
    pkg = build_vmf_preview_package(backend, game_dir=game_dir, max_texture_px=256)
    assert pkg is not None
    assert len(pkg.material_batches) == 1
    batch = pkg.material_batches[0]
    assert batch.is_displacement is True
    assert batch.seamless_scale > 0.0
    if game_dir is not None and game_dir.is_dir():
        # HL2 sky_day01_01 faces must all be uniform square arrays
        assert pkg.skybox is not None
        face_shapes = {
            pkg.skybox.pos_x.shape,
            pkg.skybox.neg_x.shape,
            pkg.skybox.pos_y.shape,
            pkg.skybox.neg_y.shape,
            pkg.skybox.pos_z.shape,
            pkg.skybox.neg_z.shape,
        }
        assert len(face_shapes) == 1
        h, w, c = next(iter(face_shapes))
        assert h == w and c == 3
        # Unpainted dual-blend displacement must synthesize slope-driven grass/rock alpha variation
        alphas = batch.vertices[:, 8]
        assert float(alphas.min()) < 0.05
        assert float(alphas.max()) > 0.95
