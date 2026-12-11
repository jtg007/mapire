"""Reusable OpenGL 3.3 visual QA contact-sheet harness backed by ``WarmMapireSession``.

Renders deterministic 4-camera ``1600x1200`` contact sheets (with automatic minimap inset
in Panel 4, real Empires VPK textures, Cycles ``alpine_moon_env`` skybox/materials, 3D
overhang cliffs, and 1:16 Cloud Abyss vista peaks + volumetric cloud banks) in ~0.4 s.

Usage::

    .venv/bin/python -m tools.render_visual_qa \\
        --archetype mountain_fortress --seed 77 --size 24576 \\
        --place-mprefab ../mapire-asset-forge/dist/nf_wall_large_01.mprefab \\
        --pocket pocket_be_north \\
        --out .cache/visual_qa/ap_highend2_moonlit_summit.png
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from source.alpine_env_pack import (
    resolve_auto_alpine_cliff_overhangs,
    resolve_cloud_abyss_preview_instances,
)
from source.skybox_assets import gui_starter_profile
from tools.map_visual_probe import _atomic_write_bytes, _font
from tools.mapire_mcp import WarmMapireSession


def build_mountain_fortress_qa_cameras(
    session: WarmMapireSession,
    *,
    pocket: dict[str, Any] | None = None,
    moon_azimuth_deg: float = 72.0,
) -> list[dict[str, Any]]:
    """Build 4 high-signal QA cameras (Panorama, Driver Moon/Abyss, Pocket/Overhang, Top-Down)."""

    from core.layout import Point2D
    from core.terrain.mountain_fortress import plan_mountain_fortress_layout

    state, terrain = session._require_scene()
    hf = terrain.heightfield
    hx = float(hf.world_width_hu) * 0.5
    base_pts = tuple(Point2D(float(b.x), float(b.y)) for b in state.bases)
    plan = plan_mountain_fortress_layout(
        hf.world_width_hu,
        hf.world_height_hu,
        base_points=base_pts,
        relief_scale_hu=max(float(state.terrain_settings.terrain_height_hu), 1536.0),
    )

    # Panel 2: genuine tank-driver perspective RIGHT ON the high northern outer pass road,
    # looking along the dark cleared roadway & 70-deg outer cliff plunge toward the full moon + cloud sea + peaks.
    np_pts = plan.north_pass_points
    driver_pt = np_pts[int(len(np_pts) * 0.34)] if np_pts else Point2D(-1600.0, hx * 0.56)
    p2_x, p2_y = round(float(driver_pt.x), 1), round(float(driver_pt.y), 1)
    p2_z = float(hf.sample_world(p2_x, p2_y))
    az_rad = math.radians(float(moon_azimuth_deg) - 10.0)
    t2_x = p2_x + math.cos(az_rad) * 16000.0
    t2_y = p2_y + math.sin(az_rad) * 16000.0
    t2_z = p2_z + 1650.0

    # Panel 3: crisp three-quarter closeup showing U-cliff pocket + nf_wall_large_01 + flanking 3D cliff overhang.
    if pocket is not None:
        px = float(pocket["origin_hu"]["x"])
        py = float(pocket["origin_hu"]["y"])
        pz = float(pocket["origin_hu"]["z"])
        open_rad = math.radians(float(pocket["yaw_degrees"]))
        overhangs = resolve_auto_alpine_cliff_overhangs(state, hf)
        near_ov = min(overhangs, key=lambda o: math.hypot(o.x - px, o.y - py)) if overhangs else None
        if near_ov is not None and math.hypot(near_ov.x - px, near_ov.y - py) < 2200.0:
            tx = round(0.62 * px + 0.38 * float(near_ov.x), 1)
            ty = round(0.62 * py + 0.38 * float(near_ov.y), 1)
            tz = round(0.65 * (pz + 150.0) + 0.35 * (float(near_ov.z) + 240.0), 1)
        else:
            tx, ty, tz = round(px, 1), round(py, 1), round(pz + 160.0, 1)
        c3_eye = [
            round(tx + math.cos(open_rad) * 1650.0 - math.sin(open_rad) * 720.0, 1),
            round(ty + math.sin(open_rad) * 1650.0 + math.cos(open_rad) * 720.0, 1),
            round(pz + 420.0, 1),
        ]
        c3_tgt = [tx, ty, tz]
    else:
        c3_eye = [-4400.0, 4800.0, 1900.0]
        c3_tgt = [-2700.0, 3300.0, 1450.0]

    return [
        {
            "label": "1. Moonlit Panorama (Matterhorn Summit, Spurs, Roads & Conifers)",
            "eye": [round(-hx * 1.18, 1), round(-hx * 1.05, 1), round(max(5600.0, hx * 0.46), 1)],
            "target": [400.0, 800.0, 1480.0],
            "fov_deg": 54.0,
        },
        {
            "label": "2. Outer Pass Driver (70deg Cliff, Full Moon, 3D Cloud Sea & Peaks)",
            "eye": [p2_x, p2_y, round(p2_z + 180.0, 1)],
            "target": [round(t2_x, 1), round(t2_y, 1), round(t2_z, 1)],
            "fov_deg": 66.0,
        },
        {
            "label": "3. Steep Wall & U-Pocket Closeup (3D Overhangs + nf_wall_large_01)",
            "eye": c3_eye,
            "target": c3_tgt,
            "fov_deg": 52.0,
        },
        {
            "label": "4. Commander Top-Down + Minimap (Moonlight Readability)",
            "eye": [0.0, -350.0, round(max(28500.0, hx * 2.40), 1)],
            "target": [0.0, 0.0, 680.0],
            "fov_deg": 48.0,
        },
    ]


def run_visual_qa(
    *,
    archetype: str = "mountain_fortress",
    seed: int = 77,
    size_hu: float = 24576.0,
    output_png: str | Path = ".cache/visual_qa/ap_highend2_moonlit_summit.png",
    place_mprefab: str | Path | None = None,
    pocket_slot_id: str = "pocket_be_north",
    mirror: bool = True,
    carve_pocket: bool = False,
    panel_width: int = 800,
    panel_height: int = 600,
    cameras: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Generate a scene, optionally place an ``.mprefab`` into a pocket, and render a 4-panel PNG."""

    session = WarmMapireSession()
    try:
        load_info = session.load_or_generate(
            archetype=archetype,
            seed=int(seed),
            width_hu=float(size_hu),
            height_hu=float(size_hu),
        )
        scene_info = session.get_scene_and_pockets()
        pockets = scene_info.get("pockets", [])
        target_pocket = next((p for p in pockets if p.get("slot_id") == pocket_slot_id), pockets[0] if pockets else None)

        placed_info: dict[str, Any] | None = None
        if place_mprefab is not None and target_pocket is not None:
            bundle = Path(place_mprefab).resolve()
            if bundle.exists():
                placed_info = session.place_or_hot_reload_mprefab(
                    mprefab_path=str(bundle),
                    x=float(target_pocket["origin_hu"]["x"]),
                    y=float(target_pocket["origin_hu"]["y"]),
                    yaw=float(target_pocket["yaw_degrees"]),
                    carve_pocket=bool(carve_pocket),
                    mirror=bool(mirror),
                )

        state, terrain = session._require_scene()
        profile = gui_starter_profile(state)
        hf = terrain.heightfield
        overhangs = resolve_auto_alpine_cliff_overhangs(state, hf)
        sky_items = resolve_cloud_abyss_preview_instances(state, hf, fog_end_hu=profile.fog_end_hu)

        active_cameras = cameras if cameras is not None else build_mountain_fortress_qa_cameras(
            session, pocket=target_pocket
        )
        out_path = Path(output_png)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        render_info = session.render_visual_sheet(
            output_png=str(out_path),
            cameras=active_cameras,
            panel_width=int(panel_width),
            panel_height=int(panel_height),
        )
        return {
            "load": load_info,
            "profile": {
                "skyname": profile.skyname,
                "sun_pitch_degrees": profile.sun_pitch_degrees,
                "sun_yaw_degrees": profile.sun_yaw_degrees,
                "sun_light": profile.sun_light,
                "ambient_light": profile.ambient_light,
                "fog_color": profile.fog_color,
                "fog_color2": profile.fog_color2,
                "fog_start_hu": profile.fog_start_hu,
                "fog_end_hu": profile.fog_end_hu,
                "fog_max_density": profile.fog_max_density,
                "env_sun_enabled": profile.env_sun_enabled,
                "farz_min_hu": profile.farz_min_hu,
            },
            "auto_overhang_count": len(overhangs),
            "skybox_peak_count": sum(1 for item in sky_items if item.zone == "skybox_peak"),
            "skybox_cloud_count": sum(1 for item in sky_items if item.zone == "skybox_cloud"),
            "pockets": pockets,
            "placed": placed_info,
            "render": render_info,
        }
    finally:
        session.dispose()


def build_fortress_6panel_cameras(session: WarmMapireSession) -> list[dict[str, Any]]:
    """Build the 6 mandatory AP-HighEnd 4 close-up & diagnostic cameras for Mountain Fortress."""

    from core.layout import Point2D
    from core.terrain.mountain_fortress import plan_mountain_fortress_layout

    state, terrain = session._require_scene()
    hf = terrain.heightfield
    hx = float(hf.world_width_hu) * 0.5
    base_pts = tuple(Point2D(float(b.x), float(b.y)) for b in state.bases)
    plan = plan_mountain_fortress_layout(
        hf.world_width_hu,
        hf.world_height_hu,
        base_points=base_pts,
        relief_scale_hu=max(float(state.terrain_settings.terrain_height_hu), 1536.0),
    )

    # Panel 2: Viaduct Bridge angled cliffside closeup (arches, tall piers over chasm, flush deck & parapets)
    v0 = plan.viaduct_slots[0]
    v_eye = [round(v0.x - 940.0, 1), round(v0.y + 840.0, 1), round(v0.z_hu + 180.0, 1)]
    v_tgt = [round(v0.x + 120.0, 1), round(v0.y - 40.0, 1), round(v0.z_hu - 160.0, 1)]

    # Panel 3: Driver view THROUGH Avalanche Gallery (warm ceiling lamps + open pillars over moonlit cloud sea)
    g0 = plan.gallery_slots[0]
    g_eye = [round(g0.x - 420.0, 1), round(g0.y - 40.0, 1), round(g0.z_hu + 112.0, 1)]
    g_tgt = [round(g0.x + 860.0, 1), round(g0.y + 240.0, 1), round(g0.z_hu + 120.0, 1)]

    # Panel 4: Bunker Hangar closeup in warm floodlight + flanking cliff overhang fusion (0 V-crack, 0 yellow block)
    h0 = next((s for s in plan.hangar_slots if "citadel" in s.slot_id), plan.hangar_slots[0])
    hrad = math.radians(float(h0.yaw_degrees))
    hc, hs = math.cos(hrad), math.sin(hrad)
    h_eye = [
        round(h0.x + 1260.0 * hc - 260.0 * hs, 1),
        round(h0.y + 1260.0 * hs + 260.0 * hc, 1),
        round(h0.z_hu + 260.0, 1),
    ]
    h_tgt = [
        round(h0.x + 20.0 * hc, 1),
        round(h0.y + 20.0 * hs, 1),
        round(h0.z_hu + 185.0, 1),
    ]

    # Panel 5: Glacier Forest Valley (elevated unobstructed vista over 200+ conifers, pass road & forest hangar)
    cu, cv, _ru, _rv = plan.forest_valleys_uv[0]
    fz = float(hf.sample_world(cu, cv))
    f_eye = [round(cu - 2200.0, 1), round(cv - 2100.0, 1), round(fz + 1180.0, 1)]
    f_tgt = [round(cu + 450.0, 1), round(cv + 950.0, 1), round(fz + 60.0, 1)]

    # Panel 6: Central Summit Citadel between North & South Arête under full moonlight
    cz = float(hf.sample_world(0.0, 0.0))
    c_eye = [-2650.0, -1420.0, round(cz + 680.0, 1)]
    c_tgt = [-120.0, 1280.0, round(cz + 380.0, 1)]

    return [
        {
            "label": "1. Commander Top-Down + Minimap (5-Chamber Figure-8, Smooth Roads & Forests)",
            "eye": [0.0, -350.0, round(max(29500.0, hx * 2.45), 1)],
            "target": [0.0, 0.0, 720.0],
            "fov_deg": 48.0,
        },
        {
            "label": "2. Viaduct Bridge Closeup (Free Arch Piers, Abyss Gorge, Z=0 Deck & Parapets)",
            "eye": v_eye,
            "target": v_tgt,
            "fov_deg": 54.0,
        },
        {
            "label": "3. Driver View THROUGH Avalanche Gallery (Warm Sodium Lamps & Cloud Abyss)",
            "eye": g_eye,
            "target": g_tgt,
            "fov_deg": 64.0,
        },
        {
            "label": "4. Bunker Hangar Closeup (Warm Floodlight + Flanking Cliff Overhang Fusion)",
            "eye": h_eye,
            "target": h_tgt,
            "fov_deg": 52.0,
        },
        {
            "label": "5. Glacier Forest Valley (200+ Dark Conifers, Boulders & Smooth Pass Road)",
            "eye": f_eye,
            "target": f_tgt,
            "fov_deg": 56.0,
        },
        {
            "label": "6. Central Summit Citadel (North & South Arete under Full Moonlight)",
            "eye": c_eye,
            "target": c_tgt,
            "fov_deg": 58.0,
        },
    ]


def render_fortress_6panel_sheet(
    *,
    seed: int = 77,
    size_hu: float = 24576.0,
    output_png: str | Path = ".cache/visual_qa/ap_highend4_fortress_complete.png",
    sheet_width: int = 1800,
    sheet_height: int = 1200,
) -> dict[str, Any]:
    """Render an exact ``1800x1200`` 3x2 6-panel AP-HighEnd 4 diagnostic contact sheet."""

    session = WarmMapireSession()
    try:
        load_info = session.load_or_generate(
            archetype="mountain_fortress",
            seed=int(seed),
            width_hu=float(size_hu),
            height_hu=float(size_hu),
        )
        state, terrain = session._require_scene()
        pockets = session.get_scene_and_pockets().get("pockets", [])
        cams = build_fortress_6panel_cameras(session)
        renderer = session._renderer
        game_dir = session._coordinator.session.game_dir
        use_gl = renderer._ensure_gl(game_dir)
        if use_gl:
            renderer._sync_gl_scene(state, terrain, game_dir, session._mprefab_service)
            # Hide editor route ribbons & marker cones so 3D panels show pure roads, cliffs & warm amber pools!
            renderer._canvas.show_routes = False
            renderer._canvas.show_markers = False

        pw = max(320, int(sheet_width) // 3)
        header_h = 28
        ph = max(240, (int(sheet_height) - header_h) // 2)
        total_w = pw * 3
        total_h = header_h + ph * 2
        sheet = Image.new("RGB", (total_w, total_h), (14, 18, 24))
        draw = ImageDraw.Draw(sheet)
        font_hdr = _font(15)
        font_lbl = _font(12)
        accent_cnt = renderer._canvas._accent_lights.light_count if (use_gl and renderer._canvas is not None) else 0
        draw.rectangle((0, 0, total_w, header_h), fill=(18, 24, 34))
        draw.text(
            (12, 6),
            f"Mapire AP-HighEnd 4 Diagnostic 6-Panel | {state.map_name} (257x257) | "
            f"mprefabs={len(state.mprefab_instances)} | accent_lights={accent_cnt} | gl={use_gl}",
            fill=(235, 242, 250),
            font=font_hdr,
        )

        for idx, cam in enumerate(cams[:6]):
            panel = renderer._grab_gl_panel(cam, pw, ph) if use_gl else renderer._minimap_panel(state, terrain, pockets, pw, ph)
            if idx == 0:
                ins = max(144, min(pw, ph) // 3)
                mini = renderer._minimap_panel(state, terrain, pockets, ins, ins)
                md = ImageDraw.Draw(mini)
                md.rectangle((0, 0, ins - 1, ins - 1), outline=(230, 238, 248), width=2)
                panel.paste(mini, (pw - ins - 8, ph - ins - 8))
            pd = ImageDraw.Draw(panel)
            lbl = str(cam.get("label", f"Panel {idx + 1}"))
            pd.rectangle((0, 0, pw, 22), fill=(12, 16, 24))
            pd.text((8, 4), lbl, fill=(244, 246, 250), font=font_lbl)
            col = idx % 3
            row = idx // 3
            sheet.paste(panel, (col * pw, header_h + row * ph))

        if (total_w, total_h) != (int(sheet_width), int(sheet_height)):
            sheet = sheet.resize((int(sheet_width), int(sheet_height)), Image.Resampling.LANCZOS)
        out_path = Path(output_png)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        import io
        buf = io.BytesIO()
        sheet.save(buf, format="PNG", optimize=True)
        _atomic_write_bytes(out_path, buf.getvalue(), overwrite=True)
        return {
            "ok": True,
            "output_png": str(out_path.resolve()),
            "size_px": [sheet.width, sheet.height],
            "gl_used": use_gl,
            "mprefab_count": len(state.mprefab_instances),
            "accent_light_count": accent_cnt,
            "load": load_info,
        }
    finally:
        session.dispose()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render Mapire OpenGL 3.3 visual QA contact sheet.")
    parser.add_argument("--archetype", default="mountain_fortress")
    parser.add_argument("--seed", type=int, default=77)
    parser.add_argument("--size", type=float, default=24576.0)
    parser.add_argument("--out", default=".cache/visual_qa/ap_highend2_moonlit_summit.png")
    parser.add_argument("--layout", choices=("4panel", "6panel"), default="4panel")
    parser.add_argument("--place-mprefab", default=None)
    parser.add_argument("--pocket", default="pocket_be_north")
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument("--panel-width", type=int, default=800)
    parser.add_argument("--panel-height", type=int, default=600)
    args = parser.parse_args(argv)
    if args.layout == "6panel":
        summary = render_fortress_6panel_sheet(
            seed=args.seed,
            size_hu=args.size,
            output_png=args.out,
        )
    else:
        summary = run_visual_qa(
            archetype=args.archetype,
            seed=args.seed,
            size_hu=args.size,
            output_png=args.out,
            place_mprefab=args.place_mprefab,
            pocket_slot_id=args.pocket,
            mirror=not args.no_mirror,
            panel_width=args.panel_width,
            panel_height=args.panel_height,
        )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
