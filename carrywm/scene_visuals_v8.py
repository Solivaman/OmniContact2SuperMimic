"""Architectural MuJoCo studio styling and multi-part furniture builders for V8 indoor scenes."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from typing import Iterable

import numpy as np

from .obstacles_v8 import BoxObstacle, CylinderObstacle, HurdleObstacle, ObstacleScene, VisualGeom

# ---------------------------------------------------------------------------
# Architectural Material & RGBA Palette (Studio Daylight + Natural Finishes)
# ---------------------------------------------------------------------------
RGBA_WALL_PLASTER = (0.93, 0.91, 0.87, 1.0)
RGBA_WALL_TRIM = (0.85, 0.82, 0.77, 1.0)
RGBA_WOOD_OAK = (0.74, 0.56, 0.38, 1.0)
RGBA_WOOD_WALNUT = (0.40, 0.26, 0.17, 1.0)
RGBA_METAL_DARK = (0.20, 0.22, 0.26, 1.0)
RGBA_METAL_BRASS = (0.78, 0.63, 0.32, 1.0)
RGBA_MARBLE = (0.93, 0.92, 0.90, 1.0)
RGBA_ISLAND_BASE = (0.27, 0.32, 0.36, 1.0)
RGBA_SOFA_SLATE = (0.31, 0.40, 0.50, 1.0)
RGBA_SOFA_CUSHION = (0.37, 0.46, 0.56, 1.0)
RGBA_FABRIC_CREAM = (0.91, 0.88, 0.82, 1.0)
RGBA_FABRIC_SAGE = (0.45, 0.56, 0.46, 1.0)
RGBA_FABRIC_TERRA = (0.75, 0.40, 0.30, 1.0)
RGBA_BED_SHEET = (0.95, 0.94, 0.91, 1.0)
RGBA_CERAMIC = (0.88, 0.85, 0.80, 1.0)
RGBA_POT_TERRA = (0.70, 0.43, 0.30, 1.0)
RGBA_FOLIAGE_1 = (0.25, 0.47, 0.29, 1.0)
RGBA_FOLIAGE_2 = (0.32, 0.55, 0.35, 1.0)
RGBA_SCREEN = (0.07, 0.08, 0.11, 1.0)
RGBA_GLASS_WIN = (0.84, 0.91, 0.97, 0.92)
RGBA_LAMP_GLOW = (0.98, 0.94, 0.83, 1.0)
RGBA_CARDBOARD = (0.76, 0.60, 0.42, 1.0)
RGBA_TAPE = (0.64, 0.48, 0.31, 1.0)
RGBA_RUG_BASE = (0.75, 0.71, 0.66, 1.0)
RGBA_RUG_BORDER = (0.52, 0.47, 0.41, 1.0)
RGBA_RUG_STRIPE = (0.66, 0.62, 0.56, 1.0)
RGBA_CLEAR_PROXY = (0.0, 0.0, 0.0, 0.0)


def _vb(
    cx: float,
    cy: float,
    cz: float,
    hx: float,
    hy: float,
    hz: float,
    rgba: tuple[float, float, float, float],
    name: str,
    *,
    material: str | None = None,
) -> VisualGeom:
    return VisualGeom(
        shape="box",
        center=(float(cx), float(cy), float(cz)),
        size=(max(float(hx), 1e-4), max(float(hy), 1e-4), max(float(hz), 1e-4)),
        rgba=rgba,
        name=name,
        material=material,
    )


def _vc(
    cx: float,
    cy: float,
    cz: float,
    radius: float,
    half_h: float,
    rgba: tuple[float, float, float, float],
    name: str,
    *,
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
    material: str | None = None,
) -> VisualGeom:
    return VisualGeom(
        shape="cylinder",
        center=(float(cx), float(cy), float(cz)),
        size=(max(float(radius), 1e-4), max(float(half_h), 1e-4)),
        rgba=rgba,
        quat=quat,
        name=name,
        material=material,
    )


def _vs(
    cx: float,
    cy: float,
    cz: float,
    radius: float,
    rgba: tuple[float, float, float, float],
    name: str,
    *,
    material: str | None = None,
) -> VisualGeom:
    return VisualGeom(
        shape="sphere",
        center=(float(cx), float(cy), float(cz)),
        size=(max(float(radius), 1e-4),),
        rgba=rgba,
        name=name,
        material=material,
    )


# ---------------------------------------------------------------------------
# Architectural Room Shell & Perimeter Walls (camera-safe cutaway)
# ---------------------------------------------------------------------------
def add_room_shell(
    visuals: list[VisualGeom],
    *,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
    floor_material: str = "mat_floor_oak",
    floor_rgba: tuple[float, float, float, float] = (0.76, 0.62, 0.45, 1.0),
    with_rug: bool = True,
    rug_center: tuple[float, float] | None = None,
    rug_half: tuple[float, float] = (1.45, 0.95),
    rug_rgba: tuple[float, float, float, float] = RGBA_RUG_BASE,
    back_wall_h: float = 2.05,
    with_window: bool = True,
    with_art: bool = True,
    name: str = "room",
) -> None:
    """Add architectural floor slab, area rug, full far (+Y) wall w/ window & art, and cutaway -Y plinth."""
    cx = 0.5 * (x_min + x_max)
    cy = 0.5 * (y_min + y_max)
    hx = 0.5 * (x_max - x_min)
    hy = 0.5 * (y_max - y_min)

    # Subtle raised floor slab inside room footprint so texture tiling looks architectural.
    visuals.append(_vb(cx, cy, 0.002, hx, hy, 0.002, floor_rgba, f"{name}_floor", material=floor_material))

    if with_rug:
        rcx, rcy = rug_center if rug_center is not None else (cx, cy)
        rhx, rhy = rug_half
        visuals.append(_vb(rcx, rcy, 0.0038, rhx + 0.06, rhy + 0.06, 0.0012, RGBA_RUG_BORDER, f"{name}_rug_border"))
        visuals.append(_vb(rcx, rcy, 0.0052, rhx, rhy, 0.0010, rug_rgba, f"{name}_rug_main"))
        for k, sx in enumerate((-0.78 * rhx, 0.78 * rhx)):
            visuals.append(_vb(rcx + sx, rcy, 0.0064, 0.045, rhy - 0.06, 0.0005, RGBA_RUG_BORDER, f"{name}_rug_str_{k}"))

    # Far (+Y) backdrop wall (visual-only perimeter outside play area; never occludes camera from -Y).
    if back_wall_h > 0.2:
        wy = y_max + 0.05
        visuals.append(
            _vb(cx, wy, 0.5 * back_wall_h, hx + 0.08, 0.05, 0.5 * back_wall_h, RGBA_WALL_PLASTER, f"{name}_back_wall", material="mat_wall_plaster")
        )
        # Baseboard & top crown molding (strictly in front of wall face wy-0.05 with zero coplanar overlap).
        visuals.append(_vb(cx, wy - 0.056, 0.055, hx + 0.06, 0.008, 0.055, RGBA_WOOD_OAK, f"{name}_back_base", material="mat_wood_oak"))
        visuals.append(_vb(cx, wy - 0.055, back_wall_h - 0.03, hx + 0.06, 0.010, 0.03, RGBA_WALL_TRIM, f"{name}_back_crown"))

        if with_window and hx >= 1.8:
            win_x = cx + 0.65
            win_z = 1.25
            whx, whz = 0.62, 0.42
            # Outer oak frame + forward glass pane + cross mullions (ordered strictly in -Y so no z-fighting).
            visuals.append(_vb(win_x, wy - 0.052, win_z, whx + 0.045, 0.006, whz + 0.045, RGBA_WOOD_WALNUT, f"{name}_win_frame", material="mat_wood_walnut"))
            visuals.append(_vb(win_x, wy - 0.061, win_z, whx, 0.004, whz, RGBA_GLASS_WIN, f"{name}_win_glass"))
            visuals.append(_vb(win_x, wy - 0.067, win_z, 0.016, 0.004, whz, RGBA_WOOD_OAK, f"{name}_win_mul_v", material="mat_wood_oak"))
            visuals.append(_vb(win_x, wy - 0.067, win_z, whx, 0.004, 0.016, RGBA_WOOD_OAK, f"{name}_win_mul_h", material="mat_wood_oak"))

        if with_art and hx >= 1.8:
            art_x = cx - 0.85
            art_z = 1.30
            visuals.append(_vb(art_x, wy - 0.052, art_z, 0.36, 0.006, 0.28, RGBA_WOOD_WALNUT, f"{name}_art_frame", material="mat_wood_walnut"))
            visuals.append(_vb(art_x, wy - 0.060, art_z, 0.31, 0.004, 0.23, RGBA_FABRIC_CREAM, f"{name}_art_mat"))
            visuals.append(_vb(art_x - 0.08, wy - 0.065, art_z + 0.03, 0.11, 0.003, 0.11, RGBA_FABRIC_TERRA, f"{name}_art_blk1"))
            visuals.append(_vb(art_x + 0.09, wy - 0.065, art_z - 0.04, 0.10, 0.003, 0.08, RGBA_SOFA_SLATE, f"{name}_art_blk2"))

    # Low architectural cutaway edge along foreground (-Y) so camera has zero occlusion.
    visuals.append(_vb(cx, y_min - 0.03, 0.040, hx + 0.04, 0.04, 0.040, RGBA_WALL_TRIM, f"{name}_front_plinth"))
    visuals.append(_vb(cx, y_min - 0.03, 0.090, hx + 0.04, 0.044, 0.010, RGBA_WOOD_OAK, f"{name}_front_cap", material="mat_wood_oak"))


def add_detailed_wall(
    boxes: list[BoxObstacle],
    visuals: list[VisualGeom],
    *,
    cx: float,
    cy: float,
    hx: float,
    hy: float,
    height: float = 0.90,
    name: str = "wall",
) -> None:
    """Add colliding plaster wall (invisible proxy) plus trimmed architectural plaster+oak visuals."""
    boxes.append(BoxObstacle((cx, cy, 0.5 * height), (hx, hy, 0.5 * height), name=name, rgba=RGBA_CLEAR_PROXY))
    cap_t = 0.018
    body_h = max(0.08, height - 2.0 * cap_t)
    visuals.append(_vb(cx, cy, 0.5 * body_h, hx, hy, 0.5 * body_h, RGBA_WALL_PLASTER, f"{name}_plaster", material="mat_wall_plaster"))
    visuals.append(_vb(cx, cy, 0.045, hx + 0.006, hy + 0.006, 0.045, RGBA_WOOD_OAK, f"{name}_base", material="mat_wood_oak"))
    visuals.append(_vb(cx, cy, height - cap_t, hx + 0.008, hy + 0.008, cap_t, RGBA_WOOD_OAK, f"{name}_cap", material="mat_wood_oak"))


# ---------------------------------------------------------------------------
# Multi-Part Indoor Furniture Builders (Collision Proxy + Detailed Visuals)
# ---------------------------------------------------------------------------
def add_detailed_sofa(
    boxes: list[BoxObstacle],
    visuals: list[VisualGeom],
    *,
    cx: float,
    cy: float,
    hx: float = 0.72,
    hy: float = 0.36,
    back_side: str = "+y",
    name: str = "sofa",
) -> None:
    """Sofa with timber legs, plinth, segmented cushions, backrest, armrests, and throw pillows."""
    # Exact collision volume matching sofa bounding envelope.
    boxes.append(BoxObstacle((cx, cy, 0.22), (hx, hy, 0.22), name=f"{name}_seat", rgba=RGBA_CLEAR_PROXY))
    # Legs & plinth
    leg_h = 0.09
    for lx in (cx - hx + 0.07, cx + hx - 0.07):
        for ly in (cy - hy + 0.07, cy + hy - 0.07):
            visuals.append(_vc(lx, ly, 0.5 * leg_h, 0.022, 0.5 * leg_h, RGBA_WOOD_OAK, f"{name}_leg", material="mat_wood_oak"))
    visuals.append(_vb(cx, cy, leg_h + 0.04, hx - 0.02, hy - 0.02, 0.04, RGBA_WOOD_WALNUT, f"{name}_plinth", material="mat_wood_walnut"))

    seat_z = leg_h + 0.14
    if back_side in ("+y", "-y"):
        sign = 1.0 if back_side == "+y" else -1.0
        back_hy = min(0.11, 0.32 * hy)
        boxes.append(BoxObstacle((cx, cy + sign * (hy - back_hy), 0.42), (hx, back_hy, 0.42), name=f"{name}_back", rgba=RGBA_CLEAR_PROXY))
        arm_x = min(0.09, 0.20 * hx)
        for s_lbl, sx in (("l", 1.0), ("r", -1.0)):
            boxes.append(BoxObstacle((cx + sx * (hx - arm_x), cy, 0.31), (arm_x, hy, 0.31), name=f"{name}_arm_{s_lbl}", rgba=RGBA_CLEAR_PROXY))
            visuals.append(_vb(cx + sx * (hx - arm_x), cy, 0.34, arm_x - 0.005, hy - 0.01, 0.23, RGBA_SOFA_SLATE, f"{name}_v_arm_{s_lbl}", material="mat_fabric_slate"))

        # Backrest + 3 segmented seat & back cushions
        visuals.append(_vb(cx, cy + sign * (hy - back_hy), 0.46, hx - 0.01, back_hy - 0.01, 0.36, RGBA_SOFA_SLATE, f"{name}_v_back", material="mat_fabric_slate"))
        inner_hx = max(0.18, hx - 2.0 * arm_x - 0.03)
        cush_hx = inner_hx / 3.0 - 0.012
        seat_hy = max(0.10, hy - back_hy - 0.01)
        seat_cy = cy - sign * back_hy
        for i, off_x in enumerate((-inner_hx * 2.0 / 3.0, 0.0, inner_hx * 2.0 / 3.0)):
            visuals.append(_vb(cx + off_x, seat_cy, seat_z + 0.04, cush_hx, seat_hy, 0.075, RGBA_SOFA_CUSHION, f"{name}_cush_{i}"))
            visuals.append(_vb(cx + off_x, cy + sign * (hy - 2.0 * back_hy + 0.02), 0.50, cush_hx, 0.055, 0.16, RGBA_SOFA_CUSHION, f"{name}_bcush_{i}"))
        # Accent pillows
        for s_lbl, sx, col in (("l", -1.0, RGBA_FABRIC_TERRA), ("r", 1.0, RGBA_FABRIC_CREAM)):
            visuals.append(_vb(cx + sx * (hx - 2.0 * arm_x - 0.12), cy + sign * 0.06, 0.42, 0.09, 0.055, 0.11, col, f"{name}_pil_{s_lbl}"))
    else:
        sign = 1.0 if back_side == "+x" else -1.0
        back_hx = min(0.11, 0.32 * hx)
        boxes.append(BoxObstacle((cx + sign * (hx - back_hx), cy, 0.42), (back_hx, hy, 0.42), name=f"{name}_back", rgba=RGBA_CLEAR_PROXY))
        arm_y = min(0.09, 0.20 * hy)
        for s_lbl, sy in (("l", 1.0), ("r", -1.0)):
            boxes.append(BoxObstacle((cx, cy + sy * (hy - arm_y), 0.31), (hx, arm_y, 0.31), name=f"{name}_arm_{s_lbl}", rgba=RGBA_CLEAR_PROXY))
            visuals.append(_vb(cx, cy + sy * (hy - arm_y), 0.34, hx - 0.01, arm_y - 0.005, 0.23, RGBA_SOFA_SLATE, f"{name}_v_arm_{s_lbl}", material="mat_fabric_slate"))
        visuals.append(_vb(cx + sign * (hx - back_hx), cy, 0.46, back_hx - 0.01, hy - 0.01, 0.36, RGBA_SOFA_SLATE, f"{name}_v_back", material="mat_fabric_slate"))
        visuals.append(_vb(cx - sign * back_hx, cy, seat_z + 0.04, max(0.10, hx - back_hx - 0.01), max(0.15, hy - 2.0 * arm_y - 0.02), 0.075, RGBA_SOFA_CUSHION, f"{name}_cush"))


def add_detailed_coffee_table(
    boxes: list[BoxObstacle],
    visuals: list[VisualGeom],
    *,
    cx: float,
    cy: float,
    hx: float = 0.42,
    hy: float = 0.24,
    height: float = 0.44,
    with_props: bool = True,
    name: str = "coffee_table",
) -> None:
    """Walnut coffee table with steel legs, lower shelf, and decorative tabletop props."""
    boxes.append(BoxObstacle((cx, cy, 0.5 * height), (hx, hy, 0.5 * height), name=name, rgba=RGBA_CLEAR_PROXY))
    top_t = 0.022
    leg_h = height - 2.0 * top_t
    for lx in (cx - hx + 0.045, cx + hx - 0.045):
        for ly in (cy - hy + 0.045, cy + hy - 0.045):
            visuals.append(_vc(lx, ly, 0.5 * leg_h, 0.016, 0.5 * leg_h, RGBA_METAL_DARK, f"{name}_leg", material="mat_metal_dark"))
    visuals.append(_vb(cx, cy, height - top_t, hx, hy, top_t, RGBA_WOOD_WALNUT, f"{name}_top", material="mat_wood_walnut"))
    visuals.append(_vb(cx, cy, 0.14, hx - 0.05, hy - 0.05, 0.010, RGBA_WOOD_OAK, f"{name}_shelf", material="mat_wood_oak"))
    if with_props:
        visuals.append(_vb(cx - 0.12, cy + 0.02, height + 0.012, 0.09, 0.07, 0.012, RGBA_SOFA_SLATE, f"{name}_book1"))
        visuals.append(_vb(cx - 0.11, cy + 0.02, height + 0.032, 0.075, 0.058, 0.008, RGBA_FABRIC_CREAM, f"{name}_book2"))
        visuals.append(_vc(cx + 0.14, cy - 0.02, height + 0.025, 0.045, 0.025, RGBA_CERAMIC, f"{name}_bowl", material="mat_ceramic"))


def add_detailed_tv_console(
    boxes: list[BoxObstacle],
    visuals: list[VisualGeom],
    *,
    cx: float,
    cy: float,
    hx: float = 0.56,
    hy: float = 0.22,
    height: float = 0.52,
    screen_face: str = "-y",
    with_tv: bool = True,
    name: str = "tv_console",
) -> None:
    """Media console with legs, cabinet compartments, brass handles, and optional flat-screen TV."""
    boxes.append(BoxObstacle((cx, cy, 0.5 * height), (hx, hy, 0.5 * height), name=name, rgba=RGBA_CLEAR_PROXY))
    leg_h = 0.12
    for lx in (cx - hx + 0.06, cx + hx - 0.06):
        for ly in (cy - hy + 0.05, cy + hy - 0.05):
            visuals.append(_vc(lx, ly, 0.5 * leg_h, 0.018, 0.5 * leg_h, RGBA_WOOD_OAK, f"{name}_leg", material="mat_wood_oak"))
    body_hz = 0.5 * (height - leg_h - 0.024)
    body_cz = leg_h + body_hz
    visuals.append(_vb(cx, cy, body_cz, hx - 0.01, hy - 0.01, body_hz, RGBA_WOOD_WALNUT, f"{name}_body", material="mat_wood_walnut"))
    visuals.append(_vb(cx, cy, height - 0.012, hx, hy, 0.012, RGBA_WOOD_OAK, f"{name}_top", material="mat_wood_oak"))
    front_sign = 1.0 if screen_face == "+y" else -1.0
    for i, dx in enumerate((-0.34 * hx, 0.34 * hx)):
        visuals.append(_vb(cx + dx, cy + front_sign * (hy - 0.005), body_cz, 0.28 * hx, 0.006, body_hz - 0.025, RGBA_WOOD_OAK, f"{name}_door_{i}", material="mat_wood_oak"))
        visuals.append(_vb(cx + dx, cy + front_sign * (hy + 0.004), body_cz + 0.05, 0.04, 0.005, 0.006, RGBA_METAL_BRASS, f"{name}_hdl_{i}", material="mat_metal_brass"))
    if with_tv:
        tv_z = height + 0.28
        visuals.append(_vb(cx, cy, height + 0.008, 0.14, 0.08, 0.008, RGBA_METAL_DARK, f"{name}_tv_base", material="mat_metal_dark"))
        visuals.append(_vb(cx, cy, height + 0.075, 0.03, 0.02, 0.06, RGBA_METAL_DARK, f"{name}_tv_neck", material="mat_metal_dark"))
        visuals.append(_vb(cx, cy, tv_z, 0.42, 0.016, 0.23, RGBA_SCREEN, f"{name}_tv_panel", material="mat_screen_dark"))
    else:
        visuals.append(_vc(cx - 0.10, cy, height + 0.055, 0.048, 0.055, RGBA_CERAMIC, f"{name}_vase", material="mat_ceramic"))
        visuals.append(_vb(cx + 0.12, cy, height + 0.012, 0.09, 0.07, 0.012, RGBA_SOFA_SLATE, f"{name}_bk"))


def add_detailed_desk_and_chair(
    boxes: list[BoxObstacle],
    visuals: list[VisualGeom],
    *,
    cx: float,
    cy: float,
    hx: float = 0.34,
    hy: float = 0.56,
    chair_dir: tuple[float, float] = (0.0, -1.0),
    desk_h: float = 0.75,
    name: str = "desk",
) -> None:
    """Study desk with steel legs, drawer pedestal, monitor, keyboard, and ergonomic swivel chair."""
    boxes.append(BoxObstacle((cx, cy, 0.5 * desk_h), (hx, hy, 0.5 * desk_h), name=f"{name}_top", rgba=RGBA_CLEAR_PROXY))
    top_t = 0.020
    visuals.append(_vb(cx, cy, desk_h - top_t, hx, hy, top_t, RGBA_WOOD_OAK, f"{name}_desktop", material="mat_wood_oak"))
    leg_h = desk_h - 2.0 * top_t
    for lx in (cx - hx + 0.04, cx + hx - 0.04):
        for ly in (cy - hy + 0.04, cy + hy - 0.04):
            visuals.append(_vb(lx, ly, 0.5 * leg_h, 0.022, 0.022, 0.5 * leg_h, RGBA_METAL_DARK, f"{name}_leg", material="mat_metal_dark"))
    # Drawer pedestal under one side
    ped_x = cx + (hx - 0.15 if hx > hy else 0.0)
    ped_y = cy + (0.0 if hx > hy else hy - 0.18)
    visuals.append(_vb(ped_x, ped_y, 0.34, min(0.14, hx - 0.03), min(0.17, hy - 0.03), 0.30, RGBA_WOOD_WALNUT, f"{name}_pedestal", material="mat_wood_walnut"))
    # Monitor + keyboard on desktop (oriented away from chair)
    dx, dy = chair_dir
    mon_cx = cx - dx * (0.45 * hx)
    mon_cy = cy - dy * (0.45 * hy)
    if abs(dy) >= abs(dx):
        visuals.append(_vb(mon_cx, mon_cy, desk_h + 0.01, 0.09, 0.06, 0.008, RGBA_METAL_DARK, f"{name}_mbase", material="mat_metal_dark"))
        visuals.append(_vb(mon_cx, mon_cy, desk_h + 0.08, 0.02, 0.015, 0.07, RGBA_METAL_DARK, f"{name}_mneck", material="mat_metal_dark"))
        visuals.append(_vb(mon_cx, mon_cy, desk_h + 0.21, 0.28, 0.014, 0.15, RGBA_SCREEN, f"{name}_mon", material="mat_screen_dark"))
        visuals.append(_vb(cx, cy, desk_h + 0.008, 0.16, 0.06, 0.006, RGBA_METAL_DARK, f"{name}_kbd"))
    else:
        visuals.append(_vb(mon_cx, mon_cy, desk_h + 0.01, 0.06, 0.09, 0.008, RGBA_METAL_DARK, f"{name}_mbase", material="mat_metal_dark"))
        visuals.append(_vb(mon_cx, mon_cy, desk_h + 0.08, 0.015, 0.02, 0.07, RGBA_METAL_DARK, f"{name}_mneck", material="mat_metal_dark"))
        visuals.append(_vb(mon_cx, mon_cy, desk_h + 0.21, 0.014, 0.28, 0.15, RGBA_SCREEN, f"{name}_mon", material="mat_screen_dark"))
        visuals.append(_vb(cx, cy, desk_h + 0.008, 0.06, 0.16, 0.006, RGBA_METAL_DARK, f"{name}_kbd"))

    # Swivel desk chair matching existing footprint
    ch_x = cx + dx * (hx + 0.27)
    ch_y = cy + dy * (hy + 0.27)
    boxes.append(BoxObstacle((ch_x, ch_y, 0.23), (0.20, 0.20, 0.23), name=f"{name}_chair_seat", rgba=RGBA_CLEAR_PROXY))
    boxes.append(
        BoxObstacle(
            (ch_x + dx * 0.16, ch_y + dy * 0.16, 0.44),
            (0.06 if abs(dx) > abs(dy) else 0.19, 0.19 if abs(dx) > abs(dy) else 0.06, 0.44),
            name=f"{name}_chair_back",
            rgba=RGBA_CLEAR_PROXY,
        )
    )
    visuals.append(_vb(ch_x, ch_y, 0.03, 0.20, 0.02, 0.02, RGBA_METAL_DARK, f"{name}_ch_star1", material="mat_metal_dark"))
    visuals.append(_vb(ch_x, ch_y, 0.03, 0.02, 0.20, 0.02, RGBA_METAL_DARK, f"{name}_ch_star2", material="mat_metal_dark"))
    visuals.append(_vc(ch_x, ch_y, 0.22, 0.025, 0.18, RGBA_METAL_DARK, f"{name}_ch_stem", material="mat_metal_dark"))
    visuals.append(_vb(ch_x, ch_y, 0.42, 0.19, 0.19, 0.035, RGBA_SOFA_SLATE, f"{name}_ch_seat", material="mat_fabric_slate"))
    b_hx = 0.03 if abs(dx) > abs(dy) else 0.18
    b_hy = 0.18 if abs(dx) > abs(dy) else 0.03
    visuals.append(_vb(ch_x + dx * 0.16, ch_y + dy * 0.16, 0.67, b_hx, b_hy, 0.21, RGBA_SOFA_SLATE, f"{name}_ch_back", material="mat_fabric_slate"))


def add_detailed_bookshelf(
    boxes: list[BoxObstacle],
    visuals: list[VisualGeom],
    *,
    cx: float,
    cy: float,
    hx: float = 0.45,
    hy: float = 0.22,
    height: float = 1.45,
    face: str = "-y",
    name: str = "bookshelf",
) -> None:
    """Walnut bookcase with shelves, varied colorful books, and ceramic accent."""
    boxes.append(BoxObstacle((cx, cy, 0.5 * height), (hx, hy, 0.5 * height), name=name, rgba=RGBA_CLEAR_PROXY))
    t = 0.020
    # Outer carcass: sides + back (stop below top cap at height-0.028) + top cap + inner shelves
    carc_hz = 0.5 * (height - 0.028)
    visuals.append(_vb(cx - hx + t, cy, carc_hz, t, hy - 0.006, carc_hz, RGBA_WOOD_WALNUT, f"{name}_side_l", material="mat_wood_walnut"))
    visuals.append(_vb(cx + hx - t, cy, carc_hz, t, hy - 0.006, carc_hz, RGBA_WOOD_WALNUT, f"{name}_side_r", material="mat_wood_walnut"))
    back_y = cy - (hy - 0.012) if face == "+y" else cy + (hy - 0.012)
    visuals.append(_vb(cx, back_y, carc_hz, max(0.04, hx - 2.0 * t), 0.010, carc_hz, RGBA_WOOD_WALNUT, f"{name}_back", material="mat_wood_walnut"))
    visuals.append(_vb(cx, cy, height - 0.014, hx, hy, 0.014, RGBA_WOOD_OAK, f"{name}_topcap", material="mat_wood_oak"))
    book_cols = (RGBA_SOFA_SLATE, RGBA_FABRIC_TERRA, RGBA_FABRIC_SAGE, RGBA_FABRIC_CREAM, RGBA_WOOD_OAK)
    shelf_zs = np.linspace(0.06, height - 0.24, 4)
    for k, sz in enumerate(shelf_zs):
        visuals.append(_vb(cx, cy, float(sz), max(0.04, hx - 2.0 * t - 0.002), hy - 0.016, 0.012, RGBA_WOOD_OAK, f"{name}_sh_{k}", material="mat_wood_oak"))
        for bi in range(4):
            bx = cx - 0.55 * hx + bi * 0.16 * hx + (0.04 if k % 2 else -0.02)
            bh = 0.085 + 0.012 * ((bi + k) % 3)
            visuals.append(_vb(bx, cy, float(sz) + 0.012 + bh, 0.024, 0.52 * hy, bh, book_cols[(bi + k) % len(book_cols)], f"{name}_bk_{k}_{bi}"))
        visuals.append(_vc(cx + 0.52 * hx, cy, float(sz) + 0.068, 0.040, 0.055, RGBA_CERAMIC, f"{name}_vase_{k}", material="mat_ceramic"))


def add_detailed_kitchen_island(
    boxes: list[BoxObstacle],
    visuals: list[VisualGeom],
    *,
    cx: float,
    cy: float,
    hx: float = 0.62,
    hy: float = 0.34,
    height: float = 0.88,
    name: str = "kitchen_island",
) -> None:
    """Modern shaker kitchen island with marble countertop, brass handles, sink, and cutting board."""
    boxes.append(BoxObstacle((cx, cy, 0.5 * height), (hx, hy, 0.5 * height), name=name, rgba=RGBA_CLEAR_PROXY))
    top_t = 0.030
    base_h = height - 2.0 * top_t
    visuals.append(_vb(cx, cy, 0.04, hx - 0.04, hy - 0.04, 0.04, RGBA_METAL_DARK, f"{name}_kick", material="mat_metal_dark"))
    visuals.append(_vb(cx, cy, 0.5 * base_h + 0.04, hx - 0.02, hy - 0.03, 0.5 * base_h - 0.04, RGBA_ISLAND_BASE, f"{name}_base"))
    visuals.append(_vb(cx, cy, height - top_t, hx, hy, top_t, RGBA_MARBLE, f"{name}_marble", material="mat_marble"))
    # Cabinet panel & brass pulls along front (-Y) and back (+Y)
    for sy_lbl, sy in (("f", -1.0), ("b", 1.0)):
        for i, dx in enumerate((-0.45 * hx, 0.0, 0.45 * hx)):
            visuals.append(_vb(cx + dx, cy + sy * (hy - 0.02), 0.46, 0.18 * hx, 0.008, 0.28, RGBA_WALL_PLASTER, f"{name}_pnl_{sy_lbl}_{i}"))
            visuals.append(_vb(cx + dx, cy + sy * (hy - 0.008), 0.62, 0.055, 0.007, 0.007, RGBA_METAL_BRASS, f"{name}_hdl_{sy_lbl}_{i}", material="mat_metal_brass"))
    # Cutting board + stainless faucet accent on marble top
    visuals.append(_vb(cx - 0.35 * hx, cy, height + 0.008, 0.14, 0.11, 0.008, RGBA_WOOD_OAK, f"{name}_board", material="mat_wood_oak"))
    visuals.append(_vb(cx + 0.35 * hx, cy, height + 0.004, 0.16, 0.13, 0.004, RGBA_METAL_DARK, f"{name}_sink", material="mat_metal_dark"))
    visuals.append(_vc(cx + 0.35 * hx, cy + 0.12, height + 0.09, 0.012, 0.09, RGBA_METAL_BRASS, f"{name}_faucet", material="mat_metal_brass"))


def add_detailed_bar_stool(
    cylinders: list[CylinderObstacle],
    visuals: list[VisualGeom],
    *,
    cx: float,
    cy: float,
    radius: float = 0.16,
    height: float = 0.64,
    name: str = "bar_stool",
) -> None:
    """Minimalist oak-seat steel bar stool matching cylinder proxy."""
    cylinders.append(CylinderObstacle((cx, cy, 0.5 * height), radius=radius, half_height=0.5 * height, name=name, rgba=RGBA_CLEAR_PROXY))
    visuals.append(_vc(cx, cy, 0.012, 0.90 * radius, 0.012, RGBA_METAL_DARK, f"{name}_base", material="mat_metal_dark"))
    visuals.append(_vc(cx, cy, 0.5 * height - 0.01, 0.022, 0.5 * height - 0.02, RGBA_METAL_DARK, f"{name}_stem", material="mat_metal_dark"))
    visuals.append(_vc(cx, cy, 0.22, 0.72 * radius, 0.010, RGBA_METAL_BRASS, f"{name}_ring", material="mat_metal_brass"))
    visuals.append(_vc(cx, cy, height - 0.022, radius, 0.022, RGBA_WOOD_OAK, f"{name}_seat", material="mat_wood_oak"))


def add_detailed_pantry(
    boxes: list[BoxObstacle],
    visuals: list[VisualGeom],
    *,
    cx: float,
    cy: float,
    hx: float = 0.45,
    hy: float = 0.26,
    height: float = 1.62,
    face: str = "-y",
    name: str = "pantry",
) -> None:
    """Modern double-door kitchen pantry/fridge cabinet."""
    boxes.append(BoxObstacle((cx, cy, 0.5 * height), (hx, hy, 0.5 * height), name=name, rgba=RGBA_CLEAR_PROXY))
    visuals.append(_vb(cx, cy, 0.5 * height, hx - 0.01, hy - 0.01, 0.5 * height, RGBA_WALL_TRIM, f"{name}_body"))
    front_sign = 1.0 if face == "+y" else -1.0
    for i, sx in enumerate((-1.0, 1.0)):
        visuals.append(_vb(cx + sx * 0.48 * hx, cy + front_sign * (hy - 0.005), 0.52 * height, 0.44 * hx, 0.010, 0.44 * height, RGBA_ISLAND_BASE, f"{name}_door_{i}"))
        visuals.append(_vb(cx + sx * 0.09 * hx, cy + front_sign * (hy + 0.010), 0.52 * height, 0.010, 0.010, 0.24 * height, RGBA_METAL_BRASS, f"{name}_hdl_{i}", material="mat_metal_brass"))


def add_detailed_bed(
    boxes: list[BoxObstacle],
    visuals: list[VisualGeom],
    *,
    cx: float,
    cy: float,
    hx: float = 0.78,
    hy: float = 0.56,
    head_side: str = "+y",
    name: str = "bed",
) -> None:
    """SceneMI-style platform bed with oak frame, tufted headboard, white sheets, sage duvet, and pillows."""
    boxes.append(BoxObstacle((cx, cy, 0.25), (hx, hy, 0.25), name=f"{name}_mattress", rgba=RGBA_CLEAR_PROXY))
    sign = 1.0 if head_side == "+y" else -1.0
    boxes.append(BoxObstacle((cx, cy + sign * (hy - 0.06), 0.52), (hx, 0.07, 0.52), name=f"{name}_headboard", rgba=RGBA_CLEAR_PROXY))
    # Legs + oak platform frame
    for lx in (cx - hx + 0.07, cx + hx - 0.07):
        for ly in (cy - hy + 0.07, cy + hy - 0.07):
            visuals.append(_vc(lx, ly, 0.07, 0.025, 0.07, RGBA_WOOD_OAK, f"{name}_leg", material="mat_wood_oak"))
    visuals.append(_vb(cx, cy, 0.19, hx, hy, 0.055, RGBA_WOOD_OAK, f"{name}_frame", material="mat_wood_oak"))
    # Crisp white mattress
    visuals.append(_vb(cx, cy - sign * 0.02, 0.34, hx - 0.04, hy - 0.07, 0.10, RGBA_BED_SHEET, f"{name}_v_matt", material="mat_fabric_cream"))
    # Folded sage duvet over foot/mid 68% of bed
    duvet_hy = 0.62 * (hy - 0.07)
    duvet_cy = cy - sign * (hy - 0.07 - duvet_hy)
    visuals.append(_vb(cx, duvet_cy, 0.365, hx - 0.025, duvet_hy, 0.095, RGBA_FABRIC_SAGE, f"{name}_duvet", material="mat_fabric_sage"))
    # Tall headboard + two plump pillows
    visuals.append(_vb(cx, cy + sign * (hy - 0.04), 0.52, hx, 0.045, 0.52, RGBA_WOOD_WALNUT, f"{name}_v_hb_frame", material="mat_wood_walnut"))
    visuals.append(_vb(cx, cy + sign * (hy - 0.065), 0.62, hx - 0.06, 0.030, 0.28, RGBA_FABRIC_CREAM, f"{name}_v_hb_pad", material="mat_fabric_cream"))
    for i, sx in enumerate((-0.44 * hx, 0.44 * hx)):
        visuals.append(_vb(cx + sx, cy + sign * (hy - 0.22), 0.48, 0.30 * hx, 0.13, 0.055, RGBA_BED_SHEET, f"{name}_pil_{i}"))


def add_detailed_nightstand(
    boxes: list[BoxObstacle],
    visuals: list[VisualGeom],
    *,
    cx: float,
    cy: float,
    hx: float = 0.22,
    hy: float = 0.22,
    height: float = 0.54,
    with_lamp: bool = True,
    name: str = "nightstand",
) -> None:
    """Oak bedside nightstand with drawer, brass pull, legs, and warm bedside lamp."""
    boxes.append(BoxObstacle((cx, cy, 0.5 * height), (hx, hy, 0.5 * height), name=name, rgba=RGBA_CLEAR_PROXY))
    for lx in (cx - hx + 0.03, cx + hx - 0.03):
        for ly in (cy - hy + 0.03, cy + hy - 0.03):
            visuals.append(_vc(lx, ly, 0.06, 0.015, 0.06, RGBA_WOOD_WALNUT, f"{name}_leg", material="mat_wood_walnut"))
    visuals.append(_vb(cx, cy, 0.12 + 0.5 * (height - 0.12), hx - 0.01, hy - 0.01, 0.5 * (height - 0.12), RGBA_WOOD_OAK, f"{name}_body", material="mat_wood_oak"))
    visuals.append(_vb(cx, cy - hy - 0.004, height - 0.13, 0.68 * hx, 0.008, 0.075, RGBA_FABRIC_CREAM, f"{name}_drawer"))
    visuals.append(_vb(cx, cy - hy - 0.014, height - 0.13, 0.035, 0.008, 0.008, RGBA_METAL_BRASS, f"{name}_pull", material="mat_metal_brass"))
    if with_lamp:
        visuals.append(_vc(cx, cy, height + 0.06, 0.045, 0.06, RGBA_CERAMIC, f"{name}_lbase", material="mat_ceramic"))
        visuals.append(_vc(cx, cy, height + 0.18, 0.095, 0.08, RGBA_LAMP_GLOW, f"{name}_lshade"))


def add_detailed_wardrobe(
    boxes: list[BoxObstacle],
    visuals: list[VisualGeom],
    *,
    cx: float,
    cy: float,
    hx: float = 0.48,
    hy: float = 0.28,
    height: float = 1.60,
    face: str = "+y",
    name: str = "wardrobe",
) -> None:
    """Walnut double-door bedroom wardrobe with brass pulls and plinth."""
    boxes.append(BoxObstacle((cx, cy, 0.5 * height), (hx, hy, 0.5 * height), name=name, rgba=RGBA_CLEAR_PROXY))
    visuals.append(_vb(cx, cy, 0.04, hx - 0.02, hy - 0.02, 0.04, RGBA_METAL_DARK, f"{name}_plinth", material="mat_metal_dark"))
    visuals.append(_vb(cx, cy, 0.52 * height, hx - 0.01, hy - 0.01, 0.48 * height, RGBA_WOOD_WALNUT, f"{name}_body", material="mat_wood_walnut"))
    front_sign = 1.0 if face == "+y" else -1.0
    for i, sx in enumerate((-1.0, 1.0)):
        visuals.append(_vb(cx + sx * 0.48 * hx, cy + front_sign * (hy - 0.004), 0.53 * height, 0.44 * hx, 0.008, 0.43 * height, RGBA_WOOD_OAK, f"{name}_door_{i}", material="mat_wood_oak"))
        visuals.append(_vb(cx + sx * 0.08 * hx, cy + front_sign * (hy + 0.009), 0.52 * height, 0.008, 0.008, 0.18 * height, RGBA_METAL_BRASS, f"{name}_hdl_{i}", material="mat_metal_brass"))


def add_detailed_bench(
    boxes: list[BoxObstacle],
    visuals: list[VisualGeom],
    *,
    cx: float,
    cy: float,
    hx: float = 0.42,
    hy: float = 0.20,
    height: float = 0.44,
    name: str = "bench",
) -> None:
    """Upholstered oak bedroom/entryway bench."""
    boxes.append(BoxObstacle((cx, cy, 0.5 * height), (hx, hy, 0.5 * height), name=name, rgba=RGBA_CLEAR_PROXY))
    for lx in (cx - hx + 0.05, cx + hx - 0.05):
        for ly in (cy - hy + 0.04, cy + hy - 0.04):
            visuals.append(_vc(lx, ly, 0.5 * (height - 0.10), 0.018, 0.5 * (height - 0.10), RGBA_METAL_DARK, f"{name}_leg", material="mat_metal_dark"))
    visuals.append(_vb(cx, cy, height - 0.095, hx, hy, 0.025, RGBA_WOOD_OAK, f"{name}_rail", material="mat_wood_oak"))
    visuals.append(_vb(cx, cy, height - 0.035, hx - 0.01, hy - 0.01, 0.035, RGBA_FABRIC_CREAM, f"{name}_pad", material="mat_fabric_cream"))


def add_detailed_floor_lamp(
    cylinders: list[CylinderObstacle],
    visuals: list[VisualGeom],
    *,
    cx: float,
    cy: float,
    radius: float = 0.16,
    height: float = 1.48,
    name: str = "floor_lamp",
) -> None:
    """Brass-stem minimalist floor lamp with glowing warm linen drum shade."""
    cylinders.append(CylinderObstacle((cx, cy, 0.5 * min(height, 1.10)), radius=radius, half_height=0.5 * min(height, 1.10), name=name, rgba=RGBA_CLEAR_PROXY))
    visuals.append(_vc(cx, cy, 0.015, radius, 0.015, RGBA_METAL_DARK, f"{name}_base", material="mat_metal_dark"))
    visuals.append(_vc(cx, cy, 0.5 * (height - 0.18), 0.016, 0.5 * (height - 0.18), RGBA_METAL_BRASS, f"{name}_stem", material="mat_metal_brass"))
    visuals.append(_vc(cx, cy, height - 0.16, min(0.18, radius + 0.02), 0.16, RGBA_LAMP_GLOW, f"{name}_shade"))


def add_detailed_potted_plant(
    cylinders: list[CylinderObstacle],
    visuals: list[VisualGeom],
    *,
    cx: float,
    cy: float,
    radius: float = 0.19,
    height: float = 0.85,
    name: str = "plant",
) -> None:
    """Terracotta ceramic planter with lush multi-canopy botanical foliage."""
    cylinders.append(CylinderObstacle((cx, cy, 0.5 * min(height, 0.80)), radius=radius, half_height=0.5 * min(height, 0.80), name=name, rgba=RGBA_CLEAR_PROXY))
    pot_h = 0.34
    visuals.append(_vc(cx, cy, 0.5 * pot_h, 0.86 * radius, 0.5 * pot_h, RGBA_POT_TERRA, f"{name}_pot"))
    visuals.append(_vc(cx, cy, pot_h + 0.01, 0.92 * radius, 0.015, RGBA_CERAMIC, f"{name}_rim", material="mat_ceramic"))
    visuals.append(_vc(cx, cy, pot_h + 0.14, 0.020, 0.14, RGBA_WOOD_WALNUT, f"{name}_trunk", material="mat_wood_walnut"))
    canopy_z = pot_h + 0.30
    visuals.append(_vs(cx, cy, canopy_z + 0.10, 0.90 * radius, RGBA_FOLIAGE_1, f"{name}_leaf_top", material="mat_foliage"))
    for idx, (dx, dy, dz, col) in enumerate(((-0.08, 0.06, 0.0, RGBA_FOLIAGE_2), (0.08, -0.05, 0.02, RGBA_FOLIAGE_1), (0.0, 0.08, -0.02, RGBA_FOLIAGE_2))):
        visuals.append(_vs(cx + dx, cy + dy, canopy_z + dz, 0.65 * radius, col, f"{name}_leaf_{idx}", material="mat_foliage"))


def add_detailed_doorway(
    boxes: list[BoxObstacle],
    hurdles: list[HurdleObstacle],
    visuals: list[VisualGeom],
    *,
    wall_x: float,
    door_cy: float,
    door_width: float,
    y_span: float = 2.25,
    wall_h: float = 1.85,
    with_threshold: bool = True,
    threshold_h: float = 0.10,
    name: str = "doorway",
) -> None:
    """Two-room partition doorway with oak jambs, overhead transom lintel, and oak-and-brass threshold."""
    y_lo = door_cy - 0.5 * door_width
    y_hi = door_cy + 0.5 * door_width
    if y_lo > -y_span:
        hy_r = 0.5 * (y_lo - (-y_span))
        add_detailed_wall(boxes, visuals, cx=wall_x, cy=-y_span + hy_r, hx=0.085, hy=hy_r, height=min(wall_h, 0.92), name=f"{name}_wall_r")
    if y_span > y_hi:
        hy_l = 0.5 * (y_span - y_hi)
        add_detailed_wall(boxes, visuals, cx=wall_x, cy=y_hi + hy_l, hx=0.085, hy=hy_l, height=wall_h, name=f"{name}_wall_l")
    # Crisp oak jamb posts & overhead header beam (visual transom; high enough for carry clearance)
    for j_lbl, jy in (("r", y_lo + 0.015), ("l", y_hi - 0.015)):
        jh = min(wall_h, 0.92) if j_lbl == "r" else wall_h
        visuals.append(_vb(wall_x, jy, 0.5 * jh, 0.10, 0.022, 0.5 * jh, RGBA_WOOD_WALNUT, f"{name}_jamb_{j_lbl}", material="mat_wood_walnut"))
    if with_threshold:
        hurdles.append(
            HurdleObstacle(
                center=(wall_x, door_cy, 0.5 * threshold_h),
                shape="box",
                radius_or_hx=0.055,
                half_y=0.5 * door_width + 0.02,
                half_z=0.5 * threshold_h,
                name=f"{name}_threshold",
                rgba=RGBA_WOOD_OAK,
            )
        )
        # Beveled oak strip + brass safety edge
        visuals.append(_vb(wall_x, door_cy, 0.5 * threshold_h, 0.052, 0.5 * door_width + 0.01, 0.5 * threshold_h, RGBA_WOOD_OAK, f"{name}_thr_oak", material="mat_wood_oak"))
        visuals.append(_vb(wall_x - 0.048, door_cy, threshold_h - 0.006, 0.010, 0.5 * door_width + 0.01, 0.008, RGBA_METAL_BRASS, f"{name}_thr_brass", material="mat_metal_brass"))


def add_detailed_studio_rack(
    boxes: list[BoxObstacle],
    visuals: list[VisualGeom],
    *,
    cx: float,
    cy: float,
    hx: float = 0.36,
    hy: float = 0.42,
    height: float = 1.48,
    name: str = "rack",
) -> None:
    """Open steel-frame architectural shelving rack with oak shelves and storage crates."""
    boxes.append(BoxObstacle((cx, cy, 0.5 * height), (hx, hy, 0.5 * height), name=name, rgba=RGBA_CLEAR_PROXY))
    for lx in (cx - hx + 0.03, cx + hx - 0.03):
        for ly in (cy - hy + 0.03, cy + hy - 0.03):
            visuals.append(_vb(lx, ly, 0.5 * (height - 0.03), 0.022, 0.022, 0.5 * (height - 0.03), RGBA_METAL_DARK, f"{name}_post", material="mat_metal_dark"))
    crate_cols = (RGBA_SOFA_SLATE, RGBA_FABRIC_SAGE, RGBA_WOOD_OAK)
    for k, sz in enumerate(np.linspace(0.14, height - 0.02, 4)):
        visuals.append(_vb(cx, cy, float(sz), hx - 0.005, hy - 0.005, 0.014, RGBA_WOOD_OAK, f"{name}_shelf_{k}", material="mat_wood_oak"))
        if k < 3:
            visuals.append(_vb(cx, cy - 0.35 * hy, float(sz) + 0.11, 0.68 * hx, 0.34 * hy, 0.095, crate_cols[k % 3], f"{name}_binA_{k}"))
            visuals.append(_vb(cx, cy + 0.35 * hy, float(sz) + 0.09, 0.62 * hx, 0.30 * hy, 0.075, RGBA_FABRIC_CREAM, f"{name}_binB_{k}"))


# ---------------------------------------------------------------------------
# Multi-Part Floor-Clutter Step-Over Obstacles (Conservative Box Proxy + Props)
# ---------------------------------------------------------------------------
def _append_clutter_proxy(
    hurdles: list[HurdleObstacle],
    *,
    cx: float,
    cy: float,
    hx: float,
    hy: float,
    height: float,
    name: str,
) -> float:
    hz = 0.5 * float(height)
    hurdles.append(
        HurdleObstacle(
            center=(float(cx), float(cy), hz),
            shape="box",
            radius_or_hx=float(hx),
            half_y=float(hy),
            half_z=hz,
            name=name,
            rgba=RGBA_CLEAR_PROXY,
        )
    )
    return float(height)


def add_floor_clutter_books_shoes(
    hurdles: list[HurdleObstacle],
    visuals: list[VisualGeom],
    *,
    cx: float,
    cy: float,
    hx: float = 0.085,
    hy: float = 0.46,
    height: float = 0.135,
    name: str = "clutter_books",
) -> None:
    """Floor clutter: stacked hardcover books, lidded shoebox, low sneakers, and flat magazine."""
    h_tot = _append_clutter_proxy(hurdles, cx=cx, cy=cy, hx=hx, hy=hy, height=height, name=name)
    # 1. Stacked hardcover books on -Y side (page core + recessed cover + spine)
    by = cy - 0.54 * hy
    b1_h = min(0.044, 0.34 * h_tot)
    b2_h = min(0.038, 0.30 * h_tot)
    b3_h = min(0.032, max(0.018, h_tot - b1_h - b2_h - 0.004))
    bhx1 = min(hx - 0.004, 0.078)
    for k, (bh, z0, rgba) in enumerate((
        (b1_h, 0.0, RGBA_SOFA_SLATE),
        (b2_h, b1_h, RGBA_FABRIC_TERRA),
        (b3_h, b1_h + b2_h, RGBA_FABRIC_SAGE),
    )):
        sc = 1.0 - 0.07 * k
        zb = z0 + 0.5 * bh
        visuals.append(_vb(cx, by, zb, bhx1 * sc, 0.115 * sc, 0.5 * bh, rgba, f"{name}_bk{k}", material="mat_fabric_slate" if k == 0 else None))
        visuals.append(_vb(cx + 0.004, by, zb, bhx1 * sc * 0.90, 0.104 * sc, 0.38 * bh, RGBA_BED_SHEET, f"{name}_pg{k}"))

    # 2. Lidded shoebox near center (cardboard box + terracotta lid strictly within height)
    s_h = min(0.115, h_tot - 0.006)
    shx = min(hx - 0.004, 0.078)
    sy = cy - 0.04 * hy
    visuals.append(_vb(cx, sy, 0.5 * s_h, shx, 0.13, 0.5 * s_h, RGBA_CARDBOARD, f"{name}_shoebox", material="mat_cardboard"))
    visuals.append(_vb(cx, sy, s_h - 0.012, min(hx - 0.001, shx + 0.003), 0.135, 0.012, RGBA_FABRIC_TERRA, f"{name}_shoelid"))

    # 3. Pair of sneakers/slippers + magazine on +Y side
    for s_idx, dy in enumerate((0.40 * hy, 0.68 * hy)):
        sy_i = cy + dy
        sn_h = min(0.072, 0.58 * h_tot)
        sn_hx = min(hx - 0.004, 0.076)
        visuals.append(_vb(cx, sy_i, 0.011, sn_hx, 0.044, 0.011, RGBA_BED_SHEET, f"{name}_sole{s_idx}"))
        visuals.append(_vb(cx - 0.008, sy_i, 0.022 + 0.5 * (sn_h - 0.022), 0.78 * sn_hx, 0.040, 0.5 * (sn_h - 0.022), RGBA_SOFA_SLATE, f"{name}_upper{s_idx}", material="mat_fabric_slate"))
    visuals.append(_vb(cx, cy + 0.84 * hy, 0.012, min(hx - 0.006, 0.068), 0.08, 0.012, RGBA_FABRIC_CREAM, f"{name}_mag"))


def add_floor_clutter_yoga_bag(
    hurdles: list[HurdleObstacle],
    visuals: list[VisualGeom],
    *,
    cx: float,
    cy: float,
    hx: float = 0.085,
    hy: float = 0.48,
    height: float = 0.145,
    name: str = "clutter_yoga",
) -> None:
    """Floor clutter: rolled sage yoga mat, gym duffel bag with handles, and lying water bottle."""
    h_tot = _append_clutter_proxy(hurdles, cx=cx, cy=cy, hx=hx, hy=hy, height=height, name=name)
    # 1. Rolled sage yoga mat along -Y..0 with two dark carrying straps
    mat_r = min(0.5 * h_tot - 0.004, hx - 0.004, 0.068)
    mat_hy = 0.44 * hy
    mat_cy = cy - 0.46 * hy
    y_quat = (0.70710678, 0.70710678, 0.0, 0.0)
    visuals.append(_vc(cx, mat_cy, mat_r + 0.001, mat_r, mat_hy, RGBA_FABRIC_SAGE, f"{name}_mat", quat=y_quat, material="mat_fabric_sage"))
    for k, off in enumerate((-0.55 * mat_hy, 0.55 * mat_hy)):
        visuals.append(_vc(cx, mat_cy + off, mat_r + 0.001, min(mat_r + 0.003, 0.5 * h_tot - 0.001), 0.012, RGBA_METAL_DARK, f"{name}_strap{k}", quat=y_quat))

    # 2. Slate gym duffel bag with top strap/zipper accent on 0..+Y
    bag_cy = cy + 0.30 * hy
    bag_h = min(h_tot - 0.006, 0.135)
    bag_hx = min(hx - 0.003, 0.080)
    bag_hy = 0.24 * hy
    visuals.append(_vb(cx, bag_cy, 0.5 * bag_h, bag_hx, bag_hy, 0.5 * bag_h, RGBA_SOFA_SLATE, f"{name}_duffel", material="mat_fabric_slate"))
    visuals.append(_vb(cx, bag_cy, bag_h - 0.006, 0.35 * bag_hx, 0.88 * bag_hy, 0.006, RGBA_METAL_BRASS, f"{name}_zip"))
    visuals.append(_vb(cx - 0.45 * bag_hx, bag_cy, bag_h - 0.018, 0.010, 0.55 * bag_hy, 0.016, RGBA_METAL_DARK, f"{name}_handle1"))
    visuals.append(_vb(cx + 0.45 * bag_hx, bag_cy, bag_h - 0.018, 0.010, 0.55 * bag_hy, 0.016, RGBA_METAL_DARK, f"{name}_handle2"))

    # 3. Lying steel water bottle at +Y edge
    bot_r = min(0.036, 0.45 * h_tot, hx - 0.010)
    bot_cy = cy + 0.78 * hy
    visuals.append(_vc(cx, bot_cy, bot_r + 0.001, bot_r, min(0.11, 0.16 * hy), RGBA_CERAMIC, f"{name}_bottle", quat=y_quat, material="mat_ceramic"))
    visuals.append(_vc(cx, bot_cy + min(0.11, 0.16 * hy) + 0.012, bot_r + 0.001, 0.75 * bot_r, 0.014, RGBA_METAL_DARK, f"{name}_cap", quat=y_quat))


def add_floor_clutter_crate_toys(
    hurdles: list[HurdleObstacle],
    visuals: list[VisualGeom],
    *,
    cx: float,
    cy: float,
    hx: float = 0.090,
    hy: float = 0.48,
    height: float = 0.145,
    name: str = "clutter_crate",
) -> None:
    """Floor clutter: slatted oak wooden crate, stacked toy blocks, play sphere, and cream bin."""
    h_tot = _append_clutter_proxy(hurdles, cx=cx, cy=cy, hx=hx, hy=hy, height=height, name=name)
    # 1. Oak storage crate on -Y side
    cr_cy = cy - 0.42 * hy
    cr_hx = min(hx - 0.004, 0.082)
    cr_hy = 0.24 * hy
    cr_h = min(0.115, h_tot - 0.025)
    visuals.append(_vb(cx, cr_cy, 0.5 * cr_h, cr_hx, cr_hy, 0.5 * cr_h, RGBA_WOOD_OAK, f"{name}_crate", material="mat_wood_oak"))
    visuals.append(_vb(cx, cr_cy, cr_h + 0.008, 0.72 * cr_hx, 0.76 * cr_hy, 0.008, RGBA_WOOD_WALNUT, f"{name}_inside"))
    # Stacked colorful blocks peeking out inside total height
    blk_h = min(0.042, max(0.014, h_tot - cr_h - 0.006))
    visuals.append(_vb(cx, cr_cy - 0.05, cr_h + 0.5 * blk_h, 0.46 * cr_hx, 0.042, 0.5 * blk_h, RGBA_FABRIC_TERRA, f"{name}_blk1"))
    visuals.append(_vb(cx, cr_cy + 0.06, cr_h + 0.4 * blk_h, 0.42 * cr_hx, 0.038, 0.4 * blk_h, RGBA_METAL_BRASS, f"{name}_blk2"))

    # 2. Play sphere ball near center
    ball_r = min(0.5 * h_tot - 0.004, hx - 0.006, 0.068)
    visuals.append(_vs(cx, cy + 0.04 * hy, ball_r + 0.001, ball_r, RGBA_FABRIC_SAGE, f"{name}_ball"))

    # 3. Cream fabric storage bin + small walnut block on +Y side
    bin_cy = cy + 0.56 * hy
    bin_h = min(0.118, h_tot - 0.008)
    bin_hx = min(hx - 0.004, 0.080)
    bin_hy = 0.28 * hy
    visuals.append(_vb(cx, bin_cy, 0.5 * bin_h, bin_hx, bin_hy, 0.5 * bin_h, RGBA_FABRIC_CREAM, f"{name}_bin", material="mat_fabric_cream"))
    visuals.append(_vb(cx, bin_cy, bin_h - 0.014, min(hx - 0.001, bin_hx + 0.002), bin_hy + 0.002, 0.010, RGBA_SOFA_SLATE, f"{name}_rim"))


def add_floor_clutter_cable_tools(
    hurdles: list[HurdleObstacle],
    visuals: list[VisualGeom],
    *,
    cx: float,
    cy: float,
    hx: float = 0.085,
    hy: float = 0.48,
    height: float = 0.130,
    name: str = "clutter_cable",
) -> None:
    """Floor clutter: rubber floor cable-bridge protector with brass stripe, metal toolbox, organizer cases."""
    h_tot = _append_clutter_proxy(hurdles, cx=cx, cy=cy, hx=hx, hy=hy, height=height, name=name)
    # 1. Full-span low rubber cable protector base + safety stripe
    cab_h = min(0.042, 0.35 * h_tot)
    visuals.append(_vb(cx, cy, 0.5 * cab_h, hx - 0.002, hy - 0.01, 0.5 * cab_h, RGBA_METAL_DARK, f"{name}_ramp", material="mat_metal_dark"))
    visuals.append(_vb(cx, cy, cab_h + 0.004, 0.48 * hx, hy - 0.02, 0.004, RGBA_METAL_BRASS, f"{name}_stripe", material="mat_metal_brass"))

    # 2. Metal toolbox on -Y side resting atop cable bridge
    tb_h = min(h_tot - cab_h - 0.012, 0.076)
    tb_cy = cy - 0.44 * hy
    tb_hx = min(hx - 0.005, 0.074)
    tb_hy = 0.24 * hy
    visuals.append(_vb(cx, tb_cy, cab_h + 0.5 * tb_h, tb_hx, tb_hy, 0.5 * tb_h, RGBA_FABRIC_TERRA, f"{name}_toolbox"))
    visuals.append(_vb(cx, tb_cy, cab_h + tb_h + 0.005, 0.18 * tb_hx, 0.45 * tb_hy, 0.005, RGBA_METAL_DARK, f"{name}_tbhandle"))

    # 3. Stacked small hardware cases on +Y side
    oc_cy = cy + 0.46 * hy
    oc_h = min(0.5 * (h_tot - cab_h - 0.008), 0.038)
    oc_hx = min(hx - 0.005, 0.074)
    visuals.append(_vb(cx, oc_cy, cab_h + 0.5 * oc_h, oc_hx, 0.22 * hy, 0.5 * oc_h, RGBA_ISLAND_BASE, f"{name}_case1"))
    visuals.append(_vb(cx, oc_cy, cab_h + 1.5 * oc_h, 0.85 * oc_hx, 0.18 * hy, 0.48 * oc_h, RGBA_WOOD_OAK, f"{name}_case2", material="mat_wood_oak"))


def add_floor_clutter_luggage_boxes(
    hurdles: list[HurdleObstacle],
    visuals: list[VisualGeom],
    *,
    cx: float,
    cy: float,
    hx: float = 0.095,
    hy: float = 0.48,
    height: float = 0.155,
    name: str = "clutter_luggage",
) -> None:
    """Floor clutter: flat carry-on hard-shell suitcase, taped delivery parcel, and folded tote."""
    h_tot = _append_clutter_proxy(hurdles, cx=cx, cy=cy, hx=hx, hy=hy, height=height, name=name)
    # 1. Flat-lying hard-shell carry-on suitcase (-Y..0)
    sc_cy = cy - 0.40 * hy
    sc_h = min(0.132, h_tot - 0.006)
    sc_hx = min(hx - 0.003, 0.088)
    sc_hy = 0.28 * hy
    visuals.append(_vb(cx, sc_cy, 0.5 * sc_h, sc_hx, sc_hy, 0.5 * sc_h, RGBA_SOFA_SLATE, f"{name}_suitcase", material="mat_fabric_slate"))
    visuals.append(_vb(cx, sc_cy, 0.5 * sc_h, sc_hx + 0.001, 0.012, 0.5 * sc_h + 0.001, RGBA_METAL_DARK, f"{name}_belt"))
    visuals.append(_vb(cx, sc_cy - sc_hy - 0.008, 0.5 * sc_h, 0.42 * sc_hx, 0.008, 0.25 * sc_h, RGBA_METAL_BRASS, f"{name}_pull", material="mat_metal_brass"))

    # 2. Taped cardboard parcel box on 0..+Y
    pb_cy = cy + 0.30 * hy
    pb_h = min(0.125, h_tot - 0.008)
    pb_hx = min(hx - 0.004, 0.082)
    pb_hy = 0.22 * hy
    visuals.append(_vb(cx, pb_cy, 0.5 * pb_h, pb_hx, pb_hy, 0.5 * pb_h, RGBA_CARDBOARD, f"{name}_parcel", material="mat_cardboard"))
    visuals.append(_vb(cx, pb_cy, pb_h - 0.002, pb_hx + 0.001, 0.022, 0.002, RGBA_TAPE, f"{name}_ptape"))
    visuals.append(_vb(cx, pb_cy, pb_h - 0.001, 0.35 * pb_hx, 0.35 * pb_hy, 0.002, RGBA_BED_SHEET, f"{name}_plabel"))

    # 3. Folded cream tote bag + small mail pouch on +Y edge
    tb_cy = cy + 0.78 * hy
    tb_h = min(0.068, 0.48 * h_tot)
    visuals.append(_vb(cx, tb_cy, 0.5 * tb_h, min(hx - 0.006, 0.072), 0.14 * hy, 0.5 * tb_h, RGBA_FABRIC_CREAM, f"{name}_tote", material="mat_fabric_cream"))


def add_side_clutter_props(
    visuals: list[VisualGeom],
    *,
    spots: tuple[tuple[float, float], ...],
    name: str = "side_props",
) -> None:
    """Visual-only decorative floor clutter (magazines/basket/plant) placed outside walkways."""
    for idx, (px, py) in enumerate(spots):
        if idx % 3 == 0:
            visuals.append(_vb(px, py, 0.035, 0.11, 0.09, 0.035, RGBA_WOOD_OAK, f"{name}_basket_{idx}", material="mat_wood_oak"))
            visuals.append(_vb(px, py, 0.075, 0.08, 0.07, 0.015, RGBA_FABRIC_CREAM, f"{name}_cloth_{idx}"))
        elif idx % 3 == 1:
            visuals.append(_vb(px, py, 0.018, 0.10, 0.08, 0.018, RGBA_SOFA_SLATE, f"{name}_magA_{idx}"))
            visuals.append(_vb(px + 0.01, py - 0.01, 0.044, 0.085, 0.068, 0.010, RGBA_FABRIC_TERRA, f"{name}_magB_{idx}"))
        else:
            visuals.append(_vc(px, py, 0.09, 0.11, 0.09, RGBA_POT_TERRA, f"{name}_pot_{idx}"))
            visuals.append(_vs(px, py, 0.24, 0.12, RGBA_FOLIAGE_1, f"{name}_fol_{idx}", material="mat_foliage"))


def add_anchor_studio_backdrop(
    ep: dict,
    scene: ObstacleScene,
    visuals: list[VisualGeom],
    *,
    name: str = "anchor",
) -> None:
    """Give step-over/S-curve/straight anchor scenes a warm architectural studio floor, backdrop, and styled obstacles."""
    gx, gy = float(ep["goal_pos"][0]), float(ep["goal_pos"][1])
    x_min = min(-1.35, float(ep["root_pos"][0]) - 0.45)
    x_max = max(gx + 0.85, 3.85)
    y_min = min(-1.75, gy - 0.90)
    y_max = max(1.75, gy + 0.90)
    add_room_shell(
        visuals,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        floor_material="mat_floor_ash",
        with_rug=True,
        rug_center=(0.5 * gx, 0.5 * gy),
        rug_half=(max(1.20, 0.42 * gx), 0.78),
        rug_rgba=(0.76, 0.73, 0.69, 1.0),
        back_wall_h=1.85,
        with_window=False,
        with_art=True,
        name=name,
    )
    # Trim any existing boxes/hurdles with polished wood+steel visual overlays matching exact dimensions without coplanar faces.
    for idx, b in enumerate(scene.boxes):
        bh_body = max(0.05, b.half[2] - 0.018)
        visuals.append(_vb(b.center[0], b.center[1], bh_body, b.half[0], b.half[1], bh_body, RGBA_WALL_PLASTER, f"{name}_b_{idx}", material="mat_wall_plaster"))
        visuals.append(_vb(b.center[0], b.center[1], 0.04, b.half[0] + 0.005, b.half[1] + 0.005, 0.04, RGBA_WOOD_OAK, f"{name}_bbase_{idx}", material="mat_wood_oak"))
        visuals.append(_vb(b.center[0], b.center[1], b.center[2] + b.half[2] - 0.018, b.half[0] + 0.007, b.half[1] + 0.007, 0.018, RGBA_WOOD_OAK, f"{name}_bcap_{idx}", material="mat_wood_oak"))
    for idx, h in enumerate(scene.hurdles):
        if h.shape == "cylinder_y":
            visuals.append(_vc(h.center[0], h.center[1], h.center[2], h.radius_or_hx, h.half_y, RGBA_WOOD_OAK, f"{name}_h_{idx}", quat=(0.70710678, 0.70710678, 0.0, 0.0), material="mat_wood_oak"))
            for s_lbl, sy in (("l", h.half_y - 0.04), ("r", -h.half_y + 0.04)):
                visuals.append(_vb(h.center[0], h.center[1] + sy, max(0.04, 0.5 * h.z_top), 0.06, 0.025, max(0.04, 0.5 * h.z_top), RGBA_METAL_DARK, f"{name}_hs_{idx}_{s_lbl}", material="mat_metal_dark"))
        else:
            visuals.append(_vb(h.center[0], h.center[1], h.center[2], h.radius_or_hx, h.half_y, h.half_z, RGBA_WOOD_OAK, f"{name}_h_{idx}", material="mat_wood_oak"))
            visuals.append(_vb(h.center[0], h.center[1], h.z_top - 0.008, h.radius_or_hx + 0.002, h.half_y, 0.008, RGBA_METAL_BRASS, f"{name}_ht_{idx}", material="mat_metal_brass"))


# ---------------------------------------------------------------------------
# MJCF XML Theme Patcher (Lighting, Skybox, Materials, Tables, Box Details)
# ---------------------------------------------------------------------------
def _set_attrs(elem: ET.Element, attrs: dict[str, str]) -> None:
    for k, v in attrs.items():
        elem.set(k, str(v))


def apply_studio_visual_theme_xml(
    xml: ET.ElementTree,
    obstacle_scene: ObstacleScene | None,
    *,
    half: Iterable[float] | None = None,
    solid_tables: bool = True,
) -> None:
    """Apply warm architectural studio lighting, floor/material assets, furniture visuals, and styled tables/box."""
    root = xml.getroot()

    # 1. Studio Daylight <visual>
    vis = xml.find("visual")
    if vis is None:
        vis = ET.SubElement(root, "visual")
    hl = vis.find("headlight")
    if hl is None:
        hl = ET.SubElement(vis, "headlight")
    _set_attrs(hl, {"diffuse": "0.22 0.22 0.21", "ambient": "0.22 0.22 0.21", "specular": "0.14 0.14 0.14"})
    rgba_el = vis.find("rgba")
    if rgba_el is None:
        rgba_el = ET.SubElement(vis, "rgba")
    _set_attrs(rgba_el, {"haze": "0.90 0.92 0.95 1"})
    qual = vis.find("quality")
    if qual is None:
        qual = ET.SubElement(vis, "quality")
    _set_attrs(qual, {"shadowsize": "2048", "offsamples": "4"})
    vmap = vis.find("map")
    if vmap is None:
        vmap = ET.SubElement(vis, "map")
    _set_attrs(vmap, {"znear": "0.02", "shadowclip": "8.0"})

    # 2. Architectural <asset> textures & PBR-tuned materials
    asset = xml.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    for tex in list(asset.findall("texture")):
        if tex.get("type") == "skybox":
            _set_attrs(tex, {
                "builtin": "gradient",
                "rgb1": "0.93 0.95 0.97",
                "rgb2": "0.78 0.83 0.89",
                "width": "512",
                "height": "512",
            })
        elif tex.get("name") == "groundplane":
            _set_attrs(tex, {
                "builtin": "checker",
                "mark": "edge",
                "rgb1": "0.84 0.82 0.78",
                "rgb2": "0.80 0.78 0.74",
                "markrgb": "0.73 0.70 0.66",
                "width": "300",
                "height": "300",
            })
    gp_mat = asset.find("./material[@name='groundplane']")
    if gp_mat is not None:
        _set_attrs(gp_mat, {"texrepeat": "6 6", "reflectance": "0.04", "specular": "0.06", "shininess": "0.10"})

    textures = (
        {"name": "tex_floor_oak", "type": "2d", "builtin": "checker", "rgb1": "0.74 0.58 0.41", "rgb2": "0.70 0.54 0.37", "mark": "edge", "markrgb": "0.58 0.43 0.28", "width": "256", "height": "256"},
        {"name": "tex_floor_ash", "type": "2d", "builtin": "checker", "rgb1": "0.80 0.74 0.65", "rgb2": "0.76 0.70 0.61", "mark": "edge", "markrgb": "0.66 0.60 0.52", "width": "256", "height": "256"},
        {"name": "tex_floor_tile", "type": "2d", "builtin": "checker", "rgb1": "0.90 0.89 0.86", "rgb2": "0.86 0.85 0.82", "mark": "edge", "markrgb": "0.74 0.72 0.69", "width": "256", "height": "256"},
        {"name": "tex_floor_concrete", "type": "2d", "builtin": "checker", "rgb1": "0.68 0.69 0.70", "rgb2": "0.65 0.66 0.67", "mark": "none", "width": "128", "height": "128"},
    )
    for t_attrs in textures:
        if asset.find(f"./texture[@name='{t_attrs['name']}']") is None:
            ET.SubElement(asset, "texture", t_attrs)

    materials = (
        {"name": "mat_floor_oak", "texture": "tex_floor_oak", "texuniform": "true", "texrepeat": "1.2 4.5", "specular": "0.18", "shininess": "0.25", "reflectance": "0.05"},
        {"name": "mat_floor_ash", "texture": "tex_floor_ash", "texuniform": "true", "texrepeat": "1.2 4.5", "specular": "0.14", "shininess": "0.20", "reflectance": "0.04"},
        {"name": "mat_floor_tile", "texture": "tex_floor_tile", "texuniform": "true", "texrepeat": "2.0 2.0", "specular": "0.26", "shininess": "0.35", "reflectance": "0.07"},
        {"name": "mat_floor_concrete", "texture": "tex_floor_concrete", "texuniform": "true", "texrepeat": "2.0 2.0", "specular": "0.08", "shininess": "0.10", "reflectance": "0.03"},
        {"name": "mat_wall_plaster", "rgba": "0.93 0.91 0.87 1", "specular": "0.04", "shininess": "0.06"},
        {"name": "mat_wood_oak", "rgba": "0.74 0.56 0.38 1", "specular": "0.20", "shininess": "0.26"},
        {"name": "mat_wood_walnut", "rgba": "0.40 0.26 0.17 1", "specular": "0.24", "shininess": "0.32"},
        {"name": "mat_metal_dark", "rgba": "0.20 0.22 0.26 1", "specular": "0.55", "shininess": "0.68"},
        {"name": "mat_metal_brass", "rgba": "0.78 0.63 0.32 1", "specular": "0.72", "shininess": "0.78"},
        {"name": "mat_marble", "rgba": "0.93 0.92 0.90 1", "specular": "0.45", "shininess": "0.60", "reflectance": "0.06"},
        {"name": "mat_fabric_slate", "rgba": "0.31 0.40 0.50 1", "specular": "0.02", "shininess": "0.02"},
        {"name": "mat_fabric_cream", "rgba": "0.91 0.88 0.82 1", "specular": "0.02", "shininess": "0.02"},
        {"name": "mat_fabric_sage", "rgba": "0.45 0.56 0.46 1", "specular": "0.02", "shininess": "0.02"},
        {"name": "mat_screen_dark", "rgba": "0.07 0.08 0.11 1", "specular": "0.75", "shininess": "0.85"},
        {"name": "mat_foliage", "rgba": "0.26 0.48 0.30 1", "specular": "0.10", "shininess": "0.14"},
        {"name": "mat_ceramic", "rgba": "0.88 0.85 0.80 1", "specular": "0.32", "shininess": "0.45"},
        {"name": "mat_cardboard", "rgba": "0.76 0.60 0.42 1", "specular": "0.04", "shininess": "0.05"},
    )
    for m_attrs in materials:
        if asset.find(f"./material[@name='{m_attrs['name']}']") is None:
            ET.SubElement(asset, "material", m_attrs)

    # 3. Balanced 3-Point Studio Lighting (avoids overexposure on bright woven rugs)
    world = xml.find("worldbody")
    for old_light in list(world.findall("light")):
        world.remove(old_light)
    ET.SubElement(world, "light", {"pos": "1.6 -2.6 4.2", "dir": "0.1 0.45 -0.88", "directional": "true", "diffuse": "0.56 0.54 0.50", "specular": "0.20 0.20 0.19", "castshadow": "true"})
    ET.SubElement(world, "light", {"pos": "3.0 3.2 3.8", "dir": "-0.3 -0.45 -0.84", "directional": "true", "diffuse": "0.24 0.27 0.32", "specular": "0.06 0.06 0.08", "castshadow": "false"})
    ET.SubElement(world, "light", {"pos": "1.8 0.0 5.0", "dir": "0 0 -1", "directional": "true", "diffuse": "0.16 0.16 0.16", "specular": "0.03 0.03 0.03", "castshadow": "false"})

    # 4. Cardboard Box Visual Detailing (mass=0, density=0, contype=0, conaffinity=0 -> zero physics change)
    box_geom = world.find(".//geom[@name='box_geom']")
    if box_geom is not None:
        box_geom.set("material", "mat_cardboard")
        box_geom.set("rgba", "0.76 0.60 0.42 1")
    box_body = world.find(".//body[@name='box']")
    if box_body is not None and half is not None:
        hx, hy, hz = [float(v) for v in half]
        # Kraft packing tape across top & vertical flaps + white shipping label on front (-X/-Y corner)
        ET.SubElement(box_body, "geom", {
            "name": "box_vis_tape_top", "type": "box",
            "pos": f"0 0 {hz + 0.0005:.5f}", "size": f"{hx:.5f} {min(0.026, 0.22 * hy):.5f} 0.0008",
            "rgba": "0.62 0.46 0.29 1", "contype": "0", "conaffinity": "0", "density": "0",
        })
        ET.SubElement(box_body, "geom", {
            "name": "box_vis_tape_l", "type": "box",
            "pos": f"{hx + 0.0005:.5f} 0 {0.72 * hz:.5f}", "size": f"0.0008 {min(0.026, 0.22 * hy):.5f} {0.28 * hz:.5f}",
            "rgba": "0.62 0.46 0.29 1", "contype": "0", "conaffinity": "0", "density": "0",
        })
        ET.SubElement(box_body, "geom", {
            "name": "box_vis_tape_r", "type": "box",
            "pos": f"{-hx - 0.0005:.5f} 0 {0.72 * hz:.5f}", "size": f"0.0008 {min(0.026, 0.22 * hy):.5f} {0.28 * hz:.5f}",
            "rgba": "0.62 0.46 0.29 1", "contype": "0", "conaffinity": "0", "density": "0",
        })
        ET.SubElement(box_body, "geom", {
            "name": "box_vis_label", "type": "box",
            "pos": f"{0.22 * hx:.5f} {-hy - 0.0005:.5f} {0.15 * hz:.5f}", "size": f"{0.26 * hx:.5f} 0.0008 {0.22 * hz:.5f}",
            "rgba": "0.95 0.94 0.91 1", "contype": "0", "conaffinity": "0", "density": "0",
        })

    # 5. Architectural Oak-and-Steel Pickup & Goal Side Tables (preserving exact collision geom)
    if solid_tables:
        table_themes = (
            ("plane_1_holder", "plane_1", "plane_1_pillar", "0.78 0.30 0.24 1"),  # coral-terracotta pickup indicator
            ("plane_2_holder", "plane_2", "plane_2_pillar", "0.22 0.64 0.38 1"),  # emerald-sage goal indicator
        )
        for holder_name, top_name, pillar_name, rim_rgba in table_themes:
            holder = world.find(f".//body[@name='{holder_name}']")
            if holder is None:
                continue
            top_g = holder.find(f"./geom[@name='{top_name}']")
            if top_g is not None:
                top_g.set("material", "mat_wood_oak")
                top_g.set("rgba", "0.76 0.59 0.40 1")
            pil_g = holder.find(f"./geom[@name='{pillar_name}']")
            if pil_g is not None:
                pil_g.set("rgba", "0 0 0 0")
            # Flush perimeter rim bezel indicating Start (coral) vs Goal (emerald) without raising top surface
            ET.SubElement(holder, "geom", {
                "name": f"{top_name}_vis_bezel", "type": "box", "pos": "0 0 -0.001",
                "size": "0.205 0.205 0.009", "rgba": rim_rgba,
                "contype": "0", "conaffinity": "0", "density": "0",
            })
            # Wood apron + lower shelf brace + 4 charcoal steel legs
            ET.SubElement(holder, "geom", {
                "name": f"{top_name}_vis_apron", "type": "box", "pos": "0 0 -0.025",
                "size": "0.184 0.184 0.016", "material": "mat_wood_walnut",
                "contype": "0", "conaffinity": "0", "density": "0",
            })
            ET.SubElement(holder, "geom", {
                "name": f"{top_name}_vis_brace", "type": "box", "pos": "0 0 -0.26",
                "size": "0.175 0.175 0.008", "material": "mat_metal_dark",
                "contype": "0", "conaffinity": "0", "density": "0",
            })
            for idx, (lx, ly) in enumerate(((-0.174, -0.174), (0.174, -0.174), (-0.174, 0.174), (0.174, 0.174))):
                ET.SubElement(holder, "geom", {
                    "name": f"{top_name}_vis_leg_{idx}", "type": "box",
                    "pos": f"{lx:.4f} {ly:.4f} -0.30", "size": "0.015 0.015 0.295",
                    "material": "mat_metal_dark", "contype": "0", "conaffinity": "0", "density": "0",
                })

    # 6. Scene Visuals Overlay (contype=0, conaffinity=0)
    if obstacle_scene is not None and getattr(obstacle_scene, "visuals", ()):
        vis_body = ET.SubElement(world, "body", {"name": "v8_visuals", "pos": "0 0 0"})
        for idx, vg in enumerate(obstacle_scene.visuals):
            attrs = {
                "name": f"v8_vis_{idx}_{vg.name}",
                "type": vg.shape,
                "pos": " ".join(f"{float(v):.6f}" for v in vg.center),
                "size": " ".join(f"{float(v):.6f}" for v in vg.size),
                "rgba": " ".join(f"{float(v):.3f}" for v in vg.rgba),
                "contype": "0",
                "conaffinity": "0",
                "density": "0",
            }
            if vg.quat != (1.0, 0.0, 0.0, 0.0):
                attrs["quat"] = " ".join(f"{float(v):.6f}" for v in vg.quat)
            if vg.material is not None:
                attrs["material"] = vg.material
            ET.SubElement(vis_body, "geom", attrs)
