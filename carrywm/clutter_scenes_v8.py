"""Complex multi-zone indoor scenes with wall-to-wall sealed floor-clutter step-overs and far random spawns."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np

from .indoor_scenes_v8 import (
    _box_footprint_half,
    _build_scene,
    _sample_table_box_centers,
    sample_box_half_upto_40cm,
)
from .obstacles_v8 import (
    BoxObstacle,
    CylinderObstacle,
    HurdleObstacle,
    ObstacleScene,
    VisualGeom,
    _base_episode,
    exact_point_sdf_2d,
)
from .scene_visuals_v8 import (
    RGBA_RUG_BASE,
    add_detailed_bar_stool,
    add_detailed_bed,
    add_detailed_bench,
    add_detailed_bookshelf,
    add_detailed_coffee_table,
    add_detailed_desk_and_chair,
    add_detailed_doorway,
    add_detailed_floor_lamp,
    add_detailed_kitchen_island,
    add_detailed_nightstand,
    add_detailed_pantry,
    add_detailed_potted_plant,
    add_detailed_sofa,
    add_detailed_studio_rack,
    add_detailed_tv_console,
    add_detailed_wall,
    add_detailed_wardrobe,
    add_floor_clutter_books_shoes,
    add_floor_clutter_cable_tools,
    add_floor_clutter_crate_toys,
    add_floor_clutter_luggage_boxes,
    add_floor_clutter_yoga_bag,
    add_room_shell,
    add_side_clutter_props,
)

CLUTTER_COMPLEX_CATEGORIES: tuple[str, ...] = (
    "clutter_living_double_stepover",
    "clutter_apartment_two_room",
    "clutter_studio_triple_gauntlet",
    "clutter_narrow_zigzag_corridor",
    "clutter_kitchen_dining_maze",
    "clutter_tall_wide_stress",
)

ROOM_Y_MIN = -2.05
ROOM_Y_MAX = 2.05
ROBOT_EYE_Z = 1.24


def _wrap_angle(a: float) -> float:
    return float((float(a) + math.pi) % (2.0 * math.pi) - math.pi)


def _segment_hits_aabb_3d(
    p0: np.ndarray,
    p1: np.ndarray,
    center: tuple[float, float, float],
    half: tuple[float, float, float],
    pad: float = 0.008,
) -> bool:
    """Return True if open 3D line segment (p0, p1) intersects axis-aligned box [center-half, center+half]."""
    d = p1 - p0
    tmin, tmax = 1e-4, 1.0 - 1e-4
    for ax in range(3):
        lo = float(center[ax]) - float(half[ax]) - pad
        hi = float(center[ax]) + float(half[ax]) + pad
        if abs(float(d[ax])) < 1e-9:
            if float(p0[ax]) < lo or float(p0[ax]) > hi:
                return False
        else:
            inv = 1.0 / float(d[ax])
            t0 = (lo - float(p0[ax])) * inv
            t1 = (hi - float(p0[ax])) * inv
            if t0 > t1:
                t0, t1 = t1, t0
            tmin = max(tmin, t0)
            tmax = min(tmax, t1)
            if tmin > tmax:
                return False
    return tmin <= tmax


def _segment_hits_cylinder_3d(
    p0: np.ndarray,
    p1: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    z_min: float,
    z_max: float,
    pad: float = 0.008,
) -> bool:
    """Return True if open 3D line segment (p0, p1) intersects upright cylinder."""
    tmin, tmax = 1e-4, 1.0 - 1e-4
    dz = float(p1[2] - p0[2])
    if abs(dz) < 1e-9:
        if float(p0[2]) < z_min - pad or float(p0[2]) > z_max + pad:
            return False
    else:
        tz0 = (z_min - pad - float(p0[2])) / dz
        tz1 = (z_max + pad - float(p0[2])) / dz
        if tz0 > tz1:
            tz0, tz1 = tz1, tz0
        tmin = max(tmin, tz0)
        tmax = min(tmax, tz1)
        if tmin > tmax:
            return False

    dx = float(p1[0] - p0[0])
    dy = float(p1[1] - p0[1])
    fx = float(p0[0] - cx)
    fy = float(p0[1] - cy)
    r = float(radius) + pad
    a = dx * dx + dy * dy
    if a < 1e-12:
        return (fx * fx + fy * fy <= r * r) and (tmin <= tmax)
    b = 2.0 * (fx * dx + fy * dy)
    c = fx * fx + fy * fy - r * r
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return False
    sq = math.sqrt(disc)
    tc0 = (-b - sq) / (2.0 * a)
    tc1 = (-b + sq) / (2.0 * a)
    return max(tmin, tc0) <= min(tmax, tc1)


def _visual_geom_is_interior_blocker(v: VisualGeom, *, x_hi_cut: float) -> bool:
    """Return True if a VisualGeom sits inside the play area above floor height and could occlude sightlines."""
    if v.shape == "box":
        top_z = float(v.center[2]) + float(v.size[2])
    elif v.shape == "cylinder":
        top_z = float(v.center[2]) + float(v.size[1])
    else:
        top_z = float(v.center[2]) + float(v.size[0])
    if top_z <= 0.06:
        return False
    cx, cy = float(v.center[0]), float(v.center[1])
    if abs(cy) >= ROOM_Y_MAX - 0.08 or cx <= -3.20 or cx >= x_hi_cut:
        return False
    return True


def check_initial_visibility(
    root_xy: tuple[float, float] | np.ndarray,
    root_yaw: float,
    init_pos: tuple[float, float, float] | np.ndarray,
    goal_pos: tuple[float, float, float] | np.ndarray,
    half: tuple[float, float, float] | np.ndarray,
    boxes: tuple[BoxObstacle, ...] | list[BoxObstacle],
    cylinders: tuple[CylinderObstacle, ...] | list[CylinderObstacle],
    *,
    visuals: tuple[VisualGeom, ...] | list[VisualGeom] = (),
    eye_z: float = ROBOT_EYE_Z,
    max_half_fov_rad: float = math.radians(34.0),
) -> tuple[bool, dict]:
    """Verify both pick-up spot (table1+box) and place-down spot (table2) are inside FOV and 3D unoccluded at t=0."""
    rx, ry = float(root_xy[0]), float(root_xy[1])
    ix, iy, iz = float(init_pos[0]), float(init_pos[1]), float(init_pos[2])
    gx, gy, gz = float(goal_pos[0]), float(goal_pos[1]), float(goal_pos[2])
    hx, hy, hz = float(half[0]), float(half[1]), float(half[2])

    ang_pick = math.atan2(iy - ry, ix - rx)
    ang_place = math.atan2(gy - ry, gx - rx)
    dyaw_pick = _wrap_angle(ang_pick - float(root_yaw))
    dyaw_place = _wrap_angle(ang_place - float(root_yaw))
    fov_ok = abs(dyaw_pick) <= max_half_fov_rad and abs(dyaw_place) <= max_half_fov_rad

    eye = np.array([rx, ry, float(eye_z)], dtype=np.float64)
    pick_targets = (
        np.array([ix, iy, iz], dtype=np.float64),
        np.array([ix, iy, max(0.20, iz - hz + 0.04)], dtype=np.float64),
    )
    place_targets = (
        np.array([gx, gy, gz], dtype=np.float64),
        np.array([gx, gy, max(0.20, gz - hz + 0.04)], dtype=np.float64),
    )

    x_hi_cut = max(gx + 0.85, 5.0)
    interior_boxes = [b for b in boxes if b.name not in ("solid_table1", "solid_table2")]
    interior_visuals = [v for v in visuals if _visual_geom_is_interior_blocker(v, x_hi_cut=x_hi_cut)]

    def _ray_clear(tgt: np.ndarray, *, include_pick_pedestal: bool) -> tuple[bool, str | None]:
        for b in interior_boxes:
            if _segment_hits_aabb_3d(eye, tgt, b.center, b.half):
                return False, f"box:{b.name}"
        for c in cylinders:
            if _segment_hits_cylinder_3d(
                eye, tgt, c.center[0], c.center[1], c.radius, c.center[2] - c.half_height, c.center[2] + c.half_height
            ):
                return False, f"cyl:{c.name}"
        for v in interior_visuals:
            if v.shape == "box":
                if _segment_hits_aabb_3d(eye, tgt, v.center, (v.size[0], v.size[1], v.size[2])):
                    return False, f"vis:{v.name}"
            elif v.shape == "cylinder":
                if _segment_hits_cylinder_3d(
                    eye, tgt, v.center[0], v.center[1], v.size[0], v.center[2] - v.size[1], v.center[2] + v.size[1]
                ):
                    return False, f"vis:{v.name}"
            else:
                r = float(v.size[0])
                if _segment_hits_aabb_3d(eye, tgt, v.center, (r, r, r)):
                    return False, f"vis:{v.name}"
        if include_pick_pedestal:
            if _segment_hits_aabb_3d(eye, tgt, (ix, iy, iz), (hx, hy, hz)):
                return False, "init_box"
            if _segment_hits_aabb_3d(eye, tgt, (ix, iy, max(0.05, iz - hz - 0.025)), (0.30, 0.30, 0.025)):
                return False, "table1_top"
        return True, None

    blocker: str | None = None
    pick_clear = True
    for pt in pick_targets:
        clr, blk = _ray_clear(pt, include_pick_pedestal=False)
        if not clr:
            pick_clear = False
            blocker = blocker or f"pick->{blk}"

    place_clear = True
    for pt in place_targets:
        clr, blk = _ray_clear(pt, include_pick_pedestal=True)
        if not clr:
            place_clear = False
            blocker = blocker or f"place->{blk}"

    ok = bool(fov_ok and pick_clear and place_clear)
    return ok, {
        "fov_ok": bool(fov_ok),
        "pick_clear": bool(pick_clear),
        "place_clear": bool(place_clear),
        "dyaw_pick_deg": round(math.degrees(dyaw_pick), 2),
        "dyaw_place_deg": round(math.degrees(dyaw_place), 2),
        "blocker": blocker,
    }


def _cutaway_h(cy: float, back_h: float, front_h: float = 0.72) -> float:
    """Keep +Y walls/tall cabinets full height while cutting down -Y foreground blockers for clean camera views."""
    return float(back_h if float(cy) >= 0.0 else min(float(back_h), float(front_h)))


def _add_room_perimeter_walls(
    boxes: list[BoxObstacle],
    visuals: list[VisualGeom],
    *,
    x_min: float,
    x_max: float,
    y_min: float = ROOM_Y_MIN,
    y_max: float = ROOM_Y_MAX,
    name: str,
) -> None:
    """Add solid room perimeter walls so no robot/box can detour around the outside of sealed clutter gates."""
    cx = 0.5 * (x_min + x_max)
    hx = 0.5 * (x_max - x_min) + 0.06
    cy = 0.5 * (y_min + y_max)
    hy = 0.5 * (y_max - y_min) + 0.06
    # +Y back perimeter wall (tall), -Y foreground perimeter wall (cutaway), -X/+X end walls (cutaway).
    add_detailed_wall(boxes, visuals, cx=cx, cy=y_max + 0.06, hx=hx, hy=0.06, height=1.78, name=f"{name}_perim_n")
    add_detailed_wall(boxes, visuals, cx=cx, cy=y_min - 0.06, hx=hx, hy=0.06, height=0.68, name=f"{name}_perim_s")
    add_detailed_wall(boxes, visuals, cx=x_min - 0.06, cy=cy, hx=0.06, hy=hy, height=0.68, name=f"{name}_perim_w")
    add_detailed_wall(boxes, visuals, cx=x_max + 0.06, cy=cy, hx=0.06, hy=hy, height=0.68, name=f"{name}_perim_e")


def _add_sealed_clutter_gate(
    boxes: list[BoxObstacle],
    hurdles: list[HurdleObstacle],
    visuals: list[VisualGeom],
    *,
    clutter_fn: Callable[..., None],
    cx: float,
    cy: float,
    cw: float,
    hx: float,
    height: float,
    y_min: float = ROOM_Y_MIN,
    y_max: float = ROOM_Y_MAX,
    wall_hx: float = 0.14,
    wall_h: float = 0.46,
    name: str,
) -> None:
    """Seal both lateral flanks of a clutter opening wall-to-wall with low dividers so stepping over is mandatory."""
    y_lo = float(cy) - 0.5 * float(cw)
    y_hi = float(cy) + 0.5 * float(cw)
    if y_lo > y_min + 0.04:
        hy_lo = 0.5 * (y_lo - y_min)
        cy_lo = y_min + hy_lo
        add_detailed_wall(
            boxes,
            visuals,
            cx=cx,
            cy=cy_lo,
            hx=wall_hx,
            hy=hy_lo,
            height=float(wall_h),
            name=f"{name}_wall_lo",
        )
    if y_max > y_hi + 0.04:
        hy_hi = 0.5 * (y_max - y_hi)
        cy_hi = y_hi + hy_hi
        add_detailed_wall(
            boxes,
            visuals,
            cx=cx,
            cy=cy_hi,
            hx=wall_hx,
            hy=hy_hi,
            height=float(wall_h),
            name=f"{name}_wall_hi",
        )
    clutter_fn(
        hurdles,
        visuals,
        cx=cx,
        cy=cy,
        hx=hx,
        hy=0.5 * float(cw) + 0.02,
        height=height,
        name=name,
    )


def _sample_far_spawn(
    rng: np.random.Generator,
    boxes: list[BoxObstacle],
    cylinders: list[CylinderObstacle],
    *,
    visuals: list[VisualGeom] = (),
    init_pos: tuple[float, float, float] = (0.0, 0.0, 0.62),
    goal_pos: tuple[float, float, float] = (4.85, 0.45, 0.62),
    half: np.ndarray | tuple[float, float, float] = (0.14, 0.14, 0.14),
    x_lo: float = -2.75,
    x_hi: float = -1.65,
    y_lo: float = -1.45,
    y_hi: float = 1.45,
    max_half_fov_rad: float = math.radians(34.0),
) -> tuple[tuple[float, float], float]:
    """Sample a collision-free far spawn whose initial FOV and 3D sightlines reach both table1 and table2."""
    probe_scene = ObstacleScene(
        name="spawn_probe",
        boxes=tuple(boxes),
        cylinders=tuple(cylinders),
        grid_origin_xy=(-3.6, -2.4),
        grid_size_xy=(5.0, 4.8),
        voxel=0.05,
    )
    ix, iy = float(init_pos[0]), float(init_pos[1])
    gx, gy = float(goal_pos[0]), float(goal_pos[1])
    t1_center = np.array([ix, iy], dtype=np.float64)
    fallback_pose: tuple[tuple[float, float], float] | None = None
    for _ in range(256):
        rx = float(rng.uniform(x_lo, x_hi))
        ry = float(rng.uniform(y_lo, y_hi))
        pt = np.array([[rx, ry]], dtype=np.float64)
        sdf = float(exact_point_sdf_2d(probe_scene, pt, include_tables=False)[0])
        if sdf < 0.44 or float(np.linalg.norm(pt[0] - t1_center)) < 1.65:
            continue
        ang_pick = math.atan2(iy - ry, ix - rx)
        ang_place = math.atan2(gy - ry, gx - rx)
        diff = _wrap_angle(ang_place - ang_pick)
        if abs(diff) > math.radians(56.0):
            continue
        mid_yaw = _wrap_angle(ang_pick + 0.5 * diff)
        if fallback_pose is None:
            fallback_pose = ((rx, ry), mid_yaw)
        max_jit = max(0.02, min(math.radians(12.0), max_half_fov_rad - 0.5 * abs(diff) - math.radians(2.0)))
        for yaw_cand in (_wrap_angle(mid_yaw + float(rng.uniform(-max_jit, max_jit))), mid_yaw):
            ok, _ = check_initial_visibility(
                (rx, ry),
                yaw_cand,
                init_pos,
                goal_pos,
                half,
                boxes,
                cylinders,
                visuals=visuals,
                max_half_fov_rad=max_half_fov_rad,
            )
            if ok:
                return (rx, ry), float(yaw_cand)
    if fallback_pose is not None:
        return fallback_pose
    mid = math.atan2(-0.55, 2.35)
    return (-2.35, 0.55), float(mid)


def make_clutter_living_double_stepover_episode(
    ep_id: int,
    half: np.ndarray,
    *,
    goal_x: float = 4.85,
    goal_y: float = 0.50,
    clutter1_h: float = 0.135,
    clutter2_h: float = 0.145,
    root_xy: tuple[float, float] | None = None,
    root_yaw: float | None = None,
    z1: float | None = None,
    z2: float | None = None,
    mirror_y: bool = False,
    solid_tables: bool = True,
) -> tuple[dict, ObstacleScene]:
    """Living room: far spawn + entry console detour -> sealed books/shoes gate -> lounge detour -> sealed toy crate gate."""
    s = -1.0 if mirror_y else 1.0
    if root_xy is None:
        root_xy = (-2.35, -s * 0.55)
    if root_yaw is None:
        root_yaw = 0.16 * s
    foot = _box_footprint_half(half)
    cw = float(max(1.18, 2.0 * foot + 0.78))
    lane_y = s * (0.76 + max(0.0, foot - 0.16) * 0.4)
    ep = _base_episode(
        ep_id,
        f"clutter_living_double_stepover_{ep_id:03d}",
        half,
        root_xy=root_xy,
        init_xy=(0.0, 0.0),
        goal_xy=(goal_x, s * abs(goal_y)),
        root_yaw=root_yaw,
        z1=z1,
        z2=z2,
    )
    ep["scene_type"] = "clutter_living_double_stepover"
    boxes: list[BoxObstacle] = []
    cylinders: list[CylinderObstacle] = []
    hurdles: list[HurdleObstacle] = []
    visuals: list[VisualGeom] = []

    x_min = -3.25
    x_max = max(5.85, goal_x + 0.95)
    add_room_shell(
        visuals,
        x_min=x_min,
        x_max=x_max,
        y_min=ROOM_Y_MIN,
        y_max=ROOM_Y_MAX,
        floor_material="mat_floor_oak",
        with_rug=True,
        rug_center=(2.40, 0.0),
        rug_half=(1.95, 1.15),
        rug_rgba=RGBA_RUG_BASE,
        back_wall_h=2.05,
        with_window=True,
        with_art=True,
        name="cld",
    )
    _add_room_perimeter_walls(boxes, visuals, x_min=x_min, x_max=x_max, name="cld")

    # Entry zone obstacle (x in [-1.57, -1.13]) forcing empty-handed detour before table1.
    add_detailed_tv_console(
        boxes, visuals, cx=-1.35, cy=-s * 0.18, hx=0.22, hy=0.45, height=0.48,
        screen_face="+y" if s > 0 else "-y", with_tv=False, name="cld_entry_con",
    )
    add_detailed_potted_plant(cylinders, visuals, cx=-1.35, cy=s * 1.56, radius=0.18, height=0.86, name="cld_entry_pl")

    # Sealed Gate 1 (books+shoes) at cx=1.05.
    _add_sealed_clutter_gate(
        boxes, hurdles, visuals, clutter_fn=add_floor_clutter_books_shoes,
        cx=1.05, cy=0.0, cw=cw, hx=0.085, height=clutter1_h, wall_h=0.46, name="cld_c1",
    )

    # Central low lounge ottoman + side sofa/coffee/TV block -s lane after x=2.02 without blocking eye sightline.
    add_detailed_bench(boxes, visuals, cx=2.48, cy=-s * 0.26, hx=0.36, hy=0.40, height=0.46, name="cld_ottoman")
    add_detailed_coffee_table(boxes, visuals, cx=2.48, cy=-s * 0.80, hx=0.34, hy=0.20, height=0.42, with_props=False, name="cld_coffee")
    add_detailed_sofa(boxes, visuals, cx=2.48, cy=-s * 1.32, hx=0.44, hy=0.34, back_side="-y" if s > 0 else "+y", name="cld_sofa")
    add_detailed_tv_console(boxes, visuals, cx=2.48, cy=-s * 1.76, hx=0.46, hy=0.16, height=0.46, screen_face="+y" if s > 0 else "-y", with_tv=False, name="cld_tv")
    add_detailed_floor_lamp(cylinders, visuals, cx=2.48, cy=s * 1.65, radius=0.16, height=1.52, name="cld_lamp")

    # Sealed Gate 2 (crate+toys) at cx=3.65 in +s offset lane.
    _add_sealed_clutter_gate(
        boxes, hurdles, visuals, clutter_fn=add_floor_clutter_crate_toys,
        cx=3.65, cy=lane_y, cw=cw, hx=0.090, height=clutter2_h, wall_h=0.46, name="cld_c2",
    )
    add_detailed_bookshelf(boxes, visuals, cx=4.42, cy=-s * 1.52, hx=0.34, hy=0.22, height=_cutaway_h(-s * 1.52, 1.42, 0.72), face="+y" if s > 0 else "-y", name="cld_book")
    add_side_clutter_props(visuals, spots=((-2.45, s * 1.55), (0.35, -s * 1.55), (3.08, -s * 1.55)), name="cld_side")

    return _build_scene(
        ep,
        name="clutter_living_double_stepover",
        boxes=boxes,
        cylinders=cylinders,
        hurdles=hurdles,
        visuals=visuals,
        solid_tables=solid_tables,
    )


def make_clutter_apartment_two_room_episode(
    ep_id: int,
    half: np.ndarray,
    *,
    goal_x: float = 5.45,
    goal_y: float = 0.45,
    door_w: float = 1.18,
    clutter1_h: float = 0.150,
    clutter2_h: float = 0.145,
    root_xy: tuple[float, float] | None = None,
    root_yaw: float | None = None,
    z1: float | None = None,
    z2: float | None = None,
    mirror_y: bool = False,
    solid_tables: bool = True,
) -> tuple[dict, ObstacleScene]:
    """Two-room apartment: far spawn + foyer divider -> sealed doorway luggage gate -> bedroom maze -> sealed yoga gate."""
    s = -1.0 if mirror_y else 1.0
    if root_xy is None:
        root_xy = (-2.40, s * 0.50)
    if root_yaw is None:
        root_yaw = -0.14 * s
    foot = _box_footprint_half(half)
    cw = float(max(door_w, 2.0 * foot + 0.78))
    lane_y = s * (0.72 + max(0.0, foot - 0.16) * 0.4)
    ep = _base_episode(
        ep_id,
        f"clutter_apartment_two_room_{ep_id:03d}",
        half,
        root_xy=root_xy,
        init_xy=(0.0, 0.0),
        goal_xy=(goal_x, s * abs(goal_y)),
        root_yaw=root_yaw,
        z1=z1,
        z2=z2,
    )
    ep["scene_type"] = "clutter_apartment_two_room"
    boxes: list[BoxObstacle] = []
    cylinders: list[CylinderObstacle] = []
    hurdles: list[HurdleObstacle] = []
    visuals: list[VisualGeom] = []

    x_min = -3.25
    x_max = max(6.40, goal_x + 0.95)
    add_room_shell(
        visuals,
        x_min=x_min,
        x_max=x_max,
        y_min=ROOM_Y_MIN,
        y_max=ROOM_Y_MAX,
        floor_material="mat_floor_ash",
        with_rug=True,
        rug_center=(1.05, 0.0),
        rug_half=(0.95, 0.85),
        rug_rgba=RGBA_RUG_BASE,
        back_wall_h=2.05,
        with_window=True,
        with_art=True,
        name="apt",
    )
    _add_room_perimeter_walls(boxes, visuals, x_min=x_min, x_max=x_max, name="apt")

    # Entry low foyer divider wall (x in [-1.47, -1.23]) forcing turn around before table1 without blocking LOS.
    add_detailed_wall(boxes, visuals, cx=-1.35, cy=s * 0.30, hx=0.12, hy=0.62, height=0.50, name="apt_entry_div")
    add_detailed_bench(boxes, visuals, cx=0.95, cy=-s * 1.32, hx=0.38, hy=0.22, height=0.45, name="apt_bench")
    add_detailed_nightstand(boxes, visuals, cx=0.95, cy=s * 1.36, hx=0.28, hy=0.26, height=0.48, with_lamp=False, name="apt_cab")

    # Sealed Low Partition Gate 1 at x=2.15 (wall-to-wall from y=-2.05 to +2.05) keeping sightlines clear.
    _add_sealed_clutter_gate(
        boxes,
        hurdles,
        visuals,
        clutter_fn=add_floor_clutter_luggage_boxes,
        cx=2.15,
        cy=0.0,
        cw=cw,
        hx=0.092,
        height=clutter1_h,
        wall_hx=0.14,
        wall_h=0.46,
        name="apt_c1",
    )

    # Room 2 low credenza & outer bed baffle (starts at x=3.12 > 2.15+0.092+0.85).
    add_detailed_tv_console(boxes, visuals, cx=3.36, cy=-s * 0.22, hx=0.24, hy=0.40, height=0.48, screen_face="+y" if s > 0 else "-y", with_tv=False, name="apt_dresser")
    add_detailed_bed(boxes, visuals, cx=3.60, cy=-s * 1.36, hx=0.52, hy=0.50, head_side="-y" if s > 0 else "+y", name="apt_bed")

    # Sealed Gate 2 (yoga mat + bag) at cx=4.45 in +s lane.
    _add_sealed_clutter_gate(
        boxes, hurdles, visuals, clutter_fn=add_floor_clutter_yoga_bag,
        cx=4.45, cy=lane_y, cw=cw, hx=0.085, height=clutter2_h, wall_h=0.46, name="apt_c2",
    )
    add_side_clutter_props(visuals, spots=((-2.45, -s * 1.55), (1.55, -s * 1.55), (5.10, -s * 1.55)), name="apt_side")

    return _build_scene(
        ep,
        name="clutter_apartment_two_room",
        boxes=boxes,
        cylinders=cylinders,
        hurdles=hurdles,
        visuals=visuals,
        solid_tables=solid_tables,
    )


def make_clutter_studio_triple_gauntlet_episode(
    ep_id: int,
    half: np.ndarray,
    *,
    goal_x: float = 6.00,
    goal_y: float = -0.15,
    clutter1_h: float = 0.130,
    clutter2_h: float = 0.155,
    clutter3_h: float = 0.135,
    root_xy: tuple[float, float] | None = None,
    root_yaw: float | None = None,
    z1: float | None = None,
    z2: float | None = None,
    mirror_y: bool = False,
    solid_tables: bool = True,
) -> tuple[dict, ObstacleScene]:
    """Studio gauntlet: far spawn + workbench detour -> 3 wall-to-wall sealed clutter gates separated by low baffles."""
    s = -1.0 if mirror_y else 1.0
    if root_xy is None:
        root_xy = (-2.40, -s * 0.50)
    if root_yaw is None:
        root_yaw = 0.14 * s
    foot = _box_footprint_half(half)
    cw = float(max(1.18, 2.0 * foot + 0.78))
    y2 = s * (0.65 + max(0.0, foot - 0.16) * 0.4)
    y3 = -s * 0.10
    ep = _base_episode(
        ep_id,
        f"clutter_studio_triple_gauntlet_{ep_id:03d}",
        half,
        root_xy=root_xy,
        init_xy=(0.0, 0.0),
        goal_xy=(goal_x, s * goal_y if mirror_y else goal_y),
        root_yaw=root_yaw,
        z1=z1,
        z2=z2,
    )
    ep["scene_type"] = "clutter_studio_triple_gauntlet"
    boxes: list[BoxObstacle] = []
    cylinders: list[CylinderObstacle] = []
    hurdles: list[HurdleObstacle] = []
    visuals: list[VisualGeom] = []

    x_min = -3.25
    x_max = max(6.95, goal_x + 0.95)
    add_room_shell(
        visuals,
        x_min=x_min,
        x_max=x_max,
        y_min=ROOM_Y_MIN,
        y_max=ROOM_Y_MAX,
        floor_material="mat_floor_concrete",
        with_rug=True,
        rug_center=(2.95, 0.0),
        rug_half=(2.40, 1.15),
        rug_rgba=(0.74, 0.72, 0.68, 1.0),
        back_wall_h=2.05,
        with_window=True,
        with_art=True,
        name="stg",
    )
    _add_room_perimeter_walls(boxes, visuals, x_min=x_min, x_max=x_max, name="stg")

    # Entry low studio workbench (x in [-1.53, -1.17]) forcing empty-handed detour without blocking LOS.
    add_detailed_bench(boxes, visuals, cx=-1.35, cy=0.0, hx=0.18, hy=0.45, height=0.48, name="stg_entry_bench")

    # Sealed Gate 1 (cable+tools) at cx=1.05.
    _add_sealed_clutter_gate(
        boxes, hurdles, visuals, clutter_fn=add_floor_clutter_cable_tools,
        cx=1.05, cy=0.0, cw=cw, hx=0.085, height=clutter1_h, wall_h=0.46, name="stg_c1",
    )

    # Baffle 1 (low storage cabinet): x in [1.99, 2.27], disjoint from c1 (<1.985) and c2 (>2.375).
    add_detailed_tv_console(boxes, visuals, cx=2.13, cy=-s * 0.42, hx=0.14, hy=0.42, height=0.48, screen_face="+y" if s > 0 else "-y", with_tv=False, name="stg_cab1")

    # Sealed Gate 2 (luggage+parcel) at cx=2.92 in +s lane.
    _add_sealed_clutter_gate(
        boxes, hurdles, visuals, clutter_fn=add_floor_clutter_luggage_boxes,
        cx=2.92, cy=y2, cw=cw, hx=0.095, height=clutter2_h, wall_h=0.46, name="stg_c2",
    )

    # Baffle 2 (low drafting bench): x in [3.92, 4.32], disjoint from c2 (<3.865) and c3 (>4.415).
    add_detailed_bench(boxes, visuals, cx=4.12, cy=s * 0.72, hx=0.20, hy=0.44, height=0.48, name="stg_bench2")

    # Sealed Gate 3 (books+shoes) at cx=4.95.
    _add_sealed_clutter_gate(
        boxes, hurdles, visuals, clutter_fn=add_floor_clutter_books_shoes,
        cx=4.95, cy=y3, cw=cw, hx=0.085, height=clutter3_h, wall_h=0.46, name="stg_c3",
    )
    add_side_clutter_props(visuals, spots=((-2.45, s * 1.55), (1.75, -s * 1.55), (5.55, s * 1.52)), name="stg_side")

    return _build_scene(
        ep,
        name="clutter_studio_triple_gauntlet",
        boxes=boxes,
        cylinders=cylinders,
        hurdles=hurdles,
        visuals=visuals,
        solid_tables=solid_tables,
    )


def make_clutter_narrow_zigzag_corridor_episode(
    ep_id: int,
    half: np.ndarray,
    *,
    goal_x: float = 5.45,
    goal_y: float = -0.55,
    corridor_w: float = 1.20,
    clutter1_h: float = 0.150,
    clutter2_h: float = 0.145,
    root_xy: tuple[float, float] | None = None,
    root_yaw: float | None = None,
    z1: float | None = None,
    z2: float | None = None,
    mirror_y: bool = False,
    solid_tables: bool = True,
) -> tuple[dict, ObstacleScene]:
    """Narrow Z-corridor: far spawn + entry divider -> Bay 1 sealed luggage clutter -> Bay 2 sealed yoga clutter."""
    s = -1.0 if mirror_y else 1.0
    if root_xy is None:
        root_xy = (-2.35, s * 0.45)
    if root_yaw is None:
        root_yaw = -0.14 * s
    foot = _box_footprint_half(half)
    cw = float(max(corridor_w, 2.0 * foot + 0.78))
    bay1_cy = s * 0.74
    bay2_cy = -s * 0.70
    ep = _base_episode(
        ep_id,
        f"clutter_narrow_zigzag_corridor_{ep_id:03d}",
        half,
        root_xy=root_xy,
        init_xy=(0.0, 0.0),
        goal_xy=(goal_x, s * abs(goal_y) * -1.0 if not mirror_y else -s * abs(goal_y)),
        root_yaw=root_yaw,
        z1=z1,
        z2=z2,
    )
    ep["scene_type"] = "clutter_narrow_zigzag_corridor"
    boxes: list[BoxObstacle] = []
    cylinders: list[CylinderObstacle] = []
    hurdles: list[HurdleObstacle] = []
    visuals: list[VisualGeom] = []

    x_min = -3.25
    x_max = max(6.45, goal_x + 0.95)
    add_room_shell(
        visuals,
        x_min=x_min,
        x_max=x_max,
        y_min=ROOM_Y_MIN,
        y_max=ROOM_Y_MAX,
        floor_material="mat_floor_ash",
        with_rug=True,
        rug_center=(2.75, 0.0),
        rug_half=(2.30, 1.25),
        rug_rgba=RGBA_RUG_BASE,
        back_wall_h=2.05,
        with_window=True,
        with_art=True,
        name="nzz",
    )
    _add_room_perimeter_walls(boxes, visuals, x_min=x_min, x_max=x_max, name="nzz")

    # Entry low divider baffle (x in [-1.51, -1.19]) forcing detour to table1 without blocking LOS.
    add_detailed_wall(boxes, visuals, cx=-1.35, cy=-s * 0.30, hx=0.16, hy=0.60, height=0.50, name="nzz_entry_div")

    # Bay 1 corridor sealed wall-to-wall with low architectural partitions (0.48 m).
    y1_lo = abs(bay1_cy) - 0.5 * cw
    y1_hi = abs(bay1_cy) + 0.5 * cw
    cy_b1_lo = s * (0.5 * (ROOM_Y_MIN + y1_lo))
    cy_b1_hi = s * (0.5 * (y1_hi + ROOM_Y_MAX))
    add_detailed_wall(boxes, visuals, cx=1.05, cy=cy_b1_lo, hx=0.42, hy=0.5 * (y1_lo - ROOM_Y_MIN), height=0.48, name="nzz_b1_lo")
    add_detailed_wall(boxes, visuals, cx=1.05, cy=cy_b1_hi, hx=0.42, hy=0.5 * (ROOM_Y_MAX - y1_hi), height=0.48, name="nzz_b1_hi")
    add_floor_clutter_luggage_boxes(
        hurdles,
        visuals,
        cx=1.05,
        cy=bay1_cy,
        hx=0.092,
        hy=0.5 * cw + 0.02,
        height=clutter1_h,
        name="nzz_c1",
    )

    # Mid low divider wall at x=2.60 ([2.48, 2.72]) forces turn down to Bay 2 while keeping 1.24 m sightlines clear.
    add_detailed_wall(boxes, visuals, cx=2.60, cy=s * 0.92, hx=0.12, hy=1.13, height=0.48, name="nzz_mid_div")

    # Bay 2 corridor sealed wall-to-wall with low architectural partitions (0.46 m).
    y2_hi = -abs(bay2_cy) + 0.5 * cw
    y2_lo = -abs(bay2_cy) - 0.5 * cw
    cy_b2_hi = s * (0.5 * (y2_hi + ROOM_Y_MAX))
    cy_b2_lo = s * (0.5 * (ROOM_Y_MIN + y2_lo))
    add_detailed_wall(boxes, visuals, cx=4.15, cy=cy_b2_hi, hx=0.42, hy=0.5 * (ROOM_Y_MAX - y2_hi), height=0.46, name="nzz_b2_hi")
    add_detailed_wall(boxes, visuals, cx=4.15, cy=cy_b2_lo, hx=0.42, hy=0.5 * (y2_lo - ROOM_Y_MIN), height=0.46, name="nzz_b2_lo")
    add_floor_clutter_yoga_bag(
        hurdles,
        visuals,
        cx=4.15,
        cy=bay2_cy,
        hx=0.085,
        hy=0.5 * cw + 0.02,
        height=clutter2_h,
        name="nzz_c2",
    )
    add_side_clutter_props(visuals, spots=((-2.45, -s * 1.55), (2.25, -s * 1.55), (5.20, s * 1.48)), name="nzz_side")

    return _build_scene(
        ep,
        name="clutter_narrow_zigzag_corridor",
        boxes=boxes,
        cylinders=cylinders,
        hurdles=hurdles,
        visuals=visuals,
        solid_tables=solid_tables,
    )


def make_clutter_kitchen_dining_maze_episode(
    ep_id: int,
    half: np.ndarray,
    *,
    goal_x: float = 5.05,
    goal_y: float = 0.45,
    clutter1_h: float = 0.145,
    clutter2_h: float = 0.135,
    root_xy: tuple[float, float] | None = None,
    root_yaw: float | None = None,
    z1: float | None = None,
    z2: float | None = None,
    mirror_y: bool = False,
    solid_tables: bool = True,
) -> tuple[dict, ObstacleScene]:
    """Kitchen-dining maze: far spawn + entry bar -> sealed toy crate gate -> island+stools detour -> sealed books gate."""
    s = -1.0 if mirror_y else 1.0
    if root_xy is None:
        root_xy = (-2.35, -s * 0.50)
    if root_yaw is None:
        root_yaw = 0.14 * s
    foot = _box_footprint_half(half)
    cw = float(max(1.18, 2.0 * foot + 0.78))
    lane_y = s * (0.74 + max(0.0, foot - 0.16) * 0.4)
    ep = _base_episode(
        ep_id,
        f"clutter_kitchen_dining_maze_{ep_id:03d}",
        half,
        root_xy=root_xy,
        init_xy=(0.0, 0.0),
        goal_xy=(goal_x, s * abs(goal_y)),
        root_yaw=root_yaw,
        z1=z1,
        z2=z2,
    )
    ep["scene_type"] = "clutter_kitchen_dining_maze"
    boxes: list[BoxObstacle] = []
    cylinders: list[CylinderObstacle] = []
    hurdles: list[HurdleObstacle] = []
    visuals: list[VisualGeom] = []

    x_min = -3.25
    x_max = max(6.05, goal_x + 0.95)
    add_room_shell(
        visuals,
        x_min=x_min,
        x_max=x_max,
        y_min=ROOM_Y_MIN,
        y_max=ROOM_Y_MAX,
        floor_material="mat_floor_tile",
        with_rug=False,
        back_wall_h=2.05,
        with_window=True,
        with_art=True,
        name="kdm",
    )
    _add_room_perimeter_walls(boxes, visuals, x_min=x_min, x_max=x_max, name="kdm")

    # Entry low bar bench + stool (x in [-1.57, -1.13]) forcing empty-handed detour while keeping LOS clear.
    add_detailed_bench(boxes, visuals, cx=-1.35, cy=s * 0.18, hx=0.22, hy=0.45, height=0.50, name="kdm_entry_cnt")
    add_detailed_bar_stool(cylinders, visuals, cx=-1.35, cy=-s * 1.15, radius=0.16, height=0.46, name="kdm_entry_st")

    # Sealed Gate 1 (crate+toys) at cx=1.15.
    _add_sealed_clutter_gate(
        boxes, hurdles, visuals, clutter_fn=add_floor_clutter_crate_toys,
        cx=1.15, cy=0.0, cw=cw, hx=0.090, height=clutter1_h, wall_h=0.46, name="kdm_c1",
    )

    # Low kitchen prep console + stools + outer pantry block y in [-1.85, +0.18] after x=2.13.
    add_detailed_tv_console(boxes, visuals, cx=2.55, cy=-s * 0.18, hx=0.42, hy=0.35, height=0.50, screen_face="+y" if s > 0 else "-y", with_tv=False, name="kdm_isl")
    add_detailed_bar_stool(cylinders, visuals, cx=2.30, cy=-s * 0.85, radius=0.16, height=0.46, name="kdm_st1")
    add_detailed_bar_stool(cylinders, visuals, cx=2.80, cy=-s * 0.85, radius=0.16, height=0.46, name="kdm_st2")
    add_detailed_pantry(boxes, visuals, cx=2.55, cy=-s * 1.58, hx=0.36, hy=0.28, height=_cutaway_h(-s * 1.58, 1.74, 0.72), face="+y" if s > 0 else "-y", name="kdm_fridge")

    # Sealed Gate 2 (books+shoes) at cx=3.80 in +s lane.
    _add_sealed_clutter_gate(
        boxes, hurdles, visuals, clutter_fn=add_floor_clutter_books_shoes,
        cx=3.80, cy=lane_y, cw=cw, hx=0.085, height=clutter2_h, wall_h=0.46, name="kdm_c2",
    )
    add_detailed_coffee_table(boxes, visuals, cx=4.45, cy=-s * 1.32, hx=0.36, hy=0.24, height=0.45, with_props=False, name="kdm_dtbl")
    add_side_clutter_props(visuals, spots=((-2.45, s * 1.55), (1.75, s * 1.58), (4.65, -s * 1.62)), name="kdm_side")

    return _build_scene(
        ep,
        name="clutter_kitchen_dining_maze",
        boxes=boxes,
        cylinders=cylinders,
        hurdles=hurdles,
        visuals=visuals,
        solid_tables=solid_tables,
    )


def make_clutter_tall_wide_stress_episode(
    ep_id: int,
    half: np.ndarray,
    *,
    goal_x: float = 4.85,
    goal_y: float = -0.42,
    clutter1_h: float = 0.158,
    clutter2_h: float = 0.158,
    root_xy: tuple[float, float] | None = None,
    root_yaw: float | None = None,
    z1: float | None = None,
    z2: float | None = None,
    mirror_y: bool = False,
    solid_tables: bool = True,
) -> tuple[dict, ObstacleScene]:
    """Stress hallway: far spawn + entry sideboard detour -> 2 wall-to-wall sealed tall/wide clutter gates."""
    s = -1.0 if mirror_y else 1.0
    if root_xy is None:
        root_xy = (-2.35, s * 0.45)
    if root_yaw is None:
        root_yaw = -0.14 * s
    foot = _box_footprint_half(half)
    cw = float(max(1.18, 2.0 * foot + 0.78))
    lane2_y = -s * (0.65 + max(0.0, foot - 0.16) * 0.4)
    ep = _base_episode(
        ep_id,
        f"clutter_tall_wide_stress_{ep_id:03d}",
        half,
        root_xy=root_xy,
        init_xy=(0.0, 0.0),
        goal_xy=(goal_x, s * goal_y if mirror_y else goal_y),
        root_yaw=root_yaw,
        z1=z1,
        z2=z2,
    )
    ep["scene_type"] = "clutter_tall_wide_stress"
    boxes: list[BoxObstacle] = []
    cylinders: list[CylinderObstacle] = []
    hurdles: list[HurdleObstacle] = []
    visuals: list[VisualGeom] = []

    x_min = -3.25
    x_max = max(5.85, goal_x + 0.95)
    add_room_shell(
        visuals,
        x_min=x_min,
        x_max=x_max,
        y_min=ROOM_Y_MIN,
        y_max=ROOM_Y_MAX,
        floor_material="mat_floor_oak",
        with_rug=True,
        rug_center=(2.30, 0.0),
        rug_half=(1.95, 1.05),
        rug_rgba=RGBA_RUG_BASE,
        back_wall_h=2.05,
        with_window=True,
        with_art=True,
        name="tws",
    )
    _add_room_perimeter_walls(boxes, visuals, x_min=x_min, x_max=x_max, name="tws")

    # Entry low sideboard baffle (x in [-1.57, -1.13]) forcing curved empty-handed approach to table1.
    add_detailed_tv_console(boxes, visuals, cx=-1.35, cy=-s * 0.15, hx=0.22, hy=0.45, height=0.50, screen_face="+y" if s > 0 else "-y", with_tv=False, name="tws_entry_cab")
    add_detailed_sofa(boxes, visuals, cx=0.45, cy=-s * 1.42, hx=0.36, hy=0.32, back_side="-y" if s > 0 else "+y", name="tws_sofa")

    # Sealed Gate 1 (deep 20cm / tall 15.8cm luggage+parcel) at cx=1.35.
    _add_sealed_clutter_gate(
        boxes, hurdles, visuals, clutter_fn=add_floor_clutter_luggage_boxes,
        cx=1.35, cy=0.0, cw=cw, hx=0.100, height=clutter1_h, wall_h=0.46, name="tws_c1",
    )

    # Mid low console baffle in [2.34, 2.84] forces bend into -s lane without occluding eye sightlines.
    add_detailed_tv_console(boxes, visuals, cx=2.59, cy=s * 0.36, hx=0.25, hy=0.44, height=0.50, screen_face="-y" if s > 0 else "+y", with_tv=False, name="tws_mid_cab")

    # Sealed Gate 2 (tall wooden toy crate+toys) at cx=3.55 in -s lane.
    _add_sealed_clutter_gate(
        boxes, hurdles, visuals, clutter_fn=add_floor_clutter_crate_toys,
        cx=3.55, cy=lane2_y, cw=cw, hx=0.095, height=clutter2_h, wall_h=0.46, name="tws_c2",
    )
    add_detailed_potted_plant(cylinders, visuals, cx=4.25, cy=s * 1.58, radius=0.18, height=0.88, name="tws_plant")
    add_side_clutter_props(visuals, spots=((-2.45, -s * 1.55), (1.95, s * 1.55)), name="tws_side")

    return _build_scene(
        ep,
        name="clutter_tall_wide_stress",
        boxes=boxes,
        cylinders=cylinders,
        hurdles=hurdles,
        visuals=visuals,
        solid_tables=solid_tables,
    )


def sample_clutter_complex_candidate(
    rng: np.random.Generator,
    category: str,
    ep_id: int,
    *,
    solid_tables: bool = True,
) -> tuple[dict, ObstacleScene, str]:
    """Sample a randomized <=40 cm multi-zone sealed-clutter + far-spawn episode."""
    half = sample_box_half_upto_40cm(rng)
    z1, z2 = _sample_table_box_centers(rng, half)
    mirror = bool(rng.integers(0, 2))
    foot = _box_footprint_half(half)

    # First build once to sample a collision-free far spawn whose initial FOV + 3D sightlines clear both tables.
    builders = {
        "clutter_living_double_stepover": (
            make_clutter_living_double_stepover_episode,
            dict(goal_x=float(rng.uniform(4.70, 5.00)), goal_y=float(rng.uniform(0.42, 0.58)), clutter1_h=float(rng.uniform(0.115, 0.145)), clutter2_h=float(rng.uniform(0.120, 0.150))),
        ),
        "clutter_apartment_two_room": (
            make_clutter_apartment_two_room_episode,
            dict(goal_x=float(rng.uniform(5.30, 5.60)), goal_y=float(rng.uniform(0.38, 0.55)), door_w=float(max(1.18, 2.0 * foot + float(rng.uniform(0.78, 0.86)))), clutter1_h=float(rng.uniform(0.125, 0.155)), clutter2_h=float(rng.uniform(0.120, 0.150))),
        ),
        "clutter_studio_triple_gauntlet": (
            make_clutter_studio_triple_gauntlet_episode,
            dict(goal_x=float(rng.uniform(5.85, 6.15)), goal_y=float(rng.uniform(-0.22, -0.05)), clutter1_h=float(rng.uniform(0.110, 0.140)), clutter2_h=float(rng.uniform(0.125, 0.155)), clutter3_h=float(rng.uniform(0.115, 0.145))),
        ),
        "clutter_narrow_zigzag_corridor": (
            make_clutter_narrow_zigzag_corridor_episode,
            dict(goal_x=float(rng.uniform(5.30, 5.60)), goal_y=float(rng.uniform(-0.62, -0.45)), corridor_w=float(max(1.18, 2.0 * foot + float(rng.uniform(0.78, 0.86)))), clutter1_h=float(rng.uniform(0.125, 0.155)), clutter2_h=float(rng.uniform(0.120, 0.150))),
        ),
        "clutter_kitchen_dining_maze": (
            make_clutter_kitchen_dining_maze_episode,
            dict(goal_x=float(rng.uniform(4.90, 5.20)), goal_y=float(rng.uniform(0.38, 0.55)), clutter1_h=float(rng.uniform(0.120, 0.150)), clutter2_h=float(rng.uniform(0.115, 0.145))),
        ),
        "clutter_tall_wide_stress": (
            make_clutter_tall_wide_stress_episode,
            dict(goal_x=float(rng.uniform(4.70, 5.00)), goal_y=float(rng.uniform(-0.50, -0.35)), clutter1_h=float(rng.uniform(0.145, 0.165)), clutter2_h=float(rng.uniform(0.145, 0.165))),
        ),
    }
    if category not in builders:
        raise ValueError(f"Unknown clutter-complex category: {category!r}")
    fn, kw = builders[category]
    tmp_ep, tmp_scene = fn(ep_id, half, z1=z1, z2=z2, mirror_y=mirror, solid_tables=False, **kw)
    root_xy, root_yaw = _sample_far_spawn(
        rng,
        list(tmp_scene.boxes),
        list(tmp_scene.cylinders),
        visuals=list(tmp_scene.visuals),
        init_pos=tmp_ep["init_pos"],
        goal_pos=tmp_ep["goal_pos"],
        half=half,
    )
    ep, scene = fn(
        ep_id,
        half,
        root_xy=root_xy,
        root_yaw=root_yaw,
        z1=z1,
        z2=z2,
        mirror_y=mirror,
        solid_tables=solid_tables,
        **kw,
    )
    return ep, scene, category
