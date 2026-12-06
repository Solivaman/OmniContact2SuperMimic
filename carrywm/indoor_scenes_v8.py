"""Architectural HOSIG & SceneMI (TRUMANS/GIMO) indoor narrow-corridor, detour & step-over scenes (<= 40 cm)."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from .obstacles_v8 import (
    DEFAULT_PELVIS_INIT_Z,
    BoxObstacle,
    CylinderObstacle,
    HurdleObstacle,
    ObstacleScene,
    VisualGeom,
    _base_episode,
    add_solid_tables_to_scene,
    exact_point_sdf_2d,
    make_cat_hurdle_episode,
)
from .scene_visuals_v8 import (
    RGBA_FABRIC_CREAM,
    RGBA_FABRIC_SAGE,
    RGBA_RUG_BASE,
    RGBA_WOOD_OAK,
    add_anchor_studio_backdrop,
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
    add_room_shell,
)

INDOOR_CATEGORIES: tuple[str, ...] = (
    "hosig_living_room",
    "hosig_office_study",
    "hosig_kitchen_island",
    "hosig_doorway_threshold",
    "scenemi_bedroom",
    "scenemi_l_corridor_stepover",
    "hosig_living_stepover",
    "scenemi_cluttered_studio",
    "hosig_narrow_corridor_hurdle",
    "scenemi_narrow_s_hurdle",
)

ANCHOR_CATEGORIES: tuple[str, ...] = (
    "cat_hurdle_multi",
    "straight_multisize",
)

ALL_INDOOR_MULTISIZE_CATEGORIES: tuple[str, ...] = INDOOR_CATEGORIES + ANCHOR_CATEGORIES


def sample_box_half_upto_40cm(rng: np.random.Generator) -> np.ndarray:
    """Sample diverse cuboid box half-extents with full dims up to 40 cm and tabletop stability."""
    steps_xy = np.round(np.arange(0.20, 0.381, 0.02), 2)
    steps_z = np.round(np.arange(0.18, 0.401, 0.02), 2)
    for _ in range(64):
        lx = float(rng.choice(steps_xy))
        ly = float(rng.choice(steps_xy))
        lz = float(rng.choice(steps_z))
        if max(lx, ly, lz) / max(min(lx, ly, lz), 1e-6) <= 2.0:
            return np.array([0.5 * lx, 0.5 * ly, 0.5 * lz], dtype=np.float64)
    return np.array([0.14, 0.14, 0.14], dtype=np.float64)


def _sample_table_box_centers(
    rng: np.random.Generator,
    half: np.ndarray,
    *,
    top_lo: float = 0.42,
    top_hi: float = 0.57,
) -> tuple[float, float]:
    """Sample box center heights z1/z2 corresponding to natural tabletop heights for variable boxes."""
    hz = float(half[2])
    max_top = min(float(top_hi), 0.76 - hz)
    lo = min(float(top_lo), max_top - 0.02)
    t1 = float(rng.uniform(lo, max_top))
    t2 = float(rng.uniform(lo, max_top))
    return t1 + hz, t2 + hz


def _box_footprint_half(half: np.ndarray) -> float:
    return float(max(float(half[0]), float(half[1])))


def _add_bar_stanchions(visuals: list[VisualGeom], h: HurdleObstacle, *, name: str) -> None:
    """Attach charcoal steel side stanchions to a horizontal cylinder hurdle."""
    for s_lbl, sy in (("l", h.half_y - 0.04), ("r", -h.half_y + 0.04)):
        visuals.append(
            VisualGeom(
                shape="box",
                center=(h.center[0], h.center[1] + sy, max(0.05, 0.5 * h.z_top)),
                size=(0.055, 0.024, max(0.05, 0.5 * h.z_top)),
                rgba=(0.20, 0.22, 0.26, 1.0),
                name=f"{name}_{s_lbl}",
                material="mat_metal_dark",
            )
        )


def _build_scene(
    ep: dict,
    *,
    name: str,
    boxes: list[BoxObstacle],
    cylinders: list[CylinderObstacle],
    hurdles: list[HurdleObstacle],
    visuals: list[VisualGeom],
    solid_tables: bool = True,
) -> tuple[dict, ObstacleScene]:
    xs = [float(ep["root_pos"][0]), float(ep["init_pos"][0]), float(ep["goal_pos"][0])]
    ys = [float(ep["root_pos"][1]), float(ep["init_pos"][1]), float(ep["goal_pos"][1])]
    for b in boxes:
        xs.extend((b.center[0] - b.half[0], b.center[0] + b.half[0]))
        ys.extend((b.center[1] - b.half[1], b.center[1] + b.half[1]))
    for c in cylinders:
        xs.extend((c.center[0] - c.radius, c.center[0] + c.radius))
        ys.extend((c.center[1] - c.radius, c.center[1] + c.radius))
    for h in hurdles:
        xs.extend((h.center[0] - h.radius_or_hx, h.center[0] + h.radius_or_hx))
        ys.extend((h.center[1] - h.half_y, h.center[1] + h.half_y))
    ox = min(xs) - 1.05
    oy = min(ys) - 1.05
    xmax = max(xs) + 1.05
    ymax = max(ys) + 1.05
    scene = ObstacleScene(
        name=name,
        boxes=tuple(boxes),
        cylinders=tuple(cylinders),
        hurdles=tuple(hurdles),
        grid_origin_xy=(float(ox), float(oy)),
        grid_size_xy=(float(max(4.6, xmax - ox)), float(max(3.6, ymax - oy))),
        voxel=0.04,
        source=name,
        visuals=tuple(visuals),
    )
    if solid_tables:
        scene = add_solid_tables_to_scene(ep, scene)
    return ep, scene


def make_hosig_living_room_episode(
    ep_id: int,
    half: np.ndarray,
    *,
    goal_x: float = 3.85,
    goal_y: float = 0.0,
    z1: float | None = None,
    z2: float | None = None,
    mirror_y: bool = False,
    solid_tables: bool = True,
) -> tuple[dict, ObstacleScene]:
    """HOSIG Living Room (tightened): oak floor, sofa+coffee table lounge, staggered TV console, lamp & planter."""
    s = -1.0 if mirror_y else 1.0
    foot = _box_footprint_half(half)
    ep = _base_episode(
        ep_id,
        f"hosig_living_room_{ep_id:03d}",
        half,
        root_xy=(-0.78, 0.0),
        init_xy=(0.0, 0.0),
        goal_xy=(goal_x, s * goal_y),
        z1=z1,
        z2=z2,
    )
    ep["scene_type"] = "hosig_living_room"
    boxes: list[BoxObstacle] = []
    cylinders: list[CylinderObstacle] = []
    visuals: list[VisualGeom] = []

    add_room_shell(
        visuals,
        x_min=-1.45,
        x_max=max(4.85, goal_x + 0.95),
        y_min=-2.15,
        y_max=2.15,
        floor_material="mat_floor_oak",
        with_rug=True,
        rug_center=(1.85, 0.0),
        rug_half=(1.55, 1.05),
        rug_rgba=RGBA_RUG_BASE,
        back_wall_h=2.05,
        with_window=True,
        with_art=True,
        name="lr",
    )

    sofa_cy = s * 1.38
    coffee_cy = s * (0.28 + max(0.0, foot - 0.14))
    add_detailed_sofa(boxes, visuals, cx=1.40, cy=sofa_cy, hx=0.70, hy=0.35, back_side="+y" if s > 0 else "-y", name="lr_sofa")
    add_detailed_coffee_table(boxes, visuals, cx=1.40, cy=coffee_cy, hx=0.40, hy=0.22, height=0.43, name="lr_coffee")

    tv_cy = -s * (0.78 + foot)
    add_detailed_tv_console(boxes, visuals, cx=2.48, cy=tv_cy, hx=0.54, hy=0.21, height=0.52, screen_face="+y" if s > 0 else "-y", name="lr_tv")
    add_detailed_floor_lamp(cylinders, visuals, cx=2.45, cy=s * 1.56, radius=0.16, height=1.52, name="lr_lamp")
    add_detailed_potted_plant(cylinders, visuals, cx=0.72, cy=-s * 1.48, radius=0.19, height=0.88, name="lr_plant")

    return _build_scene(ep, name="hosig_living_room", boxes=boxes, cylinders=cylinders, hurdles=[], visuals=visuals, solid_tables=solid_tables)


def make_hosig_office_study_episode(
    ep_id: int,
    half: np.ndarray,
    *,
    goal_x: float = 3.80,
    goal_y: float = 0.15,
    z1: float | None = None,
    z2: float | None = None,
    mirror_y: bool = False,
    solid_tables: bool = True,
) -> tuple[dict, ObstacleScene]:
    """HOSIG Office Study (tightened): desk+swivel chair, opposite staggered bookcase, stool & planter."""
    s = -1.0 if mirror_y else 1.0
    foot = _box_footprint_half(half)
    ep = _base_episode(
        ep_id,
        f"hosig_office_study_{ep_id:03d}",
        half,
        root_xy=(-0.78, 0.0),
        init_xy=(0.0, 0.0),
        goal_xy=(goal_x, s * goal_y),
        z1=z1,
        z2=z2,
    )
    ep["scene_type"] = "hosig_office_study"
    boxes: list[BoxObstacle] = []
    cylinders: list[CylinderObstacle] = []
    visuals: list[VisualGeom] = []

    add_room_shell(
        visuals,
        x_min=-1.45,
        x_max=max(4.80, goal_x + 0.95),
        y_min=-2.15,
        y_max=2.15,
        floor_material="mat_floor_ash",
        with_rug=True,
        rug_center=(1.80, 0.0),
        rug_half=(1.40, 0.95),
        rug_rgba=(0.79, 0.81, 0.82, 1.0),
        back_wall_h=2.05,
        with_window=True,
        with_art=True,
        name="study",
    )

    desk_cy = s * (0.92 + 0.45 * foot)
    add_detailed_desk_and_chair(boxes, visuals, cx=1.38, cy=desk_cy, hx=0.33, hy=0.42, chair_dir=(0.0, s), name="study_desk")
    add_detailed_bench(boxes, visuals, cx=1.38, cy=s * (0.24 + 0.45 * foot), hx=0.28, hy=0.20, height=0.45, name="study_ottoman")

    shelf_h = 1.48 if s < 0 else 1.08
    shelf_cy = -s * (0.78 + foot)
    add_detailed_bookshelf(boxes, visuals, cx=2.40, cy=shelf_cy, hx=0.45, hy=0.22, height=shelf_h, face="+y" if s > 0 else "-y", name="study_shelf")
    add_detailed_potted_plant(cylinders, visuals, cx=0.72, cy=-s * 1.48, radius=0.18, height=0.84, name="study_plant")
    add_detailed_bar_stool(cylinders, visuals, cx=2.58, cy=s * 1.45, radius=0.17, height=0.52, name="study_stool")

    return _build_scene(ep, name="hosig_office_study", boxes=boxes, cylinders=cylinders, hurdles=[], visuals=visuals, solid_tables=solid_tables)


def make_hosig_kitchen_island_episode(
    ep_id: int,
    half: np.ndarray,
    *,
    goal_x: float = 3.95,
    goal_y: float = 0.0,
    z1: float | None = None,
    z2: float | None = None,
    mirror_y: bool = False,
    solid_tables: bool = True,
) -> tuple[dict, ObstacleScene]:
    """HOSIG Kitchen/Dining (tightened): central marble island, bar stools, pantry forming narrow side aisle."""
    s = -1.0 if mirror_y else 1.0
    foot = _box_footprint_half(half)
    ep = _base_episode(
        ep_id,
        f"hosig_kitchen_island_{ep_id:03d}",
        half,
        root_xy=(-0.78, 0.0),
        init_xy=(0.0, 0.0),
        goal_xy=(goal_x, s * goal_y),
        z1=z1,
        z2=z2,
    )
    ep["scene_type"] = "hosig_kitchen_island"
    boxes: list[BoxObstacle] = []
    cylinders: list[CylinderObstacle] = []
    visuals: list[VisualGeom] = []

    add_room_shell(
        visuals,
        x_min=-1.45,
        x_max=max(4.95, goal_x + 0.95),
        y_min=-2.25,
        y_max=2.25,
        floor_material="mat_floor_tile",
        with_rug=False,
        back_wall_h=2.05,
        with_window=True,
        with_art=False,
        name="kitchen",
    )

    isl_hy = 0.34
    isl_cy = s * 0.08
    add_detailed_kitchen_island(boxes, visuals, cx=1.88, cy=isl_cy, hx=0.58, hy=isl_hy, height=0.50, name="kitchen_island")
    add_detailed_bar_stool(cylinders, visuals, cx=1.60, cy=isl_cy - s * (isl_hy + 0.24), radius=0.16, height=0.48, name="bar_stool_1")
    add_detailed_bar_stool(cylinders, visuals, cx=2.16, cy=isl_cy - s * (isl_hy + 0.24), radius=0.16, height=0.48, name="bar_stool_2")

    aisle_y = s * (isl_hy + max(1.06, 2.0 * foot + 0.72) + 0.25)
    pantry_h = 1.62 if s > 0 else 0.92
    add_detailed_pantry(boxes, visuals, cx=1.68, cy=aisle_y, hx=0.45, hy=0.25, height=pantry_h, face="-y" if s > 0 else "+y", name="kitchen_pantry")
    add_detailed_bench(boxes, visuals, cx=2.92, cy=-s * 1.48, hx=0.46, hy=0.22, height=0.46, name="dining_bench")
    add_detailed_potted_plant(cylinders, visuals, cx=3.32, cy=s * 1.45, radius=0.18, height=0.86, name="kitchen_plant")

    return _build_scene(ep, name="hosig_kitchen_island", boxes=boxes, cylinders=cylinders, hurdles=[], visuals=visuals, solid_tables=solid_tables)


def make_hosig_doorway_threshold_episode(
    ep_id: int,
    half: np.ndarray,
    *,
    goal_x: float = 3.85,
    goal_y: float = 0.0,
    z1: float | None = None,
    z2: float | None = None,
    mirror_y: bool = False,
    solid_tables: bool = True,
) -> tuple[dict, ObstacleScene]:
    """HOSIG Narrow Doorway Transition: tight framed doorway + oak-brass threshold hurdle + side console."""
    s = -1.0 if mirror_y else 1.0
    foot = _box_footprint_half(half)
    door_w = max(0.96, 2.0 * foot + 0.62)
    door_cy = s * 0.42
    ep = _base_episode(
        ep_id,
        f"hosig_doorway_threshold_{ep_id:03d}",
        half,
        root_xy=(-0.78, 0.0),
        init_xy=(0.0, 0.0),
        goal_xy=(goal_x, -s * 0.16 if abs(goal_y) < 1e-6 else s * goal_y),
        z1=z1,
        z2=z2,
    )
    ep["scene_type"] = "hosig_doorway_threshold"
    boxes: list[BoxObstacle] = []
    cylinders: list[CylinderObstacle] = []
    hurdles: list[HurdleObstacle] = []
    visuals: list[VisualGeom] = []

    add_room_shell(
        visuals,
        x_min=-1.45,
        x_max=max(4.85, goal_x + 0.95),
        y_min=-2.25,
        y_max=2.25,
        floor_material="mat_floor_oak",
        with_rug=True,
        rug_center=(0.60, 0.0),
        rug_half=(0.85, 0.85),
        rug_rgba=RGBA_FABRIC_CREAM,
        back_wall_h=2.05,
        with_window=False,
        with_art=True,
        name="door_rm",
    )

    add_detailed_doorway(
        boxes,
        hurdles,
        visuals,
        wall_x=1.88,
        door_cy=door_cy,
        door_width=door_w,
        y_span=2.22,
        wall_h=0.46,
        with_threshold=True,
        threshold_h=0.10,
        name="room_door",
    )
    add_detailed_tv_console(boxes, visuals, cx=0.92, cy=-s * 1.38, hx=0.38, hy=0.22, height=0.68, screen_face="+y" if s < 0 else "-y", with_tv=False, name="entry_console")
    add_detailed_bench(boxes, visuals, cx=2.90, cy=s * 1.36, hx=0.40, hy=0.22, height=0.46, name="room2_bench")
    add_detailed_potted_plant(cylinders, visuals, cx=2.82, cy=-s * 1.38, radius=0.18, height=0.90, name="room2_plant")

    return _build_scene(ep, name="hosig_doorway_threshold", boxes=boxes, cylinders=cylinders, hurdles=hurdles, visuals=visuals, solid_tables=solid_tables)


def make_scenemi_bedroom_episode(
    ep_id: int,
    half: np.ndarray,
    *,
    goal_x: float = 3.95,
    goal_y: float = -0.20,
    z1: float | None = None,
    z2: float | None = None,
    mirror_y: bool = False,
    solid_tables: bool = True,
) -> tuple[dict, ObstacleScene]:
    """SceneMI TRUMANS Bedroom (tightened): platform bed, nightstand+lamp, opposite wardrobe & bench."""
    s = -1.0 if mirror_y else 1.0
    foot = _box_footprint_half(half)
    ep = _base_episode(
        ep_id,
        f"scenemi_bedroom_{ep_id:03d}",
        half,
        root_xy=(-0.78, 0.0),
        init_xy=(0.0, 0.0),
        goal_xy=(goal_x, s * goal_y),
        z1=z1,
        z2=z2,
    )
    ep["scene_type"] = "scenemi_bedroom"
    boxes: list[BoxObstacle] = []
    cylinders: list[CylinderObstacle] = []
    visuals: list[VisualGeom] = []

    add_room_shell(
        visuals,
        x_min=-1.45,
        x_max=max(4.95, goal_x + 0.95),
        y_min=-2.20,
        y_max=2.20,
        floor_material="mat_floor_ash",
        with_rug=True,
        rug_center=(1.75, s * 0.20),
        rug_half=(1.35, 1.05),
        rug_rgba=(0.86, 0.83, 0.78, 1.0),
        back_wall_h=2.05,
        with_window=True,
        with_art=True,
        name="bedrm",
    )

    bed_cy = s * (0.74 + 0.45 * foot)
    add_detailed_bed(boxes, visuals, cx=1.50, cy=bed_cy, hx=0.76, hy=0.54, head_side="+y" if s > 0 else "-y", name="bed")
    add_detailed_nightstand(boxes, visuals, cx=2.52, cy=bed_cy + s * 0.35, hx=0.21, hy=0.21, height=0.54, with_lamp=True, name="nightstand")

    ward_h = 1.62 if s < 0 else 0.95
    add_detailed_wardrobe(boxes, visuals, cx=2.55, cy=-s * (0.86 + foot), hx=0.46, hy=0.28, height=ward_h, face="+y" if s > 0 else "-y", name="wardrobe")
    add_detailed_bench(boxes, visuals, cx=1.42, cy=-s * 1.42, hx=0.42, hy=0.20, height=0.44, name="bed_bench")
    add_detailed_potted_plant(cylinders, visuals, cx=0.58, cy=-s * 1.42, radius=0.17, height=0.80, name="bed_plant")

    return _build_scene(ep, name="scenemi_bedroom", boxes=boxes, cylinders=cylinders, hurdles=[], visuals=visuals, solid_tables=solid_tables)


def make_scenemi_l_corridor_stepover_episode(
    ep_id: int,
    half: np.ndarray,
    *,
    goal_x: float = 3.20,
    goal_y: float = -1.48,
    z1: float | None = None,
    z2: float | None = None,
    mirror_y: bool = False,
    solid_tables: bool = True,
) -> tuple[dict, ObstacleScene]:
    """SceneMI L-Corridor + Step-Over: narrow 90-degree hallway with an oak-brass threshold inside the corridor."""
    s = -1.0 if mirror_y else 1.0
    foot = _box_footprint_half(half)
    hall_w = max(1.06, 2.0 * foot + 0.68)
    inner_edge_y = -s * max(0.08, 0.22 * foot)
    outer_edge_y = inner_edge_y + s * hall_w
    hall_cy = 0.5 * (inner_edge_y + outer_edge_y)

    ep = _base_episode(
        ep_id,
        f"scenemi_l_corridor_stepover_{ep_id:03d}",
        half,
        root_xy=(-0.78, 0.0),
        init_xy=(0.0, 0.0),
        goal_xy=(goal_x, s * goal_y),
        z1=z1,
        z2=z2,
    )
    ep["scene_type"] = "scenemi_l_corridor_stepover"
    boxes: list[BoxObstacle] = []
    cylinders: list[CylinderObstacle] = []
    hurdles: list[HurdleObstacle] = []
    visuals: list[VisualGeom] = []

    add_room_shell(
        visuals,
        x_min=-1.45,
        x_max=4.65,
        y_min=-2.45,
        y_max=2.25,
        floor_material="mat_floor_tile",
        with_rug=True,
        rug_center=(1.55, hall_cy),
        rug_half=(1.35, 0.40),
        rug_rgba=RGBA_FABRIC_SAGE,
        back_wall_h=2.05,
        with_window=False,
        with_art=True,
        name="lcorr",
    )

    block_cy = inner_edge_y - s * 0.72
    inner_h = 0.48
    add_detailed_wall(boxes, visuals, cx=1.55, cy=block_cy, hx=0.72, hy=0.72, height=inner_h, name="l_inner_wall")

    top_wall_y = outer_edge_y + s * 0.085
    top_wall_h = 0.48
    add_detailed_wall(boxes, visuals, cx=1.75, cy=top_wall_y, hx=2.15, hy=0.085, height=top_wall_h, name="l_outer_wall_top")
    add_detailed_wall(boxes, visuals, cx=4.00, cy=s * 0.05, hx=0.085, hy=1.60, height=0.50, name="l_outer_wall_right")

    # Oak-and-brass hallway threshold hurdle crossed along +X before the 90-degree corner turn.
    hurdles.append(
        HurdleObstacle(
            center=(1.75, hall_cy, 0.055),
            shape="box",
            radius_or_hx=0.055,
            half_y=0.5 * hall_w + 0.04,
            half_z=0.055,
            name="l_corridor_threshold",
            rgba=RGBA_WOOD_OAK,
        )
    )
    add_detailed_potted_plant(cylinders, visuals, cx=3.58, cy=hall_cy, radius=0.18, height=0.88, name="hall_plant")

    return _build_scene(ep, name="scenemi_l_corridor_stepover", boxes=boxes, cylinders=cylinders, hurdles=hurdles, visuals=visuals, solid_tables=solid_tables)


# Backward-compatible alias for earlier callers/tests.
make_scenemi_l_corridor_episode = make_scenemi_l_corridor_stepover_episode


def make_hosig_living_stepover_episode(
    ep_id: int,
    half: np.ndarray,
    *,
    goal_x: float = 4.25,
    goal_y: float = 0.0,
    z1: float | None = None,
    z2: float | None = None,
    mirror_y: bool = False,
    solid_tables: bool = True,
) -> tuple[dict, ObstacleScene]:
    """HOSIG Living + Stepover: tighter sofa-bookshelf gap followed by floor timber beam step-over."""
    s = -1.0 if mirror_y else 1.0
    foot = _box_footprint_half(half)
    ep = _base_episode(
        ep_id,
        f"hosig_living_stepover_{ep_id:03d}",
        half,
        root_xy=(-0.78, 0.0),
        init_xy=(0.0, 0.0),
        goal_xy=(goal_x, s * goal_y),
        z1=z1,
        z2=z2,
    )
    ep["scene_type"] = "hosig_living_stepover"
    boxes: list[BoxObstacle] = []
    cylinders: list[CylinderObstacle] = []
    hurdles: list[HurdleObstacle] = []
    visuals: list[VisualGeom] = []

    add_room_shell(
        visuals,
        x_min=-1.45,
        x_max=max(5.20, goal_x + 0.90),
        y_min=-2.15,
        y_max=2.15,
        floor_material="mat_floor_oak",
        with_rug=True,
        rug_center=(1.40, 0.0),
        rug_half=(1.15, 0.95),
        rug_rgba=RGBA_RUG_BASE,
        back_wall_h=2.05,
        with_window=True,
        with_art=True,
        name="lstep",
    )

    add_detailed_sofa(boxes, visuals, cx=1.38, cy=-s * (0.48 + 0.45 * foot), hx=0.58, hy=0.34, back_side="-y" if s > 0 else "+y", name="ls_sofa")
    shelf_h = 1.48 if s > 0 else 0.95
    add_detailed_bookshelf(boxes, visuals, cx=1.45, cy=s * (1.28 + 0.35 * foot), hx=0.46, hy=0.22, height=shelf_h, face="-y" if s > 0 else "+y", name="ls_shelf")
    add_detailed_floor_lamp(cylinders, visuals, cx=2.22, cy=s * 1.38, radius=0.17, height=1.48, name="ls_lamp")

    hurdles.append(
        HurdleObstacle(
            center=(3.05, 0.0, 0.08),
            shape="cylinder_y",
            radius_or_hx=0.055,
            half_y=1.10,
            half_z=0.08,
            name="living_cable_bar",
            rgba=RGBA_WOOD_OAK,
        )
    )
    _add_bar_stanchions(visuals, hurdles[-1], name="lstep_bar")
    return _build_scene(ep, name="hosig_living_stepover", boxes=boxes, cylinders=cylinders, hurdles=hurdles, visuals=visuals, solid_tables=solid_tables)


def make_scenemi_cluttered_studio_episode(
    ep_id: int,
    half: np.ndarray,
    *,
    goal_x: float = 4.65,
    goal_y: float = 0.0,
    z1: float | None = None,
    z2: float | None = None,
    mirror_y: bool = False,
    solid_tables: bool = True,
) -> tuple[dict, ObstacleScene]:
    """SceneMI Cluttered Studio (tightened): workbench+chair, staggered steel rack, and oak floor sill."""
    s = -1.0 if mirror_y else 1.0
    foot = _box_footprint_half(half)
    ep = _base_episode(
        ep_id,
        f"scenemi_cluttered_studio_{ep_id:03d}",
        half,
        root_xy=(-0.78, 0.0),
        init_xy=(0.0, 0.0),
        goal_xy=(goal_x, s * goal_y),
        z1=z1,
        z2=z2,
    )
    ep["scene_type"] = "scenemi_cluttered_studio"
    boxes: list[BoxObstacle] = []
    cylinders: list[CylinderObstacle] = []
    hurdles: list[HurdleObstacle] = []
    visuals: list[VisualGeom] = []

    add_room_shell(
        visuals,
        x_min=-1.45,
        x_max=max(5.55, goal_x + 0.90),
        y_min=-2.15,
        y_max=2.15,
        floor_material="mat_floor_concrete",
        with_rug=True,
        rug_center=(1.90, 0.0),
        rug_half=(1.35, 0.90),
        rug_rgba=(0.80, 0.78, 0.74, 1.0),
        back_wall_h=2.05,
        with_window=True,
        with_art=False,
        name="studio",
    )

    add_detailed_desk_and_chair(boxes, visuals, cx=1.22, cy=s * (0.86 + 0.35 * foot), hx=0.30, hy=0.40, chair_dir=(0.0, -s), name="studio_bench1")
    rack_h = 1.48 if s < 0 else 1.05
    add_detailed_studio_rack(boxes, visuals, cx=2.36, cy=-s * (0.82 + foot), hx=0.35, hy=0.40, height=rack_h, name="studio_rack")
    add_detailed_bar_stool(cylinders, visuals, cx=1.76, cy=-s * 1.42, radius=0.17, height=0.62, name="studio_stool1")
    add_detailed_potted_plant(cylinders, visuals, cx=2.88, cy=s * 1.42, radius=0.19, height=0.88, name="studio_plant")

    hurdles.append(
        HurdleObstacle(
            center=(3.50, 0.0, 0.06),
            shape="box",
            radius_or_hx=0.06,
            half_y=1.05,
            half_z=0.06,
            name="studio_floor_sill",
            rgba=RGBA_WOOD_OAK,
        )
    )
    return _build_scene(ep, name="scenemi_cluttered_studio", boxes=boxes, cylinders=cylinders, hurdles=hurdles, visuals=visuals, solid_tables=solid_tables)


def make_hosig_narrow_corridor_hurdle_episode(
    ep_id: int,
    half: np.ndarray,
    *,
    goal_x: float = 4.45,
    goal_y: float = 0.0,
    z1: float | None = None,
    z2: float | None = None,
    mirror_y: bool = False,
    solid_tables: bool = True,
) -> tuple[dict, ObstacleScene]:
    """HOSIG Narrow Corridor + Detour + Hurdle: console detour into a tight walled hallway with step-over bar."""
    s = -1.0 if mirror_y else 1.0
    foot = _box_footprint_half(half)
    hall_w = max(0.94, 2.0 * foot + 0.60)
    hall_cy = s * 0.44
    y_bot = hall_cy - 0.5 * hall_w
    y_top = hall_cy + 0.5 * hall_w

    ep = _base_episode(
        ep_id,
        f"hosig_narrow_corridor_hurdle_{ep_id:03d}",
        half,
        root_xy=(-0.78, 0.0),
        init_xy=(0.0, 0.0),
        goal_xy=(goal_x, s * goal_y),
        z1=z1,
        z2=z2,
    )
    ep["scene_type"] = "hosig_narrow_corridor_hurdle"
    boxes: list[BoxObstacle] = []
    cylinders: list[CylinderObstacle] = []
    hurdles: list[HurdleObstacle] = []
    visuals: list[VisualGeom] = []

    add_room_shell(
        visuals,
        x_min=-1.45,
        x_max=max(5.30, goal_x + 0.85),
        y_min=-2.15,
        y_max=2.15,
        floor_material="mat_floor_ash",
        with_rug=True,
        rug_center=(2.65, hall_cy),
        rug_half=(0.95, 0.45 * hall_w),
        rug_rgba=RGBA_FABRIC_CREAM,
        back_wall_h=2.05,
        with_window=True,
        with_art=True,
        name="ncorr",
    )

    # First obstacle forces lateral shift toward +s into the hallway entrance.
    add_detailed_tv_console(boxes, visuals, cx=1.18, cy=-s * 0.14, hx=0.34, hy=0.38, height=0.50, screen_face="-y" if s > 0 else "+y", with_tv=False, name="ncorr_entry_cab")
    add_detailed_potted_plant(cylinders, visuals, cx=1.22, cy=s * 1.48, radius=0.19, height=0.88, name="ncorr_plant")

    # Tight architectural corridor walls spanning x in [1.95, 3.45].
    wall_cx = 2.70
    wall_hx = 0.72
    top_h = 0.48
    bot_h = 0.48
    add_detailed_wall(boxes, visuals, cx=wall_cx, cy=y_top + 0.085, hx=wall_hx, hy=0.085, height=top_h, name="ncorr_wall_top")
    add_detailed_wall(boxes, visuals, cx=wall_cx, cy=y_bot - 0.085, hx=wall_hx, hy=0.085, height=bot_h, name="ncorr_wall_bot")

    # Hurdle directly inside the tight hallway!
    hurdles.append(
        HurdleObstacle(
            center=(wall_cx, hall_cy, 0.075),
            shape="cylinder_y",
            radius_or_hx=0.055,
            half_y=0.5 * hall_w + 0.02,
            half_z=0.075,
            name="ncorr_hurdle_bar",
            rgba=RGBA_WOOD_OAK,
        )
    )
    _add_bar_stanchions(visuals, hurdles[-1], name="ncorr_bar")

    return _build_scene(ep, name="hosig_narrow_corridor_hurdle", boxes=boxes, cylinders=cylinders, hurdles=hurdles, visuals=visuals, solid_tables=solid_tables)


def make_scenemi_narrow_s_hurdle_episode(
    ep_id: int,
    half: np.ndarray,
    *,
    goal_x: float = 4.75,
    goal_y: float = 0.0,
    z1: float | None = None,
    z2: float | None = None,
    mirror_y: bool = False,
    solid_tables: bool = True,
) -> tuple[dict, ObstacleScene]:
    """SceneMI Narrow S-Detour + Framed Threshold: tight staggered half-walls followed by narrow doorway hurdle."""
    s = -1.0 if mirror_y else 1.0
    foot = _box_footprint_half(half)
    gap_w = max(0.96, 2.0 * foot + 0.62)

    ep = _base_episode(
        ep_id,
        f"scenemi_narrow_s_hurdle_{ep_id:03d}",
        half,
        root_xy=(-0.78, 0.0),
        init_xy=(0.0, 0.0),
        goal_xy=(goal_x, s * goal_y),
        z1=z1,
        z2=z2,
    )
    ep["scene_type"] = "scenemi_narrow_s_hurdle"
    boxes: list[BoxObstacle] = []
    cylinders: list[CylinderObstacle] = []
    hurdles: list[HurdleObstacle] = []
    visuals: list[VisualGeom] = []

    add_room_shell(
        visuals,
        x_min=-1.45,
        x_max=max(5.55, goal_x + 0.85),
        y_min=-2.25,
        y_max=2.25,
        floor_material="mat_floor_oak",
        with_rug=True,
        rug_center=(1.85, 0.0),
        rug_half=(1.25, 0.90),
        rug_rgba=RGBA_RUG_BASE,
        back_wall_h=2.05,
        with_window=True,
        with_art=True,
        name="nsh",
    )

    # Baffle 1 at x=1.18 blocks [-1.85*s, +0.06*s], leaving narrow opening on +s side bounded by bench at +s*(0.06+gap_w+0.25).
    b1_cy = -s * 0.90
    add_detailed_wall(boxes, visuals, cx=1.18, cy=b1_cy, hx=0.10, hy=0.96, height=0.48, name="nsh_baffle1")
    add_detailed_bench(boxes, visuals, cx=1.18, cy=s * (0.06 + gap_w + 0.24), hx=0.38, hy=0.20, height=0.48, name="nsh_bench1")

    # Baffle 2 at x=2.36 blocks [+1.85*s, -0.06*s], forcing tight reverse S-turn past -s side.
    b2_cy = s * 0.90
    add_detailed_wall(boxes, visuals, cx=2.36, cy=b2_cy, hx=0.10, hy=0.96, height=0.48, name="nsh_baffle2")
    add_detailed_potted_plant(cylinders, visuals, cx=2.36, cy=-s * (0.06 + gap_w + 0.22), radius=0.19, height=0.88, name="nsh_plant2")

    # Narrow doorway + oak-brass threshold hurdle at x=3.42 before reaching goal table.
    door_w = max(0.96, 2.0 * foot + 0.62)
    add_detailed_doorway(
        boxes,
        hurdles,
        visuals,
        wall_x=3.42,
        door_cy=-s * 0.16,
        door_width=door_w,
        y_span=2.15,
        wall_h=0.46,
        with_threshold=True,
        threshold_h=0.095,
        name="nsh_door",
    )

    return _build_scene(ep, name="scenemi_narrow_s_hurdle", boxes=boxes, cylinders=cylinders, hurdles=hurdles, visuals=visuals, solid_tables=solid_tables)


def sample_indoor_multisize_candidate(
    rng: np.random.Generator,
    category: str,
    draw_idx: int,
    *,
    solid_tables: bool = True,
) -> tuple[dict, ObstacleScene, str]:
    """Sample one multi-size (<= 40 cm) V3 indoor narrow-corridor/detour/step-over or anchor episode."""
    half = sample_box_half_upto_40cm(rng)
    z1, z2 = _sample_table_box_centers(rng, half)
    mirror = bool(draw_idx % 2 == 1)
    foot = _box_footprint_half(half)

    if category == "hosig_living_room":
        ep, scene = make_hosig_living_room_episode(
            draw_idx, half, goal_x=float(rng.uniform(3.60, 4.10)), goal_y=float(rng.uniform(-0.20, 0.20)),
            z1=z1, z2=z2, mirror_y=mirror, solid_tables=solid_tables,
        )
    elif category == "hosig_office_study":
        ep, scene = make_hosig_office_study_episode(
            draw_idx, half, goal_x=float(rng.uniform(3.55, 4.00)), goal_y=float(rng.uniform(0.05, 0.28)),
            z1=z1, z2=z2, mirror_y=mirror, solid_tables=solid_tables,
        )
    elif category == "hosig_kitchen_island":
        ep, scene = make_hosig_kitchen_island_episode(
            draw_idx, half, goal_x=float(rng.uniform(3.70, 4.15)), goal_y=float(rng.uniform(-0.18, 0.18)),
            z1=z1, z2=z2, mirror_y=mirror, solid_tables=solid_tables,
        )
    elif category == "hosig_doorway_threshold":
        ep, scene = make_hosig_doorway_threshold_episode(
            draw_idx, half, goal_x=float(rng.uniform(3.65, 4.10)), goal_y=float(rng.uniform(-0.18, 0.15)),
            z1=z1, z2=z2, mirror_y=mirror, solid_tables=solid_tables,
        )
    elif category == "scenemi_bedroom":
        ep, scene = make_scenemi_bedroom_episode(
            draw_idx, half, goal_x=float(rng.uniform(3.75, 4.20)), goal_y=float(rng.uniform(-0.28, -0.05)),
            z1=z1, z2=z2, mirror_y=mirror, solid_tables=solid_tables,
        )
    elif category in ("scenemi_l_corridor_stepover", "scenemi_l_corridor"):
        ep, scene = make_scenemi_l_corridor_stepover_episode(
            draw_idx, half, goal_x=float(rng.uniform(2.95, 3.35)), goal_y=float(rng.uniform(-1.60, -1.28)),
            z1=z1, z2=z2, mirror_y=mirror, solid_tables=solid_tables,
        )
    elif category == "hosig_living_stepover":
        ep, scene = make_hosig_living_stepover_episode(
            draw_idx, half, goal_x=float(rng.uniform(4.10, 4.50)), goal_y=float(rng.uniform(-0.18, 0.18)),
            z1=z1, z2=z2, mirror_y=mirror, solid_tables=solid_tables,
        )
    elif category == "scenemi_cluttered_studio":
        ep, scene = make_scenemi_cluttered_studio_episode(
            draw_idx, half, goal_x=float(rng.uniform(4.45, 4.90)), goal_y=float(rng.uniform(-0.18, 0.18)),
            z1=z1, z2=z2, mirror_y=mirror, solid_tables=solid_tables,
        )
    elif category == "hosig_narrow_corridor_hurdle":
        ep, scene = make_hosig_narrow_corridor_hurdle_episode(
            draw_idx, half, goal_x=float(rng.uniform(4.25, 4.70)), goal_y=float(rng.uniform(-0.18, 0.18)),
            z1=z1, z2=z2, mirror_y=mirror, solid_tables=solid_tables,
        )
    elif category == "scenemi_narrow_s_hurdle":
        ep, scene = make_scenemi_narrow_s_hurdle_episode(
            draw_idx, half, goal_x=float(rng.uniform(4.55, 5.00)), goal_y=float(rng.uniform(-0.18, 0.18)),
            z1=z1, z2=z2, mirror_y=mirror, solid_tables=solid_tables,
        )
    elif category in ANCHOR_CATEGORIES:
        if category == "cat_hurdle_multi":
            variant = ("hurdle0", "hurdle1", "hurdle2", "floor_bar")[draw_idx % 4]
            hx = float(rng.uniform(1.55, 1.90))
            gx = float(hx + rng.uniform(1.35, 1.75))
            ep, scene = make_cat_hurdle_episode(
                draw_idx, half, variant=variant, hurdle_x=hx, goal_x=gx, goal_y=0.0, z1=z1, z2=z2
            )
        else:  # straight_multisize
            gx = float(rng.uniform(2.20, 3.00))
            gy = float(rng.uniform(-0.38, 0.38))
            ep = _base_episode(
                draw_idx, f"straight_multisize_{draw_idx:03d}", half,
                root_xy=(-0.78, 0.0), init_xy=(0.0, 0.0), goal_xy=(gx, gy), z1=z1, z2=z2,
            )
            ep["scene_type"] = "straight_multisize"
            scene = ObstacleScene(
                name="straight_multisize", boxes=(), cylinders=(),
                grid_origin_xy=(-1.60, -1.60), grid_size_xy=(max(4.60, gx + 2.40), 3.20),
                voxel=0.04, source="empty",
            )
        vis: list[VisualGeom] = []
        add_anchor_studio_backdrop(ep, scene, vis, name=category)
        clear_boxes = tuple(replace(b, rgba=(0.0, 0.0, 0.0, 0.0)) for b in scene.boxes)
        clear_hurdles = tuple(replace(h, rgba=(0.0, 0.0, 0.0, 0.0)) for h in scene.hurdles)
        scene = replace(scene, boxes=clear_boxes, hurdles=clear_hurdles, visuals=tuple(vis))
        if solid_tables:
            scene = add_solid_tables_to_scene(ep, scene)
    else:
        raise ValueError(f"Unknown indoor/multisize category {category!r}")

    clear_r = max(0.76, foot + 0.58)
    for _ in range(25):
        rx = float(rng.uniform(-1.08, -0.70))
        ry = float(rng.uniform(-0.20, 0.20))
        if math.hypot(rx, ry) >= clear_r and float(exact_point_sdf_2d(scene, np.array([rx, ry]), include_tables=solid_tables)) >= 0.36:
            ryaw = float(rng.uniform(-0.38, 0.38))
            ep["root_pos"] = [rx, ry, DEFAULT_PELVIS_INIT_Z]
            ep["root_quat"] = [float(math.cos(0.5 * ryaw)), 0.0, 0.0, float(math.sin(0.5 * ryaw))]
            break

    sz_tag = f"{int(round(200 * half[0]))}x{int(round(200 * half[1]))}x{int(round(200 * half[2]))}"
    ep["label"] = f"v8_indoor_{category}_{sz_tag}_{draw_idx:04d}"
    return ep, scene, category
