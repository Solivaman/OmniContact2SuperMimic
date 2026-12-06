"""Obstacle representations, exact 2D clearances, CAT asset reuse, and MuJoCo injection for V8."""
from dataclasses import dataclass, replace
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from .sim import apply_solid_tables_xml


DEFAULT_PELVIS_INIT_Z = 0.778


@dataclass(frozen=True)
class BoxObstacle:
    """Static axis-aligned 3D box obstacle in world coordinates (metres)."""

    center: tuple[float, float, float]
    half: tuple[float, float, float]
    name: str = "obs"
    rgba: tuple[float, float, float, float] = (0.35, 0.45, 0.65, 0.9)


@dataclass(frozen=True)
class CylinderObstacle:
    """Static upright cylinder obstacle in world coordinates (metres)."""

    center: tuple[float, float, float]
    radius: float
    half_height: float
    name: str = "obs_cyl"
    rgba: tuple[float, float, float, float] = (0.35, 0.45, 0.65, 0.9)


@dataclass(frozen=True)
class HurdleObstacle:
    """Static low ground obstacle (CAT horizontal Y-cylinder hurdle or floor box bar) to step over."""

    center: tuple[float, float, float]
    shape: str  # "cylinder_y" or "box"
    radius_or_hx: float
    half_y: float
    half_z: float
    name: str = "cat_hurdle"
    rgba: tuple[float, float, float, float] = (0.78, 0.42, 0.18, 0.95)

    @property
    def x_span(self) -> tuple[float, float]:
        return (self.center[0] - self.radius_or_hx, self.center[0] + self.radius_or_hx)

    @property
    def z_top(self) -> float:
        return self.center[2] + self.half_z


@dataclass(frozen=True)
class VisualGeom:
    """Visual-only static geometry overlay (contype=0, conaffinity=0)."""

    shape: str  # "box", "cylinder", or "sphere"
    center: tuple[float, float, float]
    size: tuple[float, ...]
    rgba: tuple[float, float, float, float] = (0.7, 0.7, 0.7, 1.0)
    quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    name: str = "vis"
    material: str | None = None


@dataclass(frozen=True)
class ObstacleScene:
    """Collection of static obstacles with 2D/3D planning grid metadata."""

    name: str
    boxes: tuple[BoxObstacle, ...]
    cylinders: tuple[CylinderObstacle, ...]
    grid_origin_xy: tuple[float, float]
    grid_size_xy: tuple[float, float]
    voxel: float = 0.04
    source: str = "analytic"
    hurdles: tuple[HurdleObstacle, ...] = ()
    tables: tuple[BoxObstacle, ...] = ()
    visuals: tuple[VisualGeom, ...] = ()


def _aabb_point_sdf_2d(pts_xy: np.ndarray, center_xy: np.ndarray, half_xy: np.ndarray) -> np.ndarray:
    d = np.abs(pts_xy - center_xy) - half_xy
    outside = np.linalg.norm(np.maximum(d, 0.0), axis=-1)
    inside = np.minimum(np.maximum(d[..., 0], d[..., 1]), 0.0)
    return outside + inside


def exact_point_sdf_2d(
    scene: ObstacleScene,
    pts_xy: np.ndarray,
    *,
    include_tables: bool = False,
) -> np.ndarray:
    """Exact 2D signed distance from pts_xy (..., 2) to all obstacles in scene."""
    pts = np.asarray(pts_xy, dtype=np.float64)
    shape = pts.shape[:-1]
    flat = pts.reshape(-1, 2)
    sdf = np.full(len(flat), np.inf, dtype=np.float64)
    for box in scene.boxes:
        c = np.asarray(box.center[:2], dtype=np.float64)
        h = np.asarray(box.half[:2], dtype=np.float64)
        sdf = np.minimum(sdf, _aabb_point_sdf_2d(flat, c, h))
    for cyl in scene.cylinders:
        c = np.asarray(cyl.center[:2], dtype=np.float64)
        d = np.linalg.norm(flat - c, axis=-1) - float(cyl.radius)
        sdf = np.minimum(sdf, d)
    if include_tables:
        for tbl in scene.tables:
            c = np.asarray(tbl.center[:2], dtype=np.float64)
            h = np.asarray(tbl.half[:2], dtype=np.float64)
            sdf = np.minimum(sdf, _aabb_point_sdf_2d(flat, c, h))
    return sdf.reshape(shape)


def exact_hurdle_sdf_3d(hurdles: tuple[HurdleObstacle, ...], pts_xyz: np.ndarray) -> np.ndarray:
    """Exact 3D signed distance from pts_xyz (..., 3) to all low HurdleObstacles."""
    pts = np.asarray(pts_xyz, dtype=np.float64)
    shape = pts.shape[:-1]
    flat = pts.reshape(-1, 3)
    sdf = np.full(len(flat), np.inf, dtype=np.float64)
    for h in hurdles:
        if h.shape == "cylinder_y":
            d_xz = np.hypot(flat[:, 0] - h.center[0], flat[:, 2] - h.center[2]) - float(h.radius_or_hx)
            d_y = np.abs(flat[:, 1] - h.center[1]) - float(h.half_y)
            outside = np.hypot(np.maximum(d_xz, 0.0), np.maximum(d_y, 0.0))
            inside = np.minimum(np.maximum(d_xz, d_y), 0.0)
            d = outside + inside
        elif h.shape == "box":
            half = np.array([h.radius_or_hx, h.half_y, h.half_z], dtype=np.float64)
            delta = np.abs(flat - np.asarray(h.center, dtype=np.float64)) - half
            d = np.linalg.norm(np.maximum(delta, 0.0), axis=-1) + np.minimum(np.max(delta, axis=-1), 0.0)
        else:
            raise ValueError(f"Unknown HurdleObstacle shape {h.shape!r}")
        sdf = np.minimum(sdf, d)
    return sdf.reshape(shape)


def _obb_vs_aabb_sdf_2d(
    obb_center: np.ndarray,
    obb_rot: np.ndarray,
    obb_half: np.ndarray,
    aabb_center: np.ndarray,
    aabb_half: np.ndarray,
) -> float:
    """Exact 2D signed separation between an oriented rectangle (OBB) and an axis-aligned rectangle (AABB)."""
    delta = obb_center - aabb_center
    u0, u1 = obb_rot[:, 0], obb_rot[:, 1]
    hx, hy = float(obb_half[0]), float(obb_half[1])
    ax, ay = float(aabb_half[0]), float(aabb_half[1])

    # Separating Axis Theorem across the 4 edge-normal axes: e_x, e_y, u0, u1.
    axes = (
        (np.array([1.0, 0.0]), ax, hx * abs(u0[0]) + hy * abs(u1[0])),
        (np.array([0.0, 1.0]), ay, hx * abs(u0[1]) + hy * abs(u1[1])),
        (u0, ax * abs(u0[0]) + ay * abs(u0[1]), hx),
        (u1, ax * abs(u1[0]) + ay * abs(u1[1]), hy),
    )
    min_penetration = np.inf
    separated = False
    for axis, r_aabb, r_obb in axes:
        dist = abs(float(np.dot(delta, axis)))
        overlap = (r_aabb + r_obb) - dist
        if overlap < 0.0:
            separated = True
            break
        if overlap < min_penetration:
            min_penetration = overlap

    if not separated:
        return -float(min_penetration)

    # Separated convex polygons: minimum distance is attained at a vertex of one against the other.
    signs = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]], dtype=np.float64)
    obb_verts = obb_center + (signs * obb_half) @ obb_rot.T
    aabb_verts = aabb_center + signs * aabb_half

    d_obb_to_aabb = float(_aabb_point_sdf_2d(obb_verts, aabb_center, aabb_half).min())
    aabb_in_obb = (aabb_verts - obb_center) @ obb_rot
    d_aabb_to_obb = float(_aabb_point_sdf_2d(aabb_in_obb, np.zeros(2), obb_half).min())
    return min(d_obb_to_aabb, d_aabb_to_obb)


def exact_obb_clearance_2d(
    scene: ObstacleScene,
    center_xy: np.ndarray,
    yaw: float,
    half_xy: np.ndarray,
    *,
    include_tables: bool = False,
    box_bottom_z: float | None = None,
) -> float:
    """Exact 2D signed separation between a rotated rectangle (box footprint) and scene obstacles."""
    c = np.asarray(center_xy, dtype=np.float64).reshape(2)
    h = np.asarray(half_xy, dtype=np.float64).reshape(2)
    cy, sy = float(np.cos(yaw)), float(np.sin(yaw))
    rot = np.array([[cy, -sy], [sy, cy]], dtype=np.float64)

    best = np.inf
    for box in scene.boxes:
        d = _obb_vs_aabb_sdf_2d(
            c, rot, h,
            np.asarray(box.center[:2], dtype=np.float64),
            np.asarray(box.half[:2], dtype=np.float64),
        )
        if d < best:
            best = d
    for cyl in scene.cylinders:
        local_c = rot.T @ (np.asarray(cyl.center[:2], dtype=np.float64) - c)
        d = float(_aabb_point_sdf_2d(local_c, np.zeros(2), h)) - float(cyl.radius)
        if d < best:
            best = d
    if include_tables:
        for tbl in scene.tables:
            tbl_top = float(tbl.center[2] + tbl.half[2])
            if box_bottom_z is not None and float(box_bottom_z) > tbl_top + 0.05:
                continue
            d = _obb_vs_aabb_sdf_2d(
                c, rot, h,
                np.asarray(tbl.center[:2], dtype=np.float64),
                np.asarray(tbl.half[:2], dtype=np.float64),
            )
            if d < best:
                best = d
    return float(best)


def grid_axes_2d(scene: ObstacleScene) -> tuple[np.ndarray, np.ndarray]:
    """Return 1D cell-center coordinate arrays (xv, yv) for the scene's 2D planning grid."""
    vox = float(scene.voxel)
    nx = max(2, int(round(scene.grid_size_xy[0] / vox)))
    ny = max(2, int(round(scene.grid_size_xy[1] / vox)))
    ox, oy = scene.grid_origin_xy
    xv = ox + (np.arange(nx, dtype=np.float64) + 0.5) * vox
    yv = oy + (np.arange(ny, dtype=np.float64) + 0.5) * vox
    return xv, yv


def rasterize_2d(
    scene: ObstacleScene,
    *,
    z_min: float = 0.05,
    z_max: float = 1.60,
    include_tables: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize scene obstacles overlapping [z_min, z_max] onto a 2D boolean grid (Nx, Ny)."""
    xv, yv = grid_axes_2d(scene)
    xx, yy = np.meshgrid(xv, yv, indexing="ij")
    occ = np.zeros(xx.shape, dtype=bool)
    boxes_iter = scene.boxes + scene.tables if include_tables else scene.boxes
    for box in boxes_iter:
        bz_lo, bz_hi = box.center[2] - box.half[2], box.center[2] + box.half[2]
        if bz_hi < z_min or bz_lo > z_max:
            continue
        occ |= (
            (xx >= box.center[0] - box.half[0]) & (xx <= box.center[0] + box.half[0]) &
            (yy >= box.center[1] - box.half[1]) & (yy <= box.center[1] + box.half[1])
        )
    for cyl in scene.cylinders:
        cz_lo, cz_hi = cyl.center[2] - cyl.half_height, cyl.center[2] + cyl.half_height
        if cz_hi < z_min or cz_lo > z_max:
            continue
        occ |= ((xx - cyl.center[0]) ** 2 + (yy - cyl.center[1]) ** 2) <= (cyl.radius ** 2)
    return xv, yv, occ


def add_solid_tables_to_scene(
    ep: dict,
    scene: ObstacleScene,
    *,
    half_xy: tuple[float, float] = (0.20, 0.20),
) -> ObstacleScene:
    """Attach solid pickup/place pedestals (z=0..top) to scene and expand grid if needed."""
    hx, hy = float(half_xy[0]), float(half_xy[1])
    t1_p = ep["table1_pos"]
    t2_p = ep["table2_pos"]
    t1_top = float(t1_p[2]) + 0.01
    t2_top = float(t2_p[2]) + 0.01
    t1 = BoxObstacle(
        center=(float(t1_p[0]), float(t1_p[1]), 0.5 * t1_top),
        half=(hx, hy, 0.5 * t1_top),
        name="solid_table1",
        rgba=(0.7, 0.0, 0.0, 1.0),
    )
    t2 = BoxObstacle(
        center=(float(t2_p[0]), float(t2_p[1]), 0.5 * t2_top),
        half=(hx, hy, 0.5 * t2_top),
        name="solid_table2",
        rgba=(0.0, 0.7, 0.0, 1.0),
    )
    ox, oy = scene.grid_origin_xy
    lx, ly = scene.grid_size_xy
    margin = 1.20
    rx0, ry0 = float(ep["root_pos"][0]), float(ep["root_pos"][1])
    min_x = min(ox, t1.center[0] - hx - margin, t2.center[0] - hx - margin, rx0 - margin)
    min_y = min(oy, t1.center[1] - hy - margin, t2.center[1] - hy - margin, ry0 - margin)
    max_x = max(ox + lx, t1.center[0] + hx + margin, t2.center[0] + hx + margin, rx0 + margin)
    max_y = max(oy + ly, t1.center[1] + hy + margin, t2.center[1] + hy + margin, ry0 + margin)
    return replace(
        scene,
        tables=(t1, t2),
        grid_origin_xy=(min_x, min_y),
        grid_size_xy=(max_x - min_x, max_y - min_y),
    )


def _merge_mask_to_boxes(
    occ_2d: np.ndarray,
    xv: np.ndarray,
    yv: np.ndarray,
    voxel: float,
    *,
    z_lo: float = 0.0,
    z_hi: float = 1.20,
    prefix: str = "cat_obs",
) -> tuple[BoxObstacle, ...]:
    """Greedy maximal-rectangle decomposition of a 2D bool grid into disjoint BoxObstacles."""
    rem = np.asarray(occ_2d, dtype=bool).copy()
    nx, ny = rem.shape
    zc = 0.5 * (float(z_lo) + float(z_hi))
    zh = 0.5 * (float(z_hi) - float(z_lo))
    boxes: list[BoxObstacle] = []
    idx = 0
    for i in range(nx):
        for j in range(ny):
            if not rem[i, j]:
                continue
            # Expand along y first, then extend maximal contiguous x rows of the same y span.
            j_end = j + 1
            while j_end < ny and rem[i, j_end]:
                j_end += 1
            i_end = i + 1
            while i_end < nx and rem[i_end, j:j_end].all():
                i_end += 1
            rem[i:i_end, j:j_end] = False
            x0 = float(xv[i]) - 0.5 * voxel
            x1 = float(xv[i_end - 1]) + 0.5 * voxel
            y0 = float(yv[j]) - 0.5 * voxel
            y1 = float(yv[j_end - 1]) + 0.5 * voxel
            boxes.append(
                BoxObstacle(
                    center=(0.5 * (x0 + x1), 0.5 * (y0 + y1), zc),
                    half=(0.5 * (x1 - x0), 0.5 * (y1 - y0), zh),
                    name=f"{prefix}_{idx}",
                )
            )
            idx += 1
    return tuple(boxes)


def load_cat_obs_npy(
    path: Path,
    *,
    origin_xy: tuple[float, float] = (-0.5, -1.0),
    voxel: float = 0.04,
    z_min: float = 0.05,
    z_max: float = 1.60,
    offset_xy: tuple[float, float] = (0.0, 0.0),
    z_hi: float = 1.20,
    name: str | None = None,
    margin_m: float = 1.20,
) -> ObstacleScene:
    """Load a Click-and-Traverse obs.npy (Nx, Ny, Nz) voxel grid as merged MuJoCo boxes."""
    arr = np.load(Path(path), allow_pickle=False)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D CAT obs.npy array, got shape {arr.shape}")
    nx, ny, nz = arr.shape
    k0 = max(0, int(np.floor(z_min / voxel)))
    k1 = min(nz, int(np.ceil(z_max / voxel)))
    if k1 <= k0:
        occ_2d = np.zeros((nx, ny), dtype=bool)
    else:
        occ_2d = (arr[:, :, k0:k1] > 0).any(axis=2)

    ox = float(origin_xy[0]) + float(offset_xy[0])
    oy = float(origin_xy[1]) + float(offset_xy[1])
    xv = ox + (np.arange(nx, dtype=np.float64) + 0.5) * voxel
    yv = oy + (np.arange(ny, dtype=np.float64) + 0.5) * voxel
    boxes = _merge_mask_to_boxes(occ_2d, xv, yv, voxel, z_lo=0.0, z_hi=z_hi, prefix="cat_npy")
    return ObstacleScene(
        name=name or Path(path).parent.name or "cat_npy",
        boxes=boxes,
        cylinders=(),
        grid_origin_xy=(ox - margin_m, oy - margin_m),
        grid_size_xy=(nx * voxel + 2.0 * margin_m, ny * voxel + 2.0 * margin_m),
        voxel=voxel,
        source="cat_obs_npy",
    )


def _base_episode(
    ep_id: int,
    label: str,
    half: np.ndarray,
    root_xy: tuple[float, float],
    init_xy: tuple[float, float],
    goal_xy: tuple[float, float],
    *,
    root_yaw: float = 0.0,
    z1: float | None = None,
    z2: float | None = None,
) -> dict:
    half_arr = np.asarray(half, dtype=np.float32).reshape(3)
    iz = float(half_arr[2]) + 0.45 if z1 is None else float(z1)
    gz = float(half_arr[2]) + 0.45 if z2 is None else float(z2)
    init_pos = [float(init_xy[0]), float(init_xy[1]), iz]
    goal_pos = [float(goal_xy[0]), float(goal_xy[1]), gz]
    hy = 0.5 * float(root_yaw)
    return {
        "ep_id": int(ep_id),
        "label": str(label),
        "half": half_arr.astype(float).tolist(),
        "init_pos": init_pos,
        "init_quat": [1.0, 0.0, 0.0, 0.0],
        "goal_pos": goal_pos,
        "root_pos": [float(root_xy[0]), float(root_xy[1]), DEFAULT_PELVIS_INIT_Z],
        "root_quat": [float(np.cos(hy)), 0.0, 0.0, float(np.sin(hy))],
        "robot_joint_pos_mj": None,
        "table1_pos": [init_pos[0], init_pos[1], iz - float(half_arr[2]) - 0.01],
        "table2_pos": [goal_pos[0], goal_pos[1], gz - float(half_arr[2]) - 0.01],
    }


def make_table_corner_episode(
    ep_id: int,
    half: np.ndarray,
    *,
    corner_x: float = 0.65,
    corner_y: float = -0.32,
    obs_len_x: float = 1.15,
    obs_len_y: float = 1.25,
    goal_offset: tuple[float, float] = (2.35, -1.25),
    obs_h: float = 0.65,
    z1: float | None = None,
    z2: float | None = None,
    mirror_y: bool = False,
) -> tuple[dict, ObstacleScene]:
    """90-degree table-corner detour: straight path cuts the corner and early turning sweeps box corners."""
    sign = -1.0 if mirror_y else 1.0
    cy = sign * float(corner_y)
    gy = sign * float(goal_offset[1])
    ep = _base_episode(
        ep_id,
        f"table_corner_{ep_id:03d}",
        half,
        root_xy=(-0.75, 0.0),
        init_xy=(0.0, 0.0),
        goal_xy=(float(goal_offset[0]), gy),
        z1=z1,
        z2=z2,
    )
    y0, y1 = (cy, cy + obs_len_y) if mirror_y else (cy - obs_len_y, cy)
    box = BoxObstacle(
        center=(corner_x + 0.5 * obs_len_x, 0.5 * (y0 + y1), 0.5 * obs_h),
        half=(0.5 * obs_len_x, 0.5 * obs_len_y, 0.5 * obs_h),
        name="table_corner_block",
        rgba=(0.55, 0.38, 0.24, 0.92),
    )
    ox = min(-1.60, corner_x - 1.2)
    oy = min(-1.40, gy - 0.90, y0 - 0.90)
    x_max = max(float(goal_offset[0]), corner_x + obs_len_x) + 1.10
    y_max = max(1.40, gy + 0.90, y1 + 0.90)
    scene = ObstacleScene(
        name="table_corner",
        boxes=(box,),
        cylinders=(),
        grid_origin_xy=(ox, oy),
        grid_size_xy=(x_max - ox, y_max - oy),
        voxel=0.04,
        source="table_corner",
    )
    return ep, scene


def make_cat_side4_episode(
    ep_id: int,
    half: np.ndarray,
    *,
    pillar_x: float = 1.35,
    pillar_y: float = 0.0,
    pillar_r: float = 0.24,
    goal_x: float = 2.85,
    goal_y: float = 0.0,
    obs_h: float = 0.65,
    z1: float | None = None,
    z2: float | None = None,
) -> tuple[dict, ObstacleScene]:
    """CAT typical_obstacle.obs_side4 central pillar obstacle placed directly along carry line."""
    ep = _base_episode(
        ep_id,
        f"cat_side4_{ep_id:03d}",
        half,
        root_xy=(-0.75, 0.0),
        init_xy=(0.0, 0.0),
        goal_xy=(goal_x, goal_y),
        z1=z1,
        z2=z2,
    )
    cyl = CylinderObstacle(
        center=(pillar_x, pillar_y, 0.5 * obs_h),
        radius=float(pillar_r),
        half_height=0.5 * obs_h,
        name="cat_side4_pillar",
        rgba=(0.30, 0.52, 0.68, 0.92),
    )
    oy = min(-1.60, pillar_y - pillar_r - 1.2)
    y_max = max(1.60, pillar_y + pillar_r + 1.2)
    scene = ObstacleScene(
        name="cat_side4",
        boxes=(),
        cylinders=(cyl,),
        grid_origin_xy=(-1.60, oy),
        grid_size_xy=(max(4.60, goal_x + 1.60 + 1.20), y_max - oy),
        voxel=0.04,
        source="cat_typical_side4",
    )
    return ep, scene


def make_cat_side2_episode(
    ep_id: int,
    half: np.ndarray,
    *,
    wall1_x: float = 1.00,
    wall2_x: float = 2.25,
    overlap_y: float = 0.08,
    obs_h: float = 0.65,
    goal_x: float = 3.45,
    goal_y: float = 0.0,
    z1: float | None = None,
    z2: float | None = None,
    mirror_y: bool = False,
) -> tuple[dict, ObstacleScene]:
    """CAT typical_obstacle.obs_side2 staggered baffle walls widened for box-carrying clearance."""
    gy = -float(goal_y) if mirror_y else float(goal_y)
    ep = _base_episode(
        ep_id,
        f"cat_side2_{ep_id:03d}",
        half,
        root_xy=(-0.75, 0.0),
        init_xy=(0.0, 0.0),
        goal_xy=(goal_x, gy),
        z1=z1,
        z2=z2,
    )
    # Wall 1 blocks y in [-1.65, +overlap_y], forcing a detour around +y (mirrored if mirror_y=True).
    # Wall 2 blocks y in [-overlap_y, +1.65], forcing an S-curve back toward 0.
    if mirror_y:
        w1_y0, w1_y1 = -float(overlap_y), 1.65
        w2_y0, w2_y1 = -1.65, float(overlap_y)
    else:
        w1_y0, w1_y1 = -1.65, float(overlap_y)
        w2_y0, w2_y1 = -float(overlap_y), 1.65
    b1 = BoxObstacle(
        center=(wall1_x, 0.5 * (w1_y0 + w1_y1), 0.5 * obs_h),
        half=(0.14, 0.5 * (w1_y1 - w1_y0), 0.5 * obs_h),
        name="cat_side2_wall1",
        rgba=(0.42, 0.45, 0.65, 0.92),
    )
    b2 = BoxObstacle(
        center=(wall2_x, 0.5 * (w2_y0 + w2_y1), 0.5 * obs_h),
        half=(0.14, 0.5 * (w2_y1 - w2_y0), 0.5 * obs_h),
        name="cat_side2_wall2",
        rgba=(0.42, 0.45, 0.65, 0.92),
    )
    scene = ObstacleScene(
        name="cat_side2",
        boxes=(b1, b2),
        cylinders=(),
        grid_origin_xy=(-1.60, -2.20),
        grid_size_xy=(max(5.80, goal_x + 2.80), 4.40),
        voxel=0.04,
        source="cat_typical_side2",
    )
    return ep, scene


def make_cat_randobs_episode(
    ep_id: int,
    half: np.ndarray,
    *,
    seed: int = 0,
    difficulty: float = 0.5,
    obs_h: float = 0.65,
    goal_x: float = 3.20,
    z1: float | None = None,
    z2: float | None = None,
) -> tuple[dict, ObstacleScene]:
    """CAT random_obstacle-style lateral clutter with carry-safe winding corridor, merged into MuJoCo boxes."""
    rng = np.random.default_rng(seed)
    voxel = 0.04
    ox, oy = -1.40, -1.80
    lx, ly = 5.60, 3.60
    nx, ny = int(round(lx / voxel)), int(round(ly / voxel))
    xv = ox + (np.arange(nx) + 0.5) * voxel
    yv = oy + (np.arange(ny) + 0.5) * voxel

    # Winding corridor centerline anchored at x<=0.4 (pickup) and x>=goal_x-0.4 (place).
    amp = 0.38 + 0.22 * float(np.clip(difficulty, 0.0, 1.0))
    phase = float(rng.uniform(0.0, 2.0 * np.pi))
    freq = float(rng.uniform(1.5, 2.2))
    t_norm = np.clip((xv - 0.35) / max(goal_x - 0.75, 0.5), 0.0, 1.0)
    envelope = np.sin(np.pi * t_norm) ** 1.3
    y_curve = amp * envelope * np.sin(freq * np.pi * t_norm + phase)

    # Ensure carried box (width <= 0.50m) + robot has >= 0.65m half-corridor width.
    box_pad = float(max(half[0], half[1]))
    corridor_half = max(0.66, box_pad + 0.48) - 0.08 * float(np.clip(difficulty, 0.0, 1.0))

    occ_2d = np.zeros((nx, ny), dtype=bool)
    n_blocks = int(4 + round(4 * float(np.clip(difficulty, 0.0, 1.0))))
    for _ in range(n_blocks):
        x0_m = float(rng.uniform(0.55, goal_x - 0.70))
        dx_m = float(rng.uniform(0.24, 0.52))
        side = -1 if rng.random() < 0.5 else 1
        i0 = max(0, int(np.searchsorted(xv, x0_m)))
        i1 = min(nx, int(np.searchsorted(xv, x0_m + dx_m)))
        if i1 <= i0:
            continue
        # Protrude from outer boundary toward the corridor edge.
        extra_in = float(rng.uniform(-0.08, 0.12))
        for ix in range(i0, i1):
            yc = y_curve[ix]
            if side > 0:
                edge_y = yc + corridor_half - extra_in
                j0 = max(0, int(np.searchsorted(yv, edge_y)))
                j1 = min(ny, int(np.searchsorted(yv, min(ly + oy - 0.24, edge_y + 0.75))))
            else:
                edge_y = yc - corridor_half + extra_in
                j1 = min(ny, int(np.searchsorted(yv, edge_y)))
                j0 = max(0, int(np.searchsorted(yv, max(oy + 0.24, edge_y - 0.75))))
            if j1 > j0:
                occ_2d[ix, j0:j1] = True

    # Guarantee clear zones around pickup (0, 0) and goal (goal_x, 0).
    xx, yy = np.meshgrid(xv, yv, indexing="ij")
    clear_pickup = (xx ** 2 + yy ** 2) <= (0.68 ** 2)
    clear_goal = ((xx - goal_x) ** 2 + yy ** 2) <= (0.72 ** 2)
    occ_2d &= ~(clear_pickup | clear_goal)

    boxes = _merge_mask_to_boxes(occ_2d, xv, yv, voxel, z_lo=0.0, z_hi=obs_h, prefix=f"cat_rand_{seed}")
    ep = _base_episode(
        ep_id,
        f"cat_randobs_{ep_id:03d}_s{seed}",
        half,
        root_xy=(-0.75, 0.0),
        init_xy=(0.0, 0.0),
        goal_xy=(goal_x, 0.0),
        z1=z1,
        z2=z2,
    )
    scene = ObstacleScene(
        name=f"cat_randobs_s{seed}",
        boxes=boxes,
        cylinders=(),
        grid_origin_xy=(ox, oy),
        grid_size_xy=(lx, ly),
        voxel=voxel,
        source="cat_randobs_adapted",
    )
    return ep, scene


def make_cat_hurdle_episode(
    ep_id: int,
    half: np.ndarray,
    *,
    variant: str = "hurdle1",
    hurdle_x: float = 1.20,
    goal_x: float = 2.60,
    goal_y: float = 0.0,
    z1: float | None = None,
    z2: float | None = None,
) -> tuple[dict, ObstacleScene]:
    """CAT typical/random ground hurdle obstacle directly across the straight carry path."""
    if variant == "hurdle0":
        hurdle = HurdleObstacle(
            center=(hurdle_x, 0.0, 0.00), shape="cylinder_y", radius_or_hx=0.08, half_y=1.0, half_z=0.08, name="cat_hurdle0"
        )
    elif variant == "hurdle1":
        hurdle = HurdleObstacle(
            center=(hurdle_x, 0.0, 0.05), shape="cylinder_y", radius_or_hx=0.08, half_y=1.0, half_z=0.08, name="cat_hurdle1"
        )
    elif variant == "hurdle2":
        hurdle = HurdleObstacle(
            center=(hurdle_x, 0.0, 0.08), shape="cylinder_y", radius_or_hx=0.10, half_y=1.0, half_z=0.10, name="cat_hurdle2"
        )
    elif variant == "floor_bar":
        hurdle = HurdleObstacle(
            center=(hurdle_x, 0.0, 0.07), shape="box", radius_or_hx=0.08, half_y=1.0, half_z=0.07, name="cat_floor_bar"
        )
    else:
        raise ValueError(f"Unknown CAT hurdle variant {variant!r}")

    ep = _base_episode(
        ep_id,
        f"cat_{variant}_{ep_id:03d}",
        half,
        root_xy=(-0.75, 0.0),
        init_xy=(0.0, 0.0),
        goal_xy=(goal_x, goal_y),
        z1=z1,
        z2=z2,
    )
    ep["scene_type"] = f"cat_{variant}"
    scene = ObstacleScene(
        name=f"cat_{variant}",
        boxes=(),
        cylinders=(),
        hurdles=(hurdle,),
        grid_origin_xy=(-1.60, -1.60),
        grid_size_xy=(max(4.80, goal_x + 2.40), 3.20),
        voxel=0.04,
        source=f"cat_{variant}",
    )
    return ep, scene


def make_cat_side_hurdle_episode(
    ep_id: int,
    half: np.ndarray,
    *,
    variant: str = "hurdle1",
    gap_width: float | None = None,
    hurdle_x: float = 1.25,
    goal_x: float = 2.65,
    obs_h: float = 0.65,
    z1: float | None = None,
    z2: float | None = None,
) -> tuple[dict, ObstacleScene]:
    """CAT side-hurdle doorway: lateral walls prevent detouring, forcing step-over through gap."""
    ep, base_scene = make_cat_hurdle_episode(
        ep_id, half, variant=variant, hurdle_x=hurdle_x, goal_x=goal_x, goal_y=0.0, z1=z1, z2=z2
    )
    half_arr = np.asarray(half, dtype=np.float64).reshape(3)
    gw = max(1.05, 2.0 * float(max(half_arr[0], half_arr[1])) + 0.56) if gap_width is None else float(gap_width)
    wall_y0 = 0.5 * gw
    wall_y1 = 1.65
    wall_half_y = 0.5 * (wall_y1 - wall_y0)
    wall_cy = 0.5 * (wall_y0 + wall_y1)
    obs_h = float(obs_h)
    w_left = BoxObstacle(
        center=(hurdle_x, wall_cy, 0.5 * obs_h),
        half=(0.10, wall_half_y, 0.5 * obs_h),
        name="cat_side_hurdle_wall_l",
        rgba=(0.42, 0.45, 0.65, 0.92),
    )
    w_right = BoxObstacle(
        center=(hurdle_x, -wall_cy, 0.5 * obs_h),
        half=(0.10, wall_half_y, 0.5 * obs_h),
        name="cat_side_hurdle_wall_r",
        rgba=(0.42, 0.45, 0.65, 0.92),
    )
    h0 = base_scene.hurdles[0]
    hurdle = HurdleObstacle(
        center=h0.center,
        shape=h0.shape,
        radius_or_hx=h0.radius_or_hx,
        half_y=0.5 * gw + 0.08,
        half_z=h0.half_z,
        name=f"side_{h0.name}",
    )
    ep["label"] = f"cat_side_hurdle_{ep_id:03d}"
    ep["scene_type"] = "cat_side_hurdle"
    scene = ObstacleScene(
        name="cat_side_hurdle",
        boxes=(w_left, w_right),
        cylinders=(),
        hurdles=(hurdle,),
        grid_origin_xy=(-1.60, -2.00),
        grid_size_xy=(max(4.80, goal_x + 2.40), 4.00),
        voxel=0.04,
        source=f"cat_side_{variant}",
    )
    return ep, scene


def make_s_curve_obstacles_episode(
    ep_id: int,
    half: np.ndarray,
    *,
    wall1_x: float = 1.25,
    wall2_x: float = 2.55,
    overlap_y: float = 0.06,
    pillar_x: float = 1.90,
    pillar_y: float = 0.42,
    pillar_r: float = 0.18,
    obs_h: float = 0.65,
    goal_x: float = 3.85,
    goal_y: float = 0.0,
    z1: float | None = None,
    z2: float | None = None,
    mirror_y: bool = False,
    solid_tables: bool = True,
) -> tuple[dict, ObstacleScene]:
    """Half-G1-height (0.65 m) S-curve baffles fused with an in-corridor cylinder obstacle."""
    ep, base_scene = make_cat_side2_episode(
        ep_id,
        half,
        wall1_x=wall1_x,
        wall2_x=wall2_x,
        overlap_y=overlap_y,
        obs_h=obs_h,
        goal_x=goal_x,
        goal_y=goal_y,
        z1=z1,
        z2=z2,
        mirror_y=mirror_y,
    )
    py = -float(pillar_y) if mirror_y else float(pillar_y)
    cyl = CylinderObstacle(
        center=(float(pillar_x), py, 0.5 * float(obs_h)),
        radius=float(pillar_r),
        half_height=0.5 * float(obs_h),
        name="s_curve_mid_pillar",
        rgba=(0.30, 0.52, 0.68, 0.92),
    )
    ep["label"] = f"s_curve_obs_{ep_id:03d}"
    ep["scene_type"] = "s_curve_obs"
    scene = replace(
        base_scene,
        name="s_curve_obs",
        cylinders=(cyl,),
        source="s_curve_obs",
    )
    if solid_tables:
        scene = add_solid_tables_to_scene(ep, scene)
    return ep, scene


def make_s_curve_stepover_combo_episode(
    ep_id: int,
    half: np.ndarray,
    *,
    wall1_x: float = 1.15,
    wall2_x: float = 2.35,
    overlap_y: float = 0.06,
    hurdle_x: float = 3.35,
    hurdle_variant: str = "hurdle1",
    obs_h: float = 0.65,
    goal_x: float = 4.65,
    goal_y: float = 0.0,
    z1: float | None = None,
    z2: float | None = None,
    mirror_y: bool = False,
    solid_tables: bool = True,
) -> tuple[dict, ObstacleScene]:
    """Fused episode: half-G1-height S-curve detour followed by a CAT low ground hurdle step-over."""
    ep, side_scene = make_cat_side2_episode(
        ep_id,
        half,
        wall1_x=wall1_x,
        wall2_x=wall2_x,
        overlap_y=overlap_y,
        obs_h=obs_h,
        goal_x=goal_x,
        goal_y=goal_y,
        z1=z1,
        z2=z2,
        mirror_y=mirror_y,
    )
    _, h_scene = make_cat_hurdle_episode(
        ep_id,
        half,
        variant=hurdle_variant,
        hurdle_x=hurdle_x,
        goal_x=goal_x,
        goal_y=goal_y,
        z1=z1,
        z2=z2,
    )
    ep["label"] = f"s_curve_stepover_{ep_id:03d}"
    ep["scene_type"] = "s_curve_stepover"
    scene = replace(
        side_scene,
        name="s_curve_stepover",
        hurdles=h_scene.hurdles,
        source=f"s_curve_{hurdle_variant}",
    )
    if solid_tables:
        scene = add_solid_tables_to_scene(ep, scene)
    return ep, scene


def compile_scene_with_obstacles(
    sim_root: Path,
    half: tuple[float, float, float] | np.ndarray,
    obstacle_scene: ObstacleScene | None,
    *,
    headless: bool = True,
    solid_tables: bool = False,
    visual_style: bool = False,
) -> tuple[mj.MjModel, tuple[int, ...]]:
    """Compile the official G1 carry-box MuJoCo model with static colliding obstacles."""
    root = Path(sim_root).resolve()
    scene_xml = root / "g1_description" / "omnicontact_carry_box.xml"
    xml = ET.parse(scene_xml)
    half_arr = np.asarray(half, dtype=np.float64).reshape(3)
    size_str = " ".join(str(float(v)) for v in half_arr)
    for name in ("box_geom", "ghost_box_geom"):
        elem = xml.find(f".//geom[@name='{name}']")
        if elem is not None:
            elem.set("size", size_str)
    if solid_tables:
        apply_solid_tables_xml(xml)

    world = xml.find("worldbody")
    if headless:
        ghost_inc = xml.find("include[@file='g1_ghost.xml']")
        if ghost_inc is not None:
            xml.getroot().remove(ghost_inc)
        for body in list(world.findall("body")):
            bname = body.get("name", "")
            if bname.startswith(("ghost_", "ref_")):
                world.remove(body)

    inertial = xml.find(".//body[@name='box']/inertial")
    x, y, z = 2.0 * half_arr
    inertia = float(inertial.get("mass")) / 12.0 * np.array([y * y + z * z, x * x + z * z, x * x + y * y])
    inertial.set("diaginertia", " ".join(str(float(v)) for v in inertia))

    obs_names: list[str] = []
    has_any = bool(obstacle_scene is not None and (obstacle_scene.boxes or obstacle_scene.cylinders or obstacle_scene.hurdles))
    if has_any:
        obs_body = ET.SubElement(world, "body", {"name": "v8_obstacles", "pos": "0 0 0"})
        for idx, box in enumerate(obstacle_scene.boxes):
            gname = f"v8_obs_{len(obs_names)}"
            obs_names.append(gname)
            ET.SubElement(
                obs_body,
                "geom",
                {
                    "name": gname,
                    "type": "box",
                    "pos": " ".join(f"{float(v):.6f}" for v in box.center),
                    "size": " ".join(f"{float(v):.6f}" for v in box.half),
                    "rgba": " ".join(f"{float(v):.3f}" for v in box.rgba),
                    # Collide with G1 (1/1) and box_geom (4/3), skip table_plane (2/4).
                    "contype": "1",
                    "conaffinity": "5",
                    "friction": "0.8 0.01 0.001",
                },
            )
        for idx, cyl in enumerate(obstacle_scene.cylinders):
            gname = f"v8_obs_{len(obs_names)}"
            obs_names.append(gname)
            ET.SubElement(
                obs_body,
                "geom",
                {
                    "name": gname,
                    "type": "cylinder",
                    "pos": " ".join(f"{float(v):.6f}" for v in cyl.center),
                    "size": f"{float(cyl.radius):.6f} {float(cyl.half_height):.6f}",
                    "rgba": " ".join(f"{float(v):.3f}" for v in cyl.rgba),
                    "contype": "1",
                    "conaffinity": "5",
                    "friction": "0.8 0.01 0.001",
                },
            )
        for idx, h in enumerate(obstacle_scene.hurdles):
            gname = f"v8_hurdle_{idx}"
            obs_names.append(gname)
            attrs = {
                "name": gname,
                "pos": " ".join(f"{float(v):.6f}" for v in h.center),
                "rgba": " ".join(f"{float(v):.3f}" for v in h.rgba),
                "contype": "1",
                "conaffinity": "5",
                "friction": "0.8 0.01 0.001",
            }
            if h.shape == "cylinder_y":
                attrs["type"] = "cylinder"
                attrs["quat"] = "0.70710678 0.70710678 0 0"
                attrs["size"] = f"{float(h.radius_or_hx):.6f} {float(h.half_y):.6f}"
            elif h.shape == "box":
                attrs["type"] = "box"
                attrs["size"] = f"{float(h.radius_or_hx):.6f} {float(h.half_y):.6f} {float(h.half_z):.6f}"
            else:
                raise ValueError(f"Unknown HurdleObstacle shape {h.shape!r}")
            ET.SubElement(obs_body, "geom", attrs)

    if visual_style:
        from .scene_visuals_v8 import apply_studio_visual_theme_xml

        apply_studio_visual_theme_xml(xml, obstacle_scene, half=half_arr, solid_tables=solid_tables)

    with tempfile.TemporaryDirectory(prefix="carry-v8-scene-") as tmp:
        work = Path(tmp)
        for asset in scene_xml.parent.iterdir():
            if asset != scene_xml:
                (work / asset.name).symlink_to(asset)
        xml.write(work / scene_xml.name, encoding="utf-8")
        model = mj.MjModel.from_xml_path(str(work / scene_xml.name))

    model.opt.timestep = 0.005
    if model.nu != 29 or not np.array_equal(model.jnt_qposadr[model.actuator_trnid[:, 0]], np.arange(7, 36)):
        raise ValueError("Scene actuator order differs from the released G1 29-DoF carry scene")
    obs_ids = tuple(int(mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, n)) for n in obs_names)
    return model, obs_ids
