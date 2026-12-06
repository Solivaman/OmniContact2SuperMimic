"""Click-and-Traverse-inspired 2D potential field and coupled pelvis/box SE(2) carry planner."""
from dataclasses import dataclass, replace
import math

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .obstacles_v8 import (
    ObstacleScene,
    exact_obb_clearance_2d,
    exact_point_sdf_2d,
    grid_axes_2d,
)


def _wrap_angle(angle: float) -> float:
    return float(math.atan2(math.sin(angle), math.cos(angle)))


def _rot2(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]], dtype=np.float64)


def _bilinear_sample(field: np.ndarray, xv: np.ndarray, yv: np.ndarray, voxel: float, pts_xy: np.ndarray) -> np.ndarray:
    """Bilinearly interpolate a 2D scalar or vector grid (Nx, Ny, ...) at pts_xy (N, 2)."""
    pts = np.asarray(pts_xy, dtype=np.float64)
    single = pts.ndim == 1
    if single:
        pts = pts[None, :]
    nx, ny = field.shape[0], field.shape[1]
    fx = np.clip((pts[:, 0] - xv[0]) / voxel, 0.0, nx - 1.000001)
    fy = np.clip((pts[:, 1] - yv[0]) / voxel, 0.0, ny - 1.000001)
    ix = np.floor(fx).astype(np.int64)
    iy = np.floor(fy).astype(np.int64)
    wx = fx - ix
    wy = fy - iy
    ix1 = np.minimum(ix + 1, nx - 1)
    iy1 = np.minimum(iy + 1, ny - 1)

    v00 = field[ix, iy]
    v10 = field[ix1, iy]
    v01 = field[ix, iy1]
    v11 = field[ix1, iy1]
    if field.ndim == 3:
        wx = wx[:, None]
        wy = wy[:, None]
    out = (
        (1.0 - wx) * (1.0 - wy) * v00
        + wx * (1.0 - wy) * v10
        + (1.0 - wx) * wy * v01
        + wx * wy * v11
    )
    return out[0] if single else out


def _solve_eikonal_2d(
    occ_mask: np.ndarray,
    goal_mask: np.ndarray,
    voxel: float,
    *,
    eikonal_iters: int = 24,
) -> np.ndarray:
    """Compute geodesic distance T on a 2D grid via 8-connected Dijkstra + isotropic Godunov Eikonal polish."""
    nx, ny = occ_mask.shape
    free = ~occ_mask
    if not np.any(goal_mask & free):
        raise ValueError("Goal region is completely inside inflated obstacles")

    # Build 8-connected graph over free cells for fast exact reachability & warm-start.
    idx_grid = np.arange(nx * ny, dtype=np.int64).reshape(nx, ny)
    rows_l, cols_l, w_l = [], [], []
    diag = math.sqrt(2.0) * float(voxel)
    card = float(voxel)
    for dx, dy, cost in ((1, 0, card), (0, 1, card), (1, 1, diag), (1, -1, diag)):
        x0 = max(0, -dx)
        x1 = min(nx, nx - dx)
        y0 = max(0, -dy)
        y1 = min(ny, ny - dy)
        valid = free[x0:x1, y0:y1] & free[x0 + dx : x1 + dx, y0 + dy : y1 + dy]
        u = idx_grid[x0:x1, y0:y1][valid]
        v = idx_grid[x0 + dx : x1 + dx, y0 + dy : y1 + dy][valid]
        rows_l.extend((u, v))
        cols_l.extend((v, u))
        w_l.extend((np.full(len(u), cost), np.full(len(u), cost)))

    if rows_l:
        rows = np.concatenate(rows_l)
        cols = np.concatenate(cols_l)
        weights = np.concatenate(w_l)
        graph = csr_matrix((weights, (rows, cols)), shape=(nx * ny, nx * ny))
        sources = idx_grid[goal_mask & free]
        dist = dijkstra(graph, directed=False, indices=sources, min_only=True).reshape(nx, ny)
    else:
        dist = np.full((nx, ny), np.inf, dtype=np.float64)
        dist[goal_mask & free] = 0.0

    # Isotropic Godunov Eikonal refinement on finite free cells.
    T = dist.copy()
    T[goal_mask & free] = 0.0
    solve_mask = free & (~goal_mask) & np.isfinite(T)
    h = float(voxel)
    h2_2 = 2.0 * h * h
    for _ in range(eikonal_iters):
        tx_m = np.empty_like(T)
        tx_p = np.empty_like(T)
        ty_m = np.empty_like(T)
        ty_p = np.empty_like(T)
        tx_m[1:, :] = T[:-1, :]
        tx_m[0, :] = np.inf
        tx_p[:-1, :] = T[1:, :]
        tx_p[-1, :] = np.inf
        ty_m[:, 1:] = T[:, :-1]
        ty_m[:, 0] = np.inf
        ty_p[:, :-1] = T[:, 1:]
        ty_p[:, -1] = np.inf

        a = np.minimum(tx_m, tx_p)
        b = np.minimum(ty_m, ty_p)
        ab_min = np.minimum(a, b)
        both_fin = np.isfinite(a) & np.isfinite(b)
        a_s = np.where(both_fin, a, 0.0)
        b_s = np.where(both_fin, b, 0.0)
        diff = np.where(both_fin, np.abs(a_s - b_s), np.inf)
        two_d = np.where(
            both_fin,
            0.5 * (a_s + b_s + np.sqrt(np.maximum(h2_2 - diff * diff, 0.0))),
            np.inf,
        )
        upd = np.where(diff >= h, ab_min + h, two_d)
        T[solve_mask] = np.minimum(T[solve_mask], upd[solve_mask])

    finite_free = free & np.isfinite(T)
    max_t = float(T[finite_free].max()) if np.any(finite_free) else 0.0
    T[~finite_free] = max_t + 2.0 * h
    return T


class PotentialField2D:
    """2D Click-and-Traverse potential field: inflated geodesic GF + un-inflated exact SDF/BF."""

    def __init__(
        self,
        scene: ObstacleScene,
        goal_xy: np.ndarray,
        *,
        start_xy: np.ndarray | None = None,
        inflate_radius: float = 0.34,
        r_proj: float = 0.24,
        goal_seed_r: float = 0.12,
    ) -> None:
        self.scene = scene
        self.voxel = float(scene.voxel)
        self.goal_xy = np.asarray(goal_xy, dtype=np.float64).reshape(2)
        self.inflate_radius = float(inflate_radius)
        self.r_proj = float(r_proj)

        xv, yv = grid_axes_2d(scene)
        self.xv, self.yv = xv, yv
        xx, yy = np.meshgrid(xv, yv, indexing="ij")
        grid_pts = np.stack((xx, yy), axis=-1)

        # Exact raw SDF and outward unit normal field on un-inflated obstacles.
        self.sdf_transit = exact_point_sdf_2d(scene, grid_pts, include_tables=False)
        self.bf_transit = self._sdf_normals(self.sdf_transit)
        if scene.tables:
            self.sdf_raw = exact_point_sdf_2d(scene, grid_pts, include_tables=True)
            self.bf_raw = self._sdf_normals(self.sdf_raw)
            self._tables_scene = replace(scene, boxes=(), cylinders=())
            self.sdf_tables = exact_point_sdf_2d(self._tables_scene, grid_pts, include_tables=True)
            self.bf_tables = self._sdf_normals(self.sdf_tables)
            table_inf = min(self.inflate_radius, 0.24)
            occ_inf = (self.sdf_transit <= self.inflate_radius) | (self.sdf_tables <= table_inf)
            d_inf = np.minimum(
                np.maximum(self.sdf_transit - self.inflate_radius, 0.0),
                np.maximum(self.sdf_tables - table_inf, 0.0),
            )
        else:
            self.sdf_raw = self.sdf_transit
            self.bf_raw = self.bf_transit
            self._tables_scene = None
            self.sdf_tables = None
            self.bf_tables = None
            occ_inf = self.sdf_raw <= self.inflate_radius
            d_inf = np.maximum(self.sdf_transit - self.inflate_radius, 0.0)

        clear_r = 0.16
        dist_goal = np.hypot(xx - self.goal_xy[0], yy - self.goal_xy[1])
        occ_inf &= ~((dist_goal <= clear_r) & (self.sdf_raw > 0.02))
        if start_xy is not None:
            sxy = np.asarray(start_xy, dtype=np.float64).reshape(2)
            dist_start = np.hypot(xx - sxy[0], yy - sxy[1])
            occ_inf &= ~((dist_start <= clear_r) & (self.sdf_raw > 0.02))
        self.occ_inf = occ_inf

        goal_seed = dist_goal <= max(float(goal_seed_r), 1.6 * self.voxel)
        if not np.any(goal_seed & (~occ_inf)):
            # Fallback to nearest free cell to goal_xy.
            free_idx = np.argwhere(~occ_inf)
            if len(free_idx) == 0:
                raise ValueError("No free space left on 2D potential field grid")
            pts_free = np.column_stack((xv[free_idx[:, 0]], yv[free_idx[:, 1]]))
            best = free_idx[int(np.argmin(np.linalg.norm(pts_free - self.goal_xy, axis=1)))]
            goal_seed = np.zeros_like(occ_inf)
            goal_seed[best[0], best[1]] = True

        self.T = _solve_eikonal_2d(occ_inf, goal_seed, self.voxel)

        # Free-cell-only gradient (avoids occupied boundary cliff) + tangential blend + saddle escape.
        free = ~occ_inf
        h = self.voxel
        dtx = np.zeros_like(self.T)
        both_x = free[2:, :] & free[:-2, :] & free[1:-1, :]
        fwd_x = (~free[:-2, :]) & free[2:, :] & free[1:-1, :]
        bwd_x = free[:-2, :] & (~free[2:, :]) & free[1:-1, :]
        dtx[1:-1, :] = np.where(
            both_x,
            (self.T[2:, :] - self.T[:-2, :]) / (2.0 * h),
            np.where(
                fwd_x,
                (self.T[2:, :] - self.T[1:-1, :]) / h,
                np.where(bwd_x, (self.T[1:-1, :] - self.T[:-2, :]) / h, 0.0),
            ),
        )
        edge_x0 = free[0, :] & free[1, :]
        edge_x1 = free[-1, :] & free[-2, :]
        dtx[0, edge_x0] = (self.T[1, edge_x0] - self.T[0, edge_x0]) / h
        dtx[-1, edge_x1] = (self.T[-1, edge_x1] - self.T[-2, edge_x1]) / h

        dty = np.zeros_like(self.T)
        both_y = free[:, 2:] & free[:, :-2] & free[:, 1:-1]
        fwd_y = (~free[:, :-2]) & free[:, 2:] & free[:, 1:-1]
        bwd_y = free[:, :-2] & (~free[:, 2:]) & free[:, 1:-1]
        dty[:, 1:-1] = np.where(
            both_y,
            (self.T[:, 2:] - self.T[:, :-2]) / (2.0 * h),
            np.where(
                fwd_y,
                (self.T[:, 2:] - self.T[:, 1:-1]) / h,
                np.where(bwd_y, (self.T[:, 1:-1] - self.T[:, :-2]) / h, 0.0),
            ),
        )
        edge_y0 = free[:, 0] & free[:, 1]
        edge_y1 = free[:, -1] & free[:, -2]
        dty[edge_y0, 0] = (self.T[edge_y0, 1] - self.T[edge_y0, 0]) / h
        dty[edge_y1, -1] = (self.T[edge_y1, -1] - self.T[edge_y1, -2]) / h

        g = np.stack((-dtx, -dty), axis=-1)
        g_mag = np.linalg.norm(g, axis=-1)
        proj = np.sum(g * self.bf_raw, axis=-1, keepdims=True)
        g_perp = g - proj * self.bf_raw

        t = np.clip(d_inf / max(self.r_proj, 1e-6), 0.0, 1.0)
        smooth = t * t * (3.0 - 2.0 * t)
        w = (1.0 - smooth)[..., None]
        g_mix = (1.0 - w) * g + w * g_perp

        mix_mag = np.linalg.norm(g_mix, axis=-1)
        saddle = free & ((mix_mag < 0.15 * np.maximum(g_mag, 1e-6)) | (mix_mag < 0.05))
        if np.any(saddle):
            nx, ny = self.T.shape
            offsets = (
                (-1, 0, h),
                (1, 0, h),
                (0, -1, h),
                (0, 1, h),
                (-1, -1, math.sqrt(2.0) * h),
                (-1, 1, math.sqrt(2.0) * h),
                (1, -1, math.sqrt(2.0) * h),
                (1, 1, math.sqrt(2.0) * h),
            )
            for ix, iy in np.argwhere(saddle):
                t_cur = float(self.T[ix, iy])
                best_score = np.inf
                best_vec = None
                for dx, dy, step_d in offsets:
                    jx, jy = int(ix + dx), int(iy + dy)
                    if 0 <= jx < nx and 0 <= jy < ny and free[jx, jy]:
                        slope = (float(self.T[jx, jy]) - t_cur) / step_d
                        if slope < 0.0:
                            score = slope - 1e-6 * dy
                            if score < best_score:
                                best_score = score
                                best_vec = np.array([float(dx), float(dy)], dtype=np.float64)
                if best_vec is not None:
                    best_vec /= float(np.linalg.norm(best_vec))
                    if float(d_inf[ix, iy]) <= 0.02:
                        bf_v = self.bf_raw[ix, iy]
                        dot = float(np.dot(best_vec, bf_v))
                        if dot < 0.0:
                            best_vec = best_vec - dot * bf_v
                    g_mix[ix, iy] = best_vec

        g_mix[occ_inf] = self.bf_raw[occ_inf]

        mag = np.linalg.norm(g_mix, axis=-1, keepdims=True)
        self.gf = np.divide(g_mix, np.maximum(mag, 1e-8), out=np.zeros_like(g_mix), where=mag > 1e-8)

    def _sdf_normals(self, sdf: np.ndarray) -> np.ndarray:
        if not np.isfinite(sdf).all():
            return np.zeros((*sdf.shape, 2), dtype=np.float64)
        gx, gy = np.gradient(sdf, self.voxel, self.voxel, edge_order=2)
        bf = np.stack((gx, gy), axis=-1)
        bnorm = np.linalg.norm(bf, axis=-1, keepdims=True)
        return np.divide(bf, np.maximum(bnorm, 1e-8), out=np.zeros_like(bf), where=bnorm > 1e-8)

    def query_guidance(self, xy: np.ndarray) -> tuple[np.ndarray, float]:
        """Return (unit_guidance_dir_xy[2], geodesic_dist) at world XY."""
        g = _bilinear_sample(self.gf, self.xv, self.yv, self.voxel, xy)
        n = float(np.linalg.norm(g))
        if n > 1e-8:
            g = g / n
        t_val = float(_bilinear_sample(self.T, self.xv, self.yv, self.voxel, xy))
        return g.astype(np.float64), t_val

    def query_repulsion(self, pts_xy: np.ndarray, *, include_tables: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Return exact un-inflated 2D SDF[N] and interpolated outward normal BF[N, 2]."""
        pts = np.asarray(pts_xy, dtype=np.float64)
        use_tables = bool(include_tables and self.scene.tables)
        sdf = exact_point_sdf_2d(self.scene, pts, include_tables=use_tables)
        bf_field = self.bf_raw if use_tables else self.bf_transit
        bf = _bilinear_sample(bf_field, self.xv, self.yv, self.voxel, pts)
        norm = np.linalg.norm(bf, axis=-1, keepdims=True)
        bf_unit = np.divide(bf, np.maximum(norm, 1e-8), out=np.zeros_like(bf), where=norm > 1e-8)
        return sdf, bf_unit

    def query_table_repulsion(self, pts_xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return exact 2D SDF[N] and outward unit normals[N, 2] with respect to solid tables only."""
        pts = np.asarray(pts_xy, dtype=np.float64)
        if self._tables_scene is None or self.bf_tables is None:
            n_pts = pts.shape[:-1] if pts.ndim >= 2 else ()
            return np.full(n_pts, np.inf, dtype=np.float64), np.zeros((*n_pts, 2), dtype=np.float64)
        sdf = exact_point_sdf_2d(self._tables_scene, pts, include_tables=True)
        bf = _bilinear_sample(self.bf_tables, self.xv, self.yv, self.voxel, pts)
        norm = np.linalg.norm(bf, axis=-1, keepdims=True)
        bf_unit = np.divide(bf, np.maximum(norm, 1e-8), out=np.zeros_like(bf), where=norm > 1e-8)
        return sdf, bf_unit


@dataclass(frozen=True)
class SE2PlanResult:
    """Planned 50 Hz SE(2) pelvis trajectory and clearance diagnostics."""

    xy: np.ndarray
    yaw: np.ndarray
    goal_xy: np.ndarray
    goal_yaw: float
    diagnostics: dict


_BODY_POINTS = np.array(
    [
        [0.0, 0.0],
        [0.0, 0.16],
        [0.0, -0.16],
        [0.08, 0.14],
        [0.08, -0.14],
    ],
    dtype=np.float64,
)
_BODY_MARGINS = np.array([0.19, 0.07, 0.07, 0.07, 0.07], dtype=np.float64)


def _box_perimeter_points(half_xy: np.ndarray) -> np.ndarray:
    hx, hy = float(half_xy[0]), float(half_xy[1])
    return np.array(
        [
            [hx, hy],
            [hx, -hy],
            [-hx, hy],
            [-hx, -hy],
            [hx, 0.0],
            [-hx, 0.0],
            [0.0, hy],
            [0.0, -hy],
        ],
        dtype=np.float64,
    )


def _world_body_points(xy: np.ndarray, yaw: float) -> np.ndarray:
    return xy[None, :] + _BODY_POINTS @ _rot2(yaw).T


def _world_box_pose(
    xy: np.ndarray,
    yaw: float,
    local_box_xy: np.ndarray,
    local_box_yaw: float,
) -> tuple[np.ndarray, float]:
    rot = _rot2(yaw)
    return xy + rot @ local_box_xy, _wrap_angle(yaw + local_box_yaw)


def _body_clearance(scene: ObstacleScene, xy: np.ndarray, yaw: float) -> float:
    pts = _world_body_points(xy, yaw)
    sdfs = exact_point_sdf_2d(scene, pts, include_tables=True) - _BODY_MARGINS
    return float(sdfs.min())


def choose_preplace_pose(
    scene: ObstacleScene,
    start_xy: np.ndarray,
    goal_obj_xy: np.ndarray,
    local_box_xy: np.ndarray,
    local_box_yaw: float,
    box_half_xy: np.ndarray,
    *,
    standoff: float = 0.30,
    inflate_radius: float = 0.34,
) -> tuple[np.ndarray, float]:
    """Select an obstacle-free pre-place pelvis pose around goal_obj_xy using geodesic distance from start."""
    start_xy = np.asarray(start_xy, dtype=np.float64).reshape(2)
    goal_obj_xy = np.asarray(goal_obj_xy, dtype=np.float64).reshape(2)
    local_box_xy = np.asarray(local_box_xy, dtype=np.float64).reshape(2)
    box_half_xy = np.asarray(box_half_xy, dtype=np.float64).reshape(2)

    # One geodesic field seeded at start_xy ranks all candidate pre-place poses in O(1).
    pf_start = PotentialField2D(scene, start_xy, inflate_radius=inflate_radius)

    incoming = goal_obj_xy - start_xy
    incoming_yaw = math.atan2(incoming[1], incoming[0]) if np.linalg.norm(incoming) > 1e-6 else 0.0

    best_feasible = None
    best_fallback = None
    req_body_clr = 0.095 if scene.tables else 0.04
    cand_yaws = [0.0, 0.5 * math.pi, math.pi, -0.5 * math.pi] + [
        _wrap_angle(incoming_yaw + (2.0 * math.pi * k) / 16.0) for k in range(16)
    ]
    for yaw_cand in cand_yaws:
        fwd = np.array([math.cos(yaw_cand), math.sin(yaw_cand)], dtype=np.float64)
        rot = _rot2(yaw_cand)
        box_standoff_xy = goal_obj_xy - fwd * float(standoff)
        pelvis_cand = box_standoff_xy - rot @ local_box_xy

        body_clr = _body_clearance(scene, pelvis_cand, yaw_cand)
        box_clr = exact_obb_clearance_2d(
            scene, box_standoff_xy, _wrap_angle(yaw_cand + local_box_yaw), box_half_xy, include_tables=False
        )
        # Verify the Phase 24 forward lowering sweep does not hit non-target obstacles.
        sweep_clr = min(
            exact_obb_clearance_2d(
                scene,
                box_standoff_xy + s * (goal_obj_xy - box_standoff_xy),
                _wrap_angle(yaw_cand + local_box_yaw),
                box_half_xy,
                include_tables=False,
            )
            for s in (0.25, 0.5, 0.75, 1.0)
        )
        _, geo_t = pf_start.query_guidance(pelvis_cand)
        ang_pen = 0.15 * abs(_wrap_angle(yaw_cand - incoming_yaw))
        score = geo_t + ang_pen

        if body_clr >= req_body_clr and box_clr >= 0.05 and sweep_clr >= 0.02:
            if best_feasible is None or score < best_feasible[0]:
                best_feasible = (score, pelvis_cand, yaw_cand)
        min_clr = min(body_clr, box_clr, sweep_clr)
        fallback_key = (min_clr - 0.1 * score, pelvis_cand, yaw_cand)
        if best_fallback is None or fallback_key[0] > best_fallback[0]:
            best_fallback = fallback_key

    chosen = best_feasible if best_feasible is not None else best_fallback
    return chosen[1].astype(np.float64), float(chosen[2])


def _rollout_once(
    pf: PotentialField2D,
    start_xy: np.ndarray,
    start_yaw: float,
    goal_xy: np.ndarray,
    goal_yaw: float,
    local_box_xy: np.ndarray,
    local_box_yaw: float,
    box_half_xy: np.ndarray,
    *,
    mode: str,
    d_safe: float,
    k_rep: float,
    k_tau: float,
    min_box_clearance: float,
    min_body_clearance: float,
    carry_box_bottom_z: float | None = None,
    dt: float = 0.02,
    max_steps: int = 1100,
) -> tuple[bool, np.ndarray, np.ndarray, dict]:
    scene = pf.scene
    box_local_pts = _box_perimeter_points(box_half_xy)
    box_margins = np.full(len(box_local_pts), 0.03, dtype=np.float64)
    box_include_tables = bool(
        scene.tables and (
            carry_box_bottom_z is None
            or any((tbl.center[2] + tbl.half[2] + 0.05 > float(carry_box_bottom_z)) for tbl in scene.tables)
        )
    )

    xy = start_xy.astype(np.float64).copy()
    yaw = float(start_yaw)
    xy_hist = [xy.copy()]
    yaw_hist = [yaw]

    vx_f = 0.0
    vy_f = 0.0
    omega_f = 0.0
    omega_max = 1.05
    alpha = 0.35

    min_box_clr = np.inf
    min_body_clr = np.inf
    min_turn_box_clr = np.inf
    guard_interventions = 0

    def record_clearances(p_xy: np.ndarray, p_yaw: float, turn_rate: float) -> tuple[float, float]:
        nonlocal min_box_clr, min_body_clr, min_turn_box_clr
        b_xy, b_yaw = _world_box_pose(p_xy, p_yaw, local_box_xy, local_box_yaw)
        bx_c = exact_obb_clearance_2d(
            scene, b_xy, b_yaw, box_half_xy, include_tables=True, box_bottom_z=carry_box_bottom_z
        )
        bd_c = _body_clearance(scene, p_xy, p_yaw)
        min_box_clr = min(min_box_clr, bx_c)
        min_body_clr = min(min_body_clr, bd_c)
        if abs(turn_rate) > 0.15:
            min_turn_box_clr = min(min_turn_box_clr, bx_c)
        return bx_c, bd_c

    record_clearances(xy, yaw, 0.0)

    def step_clearance(xy_next: np.ndarray, yaw_next: float) -> tuple[float, float]:
        b_xy1, b_yaw1 = _world_box_pose(xy_next, yaw_next, local_box_xy, local_box_yaw)
        bx1 = exact_obb_clearance_2d(
            scene, b_xy1, b_yaw1, box_half_xy, include_tables=True, box_bottom_z=carry_box_bottom_z
        )
        bd1 = _body_clearance(scene, xy_next, yaw_next)
        mid_xy = 0.5 * (xy + xy_next)
        mid_yaw = _wrap_angle(yaw + 0.5 * _wrap_angle(yaw_next - yaw))
        b_xym, b_yawm = _world_box_pose(mid_xy, mid_yaw, local_box_xy, local_box_yaw)
        bxm = exact_obb_clearance_2d(
            scene, b_xym, b_yawm, box_half_xy, include_tables=True, box_bottom_z=carry_box_bottom_z
        )
        return min(bx1, bxm), bd1

    reached_xy = False
    stall_counter = 0
    best_dist = float(np.linalg.norm(goal_xy - xy))

    for step in range(max_steps):
        to_goal = goal_xy - xy
        dist_goal = float(np.linalg.norm(to_goal))
        if dist_goal < 0.03:
            reached_xy = True
            break

        g_nav, _ = pf.query_guidance(xy)
        if np.linalg.norm(g_nav) < 1e-6:
            g_nav = to_goal / max(dist_goal, 1e-8)

        # Blend smoothly to direct goal direction near the unobstructed goal region.
        if dist_goal < 0.35:
            direct = to_goal / max(dist_goal, 1e-8)
            w_dir = 1.0 - dist_goal / 0.35
            d_nav = (1.0 - w_dir) * g_nav + w_dir * direct
            d_nav /= max(float(np.linalg.norm(d_nav)), 1e-8)
        else:
            d_nav = g_nav

        # Separate transit obstacles (full d_safe) from solid tables (tight table_d_safe = 0.085 m)
        # so nominal pickup/pre-place poses (body clearance ~0.11 m) do not experience spurious pushback.
        body_pts = _world_body_points(xy, yaw)
        sdf_tr_body, bf_tr_body = pf.query_repulsion(body_pts, include_tables=False)
        pts_list = [body_pts]
        margins_list = [_BODY_MARGINS]
        sdf_list = [sdf_tr_body]
        bf_list = [bf_tr_body]
        dsafe_list = [np.full(len(body_pts), float(d_safe), dtype=np.float64)]

        box_pts = None
        if mode == "coupled":
            b_xy, b_yaw = _world_box_pose(xy, yaw, local_box_xy, local_box_yaw)
            box_pts = b_xy[None, :] + box_local_pts @ _rot2(b_yaw).T
            sdf_tr_box, bf_tr_box = pf.query_repulsion(box_pts, include_tables=False)
            pts_list.append(box_pts)
            margins_list.append(box_margins)
            sdf_list.append(sdf_tr_box)
            bf_list.append(bf_tr_box)
            dsafe_list.append(np.full(len(box_pts), float(d_safe), dtype=np.float64))

        if pf.scene.tables:
            table_d_safe = 0.085
            sdf_tb_body, bf_tb_body = pf.query_table_repulsion(body_pts)
            pts_list.append(body_pts)
            margins_list.append(_BODY_MARGINS)
            sdf_list.append(sdf_tb_body)
            bf_list.append(bf_tb_body)
            dsafe_list.append(np.full(len(body_pts), table_d_safe, dtype=np.float64))
            if box_pts is not None and box_include_tables:
                sdf_tb_box, bf_tb_box = pf.query_table_repulsion(box_pts)
                pts_list.append(box_pts)
                margins_list.append(box_margins)
                sdf_list.append(sdf_tb_box)
                bf_list.append(bf_tb_box)
                dsafe_list.append(np.full(len(box_pts), table_d_safe, dtype=np.float64))

        all_pts = np.vstack(pts_list)
        all_margins = np.concatenate(margins_list)
        sdf_vals = np.concatenate(sdf_list)
        bf_vals = np.vstack(bf_list)
        dsafe_vals = np.concatenate(dsafe_list)
        eff_dist = sdf_vals - all_margins
        active = eff_dist < dsafe_vals
        f_rep = np.zeros(2, dtype=np.float64)
        tau_rep = 0.0
        if np.any(active):
            ratio = np.clip(1.0 - eff_dist[active] / np.maximum(dsafe_vals[active], 1e-6), 0.0, 2.2)
            # Amplify repulsion if penetrating margin.
            mags = k_rep * (ratio * ratio)
            forces = mags[:, None] * bf_vals[active]
            f_rep = forces.sum(axis=0)
            fnorm = float(np.linalg.norm(f_rep))
            if fnorm > 2.6:
                f_rep = f_rep * (2.6 / fnorm)
            r_arms = all_pts[active] - xy[None, :]
            tau_rep = float(np.sum(r_arms[:, 0] * forces[:, 1] - r_arms[:, 1] * forces[:, 0]))
            tau_rep = float(np.clip(tau_rep, -2.5, 2.5))

        v_world_des = d_nav + f_rep
        vnorm = float(np.linalg.norm(v_world_des))
        if vnorm > 1.0:
            v_world_des = v_world_des / vnorm

        # Near final 0.35m align yaw smoothly toward goal_yaw; otherwise align with navigation dir.
        nav_yaw = math.atan2(d_nav[1], d_nav[0])
        if dist_goal < 0.35:
            w_y = 1.0 - dist_goal / 0.35
            des_yaw = _wrap_angle(nav_yaw + w_y * _wrap_angle(goal_yaw - nav_yaw))
        else:
            des_yaw = nav_yaw

        eff_omega_max = 0.78 if mode == "pelvis_only" else omega_max
        yaw_err = _wrap_angle(des_yaw - yaw)
        omega_raw = 2.0 * yaw_err + (k_tau * tau_rep if mode == "coupled" else 0.0)
        omega_raw = float(np.clip(omega_raw, -eff_omega_max, eff_omega_max))

        # Curvature-speed coupling (and clean in-place heading alignment before walking for empty-handed Phase 11).
        if mode == "pelvis_only" and abs(yaw_err) > 0.55:
            vx_raw = 0.0
            vy_raw = 0.0
        else:
            v_cap = 0.62 * max(0.28, 1.0 - 0.65 * abs(omega_raw) / eff_omega_max)
            if dist_goal < 0.25:
                v_cap = min(v_cap, max(0.18, 2.4 * dist_goal))

            v_local = _rot2(yaw).T @ (v_world_des * v_cap)
            vx_raw = float(np.clip(v_local[0], -0.15, v_cap))
            vy_raw = float(np.clip(v_local[1], -0.22, 0.22))

        vx_cmd = (1.0 - alpha) * vx_f + alpha * vx_raw
        vy_cmd = (1.0 - alpha) * vy_f + alpha * vy_raw
        omega_cmd = (1.0 - alpha) * omega_f + alpha * omega_raw

        xy_cand = xy + dt * (_rot2(yaw) @ np.array([vx_cmd, vy_cmd]))
        yaw_cand = _wrap_angle(yaw + dt * omega_cmd)

        if mode == "coupled":
            bx_c, bd_c = step_clearance(xy_cand, yaw_cand)
            if bx_c < min_box_clearance or bd_c < min_body_clearance:
                guard_interventions += 1
                # Identify closest obstacle normal from body/box points for outward nudge.
                worst_idx = int(np.argmin(eff_dist))
                n_out = bf_vals[worst_idx]
                if np.linalg.norm(n_out) < 1e-6:
                    n_out = -d_nav
                # Try delaying the turn (hold yaw) and/or stepping outward along obstacle normal.
                candidates = [
                    (xy + dt * (_rot2(yaw) @ np.array([vx_cmd, vy_cmd])), yaw, 0.0, vx_cmd, vy_cmd),
                    (xy + dt * (0.35 * n_out + 0.20 * d_nav), yaw, 0.0, 0.0, 0.0),
                    (
                        xy + dt * (0.35 * n_out + 0.20 * d_nav),
                        _wrap_angle(yaw - 0.45 * dt * np.sign(omega_cmd or 1.0)),
                        -0.45 * np.sign(omega_cmd or 1.0),
                        0.0,
                        0.0,
                    ),
                ]
                best_cand = None
                for c_xy, c_yaw, c_om, c_vx, c_vy in candidates:
                    c_bx, c_bd = step_clearance(c_xy, c_yaw)
                    # Score prioritizes satisfying clearance, then progress toward goal.
                    feas = min(c_bx - min_box_clearance, c_bd - min_body_clearance)
                    prog = -float(np.linalg.norm(goal_xy - c_xy))
                    key = (0 if feas >= 0.0 else -1, feas if feas < 0.0 else prog)
                    if best_cand is None or key > best_cand[0]:
                        best_cand = (key, c_xy, c_yaw, c_om, c_vx, c_vy)
                _, xy_cand, yaw_cand, omega_cmd, vx_cmd, vy_cmd = best_cand

        vx_f, vy_f, omega_f = vx_cmd, vy_cmd, omega_cmd
        xy, yaw = xy_cand, yaw_cand
        xy_hist.append(xy.copy())
        yaw_hist.append(yaw)
        record_clearances(xy, yaw, omega_cmd)

        if dist_goal < best_dist - 0.01:
            best_dist = dist_goal
            stall_counter = 0
        elif mode == "pelvis_only" and abs(yaw_err) > 0.55 and abs(omega_cmd) > 0.10:
            # Intentional in-place heading alignment at start of far approach should not trigger stall abort.
            pass
        else:
            stall_counter += 1
            if stall_counter > 140:
                break

    # Final smooth settle to exact goal_xy and goal_yaw while verifying intermediate turn clearances.
    if reached_xy:
        # Linear finish to exact goal_xy (max 15 frames).
        rem_xy = goal_xy - xy
        rem_dist = float(np.linalg.norm(rem_xy))
        if rem_dist > 1e-4:
            n_fin = max(2, int(math.ceil(rem_dist / 0.01)))
            for s in np.linspace(0.0, 1.0, n_fin + 1)[1:]:
                p = xy + s * rem_xy
                xy_hist.append(p.copy())
                yaw_hist.append(yaw)
                record_clearances(p, yaw, 0.0)
            xy = goal_xy.copy()

        # Rotate yaw -> goal_yaw while checking every intermediate pose.
        rem_yaw = _wrap_angle(goal_yaw - yaw)
        if abs(rem_yaw) > 1e-3:
            n_turn = max(2, int(math.ceil(abs(rem_yaw) / (0.9 * dt))))
            turn_ok = True
            cand_xy = []
            cand_yaw = []
            for s in np.linspace(0.0, 1.0, n_turn + 1)[1:]:
                yw = _wrap_angle(yaw + s * rem_yaw)
                if mode == "coupled":
                    b_xy, b_yaw = _world_box_pose(xy, yw, local_box_xy, local_box_yaw)
                    if exact_obb_clearance_2d(
                        scene, b_xy, b_yaw, box_half_xy, include_tables=True, box_bottom_z=carry_box_bottom_z
                    ) < min_box_clearance:
                        turn_ok = False
                        break
                cand_xy.append(xy.copy())
                cand_yaw.append(yw)

            if not turn_ok and mode == "coupled":
                # Nudge outward along closest normal, rotate safely, then slide back to goal_xy.
                b_xy, b_yaw = _world_box_pose(xy, yaw, local_box_xy, local_box_yaw)
                b_pts = b_xy[None, :] + box_local_pts @ _rot2(b_yaw).T
                sdfs, bfs = pf.query_repulsion(b_pts, include_tables=box_include_tables)
                n_out = bfs[int(np.argmin(sdfs))]
                if np.linalg.norm(n_out) < 1e-6:
                    n_out = np.array([0.0, 1.0])
                nudge_xy = xy + 0.14 * n_out
                for s in np.linspace(0.0, 1.0, 12)[1:]:
                    p = xy + s * (nudge_xy - xy)
                    xy_hist.append(p.copy())
                    yaw_hist.append(yaw)
                    record_clearances(p, yaw, 0.0)
                for s in np.linspace(0.0, 1.0, n_turn + 1)[1:]:
                    yw = _wrap_angle(yaw + s * rem_yaw)
                    xy_hist.append(nudge_xy.copy())
                    yaw_hist.append(yw)
                    record_clearances(nudge_xy, yw, 0.9 * np.sign(rem_yaw))
                for s in np.linspace(0.0, 1.0, 12)[1:]:
                    p = nudge_xy + s * (goal_xy - nudge_xy)
                    xy_hist.append(p.copy())
                    yaw_hist.append(goal_yaw)
                    record_clearances(p, goal_yaw, 0.0)
            else:
                for p, yw in zip(cand_xy, cand_yaw):
                    xy_hist.append(p)
                    yaw_hist.append(yw)
                    record_clearances(p, yw, 0.9 * np.sign(rem_yaw))

    if not math.isfinite(min_turn_box_clr):
        min_turn_box_clr = float(min_box_clr)

    if mode == "coupled":
        success = reached_xy and (min_box_clr >= min_box_clearance - 1e-3) and (min_body_clr >= min_body_clearance - 1e-3)
    else:
        success = reached_xy and (min_body_clr >= min_body_clearance - 1e-3)

    diag = {
        "mode": mode,
        "reached_goal": bool(reached_xy),
        "steps": int(len(xy_hist)),
        "ref_min_box_clearance_m": float(min_box_clr),
        "ref_min_turn_box_clearance_m": float(min_turn_box_clr),
        "ref_min_body_clearance_m": float(min_body_clr),
        "guard_interventions": int(guard_interventions),
        "final_xy_err_m": float(np.linalg.norm(xy_hist[-1] - goal_xy)),
    }
    return bool(success), np.asarray(xy_hist, dtype=np.float64), np.asarray(yaw_hist, dtype=np.float64), diag


def plan_carry_se2_path(
    *,
    start_xy: np.ndarray,
    start_yaw: float,
    goal_obj_xy: np.ndarray,
    local_box_xy: np.ndarray,
    local_box_yaw: float,
    box_half_xy: np.ndarray,
    scene: ObstacleScene,
    mode: str = "coupled",
    standoff: float = 0.30,
    min_box_clearance: float = 0.05,
    min_body_clearance: float = 0.04,
    goal_xy_override: np.ndarray | None = None,
    goal_yaw_override: float | None = None,
    carry_box_bottom_z: float | None = None,
) -> SE2PlanResult:
    """Plan an obstacle-aware SE(2) carry trajectory for pelvis + carried box."""
    if mode not in ("coupled", "pelvis_only"):
        raise ValueError(f"Unknown avoid mode {mode!r}; expected 'coupled' or 'pelvis_only'")

    start_xy = np.asarray(start_xy, dtype=np.float64).reshape(2)
    goal_obj_xy = np.asarray(goal_obj_xy, dtype=np.float64).reshape(2)
    local_box_xy = np.asarray(local_box_xy, dtype=np.float64).reshape(2)
    box_half_xy = np.asarray(box_half_xy, dtype=np.float64).reshape(2)

    # Escalate inflation radius and repulsive strength if a tight corner causes clearance shortfall,
    # then fall back to a tighter inflation radius for genuine narrow doorways/hallways.
    if mode == "pelvis_only":
        schedules = (
            (0.26, 0.22, 1.6, 1.6),
            (0.32, 0.28, 2.2, 2.2),
            (0.22, 0.18, 1.4, 1.5),
        )
    else:
        schedules = (
            (0.34, 0.28, 1.6, 1.8),
            (0.42, 0.35, 2.2, 2.4),
            (0.50, 0.42, 3.0, 3.0),
            (0.26, 0.22, 1.8, 2.0),
        )
    best_attempt = None
    for attempt_idx, (inf_r, d_safe, k_rep, k_tau) in enumerate(schedules):
        try:
            if goal_xy_override is not None:
                goal_xy = np.asarray(goal_xy_override, dtype=np.float64).reshape(2)
                goal_yaw = float(start_yaw if goal_yaw_override is None else goal_yaw_override)
            else:
                goal_xy, goal_yaw = choose_preplace_pose(
                    scene,
                    start_xy,
                    goal_obj_xy,
                    local_box_xy,
                    local_box_yaw,
                    box_half_xy,
                    standoff=standoff,
                    inflate_radius=inf_r,
                )
            pf = PotentialField2D(scene, goal_xy, start_xy=start_xy, inflate_radius=inf_r)
            ok, xy_seq, yaw_seq, diag = _rollout_once(
                pf,
                start_xy,
                start_yaw,
                goal_xy,
                goal_yaw,
                local_box_xy,
                local_box_yaw,
                box_half_xy,
                mode=mode,
                d_safe=d_safe,
                k_rep=k_rep,
                k_tau=k_tau,
                min_box_clearance=min_box_clearance,
                min_body_clearance=min_body_clearance,
                carry_box_bottom_z=carry_box_bottom_z,
            )
            diag["attempt"] = attempt_idx + 1
            diag["inflate_radius_m"] = inf_r
            if ok:
                return SE2PlanResult(xy=xy_seq, yaw=yaw_seq, goal_xy=goal_xy, goal_yaw=goal_yaw, diagnostics=diag)
            score = (
                1 if diag["reached_goal"] else 0,
                min(diag["ref_min_box_clearance_m"], diag["ref_min_body_clearance_m"]),
                -diag["final_xy_err_m"],
            )
            if best_attempt is None or score > best_attempt[0]:
                best_attempt = (score, SE2PlanResult(xy=xy_seq, yaw=yaw_seq, goal_xy=goal_xy, goal_yaw=goal_yaw, diagnostics=diag))
        except ValueError:
            continue

    if best_attempt is None:
        raise ValueError(f"Potential-field planner failed to find any valid path in scene {scene.name!r}")
    return best_attempt[1]
