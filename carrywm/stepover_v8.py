"""V8 Phase 2 carry step-over: CAT 3D-SDF swing-foot arcs and whole-body damped IK."""
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from .geometry_v7 import CONTACT_GAP, LEG_CLEARANCE, MAX_PENETRATION, _Probe, _faces
from .obstacles_v8 import HurdleObstacle, ObstacleScene, exact_hurdle_sdf_3d
from .sim import _matrix


# G1 foot contact spheres sit at z = -0.017558 - 0.03 - 0.005 = -0.052558 m
# relative to ankle_pitch_link, spanning x in [-0.055, +0.125], y in [-0.030, +0.030].
SOLE_OFFSET_Z = -0.0526
SOLE_POINTS_LOCAL = np.array(
    [
        [-0.055, -0.030, SOLE_OFFSET_Z],
        [-0.055, +0.030, SOLE_OFFSET_Z],
        [0.035, -0.030, SOLE_OFFSET_Z],
        [0.035, +0.030, SOLE_OFFSET_Z],
        [0.125, -0.030, SOLE_OFFSET_Z],
        [0.125, +0.030, SOLE_OFFSET_Z],
    ],
    dtype=np.float64,
)


def _quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float64,
    )


def _quat_norm(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    return q / max(float(np.linalg.norm(q)), 1e-8)


def _quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _yaw_from_quat(q: np.ndarray) -> float:
    w, x, y, z = _quat_norm(q)
    return float(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _yaw_quat(yaw: float) -> np.ndarray:
    h = 0.5 * float(yaw)
    return np.array([math.cos(h), 0.0, 0.0, math.sin(h)], dtype=np.float64)


def _rot_err(target_mat: np.ndarray, actual_mat: np.ndarray) -> np.ndarray:
    return 0.5 * np.cross(actual_mat.T, target_mat.T).sum(axis=0)


def _slerp(q0: np.ndarray, q1: np.ndarray, t: float) -> np.ndarray:
    q0 = _quat_norm(q0)
    q1 = _quat_norm(q1)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        return _quat_norm((1.0 - t) * q0 + t * q1)
    theta0 = math.acos(min(1.0, dot))
    sin0 = math.sin(theta0)
    w0 = math.sin((1.0 - t) * theta0) / sin0
    w1 = math.sin(t * theta0) / sin0
    return _quat_norm(w0 * q0 + w1 * q1)


def sole_hurdle_clearance_3d(
    hurdles: tuple[HurdleObstacle, ...],
    ankle_pos: np.ndarray,
    ankle_quat: np.ndarray | None = None,
) -> float:
    """Exact 3D signed distance from the 6 G1 foot-sole contact points to all hurdles."""
    if not hurdles:
        return float("inf")
    pos = np.asarray(ankle_pos, dtype=np.float64)
    single = pos.ndim == 1
    if single:
        pos = pos[None, :]
    if ankle_quat is None:
        pts = pos[:, None, :] + SOLE_POINTS_LOCAL[None, :, :]
    else:
        mats = _matrix(np.asarray(ankle_quat, dtype=np.float64).reshape(len(pos), 4))
        pts = pos[:, None, :] + np.einsum("nij,kj->nki", mats, SOLE_POINTS_LOCAL)
    return float(exact_hurdle_sdf_3d(hurdles, pts).min())


def build_swing_foot_arc(
    p0: np.ndarray,
    p1: np.ndarray,
    hurdle: HurdleObstacle,
    n_frames: int,
    *,
    foot_yaw: float = 0.0,
    min_sole_clearance: float = 0.075,
    max_lift_height: float = 0.38,
) -> tuple[np.ndarray, float]:
    """Generate a CAT 3D-SDF-verified parabolic/bell swing-foot ankle trajectory over a hurdle."""
    p0 = np.asarray(p0, dtype=np.float64).reshape(3)
    p1 = np.asarray(p1, dtype=np.float64).reshape(3)
    s = np.linspace(0.0, 1.0, int(n_frames), dtype=np.float64)
    # C2 quintic horizontal progress + wider bell vertical clearance profile.
    u = 10.0 * s**3 - 15.0 * s**4 + 6.0 * s**5
    chunky_clutter = hurdle.shape == "box" and (hurdle.radius_or_hx >= 0.070 or hurdle.z_top >= 0.125)
    bell = np.sin(math.pi * s) ** (0.80 if chunky_clutter else 1.20)
    eff_min_clr = max(float(min_sole_clearance), 0.095) if chunky_clutter else float(min_sole_clearance)
    eff_max_lift = max(float(max_lift_height), 0.43) if chunky_clutter else float(max_lift_height)

    lift_h = max(hurdle.z_top - SOLE_OFFSET_Z + eff_min_clr + 0.02 - p0[2], 0.16)
    yaw_q = np.tile(_yaw_quat(foot_yaw), (int(n_frames), 1))

    best_arc = None
    best_clr = -np.inf
    for _ in range(20):
        arc = (1.0 - u[:, None]) * p0[None, :] + u[:, None] * p1[None, :]
        arc[:, 2] += lift_h * bell
        # Check clearance across the crossing portion (exclude stationary start/land frames).
        mid_idx = slice(1, max(2, int(n_frames) - 1))
        clr = sole_hurdle_clearance_3d((hurdle,), arc[mid_idx], yaw_q[mid_idx])
        if clr > best_clr:
            best_clr = clr
            best_arc = arc.copy()
        if clr >= eff_min_clr:
            return arc, float(clr)
        lift_h += 0.015
        if lift_h > eff_max_lift:
            break
    return best_arc, float(best_clr)


class _StepOverIKProbe:
    """Whole-body damped least-squares Jacobian IK solver for G1 carry step-over."""

    def __init__(self, root: Path, half: np.ndarray) -> None:
        self.probe = _Probe(root, tuple(float(x) for x in half))
        m = self.probe.model
        # Active vars: pelvis xyz (0:3), pelvis local roll/pitch (3:5), 27 active joints (skip waist roll/pitch 12,13).
        self.joint_idx = np.array([j for j in range(29) if j not in (12, 13)], dtype=np.int32)
        self.vel_cols = np.concatenate((np.array([0, 1, 2, 3, 4], dtype=np.int32), 6 + self.joint_idx))
        self.limits = m.jnt_range[m.actuator_trnid[:, 0]]
        self.pelvis_body = m.body("pelvis").id

    def solve_frame(
        self,
        *,
        pelvis_target: np.ndarray,
        yaw: float,
        pelvis_init: np.ndarray,
        quat_init: np.ndarray,
        q_init: np.ndarray,
        q_nominal: np.ndarray,
        left_ankle_target: np.ndarray,
        right_ankle_target: np.ndarray,
        ankle_rot_target: np.ndarray,
        left_pad_target: np.ndarray,
        right_pad_target: np.ndarray,
        box_pose7: np.ndarray,
        stance_side: str = "both",
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        m, d = self.probe.model, self.probe.data
        d.qpos[self.probe.box_qpos : self.probe.box_qpos + 7] = box_pose7
        p = np.asarray(pelvis_init, dtype=np.float64).copy()
        q_rot = _quat_norm(quat_init)
        q = np.asarray(q_init, dtype=np.float64).copy()
        yaw_q = _yaw_quat(yaw)

        eye_n = np.eye(len(self.vel_cols), dtype=np.float64)
        jp = np.empty((3, m.nv), dtype=np.float64)
        jr = np.empty((3, m.nv), dtype=np.float64)

        w_la_p = 6.0 if stance_side in ("left", "both") else 5.5
        w_ra_p = 6.0 if stance_side in ("right", "both") else 5.5
        w_la_r = 1.0
        w_ra_r = 1.0
        w_hand_p = 3.6
        w_hand_n = 0.35

        pad_targets = (left_pad_target, right_pad_target)
        ankle_targets = (left_ankle_target, right_ankle_target)
        ankle_pos_weights = (w_la_p, w_ra_p)
        ankle_rot_weights = (w_la_r, w_ra_r)

        for _ in range(18):
            self.probe.pose(p, q_rot, q)
            mj.mj_comPos(m, d)
            pads = self.probe.pad_positions()
            ankles = d.xpos[self.probe.ankles]

            rows, rhs = [], []
            # 1. Left & right inner palm pads on box opposite faces.
            for i, body in enumerate(self.probe.wrists):
                mj.mj_jac(m, d, jp, jr, pads[i], body)
                rows.append(w_hand_p * jp[:, self.vel_cols])
                rhs.append(w_hand_p * (pad_targets[i] - pads[i]))

                desired = pad_targets[1 - i] - pad_targets[i]
                desired /= max(float(np.linalg.norm(desired)), 1e-8)
                normal = d.xmat[body].reshape(3, 3)[:, 1] * (-1.0 if i == 0 else 1.0)
                rows.append(w_hand_n * (np.eye(3) - np.outer(normal, normal)) @ jr[:, self.vel_cols])
                rhs.append(w_hand_n * np.cross(normal, desired))

            # 2. Left & right ankle pitch positions + level yaw orientations.
            for i, body in enumerate(self.probe.ankles):
                mj.mj_jac(m, d, jp, jr, ankles[i], body)
                rows.append(ankle_pos_weights[i] * jp[:, self.vel_cols])
                rhs.append(ankle_pos_weights[i] * (ankle_targets[i] - ankles[i]))

                actual_r = d.xmat[body].reshape(3, 3)
                dr = _rot_err(ankle_rot_target, actual_r)
                rows.append(ankle_rot_weights[i] * jr[:, self.vel_cols])
                rhs.append(ankle_rot_weights[i] * dr)

            # 3. Pelvis position soft guidance + posture regularization toward prev & carry pose.
            pelvis_row = np.zeros((3, len(self.vel_cols)), dtype=np.float64)
            pelvis_row[:, :3] = np.diag([0.55, 0.70, 0.85])
            rows.append(pelvis_row)
            rhs.append(np.array([0.55, 0.70, 0.85]) * (pelvis_target - p))

            # Mild upright roll/pitch regularization.
            tilt_q = _quat_mul(_quat_conj(yaw_q), q_rot)
            tilt_err = -2.0 * (1.0 if tilt_q[0] >= 0.0 else -1.0) * tilt_q[1:3]
            tilt_row = np.zeros((2, len(self.vel_cols)), dtype=np.float64)
            tilt_row[0, 3] = 0.35
            tilt_row[1, 4] = 0.35
            rows.append(tilt_row)
            rhs.append(0.35 * tilt_err)

            q_reg = np.zeros((len(self.joint_idx), len(self.vel_cols)), dtype=np.float64)
            q_reg[:, 5:] = 0.10 * np.eye(len(self.joint_idx))
            rows.append(q_reg)
            rhs.append(0.10 * (q_init[self.joint_idx] - q[self.joint_idx]))

            q_nom = np.zeros((len(self.joint_idx), len(self.vel_cols)), dtype=np.float64)
            q_nom[:, 5:] = 0.05 * np.eye(len(self.joint_idx))
            rows.append(q_nom)
            rhs.append(0.05 * (q_nominal[self.joint_idx] - q[self.joint_idx]))

            jac = np.vstack(rows)
            b_vec = np.concatenate(rhs)
            inc = np.linalg.solve(jac.T @ jac + 2.5e-3 * eye_n, jac.T @ b_vec)
            scale = min(1.0, 0.14 / max(1e-8, float(np.abs(inc).max())))
            inc *= scale

            p[0] = float(np.clip(p[0] + inc[0], pelvis_target[0] - 0.05, pelvis_target[0] + 0.05))
            p[1] = float(np.clip(p[1] + inc[1], pelvis_target[1] - 0.09, pelvis_target[1] + 0.09))
            p[2] = float(np.clip(p[2] + inc[2], pelvis_target[2] - 0.08, pelvis_target[2] + 0.06))

            delta_tilt = np.array([1.0, 0.5 * inc[3], 0.5 * inc[4], 0.0], dtype=np.float64)
            q_cand = _quat_norm(_quat_mul(q_rot, delta_tilt))
            rel_tilt = _quat_mul(_quat_conj(yaw_q), q_cand)
            if rel_tilt[0] < 0.0:
                rel_tilt = -rel_tilt
            # Keep pelvis roll/pitch bounded and preserve target yaw exactly.
            rel_tilt[1] = float(np.clip(rel_tilt[1], -0.09, 0.09))
            rel_tilt[2] = float(np.clip(rel_tilt[2], -0.09, 0.09))
            rel_tilt[3] = 0.0
            q_rot = _quat_norm(_quat_mul(yaw_q, _quat_norm(rel_tilt)))

            q[self.joint_idx] = np.clip(
                q[self.joint_idx] + inc[5:],
                self.limits[self.joint_idx, 0],
                self.limits[self.joint_idx, 1],
            )

            # Early exit once ankles & pads are within 3 mm.
            self.probe.pose(p, q_rot, q)
            err_p = max(
                float(np.linalg.norm(pad_targets[0] - self.probe.pad_positions()[0])),
                float(np.linalg.norm(pad_targets[1] - self.probe.pad_positions()[1])),
                float(np.linalg.norm(ankle_targets[0] - d.xpos[self.probe.ankles[0]])),
                float(np.linalg.norm(ankle_targets[1] - d.xpos[self.probe.ankles[1]])),
            )
            if err_p < 0.003:
                break

        self.probe.pose(p, q_rot, q)
        _, _, leg_clr = self.probe.distances()
        return p, q_rot, q, float(leg_clr)


def plan_carry_stepover_segment(
    *,
    root: Path,
    half: np.ndarray,
    pelvis_start: np.ndarray,
    quat_start: np.ndarray,
    dof_nominal: np.ndarray,
    obj_pos_start: np.ndarray,
    obj_quat_start: np.ndarray,
    left_ankle_start: np.ndarray,
    right_ankle_start: np.ndarray,
    local_left: np.ndarray,
    hurdle: HurdleObstacle,
    fwd_xy: np.ndarray,
    s_pre_dist: float = 0.21,
    s_post_dist: float = 0.15,
    box_raise_m: float = 0.070,
    pelvis_crouch_m: float = 0.055,
    min_sole_clearance: float = 0.075,
) -> dict:
    """Plan a 5-substage bilateral-grasp step-over segment across one low hurdle.

    Substages:
      A (14f): weight shift onto right stance foot + raise carried box by box_raise_m
      B (30f): lead foot (left) parabolic/bell swing over hurdle (CAT 3D SDF verified)
      C (14f): double-support weight transfer onto planted left foot
      D (30f): trail foot (right) parabolic/bell swing over hurdle (CAT 3D SDF verified)
      E (14f): re-center pelvis, lower box back to nominal carry height, settle to dof_nominal
    """
    fwd = np.asarray(fwd_xy, dtype=np.float64).reshape(2)
    fwd /= max(float(np.linalg.norm(fwd)), 1e-8)
    left_dir = np.array([-fwd[1], fwd[0]], dtype=np.float64)
    yaw = float(math.atan2(fwd[1], fwd[0]))
    ankle_rot = _matrix(_yaw_quat(yaw))[:3, :3]

    p_start = np.asarray(pelvis_start, dtype=np.float64).reshape(3)
    q_start = _quat_norm(quat_start)
    dof_nom = np.asarray(dof_nominal, dtype=np.float64).reshape(29)
    obj_p0 = np.asarray(obj_pos_start, dtype=np.float64).reshape(3)
    obj_q0 = _quat_norm(obj_quat_start)
    la0 = np.asarray(left_ankle_start, dtype=np.float64).reshape(3)
    ra0 = np.asarray(right_ankle_start, dtype=np.float64).reshape(3)
    obj_rel = obj_p0 - p_start

    # Compute landing stride past the hurdle along fwd.
    chunky_clutter = hurdle.shape == "box" and (hurdle.radius_or_hx >= 0.070 or hurdle.z_top >= 0.125)
    eff_post_dist = max(float(s_post_dist), 0.18) if chunky_clutter else float(s_post_dist)
    stride_m = float(2.0 * hurdle.radius_or_hx + s_pre_dist + eff_post_dist)
    la1 = la0 + np.array([fwd[0] * stride_m, fwd[1] * stride_m, 0.0], dtype=np.float64)
    ra1 = ra0 + np.array([fwd[0] * stride_m, fwd[1] * stride_m, 0.0], dtype=np.float64)
    p_end = p_start + np.array([fwd[0] * stride_m, fwd[1] * stride_m, 0.0], dtype=np.float64)

    # Build CAT 3D-SDF-verified swing arcs for lead (left) and trail (right) ankles.
    n_swing = 34 if chunky_clutter else 30
    n_a, n_b, n_c, n_d, n_e = 14, n_swing, 14, n_swing, 14
    la_arc, clr_l = build_swing_foot_arc(
        la0, la1, hurdle, n_b, foot_yaw=yaw, min_sole_clearance=min_sole_clearance
    )
    ra_arc, clr_r = build_swing_foot_arc(
        ra0, ra1, hurdle, n_d, foot_yaw=yaw, min_sole_clearance=min_sole_clearance
    )

    n_total = n_a + n_b + n_c + n_d + n_e
    pelvis_tgt = np.empty((n_total, 3), dtype=np.float64)
    la_tgt = np.empty((n_total, 3), dtype=np.float64)
    ra_tgt = np.empty((n_total, 3), dtype=np.float64)
    obj_tgt = np.empty((n_total, 3), dtype=np.float64)
    stance_tags: list[str] = []

    lat_shift = 0.055
    p_mid_xy = 0.5 * (p_start[:2] + p_end[:2])
    z_nom = p_start[2]
    eff_crouch = min(float(pelvis_crouch_m), 0.045) if chunky_clutter else float(pelvis_crouch_m)
    z_dip = z_nom - eff_crouch

    idx = 0
    # Substage A: shift weight to right foot, raise box, dip pelvis slightly.
    for k in range(n_a):
        s = 0.5 * (1.0 - math.cos(math.pi * k / max(n_a - 1, 1)))
        pelvis_tgt[idx, :2] = p_start[:2] - s * lat_shift * left_dir
        pelvis_tgt[idx, 2] = z_nom + s * (z_dip - z_nom)
        la_tgt[idx], ra_tgt[idx] = la0, ra0
        obj_tgt[idx] = np.array([pelvis_tgt[idx, 0] + obj_rel[0], pelvis_tgt[idx, 1] + obj_rel[1], obj_p0[2] + s * box_raise_m])
        stance_tags.append("both")
        idx += 1

    # Substage B: left foot swings over hurdle, right foot planted at ra0.
    p_b0 = pelvis_tgt[idx - 1].copy()
    p_b1 = np.array([p_mid_xy[0] - lat_shift * left_dir[0], p_mid_xy[1] - lat_shift * left_dir[1], z_dip])
    for k in range(n_b):
        s = 0.5 * (1.0 - math.cos(math.pi * k / max(n_b - 1, 1)))
        pelvis_tgt[idx] = (1.0 - s) * p_b0 + s * p_b1
        la_tgt[idx] = la_arc[k]
        ra_tgt[idx] = ra0
        obj_tgt[idx] = np.array([pelvis_tgt[idx, 0] + obj_rel[0], pelvis_tgt[idx, 1] + obj_rel[1], obj_p0[2] + box_raise_m])
        stance_tags.append("right")
        idx += 1

    # Substage C: double-support weight transfer onto planted left foot (la1).
    p_c0 = pelvis_tgt[idx - 1].copy()
    p_c1 = np.array([p_mid_xy[0] + lat_shift * left_dir[0], p_mid_xy[1] + lat_shift * left_dir[1], z_dip])
    for k in range(n_c):
        s = 0.5 * (1.0 - math.cos(math.pi * k / max(n_c - 1, 1)))
        pelvis_tgt[idx] = (1.0 - s) * p_c0 + s * p_c1
        la_tgt[idx], ra_tgt[idx] = la1, ra0
        obj_tgt[idx] = np.array([pelvis_tgt[idx, 0] + obj_rel[0], pelvis_tgt[idx, 1] + obj_rel[1], obj_p0[2] + box_raise_m])
        stance_tags.append("both")
        idx += 1

    # Substage D: right foot swings over hurdle, left foot planted at la1.
    p_d0 = pelvis_tgt[idx - 1].copy()
    p_d1 = np.array([p_end[0] + lat_shift * left_dir[0], p_end[1] + lat_shift * left_dir[1], z_dip])
    for k in range(n_d):
        s = 0.5 * (1.0 - math.cos(math.pi * k / max(n_d - 1, 1)))
        pelvis_tgt[idx] = (1.0 - s) * p_d0 + s * p_d1
        la_tgt[idx] = la1
        ra_tgt[idx] = ra_arc[k]
        obj_tgt[idx] = np.array([pelvis_tgt[idx, 0] + obj_rel[0], pelvis_tgt[idx, 1] + obj_rel[1], obj_p0[2] + box_raise_m])
        stance_tags.append("left")
        idx += 1

    # Substage E: settle pelvis to p_end, lower box back to nominal carry height.
    p_e0 = pelvis_tgt[idx - 1].copy()
    for k in range(n_e):
        s = 0.5 * (1.0 - math.cos(math.pi * k / max(n_e - 1, 1)))
        pelvis_tgt[idx] = (1.0 - s) * p_e0 + s * p_end
        la_tgt[idx], ra_tgt[idx] = la1, ra1
        obj_tgt[idx] = np.array([pelvis_tgt[idx, 0] + obj_rel[0], pelvis_tgt[idx, 1] + obj_rel[1], obj_p0[2] + (1.0 - s) * box_raise_m])
        stance_tags.append("both")
        idx += 1

    # Solve whole-body IK at 3-frame knots, then interpolate smoothly to all 50 Hz frames.
    ik_probe = _StepOverIKProbe(root, half)
    axis = _matrix(obj_q0) @ np.asarray(local_left, dtype=np.float64)

    knot_ids = np.unique(np.r_[np.arange(0, n_total, 3), n_total - 1])
    knot_p = np.empty((len(knot_ids), 3), dtype=np.float64)
    knot_qrot = np.empty((len(knot_ids), 4), dtype=np.float64)
    knot_q = np.empty((len(knot_ids), 29), dtype=np.float64)

    cur_p = p_start.copy()
    cur_qrot = q_start.copy()
    cur_q = dof_nom.copy()
    min_leg_box = np.inf
    extra_box_lift = 0.0
    target_leg_box_clr = 0.024 if chunky_clutter else max(LEG_CLEARANCE + 0.004, 0.021)
    t_e0 = n_a + n_b + n_c + n_d

    for ki, t in enumerate(knot_ids):
        e_scale = 1.0 if t < t_e0 else (1.0 - 0.5 * (1.0 - math.cos(math.pi * (t - t_e0) / max(n_e - 1, 1))))
        box_p = obj_tgt[t].copy()
        box_p[2] += extra_box_lift * e_scale
        box7 = np.r_[box_p, obj_q0]
        p_sol, qr_sol, q_sol, leg_clr = ik_probe.solve_frame(
            pelvis_target=pelvis_tgt[t],
            yaw=yaw,
            pelvis_init=cur_p,
            quat_init=cur_qrot,
            q_init=cur_q,
            q_nominal=dof_nom,
            left_ankle_target=la_tgt[t],
            right_ankle_target=ra_tgt[t],
            ankle_rot_target=ankle_rot,
            left_pad_target=box_p + axis,
            right_pad_target=box_p - axis,
            box_pose7=box7,
            stance_side=stance_tags[t],
        )
        retries = 0
        while (
            leg_clr < target_leg_box_clr
            and retries < 4
            and extra_box_lift < 0.14
            and (box_p[2] - pelvis_tgt[t, 2]) < 0.42
        ):
            # Raise box further if lifted thigh approaches box bottom.
            step_lift = 0.022
            if t < t_e0:
                extra_box_lift += step_lift
            box_p[2] += step_lift
            retries += 1
            p_sol, qr_sol, q_sol, leg_clr = ik_probe.solve_frame(
                pelvis_target=pelvis_tgt[t],
                yaw=yaw,
                pelvis_init=p_sol,
                quat_init=qr_sol,
                q_init=q_sol,
                q_nominal=dof_nom,
                left_ankle_target=la_tgt[t],
                right_ankle_target=ra_tgt[t],
                ankle_rot_target=ankle_rot,
                left_pad_target=box_p + axis,
                right_pad_target=box_p - axis,
                box_pose7=np.r_[box_p, obj_q0],
                stance_side=stance_tags[t],
            )
        obj_tgt[t, 2] = box_p[2]

        min_leg_box = min(min_leg_box, leg_clr)
        knot_p[ki], knot_qrot[ki], knot_q[ki] = p_sol, qr_sol, q_sol
        cur_p, cur_qrot, cur_q = p_sol, qr_sol, q_sol

    # Pin final frame cleanly back to nominal carry posture and height at p_end.
    knot_p[-1] = p_end
    knot_qrot[-1] = q_start
    knot_q[-1] = dof_nom
    obj_tgt[-1] = np.array([p_end[0] + obj_rel[0], p_end[1] + obj_rel[1], obj_p0[2]])

    times = np.arange(n_total, dtype=np.float64)
    pelvis_seq = np.column_stack([np.interp(times, knot_ids, knot_p[:, j]) for j in range(3)]).astype(np.float32)
    q_seq = np.column_stack([np.interp(times, knot_ids, knot_q[:, j]) for j in range(29)]).astype(np.float32)
    obj_seq = np.column_stack([np.interp(times, knot_ids, obj_tgt[knot_ids, j]) for j in range(3)]).astype(np.float32)
    obj_seq_q = np.tile(obj_q0.astype(np.float32), (n_total, 1))

    quat_seq = np.empty((n_total, 4), dtype=np.float32)
    for k_i in range(len(knot_ids) - 1):
        t0, t1 = int(knot_ids[k_i]), int(knot_ids[k_i + 1])
        for t in range(t0, t1 + 1):
            u = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            quat_seq[t] = _slerp(knot_qrot[k_i], knot_qrot[k_i + 1], u).astype(np.float32)

    # Verify actual FK sole clearance and palm tracking error across all frames.
    probe = ik_probe.probe
    d = probe.data
    min_foot_hurdle = min(clr_l, clr_r)
    max_palm_drift = 0.0
    for t in range(n_total):
        d.qpos[probe.box_qpos : probe.box_qpos + 7] = np.r_[obj_seq[t], obj_seq_q[t]]
        probe.pose(pelvis_seq[t], quat_seq[t], q_seq[t])
        pads = probe.pad_positions()
        drift = max(
            float(np.linalg.norm(pads[0] - (obj_seq[t] + axis))),
            float(np.linalg.norm(pads[1] - (obj_seq[t] - axis))),
        )
        max_palm_drift = max(max_palm_drift, drift)
        if n_a <= t < n_a + n_b:
            c = sole_hurdle_clearance_3d((hurdle,), d.xpos[probe.ankles[0]], d.xquat[probe.ankles[0]])
            min_foot_hurdle = min(min_foot_hurdle, c)
        elif n_a + n_b + n_c <= t < n_a + n_b + n_c + n_d:
            c = sole_hurdle_clearance_3d((hurdle,), d.xpos[probe.ankles[1]], d.xquat[probe.ankles[1]])
            min_foot_hurdle = min(min_foot_hurdle, c)

    return {
        "pelvis_seq": pelvis_seq,
        "quat_seq": quat_seq,
        "q_seq": q_seq,
        "obj_pos_seq": obj_seq,
        "obj_quat_seq": obj_seq_q,
        "stride_m": float(stride_m),
        "ref_min_foot_hurdle_clearance_m": float(min_foot_hurdle),
        "ref_min_leg_box_clearance_m": float(min_leg_box),
        "max_palm_drift_m": float(max_palm_drift),
    }
