"""Obstacle-aware V8 carry CF-Gen integrating 2D potential fields into V7 carry geometry."""
from functools import lru_cache
import math
from pathlib import Path

import numpy as np

from .data import DT, pack_reference
from .geometry_v7 import _CarryGeometry, _probe
from .obstacles_v8 import ObstacleScene
from .potential_field_v8 import _body_clearance, _rot2, _wrap_angle, choose_preplace_pose, plan_carry_se2_path
from .sim import _generator, _matrix
from .stepover_v8 import plan_carry_stepover_segment


def _yaw_from_quat(q: np.ndarray) -> float:
    w, x, y, z = [float(v) for v in np.asarray(q, dtype=np.float64).reshape(4)]
    return float(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _smooth_weights(n: int) -> np.ndarray:
    if n <= 1:
        return np.zeros(max(1, n), dtype=np.float32)
    t = np.linspace(0.0, 1.0, int(n), dtype=np.float64)
    return (0.5 * (1.0 - np.cos(math.pi * t))).astype(np.float32)


def _smooth_lerp(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    a_arr = np.asarray(a, dtype=np.float32)
    b_arr = np.asarray(b, dtype=np.float32)
    w = _smooth_weights(n)[:, None]
    return (1.0 - w) * a_arr[None, :] + w * b_arr[None, :]


def _smooth_slerp(q0: np.ndarray, q1: np.ndarray, n: int) -> np.ndarray:
    a = np.asarray(q0, dtype=np.float64).reshape(4)
    b = np.asarray(q1, dtype=np.float64).reshape(4)
    a /= max(float(np.linalg.norm(a)), 1e-8)
    b /= max(float(np.linalg.norm(b)), 1e-8)
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    w = _smooth_weights(n).astype(np.float64)
    if dot > 0.9995:
        out = (1.0 - w)[:, None] * a[None, :] + w[:, None] * b[None, :]
    else:
        theta0 = math.acos(min(1.0, dot))
        sin0 = math.sin(theta0)
        s0 = np.sin((1.0 - w) * theta0) / sin0
        s1 = np.sin(w * theta0) / sin0
        out = s0[:, None] * a[None, :] + s1[:, None] * b[None, :]
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-8)
    return out.astype(np.float32)


class _CarryAvoidGeometry(_CarryGeometry):
    """V8 carry generator: V7 grasp/lift/lower IK + potential-field carry SE(2) + V2 hurdle step-over."""

    obstacle_scene: ObstacleScene | None = None
    avoid_mode: str = "coupled"
    planner_cfg: dict | None = None
    last_diagnostics: dict | None = None
    root_path: Path | None = None

    def _solve_level_grasp_ik(
        self,
        *,
        pelvis_pos: np.ndarray,
        pelvis_quat: np.ndarray,
        left_ankle_pos: np.ndarray,
        left_ankle_quat: np.ndarray,
        right_ankle_pos: np.ndarray,
        right_ankle_quat: np.ndarray,
        left_palm_pos: np.ndarray,
        right_palm_pos: np.ndarray,
        seed_joint_pos: np.ndarray,
        wrist_level_weight: float = 7.5,
        wrist_z_bias_m: float = 0.030,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Analytical MuJoCo damped-LS grasp/place IK keeping forearms nearly horizontal on short/low boxes."""
        import mujoco as mj
        from policy.omnicontact.CFgen_meta1_loco import DEFAULT_PELVIS_Z

        m, d = self.probe.model, self.probe.data
        joint_idx = np.array([j for j in range(29) if j not in (12, 13)], dtype=np.int32)
        vel_cols = np.concatenate((np.array([2, 4], dtype=np.int32), 6 + joint_idx))
        limits = self.probe.limits.copy()
        limits[14, 0] = max(limits[14, 0], 0.0)
        lo = np.concatenate((np.array([0.44, 0.0], dtype=np.float64), limits[joint_idx, 0]))
        hi = np.concatenate((np.array([float(DEFAULT_PELVIS_Z), 0.62], dtype=np.float64), limits[joint_idx, 1]))
        eye_n = np.eye(len(vel_cols), dtype=np.float64)

        yaw = _yaw_from_quat(pelvis_quat)
        hy = 0.5 * yaw
        yaw_q = np.array([math.cos(hy), 0.0, 0.0, math.sin(hy)], dtype=np.float64)
        la_rot = _matrix(np.asarray(left_ankle_quat, dtype=np.float64))
        ra_rot = _matrix(np.asarray(right_ankle_quat, dtype=np.float64))

        target_z = 0.5 * (float(left_palm_pos[2]) + float(right_palm_pos[2]))
        pel_z_tgt = float(np.clip(target_z + 0.04, 0.50, float(DEFAULT_PELVIS_Z)))
        p = np.asarray(pelvis_pos, dtype=np.float64).reshape(3).copy()
        p[2] = pel_z_tgt
        q = np.asarray(seed_joint_pos, dtype=np.float64).reshape(29).copy()
        squat_drop = max(0.0, float(DEFAULT_PELVIS_Z) - p[2])
        if squat_drop > 0.08:
            init_pitch = float(np.clip(0.8 * squat_drop, 0.05, 0.25))
            hp = 0.5 * init_pitch
            wy, zy = yaw_q[0], yaw_q[3]
            wp, yp = math.cos(hp), math.sin(hp)
            q_rot = np.array([wy * wp, -zy * yp, wy * yp, zy * wp], dtype=np.float64)
            # Warm-start knee/hip/ankle squat flexion when seeding from an upright stance (e.g. phase 11 or 24).
            if float(q[3]) < 0.70 and float(q[9]) < 0.70:
                d_knee = float(np.clip(4.0 * squat_drop, 0.25, 1.05))
                for k_i, h_i, a_i in ((3, 0, 4), (9, 6, 10)):
                    q[k_i] = float(np.clip(q[k_i] + d_knee, limits[k_i, 0], limits[k_i, 1]))
                    q[h_i] = float(np.clip(q[h_i] - 0.55 * d_knee, limits[h_i, 0], limits[h_i, 1]))
                    q[a_i] = float(np.clip(q[a_i] - 0.45 * d_knee, limits[a_i, 0], limits[a_i, 1]))
        else:
            q_rot = np.asarray(pelvis_quat, dtype=np.float64).reshape(4).copy()
            q_rot /= max(float(np.linalg.norm(q_rot)), 1e-8)

        pad_targets = (
            np.asarray(left_palm_pos, dtype=np.float64).reshape(3),
            np.asarray(right_palm_pos, dtype=np.float64).reshape(3),
        )
        ankle_targets = (
            np.asarray(left_ankle_pos, dtype=np.float64).reshape(3),
            np.asarray(right_ankle_pos, dtype=np.float64).reshape(3),
        )
        ankle_rots = (la_rot, ra_rot)
        jp = np.empty((3, m.nv), dtype=np.float64)
        jp_w = np.empty((3, m.nv), dtype=np.float64)
        jr = np.empty((3, m.nv), dtype=np.float64)
        q_nom = np.asarray(seed_joint_pos, dtype=np.float64).reshape(29)

        def _rot_err(tgt_m: np.ndarray, cur_m: np.ndarray) -> np.ndarray:
            return 0.5 * np.cross(cur_m.T, tgt_m.T).sum(axis=0)

        def _extract_pitch(cur_q: np.ndarray) -> float:
            rel = np.array([
                yaw_q[0] * cur_q[0] + yaw_q[3] * cur_q[3],
                yaw_q[0] * cur_q[1] + yaw_q[3] * cur_q[2],
                yaw_q[0] * cur_q[2] - yaw_q[3] * cur_q[1],
                yaw_q[0] * cur_q[3] - yaw_q[3] * cur_q[0],
            ], dtype=np.float64)
            if rel[0] < 0.0:
                rel = -rel
            return float(2.0 * math.atan2(rel[2], max(abs(rel[0]), 1e-8)))

        for _ in range(65):
            self.probe.pose(p, q_rot, q)
            mj.mj_comPos(m, d)
            pads = self.probe.pad_positions()
            ankles = d.xpos[self.probe.ankles]
            wrists = d.xpos[self.probe.wrists]

            rows, rhs = [], []
            for i, body in enumerate(self.probe.wrists):
                mj.mj_jac(m, d, jp, jr, pads[i], body)
                rows.append(45.0 * jp[:, vel_cols])
                rhs.append(45.0 * (pad_targets[i] - pads[i]))

                desired = pad_targets[1 - i] - pad_targets[i]
                desired /= max(float(np.linalg.norm(desired)), 1e-8)
                normal = d.xmat[body].reshape(3, 3)[:, 1] * (-1.0 if i == 0 else 1.0)
                rows.append(5.0 * (np.eye(3) - np.outer(normal, normal)) @ jr[:, vel_cols])
                rhs.append(5.0 * np.cross(normal, desired))

                if wrist_level_weight > 0.0 and target_z < 0.72:
                    mj.mj_jac(m, d, jp_w, jr, wrists[i], body)
                    rows.append((wrist_level_weight * (jp_w[2, vel_cols] - jp[2, vel_cols]))[None, :])
                    rhs.append(np.array([wrist_level_weight * (wrist_z_bias_m - (wrists[i, 2] - pads[i, 2]))]))

            for i, body in enumerate(self.probe.ankles):
                mj.mj_jac(m, d, jp, jr, ankles[i], body)
                rows.append(28.0 * jp[:, vel_cols])
                rhs.append(28.0 * (ankle_targets[i] - ankles[i]))
                dr = _rot_err(ankle_rots[i], d.xmat[body].reshape(3, 3))
                rows.append(6.0 * jr[:, vel_cols])
                rhs.append(6.0 * dr)

            pitch_now = _extract_pitch(q_rot)
            if target_z < 0.72:
                row_p = np.zeros((2, len(vel_cols)), dtype=np.float64)
                row_p[0, 0] = 0.75
                row_p[1, 1] = 0.35
                rows.append(row_p)
                rhs.append(np.array([0.75 * (pel_z_tgt - p[2]), 0.35 * (0.24 - pitch_now)]))

            q_reg = np.zeros((len(joint_idx), len(vel_cols)), dtype=np.float64)
            q_reg[:, 2:] = 0.04 * np.eye(len(joint_idx))
            rows.append(q_reg)
            rhs.append(0.04 * (q_nom[joint_idx] - q[joint_idx]))

            jac = np.vstack(rows)
            b_vec = np.concatenate(rhs)
            x_cur = np.concatenate((np.array([p[2], pitch_now], dtype=np.float64), q[joint_idx]))
            H = jac.T @ jac + 2e-3 * eye_n
            g = jac.T @ b_vec
            free = np.ones(len(vel_cols), dtype=bool)
            inc = np.zeros(len(vel_cols), dtype=np.float64)
            for _as in range(6):
                idx_f = np.flatnonzero(free)
                if len(idx_f) == 0:
                    break
                inc_try = np.zeros(len(vel_cols), dtype=np.float64)
                inc_try[idx_f] = np.linalg.solve(H[np.ix_(idx_f, idx_f)], g[idx_f])
                blocked = ((x_cur <= lo + 1e-6) & (inc_try < 0.0)) | ((x_cur >= hi - 1e-6) & (inc_try > 0.0))
                inc = inc_try
                if not np.any(blocked & free):
                    break
                free &= ~blocked
            inc *= min(1.0, 0.16 / max(1e-8, float(np.abs(inc).max())))

            p[2] = float(np.clip(p[2] + inc[0], lo[0], hi[0]))
            next_pitch = float(np.clip(pitch_now + inc[1], lo[1], hi[1]))
            hp = 0.5 * next_pitch
            wp, yp = math.cos(hp), math.sin(hp)
            wy, zy = yaw_q[0], yaw_q[3]
            q_rot = np.array([wy * wp, -zy * yp, wy * yp, zy * wp], dtype=np.float64)
            q_rot /= max(float(np.linalg.norm(q_rot)), 1e-8)

            q[joint_idx] = np.clip(q[joint_idx] + inc[2:], limits[joint_idx, 0], limits[joint_idx, 1])

            self.probe.pose(p, q_rot, q)
            pads_now = self.probe.pad_positions()
            wrists_now = d.xpos[self.probe.wrists]
            err = max(
                float(np.linalg.norm(pad_targets[0] - pads_now[0])),
                float(np.linalg.norm(pad_targets[1] - pads_now[1])),
                float(np.linalg.norm(ankle_targets[0] - d.xpos[self.probe.ankles[0]])),
                float(np.linalg.norm(ankle_targets[1] - d.xpos[self.probe.ankles[1]])),
            )
            if err < 0.0025 and (target_z >= 0.72 or max(wrists_now[0, 2] - pads_now[0, 2], wrists_now[1, 2] - pads_now[1, 2]) <= 0.055):
                break

        self.probe.pose(p, q_rot, q)
        pads_f = self.probe.pad_positions()
        ank_f = d.xpos[self.probe.ankles]
        pad_err = max(float(np.linalg.norm(pad_targets[0] - pads_f[0])), float(np.linalg.norm(pad_targets[1] - pads_f[1])))
        ank_err = max(float(np.linalg.norm(ankle_targets[0] - ank_f[0])), float(np.linalg.norm(ankle_targets[1] - ank_f[1])))
        if pad_err <= 0.015 and ank_err <= 0.012:
            return p.astype(np.float32), q_rot.astype(np.float32), q.astype(np.float32)

        return super()._solve_fixed_feet_hand_ik(
            pelvis_pos=pelvis_pos,
            pelvis_quat=pelvis_quat,
            left_ankle_pos=left_ankle_pos,
            left_ankle_quat=left_ankle_quat,
            right_ankle_pos=right_ankle_pos,
            right_ankle_quat=right_ankle_quat,
            left_palm_pos=left_palm_pos,
            right_palm_pos=right_palm_pos,
            seed_joint_pos=seed_joint_pos,
            **self.ik_params,
        )

    def generate(
        self,
        pelvis_pos: np.ndarray,
        pelvis_quat: np.ndarray,
        obj_pos: np.ndarray,
        obj_quat: np.ndarray,
        box_half_dims: np.ndarray = np.array([0.2, 0.3, 0.15]),
        target_obj_pos: np.ndarray = np.array([1.0, 1.0, 0.5]),
    ):
        if self.obstacle_scene is None:
            self.last_diagnostics = None
            return super().generate(
                pelvis_pos,
                pelvis_quat,
                obj_pos,
                obj_quat,
                box_half_dims=box_half_dims,
                target_obj_pos=target_obj_pos,
            )

        from common.utils import align_quat_hemisphere, quat_apply, quat_conjugate, quat_mul, yaw_quat, yaw_to_quat
        from policy.omnicontact.CFgen_meta1_loco import (
            DEFAULT_JOINT_POS_MJ,
            DEFAULT_PELVIS_Z,
            _append_contactloco_recover,
            _append_contactloco_turn,
            _append_contactloco_walk,
            _append_fk_block,
            _append_loco_approach,
            _fk_reference_sequence,
            _fk_reference_sequence_from_joints,
            _object_sequence_in_base_frame,
        )

        pelvis_pos0 = np.asarray(pelvis_pos, dtype=np.float32).copy()
        pelvis_quat0 = np.asarray(pelvis_quat, dtype=np.float32).copy()
        obj_pos0 = np.asarray(obj_pos, dtype=np.float32).copy()
        obj_quat0 = np.asarray(obj_quat, dtype=np.float32).copy()
        target_obj_pos = np.asarray(target_obj_pos, dtype=np.float32).copy()
        half_dims = np.asarray(box_half_dims, dtype=np.float32).reshape(3)

        # Phase 11: approach pickup face (use empty-handed SE2 obstacle avoidance for far/obstructed spawns).
        face, target_yaw_quat, target_yaw = self._get_target_face_info(obj_pos0, obj_quat0, pelvis_pos0, half_dims)
        b = self._new_builder()
        fwd13 = quat_apply(target_yaw_quat, np.array([1.0, 0.0, 0.0], dtype=np.float32)).astype(np.float32)
        face_pos = np.asarray(face["pos"], dtype=np.float32).reshape(3)
        pelvis_p11_target = np.array(
            [
                face_pos[0] - fwd13[0] * self.cfg["phase11_pregrasp_standoff_dist"],
                face_pos[1] - fwd13[1] * self.cfg["phase11_pregrasp_standoff_dist"],
                DEFAULT_PELVIS_Z,
            ],
            dtype=np.float32,
        )
        has_2d_obs_p11 = bool(self.obstacle_scene.boxes or self.obstacle_scene.cylinders or self.obstacle_scene.tables)
        if has_2d_obs_p11 and (
            _body_clearance(self.obstacle_scene, pelvis_p11_target[:2], float(target_yaw)) < 0.06
            or (self.obstacle_scene.hurdles and float(pelvis_p11_target[0]) > float(obj_pos0[0]) + 0.12)
        ):
            probe_pelvis = np.array(
                [float(obj_pos0[0]) - 0.85, float(obj_pos0[1]), float(obj_pos0[2])],
                dtype=np.float32,
            )
            face, target_yaw_quat, target_yaw = self._get_target_face_info(obj_pos0, obj_quat0, probe_pelvis, half_dims)
            fwd13 = quat_apply(target_yaw_quat, np.array([1.0, 0.0, 0.0], dtype=np.float32)).astype(np.float32)
            face_pos = np.asarray(face["pos"], dtype=np.float32).reshape(3)
            pelvis_p11_target = np.array(
                [
                    face_pos[0] - fwd13[0] * self.cfg["phase11_pregrasp_standoff_dist"],
                    face_pos[1] - fwd13[1] * self.cfg["phase11_pregrasp_standoff_dist"],
                    DEFAULT_PELVIS_Z,
                ],
                dtype=np.float32,
            )

        p11_dist = float(np.linalg.norm(pelvis_p11_target[:2] - pelvis_pos0[:2]))
        min_seg_clr = float(
            min(
                _body_clearance(
                    self.obstacle_scene,
                    (1.0 - t_s) * pelvis_pos0[:2].astype(np.float64) + t_s * pelvis_p11_target[:2].astype(np.float64),
                    float(target_yaw),
                )
                for t_s in np.linspace(0.0, 1.0, 16)
            )
        ) if has_2d_obs_p11 else float("inf")

        p11_diag: dict | None = None
        if self.avoid_mode != "flat" and has_2d_obs_p11 and (p11_dist > 0.30 or min_seg_clr < 0.08):
            p11_plan = plan_carry_se2_path(
                start_xy=pelvis_pos0[:2],
                start_yaw=_yaw_from_quat(yaw_quat(pelvis_quat0)),
                goal_obj_xy=pelvis_p11_target[:2],
                local_box_xy=np.zeros(2, dtype=np.float64),
                local_box_yaw=0.0,
                box_half_xy=np.array([0.05, 0.05], dtype=np.float64),
                scene=self.obstacle_scene,
                mode="pelvis_only",
                goal_xy_override=pelvis_p11_target[:2].astype(np.float64),
                goal_yaw_override=float(target_yaw),
                carry_box_bottom_z=1.5,
                **dict(self.planner_cfg or {}),
            )
            n_p11 = len(p11_plan.xy)
            base_pos_p11 = np.column_stack(
                (p11_plan.xy.astype(np.float32), np.full(n_p11, float(DEFAULT_PELVIS_Z), dtype=np.float32))
            )
            base_quat_p11 = align_quat_hemisphere(
                np.array([yaw_to_quat(float(yw)).astype(np.float32) for yw in p11_plan.yaw], dtype=np.float32)
            )
            fk_p11 = _fk_reference_sequence(base_pos_p11, base_quat_p11, DEFAULT_JOINT_POS_MJ)
            _append_fk_block(
                b,
                11,
                fk_refs=fk_p11,
                object_pos=obj_pos0,
                object_quat=obj_quat0,
                contact=self._contact0,
            )
            b.pad(11, contact=self._contact0, count=8)
            p11_diag = dict(p11_plan.diagnostics)
        else:
            _append_loco_approach(
                b,
                pelvis_start=pelvis_pos0,
                pelvis_target=pelvis_p11_target,
                yaw_start=yaw_quat(pelvis_quat0),
                yaw_target=target_yaw_quat,
                step_linear=self.step_linear,
                step_angular=self.step_angular,
                object_pos=obj_pos0,
                object_quat=obj_quat0,
            )
        phase11_pelvis_pos = b.last("base_p").copy()
        phase11_pelvis_quat = b.last("base_q").copy()

        # Phase 12: high-lift behind table edge -> wide pre-clamp over box -> symmetric clamp.
        grasp_targets = self._grasp_targets(obj_pos0, face, target_yaw_quat)
        lw_contact = np.asarray(grasp_targets["lw_contact"], dtype=np.float32).reshape(3)
        rw_contact = np.asarray(grasp_targets["rw_contact"], dtype=np.float32).reshape(3)
        hand_axis_u = (lw_contact - rw_contact).astype(np.float32)
        hand_axis_u /= max(float(np.linalg.norm(hand_axis_u)), 1e-6)
        table1_top = float(obj_pos0[2] - half_dims[2])

        q_phase11 = DEFAULT_JOINT_POS_MJ.copy()
        pelvis_contact, pelvis_quat_contact, q_contact = self._solve_level_grasp_ik(
            pelvis_pos=b.last("base_p"),
            pelvis_quat=b.last("base_q"),
            left_ankle_pos=b.last("la_p"),
            left_ankle_quat=b.last("la_q"),
            right_ankle_pos=b.last("ra_p"),
            right_ankle_quat=b.last("ra_q"),
            left_palm_pos=lw_contact,
            right_palm_pos=rw_contact,
            seed_joint_pos=q_phase11,
        )

        # 12a: raise hands high behind the table front lip while staying planted.
        z_hover = float(min(1.00, max(float(lw_contact[2]) + 0.12, table1_top + 0.20)))
        lw_hover = (lw_contact - fwd13 * 0.14 + hand_axis_u * 0.06).astype(np.float32)
        rw_hover = (rw_contact - fwd13 * 0.14 - hand_axis_u * 0.06).astype(np.float32)
        lw_hover[2] = z_hover
        rw_hover[2] = z_hover
        p_hover, qrot_hover, q_hover = self._solve_fixed_feet_hand_ik(
            pelvis_pos=phase11_pelvis_pos,
            pelvis_quat=phase11_pelvis_quat,
            left_ankle_pos=b.last("la_p"),
            left_ankle_quat=b.last("la_q"),
            right_ankle_pos=b.last("ra_p"),
            right_ankle_quat=b.last("ra_q"),
            left_palm_pos=lw_hover,
            right_palm_pos=rw_hover,
            seed_joint_pos=q_phase11,
            pelvis_z_min=float(DEFAULT_PELVIS_Z) - 0.05,
            **self.ik_params,
        )

        # 12b: reach forward over table lip and descend to wide side pre-clamp pose.
        pre_lat = float(np.clip(0.06 - 0.15 * max(0.0, float(face["w"]) - 0.12), 0.035, 0.055))
        lw_pre = (lw_contact + hand_axis_u * pre_lat).astype(np.float32)
        rw_pre = (rw_contact - hand_axis_u * pre_lat).astype(np.float32)
        p_pre, qrot_pre, q_pre = self._solve_level_grasp_ik(
            pelvis_pos=pelvis_contact,
            pelvis_quat=pelvis_quat_contact,
            left_ankle_pos=b.last("la_p"),
            left_ankle_quat=b.last("la_q"),
            right_ankle_pos=b.last("ra_p"),
            right_ankle_quat=b.last("ra_q"),
            left_palm_pos=lw_pre,
            right_palm_pos=rw_pre,
            seed_joint_pos=q_contact,
        )

        n12a = 24
        n12b = max(24, int(abs(float(p_pre[2]) - float(p_hover[2])) * self.cfg["courch_vel"]))
        n12c = 16
        q_seq12 = np.concatenate(
            (
                _smooth_lerp(q_phase11, q_hover, n12a),
                _smooth_lerp(q_hover, q_pre, n12b)[1:],
                _smooth_lerp(q_pre, q_contact, n12c)[1:],
            ),
            axis=0,
        )
        p_seq12 = np.concatenate(
            (
                _smooth_lerp(phase11_pelvis_pos, p_hover, n12a),
                _smooth_lerp(p_hover, p_pre, n12b)[1:],
                _smooth_lerp(p_pre, pelvis_contact, n12c)[1:],
            ),
            axis=0,
        )
        qrot_seq12 = np.concatenate(
            (
                _smooth_slerp(phase11_pelvis_quat, qrot_hover, n12a),
                _smooth_slerp(qrot_hover, qrot_pre, n12b)[1:],
                _smooth_slerp(qrot_pre, pelvis_quat_contact, n12c)[1:],
            ),
            axis=0,
        )
        self._append_joint_fk_phase(
            b,
            12,
            obj_pos=obj_pos0,
            obj_quat=obj_quat0,
            qseq=q_seq12,
            pelvis_seq=p_seq12,
            pelvis_quat_seq=qrot_seq12,
            contact=self._contact0,
        )

        # Phase 21: clamp dwell -> pure vertical lift-off -> smooth retract to natural waist-height carry
        # while always clearing both pickup and goal solid tabletops cleanly.
        carry_z = float(
            np.clip(
                max(
                    0.62 + float(half_dims[2]),
                    float(obj_pos0[2]) + 0.12,
                    float(target_obj_pos[2]) + 0.12,
                ),
                0.68,
                0.86,
            )
        )
        lift_z = float(min(carry_z, max(min(carry_z, float(obj_pos0[2]) + 0.10), float(obj_pos0[2]) + 0.07)))
        hand_axis21 = (lw_contact - rw_contact).astype(np.float32)
        hand_axis21 /= max(float(np.linalg.norm(hand_axis21)), 1e-6)
        hand_half_width21 = float(face["w"])

        o21_lift = np.array([obj_pos0[0], obj_pos0[1], lift_z], dtype=np.float32)
        lw21_lift = (o21_lift + hand_axis21 * hand_half_width21).astype(np.float32)
        rw21_lift = (o21_lift - hand_axis21 * hand_half_width21).astype(np.float32)
        p_lift_seed = pelvis_contact.copy()
        p_lift_seed[2] = float(min(float(DEFAULT_PELVIS_Z), float(pelvis_contact[2]) + (lift_z - float(obj_pos0[2]))))
        q_lift_seed = q_contact.copy()
        p_lift, qrot_lift, q_lift = self._solve_fixed_feet_hand_ik(
            pelvis_pos=p_lift_seed,
            pelvis_quat=pelvis_quat_contact,
            left_ankle_pos=b.last("la_p"),
            left_ankle_quat=b.last("la_q"),
            right_ankle_pos=b.last("ra_p"),
            right_ankle_quat=b.last("ra_q"),
            left_palm_pos=lw21_lift,
            right_palm_pos=rw21_lift,
            seed_joint_pos=q_lift_seed,
            object_pos=o21_lift,
            **self.ik_params,
        )

        q21_target = q_lift.copy()
        q21_target[:15] = DEFAULT_JOINT_POS_MJ[:15]
        pelvis_p21_target = phase11_pelvis_pos.copy()
        pelvis_p21_target[2] = float(DEFAULT_PELVIS_Z)
        pelvis_quat_p21_seed = yaw_quat(pelvis_quat_contact).astype(np.float32)
        o21_target = pelvis_p21_target.copy()
        carry_fwd = float(np.clip(2.0 * float(face["w"]), 0.20, 0.34))
        local_o21_xy = np.array([carry_fwd, 0.0, 0.0], dtype=np.float32)
        o21_target[:2] = (pelvis_p21_target + quat_apply(pelvis_quat_p21_seed, local_o21_xy))[:2]
        o21_target[2] = carry_z
        lw21_target = (o21_target + hand_axis21 * hand_half_width21).astype(np.float32)
        rw21_target = (o21_target - hand_axis21 * hand_half_width21).astype(np.float32)

        pelvis_p21_target, pelvis_quat_p21_target, q21_target = self._solve_fixed_feet_hand_ik(
            pelvis_pos=pelvis_p21_target,
            pelvis_quat=pelvis_quat_p21_seed,
            left_ankle_pos=b.last("la_p"),
            left_ankle_quat=b.last("la_q"),
            right_ankle_pos=b.last("ra_p"),
            right_ankle_quat=b.last("ra_q"),
            left_palm_pos=lw21_target,
            left_palm_quat=None,
            right_palm_pos=rw21_target,
            right_palm_quat=None,
            seed_joint_pos=q21_target,
            object_pos=o21_target,
            pelvis_z_min=DEFAULT_PELVIS_Z,
            **self.ik_params,
        )

        n21a = 12  # stationary clamp dwell
        n21b = 20  # pure vertical lift-off
        n21c = max(32, int(abs(float(pelvis_p21_target[2]) - float(p_lift[2])) * self.cfg["courch_vel"]))
        obj_p21_start = b.last("obj_p").astype(np.float32)
        obj_seq21 = np.concatenate(
            (
                np.repeat(obj_p21_start[None, :], n21a, axis=0),
                _smooth_lerp(obj_p21_start, o21_lift, n21b)[1:],
                _smooth_lerp(o21_lift, o21_target, n21c)[1:],
            ),
            axis=0,
        )
        q_seq21 = np.concatenate(
            (
                np.repeat(q_contact[None, :], n21a, axis=0),
                _smooth_lerp(q_contact, q_lift, n21b)[1:],
                _smooth_lerp(q_lift, q21_target, n21c)[1:],
            ),
            axis=0,
        )
        p_seq21 = np.concatenate(
            (
                np.repeat(pelvis_contact[None, :], n21a, axis=0),
                _smooth_lerp(pelvis_contact, p_lift, n21b)[1:],
                _smooth_lerp(p_lift, pelvis_p21_target, n21c)[1:],
            ),
            axis=0,
        )
        qrot_seq21 = np.concatenate(
            (
                np.repeat(pelvis_quat_contact[None, :], n21a, axis=0),
                _smooth_slerp(pelvis_quat_contact, qrot_lift, n21b)[1:],
                _smooth_slerp(qrot_lift, pelvis_quat_p21_target, n21c)[1:],
            ),
            axis=0,
        )
        self._append_joint_fk_phase(
            b,
            21,
            obj_pos=obj_seq21,
            obj_quat=b.last("obj_q"),
            qseq=q_seq21,
            pelvis_seq=p_seq21,
            pelvis_quat_seq=qrot_seq21,
            contact=self._contact1_hands,
        )
        b.pad(21, contact=self._contact1_hands, count=self.pad)

        # Phase 22/23 (V8): potential-field carry detour keeping carried box + pelvis clear.
        pelvis21 = b.last("base_p")
        quat21 = b.last("base_q")
        dof21 = b.last("dof_pos")
        obj_p21 = b.last("obj_p")
        obj_q21 = b.last("obj_q")

        yaw21_q = yaw_quat(quat21).astype(np.float32)
        pelvis_tilt21 = quat_mul(quat_conjugate(yaw21_q), quat21).astype(np.float32)
        yaw21 = _yaw_from_quat(yaw21_q)

        # Extract pelvis-yaw-local box center offset and horizontal OBB footprint.
        local_box_xy = _rot2(-yaw21) @ (obj_p21[:2].astype(np.float64) - pelvis21[:2].astype(np.float64))
        box_rot = _matrix(obj_q21)
        vertical = int(np.argmax(np.abs(box_rot[2])))
        horiz = [a for a in range(3) if a != vertical]
        axis0_xy = box_rot[:2, horiz[0]]
        box_world_yaw = float(math.atan2(float(axis0_xy[1]), float(axis0_xy[0])))
        local_box_yaw = _wrap_angle(box_world_yaw - yaw21)
        box_half_xy = np.array([float(half_dims[horiz[0]]), float(half_dims[horiz[1]])], dtype=np.float64)

        cfg_kw = dict(self.planner_cfg or {})
        standoff = float(self.cfg["phase22_object_goal_standoff"])
        carry_box_bottom_z = float(obj_p21[2] - half_dims[2])
        has_2d_obs = bool(self.obstacle_scene.boxes or self.obstacle_scene.cylinders or self.obstacle_scene.tables)

        def _append_se2_plan(plan_res) -> None:
            n_carry = len(plan_res.xy)
            base_pos_seq = np.column_stack(
                (plan_res.xy.astype(np.float32), np.full(n_carry, float(pelvis21[2]), dtype=np.float32))
            )
            base_quat_seq = align_quat_hemisphere(
                np.array(
                    [quat_mul(yaw_to_quat(float(yw)).astype(np.float32), pelvis_tilt21) for yw in plan_res.yaw],
                    dtype=np.float32,
                )
            )
            fk_refs = _fk_reference_sequence(base_pos_seq, base_quat_seq, dof21)
            obj_seq_p, obj_seq_q = _object_sequence_in_base_frame(
                b.last("obj_p"), b.last("obj_q"), base_pos_seq, base_quat_seq
            )
            _append_fk_block(
                b,
                23,
                fk_refs=fk_refs,
                object_pos=obj_seq_p,
                object_quat=obj_seq_q,
                contact=self._contact1_hands,
            )

        if self.obstacle_scene.hurdles and self.avoid_mode != "flat":
            # V2 / Fused: route around tables + half-height obstacles via potential field, then step over hurdles.
            step_diags = []
            se2_diags = []
            seg_dir = (target_obj_pos[:2] - pelvis21[:2]).astype(np.float64)
            seg_len = max(float(np.linalg.norm(seg_dir)), 1e-6)
            seg_u = seg_dir / seg_len
            hurdles_sorted = sorted(
                self.obstacle_scene.hurdles,
                key=lambda h: float(np.dot(np.asarray(h.center[:2]) - pelvis21[:2], seg_u)),
            )
            for h in hurdles_sorted:
                proj = float(np.dot(np.asarray(h.center[:2]) - pelvis21[:2], seg_u))
                if proj <= 0.05 or proj >= seg_len - 0.15:
                    continue
                cur_p = b.last("base_p")
                cur_q = b.last("base_q")
                cur_yaw = _yaw_from_quat(yaw_quat(cur_q))
                cross_x = 1.0 if float(target_obj_pos[0]) >= float(cur_p[0]) else -1.0
                cross_dir = np.array([cross_x, 0.0], dtype=np.float64)
                cross_yaw = float(math.atan2(cross_dir[1], cross_dir[0]))
                cross_yaw_q = yaw_to_quat(cross_yaw).astype(np.float32)

                cur_ankle_mid = 0.5 * (b.last("la_p")[:2] + b.last("ra_p")[:2])
                ankle_fwd_off = float(np.dot(cur_ankle_mid - cur_p[:2], cross_dir))
                s_pre_dist = 0.20
                ankle_pre_x = float(h.center[0]) - cross_dir[0] * (float(h.radius_or_hx) + s_pre_dist)
                pelvis_pre_xy = np.array([ankle_pre_x - cross_dir[0] * ankle_fwd_off, float(h.center[1])], dtype=np.float32)

                if has_2d_obs:
                    cur_box_p = b.last("obj_p")
                    cur_box_q = b.last("obj_q")
                    cur_local_xy = _rot2(-cur_yaw) @ (cur_box_p[:2].astype(np.float64) - cur_p[:2].astype(np.float64))
                    pre_plan = plan_carry_se2_path(
                        start_xy=cur_p[:2],
                        start_yaw=cur_yaw,
                        goal_obj_xy=pelvis_pre_xy.astype(np.float64),
                        local_box_xy=cur_local_xy,
                        local_box_yaw=local_box_yaw,
                        box_half_xy=box_half_xy,
                        scene=self.obstacle_scene,
                        mode=self.avoid_mode,
                        standoff=standoff,
                        goal_xy_override=pelvis_pre_xy.astype(np.float64),
                        goal_yaw_override=cross_yaw,
                        carry_box_bottom_z=carry_box_bottom_z,
                        **cfg_kw,
                    )
                    se2_diags.append(pre_plan.diagnostics)
                    _append_se2_plan(pre_plan)
                else:
                    delta_pre = pelvis_pre_xy - cur_p[:2]
                    if float(np.linalg.norm(delta_pre)) > 0.03:
                        walk_yaw_q = yaw_to_quat(float(math.atan2(delta_pre[1], delta_pre[0]))).astype(np.float32)
                        _append_contactloco_turn(
                            b, 22, pelvis_pos=cur_p, yaw_start=cur_q, yaw_target=walk_yaw_q,
                            step_angular=self.step_angular, object_pos=b.last("obj_p"), object_quat=b.last("obj_q"),
                            dof_pos=dof21, contact=self._contact1_hands, preserve_pelvis_tilt=True,
                        )
                        _append_contactloco_walk(
                            b, 23, pelvis_start=b.last("base_p"),
                            pelvis_target=np.array([pelvis_pre_xy[0], pelvis_pre_xy[1], cur_p[2]], dtype=np.float32),
                            yaw=b.last("base_q"), step_linear=0.012, object_pos=b.last("obj_p"),
                            object_quat=b.last("obj_q"), dof_pos=dof21, contact=self._contact1_hands, keep_pelvis_z=True,
                        )
                    _append_contactloco_turn(
                        b, 22, pelvis_pos=b.last("base_p"), yaw_start=b.last("base_q"), yaw_target=cross_yaw_q,
                        step_angular=self.step_angular, object_pos=b.last("obj_p"), object_quat=b.last("obj_q"),
                        dof_pos=dof21, contact=self._contact1_hands, preserve_pelvis_tilt=True,
                    )
                b.pad(23, contact=self._contact1_hands, count=8)

                chunky_h = h.shape == "box" and (h.radius_or_hx >= 0.070 or h.z_top >= 0.125)
                extra_h_raise = max(0.0, float(h.z_top) - 0.10) * (1.35 if chunky_h else 1.0)
                base_raise = 0.080 if chunky_h else 0.070
                min_bot_z = 0.76 if chunky_h else 0.73
                step_res = plan_carry_stepover_segment(
                    root=self.root_path,
                    half=half_dims,
                    pelvis_start=b.last("base_p"),
                    quat_start=b.last("base_q"),
                    dof_nominal=dof21,
                    obj_pos_start=b.last("obj_p"),
                    obj_quat_start=b.last("obj_q"),
                    left_ankle_start=b.last("la_p"),
                    right_ankle_start=b.last("ra_p"),
                    local_left=self.local_left,
                    hurdle=h,
                    fwd_xy=cross_dir,
                    s_pre_dist=s_pre_dist,
                    box_raise_m=float(min(0.19, max(base_raise, min_bot_z - carry_box_bottom_z, base_raise + extra_h_raise))),
                )
                fk_step = _fk_reference_sequence_from_joints(
                    step_res["pelvis_seq"], step_res["quat_seq"], step_res["q_seq"]
                )
                _append_fk_block(
                    b, 23, fk_refs=fk_step, object_pos=step_res["obj_pos_seq"],
                    object_quat=step_res["obj_quat_seq"], contact=self._contact1_hands,
                )
                step_diags.append(step_res)

            # Finish walk from post-hurdle landing to pre-place standoff pose (routing around table2 if solid).
            cur_p = b.last("base_p")
            cur_yaw_q = b.last("base_q")
            if has_2d_obs:
                cur_yaw = _yaw_from_quat(yaw_quat(cur_yaw_q))
                cur_box_p = b.last("obj_p")
                cur_local_xy = _rot2(-cur_yaw) @ (cur_box_p[:2].astype(np.float64) - cur_p[:2].astype(np.float64))
                fin_plan = plan_carry_se2_path(
                    start_xy=cur_p[:2],
                    start_yaw=cur_yaw,
                    goal_obj_xy=target_obj_pos[:2],
                    local_box_xy=cur_local_xy,
                    local_box_yaw=local_box_yaw,
                    box_half_xy=box_half_xy,
                    scene=self.obstacle_scene,
                    mode=self.avoid_mode,
                    standoff=standoff,
                    carry_box_bottom_z=carry_box_bottom_z,
                    **cfg_kw,
                )
                se2_diags.append(fin_plan.diagnostics)
                _append_se2_plan(fin_plan)
            else:
                goal_xy, goal_yaw = choose_preplace_pose(
                    self.obstacle_scene,
                    cur_p[:2],
                    target_obj_pos[:2],
                    local_box_xy,
                    local_box_yaw,
                    box_half_xy,
                    standoff=standoff,
                )
                delta_fin = goal_xy.astype(np.float32) - cur_p[:2]
                if float(np.linalg.norm(delta_fin)) > 0.02:
                    fin_walk_q = yaw_to_quat(float(math.atan2(delta_fin[1], delta_fin[0]))).astype(np.float32)
                    _append_contactloco_turn(
                        b, 22, pelvis_pos=cur_p, yaw_start=cur_yaw_q, yaw_target=fin_walk_q,
                        step_angular=self.step_angular, object_pos=b.last("obj_p"), object_quat=b.last("obj_q"),
                        dof_pos=dof21, contact=self._contact1_hands, preserve_pelvis_tilt=True,
                    )
                    _append_contactloco_walk(
                        b, 23, pelvis_start=b.last("base_p"),
                        pelvis_target=np.array([float(goal_xy[0]), float(goal_xy[1]), cur_p[2]], dtype=np.float32),
                        yaw=b.last("base_q"), step_linear=0.012, object_pos=b.last("obj_p"),
                        object_quat=b.last("obj_q"), dof_pos=dof21, contact=self._contact1_hands, keep_pelvis_z=True,
                    )
                _append_contactloco_turn(
                    b, 22, pelvis_pos=b.last("base_p"), yaw_start=b.last("base_q"),
                    yaw_target=yaw_to_quat(goal_yaw).astype(np.float32),
                    step_angular=self.step_angular, object_pos=b.last("obj_p"), object_quat=b.last("obj_q"),
                    dof_pos=dof21, contact=self._contact1_hands, preserve_pelvis_tilt=True,
                )
            b.pad(23, contact=self._contact1_hands, count=self.pad)
            self.last_diagnostics = {
                "mode": "stepover",
                "reached_goal": all(bool(sd.get("reached_goal", True)) for sd in se2_diags),
                "num_hurdles_crossed": len(step_diags),
                "ref_min_foot_hurdle_clearance_m": min(
                    (d["ref_min_foot_hurdle_clearance_m"] for d in step_diags), default=float("inf")
                ),
                "ref_min_leg_box_clearance_m": min(
                    (d["ref_min_leg_box_clearance_m"] for d in step_diags), default=float("inf")
                ),
                "max_palm_drift_m": max((d["max_palm_drift_m"] for d in step_diags), default=0.0),
            }
            if se2_diags:
                self.last_diagnostics["ref_min_box_clearance_m"] = min(
                    float(sd["ref_min_box_clearance_m"]) for sd in se2_diags
                )
                self.last_diagnostics["ref_min_turn_box_clearance_m"] = min(
                    float(sd["ref_min_turn_box_clearance_m"]) for sd in se2_diags
                )
                self.last_diagnostics["ref_min_body_clearance_m"] = min(
                    float(sd["ref_min_body_clearance_m"]) for sd in se2_diags
                )
        else:
            plan = plan_carry_se2_path(
                start_xy=pelvis21[:2],
                start_yaw=yaw21,
                goal_obj_xy=target_obj_pos[:2],
                local_box_xy=local_box_xy,
                local_box_yaw=local_box_yaw,
                box_half_xy=box_half_xy,
                scene=self.obstacle_scene,
                mode=self.avoid_mode,
                standoff=standoff,
                carry_box_bottom_z=carry_box_bottom_z,
                **cfg_kw,
            )
            self.last_diagnostics = dict(plan.diagnostics)
            _append_se2_plan(plan)
            b.pad(23, contact=self._contact1_hands, count=self.pad)

        if p11_diag is not None and self.last_diagnostics is not None:
            self.last_diagnostics["reached_goal"] = bool(
                self.last_diagnostics.get("reached_goal", True) and p11_diag.get("reached_goal", True)
            )
            self.last_diagnostics["phase11_reached_goal"] = bool(p11_diag.get("reached_goal", True))
            self.last_diagnostics["phase11_min_body_clearance_m"] = float(p11_diag.get("ref_min_body_clearance_m", 0.0))
            self.last_diagnostics["phase11_steps"] = int(p11_diag.get("steps", 0))

        # Phase 24: fixed-feet lowering IK onto target_obj_pos.
        pelvis_p24_0 = b.last("base_p")
        yaw24 = b.last("base_q")
        o24_0 = b.last("obj_p")
        oq24 = b.last("obj_q")
        q24_0 = b.last("dof_pos")

        o24_1 = target_obj_pos.copy()
        oq24_1 = yaw_quat(oq24)
        hand_axis24 = (b.last("lw_p") - b.last("rw_p")).astype(np.float32)
        hand_axis24 /= max(float(np.linalg.norm(hand_axis24)), 1e-6)
        hand_half_width24 = float(face["w"])
        lw24_1 = (o24_1 + hand_axis24 * hand_half_width24).astype(np.float32)
        rw24_1 = (o24_1 - hand_axis24 * hand_half_width24).astype(np.float32)
        pelvis_p24_1, pelvis_quat_p24_1, q24_1 = self._solve_level_grasp_ik(
            pelvis_pos=pelvis_p24_0,
            pelvis_quat=yaw24,
            left_ankle_pos=b.last("la_p"),
            left_ankle_quat=b.last("la_q"),
            right_ankle_pos=b.last("ra_p"),
            right_ankle_quat=b.last("ra_q"),
            left_palm_pos=lw24_1,
            right_palm_pos=rw24_1,
            seed_joint_pos=q24_0,
        )
        n24 = max(50, int(abs(pelvis_p24_0[2] - pelvis_p24_1[2]) * self.cfg["courch_vel"]))
        self._append_joint_fk_phase(
            b,
            24,
            obj_pos=self._vec_lerp(o24_0, o24_1, n24),
            obj_quat=b.last("obj_q"),
            qseq=self._joint_lerp(q24_0, q24_1, n24),
            pelvis_seq=self._vec_lerp(pelvis_p24_0, pelvis_p24_1, n24),
            pelvis_quat_seq=self._quat_slerp_sequence(yaw24, pelvis_quat_p24_1, n24),
            contact=self._contact1_hands,
        )

        # Phase 25: safe high release above table2 before recovering to default pose.
        table2_top = float(o24_1[2] - half_dims[2])
        fwd24 = quat_apply(yaw_quat(pelvis_quat_p24_1), np.array([1.0, 0.0, 0.0], dtype=np.float32)).astype(np.float32)
        z_rel = float(min(1.00, max(float(lw24_1[2]) + 0.12, table2_top + 0.20)))
        lw_rel = (lw24_1 + hand_axis24 * 0.06 - fwd24 * 0.10).astype(np.float32)
        rw_rel = (rw24_1 - hand_axis24 * 0.06 - fwd24 * 0.10).astype(np.float32)
        lw_rel[2] = z_rel
        rw_rel[2] = z_rel
        p_rel_seed = pelvis_p24_1.copy()
        p_rel_seed[2] = float(DEFAULT_PELVIS_Z)
        p_rel, qrot_rel, q_rel = self._solve_fixed_feet_hand_ik(
            pelvis_pos=p_rel_seed,
            pelvis_quat=yaw_quat(pelvis_quat_p24_1).astype(np.float32),
            left_ankle_pos=b.last("la_p"),
            left_ankle_quat=b.last("la_q"),
            right_ankle_pos=b.last("ra_p"),
            right_ankle_quat=b.last("ra_q"),
            left_palm_pos=lw_rel,
            right_palm_pos=rw_rel,
            seed_joint_pos=q24_1,
            pelvis_z_min=float(DEFAULT_PELVIS_Z) - 0.05,
            **self.ik_params,
        )
        n25_rel = 28
        self._append_joint_fk_phase(
            b,
            25,
            obj_pos=o24_1,
            obj_quat=oq24_1,
            qseq=_smooth_lerp(q24_1, q_rel, n25_rel),
            pelvis_seq=_smooth_lerp(pelvis_p24_1, p_rel, n25_rel),
            pelvis_quat_seq=_smooth_slerp(pelvis_quat_p24_1, qrot_rel, n25_rel),
            contact=self._contact0,
        )
        _append_contactloco_recover(
            b,
            25,
            recover_frames=60,
            recover_contact=self._contact0,
            recover_pad=50,
        )
        return b.finalize(), target_yaw


@lru_cache(maxsize=2)
def _v8_type(root: Path):
    return type("V8AvoidCarryBox", (_CarryAvoidGeometry, type(_generator(root))), {})


def generate_v8_avoid_clip(
    root: Path | str,
    pose: np.ndarray,
    box: np.ndarray,
    half: np.ndarray,
    goal: np.ndarray,
    obstacle_scene: ObstacleScene | None,
    *,
    mode: str = "coupled",
    planner_cfg: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Generate a 111-dim V7/Ultra-compatible carry reference clip with V8 obstacle avoidance."""
    root_p = Path(root).resolve()
    gen = _v8_type(root_p)()
    gen.cfg["ik_joint_indices"] = np.array([j for j in range(29) if j not in (12, 13)])
    gen.probe = _probe(root_p, tuple(float(x) for x in half))
    gen._left_palm_center, gen._right_palm_center = gen.probe.pads.astype(np.float32)
    gen.initial_box_rot = _matrix(box[3:7])
    gen.obstacle_scene = obstacle_scene
    gen.avoid_mode = mode
    gen.planner_cfg = planner_cfg
    gen.root_path = root_p

    traj, _ = gen.generate(
        np.asarray(pose[:3], dtype=np.float32),
        np.asarray(pose[3:7], dtype=np.float32),
        np.asarray(box[:3], dtype=np.float32),
        np.asarray(box[3:7], dtype=np.float32),
        box_half_dims=np.asarray(half, dtype=np.float32),
        target_obj_pos=np.asarray(goal, dtype=np.float32),
    )
    pairs = (
        ("ref_left_wrist_pos", "ref_left_wrist_quat"),
        ("ref_right_wrist_pos", "ref_right_wrist_quat"),
        ("ref_torso_future_pos", "ref_torso_future_quat"),
        ("ref_left_ankle_future_pos", "ref_left_ankle_future_quat"),
        ("ref_right_ankle_future_pos", "ref_right_ankle_future_quat"),
    )
    links = np.stack(
        [
            np.concatenate(
                (
                    np.asarray(traj[p], dtype=np.float32),
                    np.asarray(traj[r], dtype=np.float32)
                    / np.maximum(np.linalg.norm(traj[r], axis=-1, keepdims=True), 1e-8),
                ),
                axis=-1,
            )
            for p, r in pairs
        ],
        axis=1,
    )
    q = np.asarray(traj["dof_pos"], dtype=np.float32)
    dq = np.gradient(q, DT, axis=0).astype(np.float32)
    base_p = np.asarray(traj["ref_base_pos"], dtype=np.float32)
    base_q = np.asarray(traj["ref_base_quat"], dtype=np.float32)
    base_q = base_q / np.maximum(np.linalg.norm(base_q, axis=-1, keepdims=True), 1e-8)
    obj_p = np.asarray(traj["ref_object_pos"], dtype=np.float32)
    obj_q = np.asarray(traj["ref_object_quat"], dtype=np.float32)
    obj_q = obj_q / np.maximum(np.linalg.norm(obj_q, axis=-1, keepdims=True), 1e-8)
    frames = pack_reference(
        links,
        traj["ref_contact"],
        q,
        dq,
        np.concatenate((base_p, base_q), axis=-1),
        np.concatenate((obj_p, obj_q), axis=-1),
    )
    phase = np.asarray(traj["ref_phase"], dtype=np.int32).reshape(-1)
    diag = dict(gen.last_diagnostics or {})
    diag["clip_frames"] = int(len(frames))
    return frames, phase, diag
