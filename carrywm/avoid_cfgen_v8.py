"""Obstacle-aware V8 carry CF-Gen integrating 2D potential fields into V7 carry geometry."""
from functools import lru_cache
import math
from pathlib import Path

import numpy as np

from .data import DT, pack_reference
from .geometry_v7 import _CarryGeometry, _probe
from .obstacles_v8 import ObstacleScene
from .potential_field_v8 import _rot2, _wrap_angle, choose_preplace_pose, plan_carry_se2_path
from .sim import _generator, _matrix
from .stepover_v8 import plan_carry_stepover_segment


def _yaw_from_quat(q: np.ndarray) -> float:
    w, x, y, z = [float(v) for v in np.asarray(q, dtype=np.float64).reshape(4)]
    return float(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


class _CarryAvoidGeometry(_CarryGeometry):
    """V8 carry generator: V7 grasp/lift/lower IK + potential-field carry SE(2) + V2 hurdle step-over."""

    obstacle_scene: ObstacleScene | None = None
    avoid_mode: str = "coupled"
    planner_cfg: dict | None = None
    last_diagnostics: dict | None = None
    root_path: Path | None = None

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

        # Phase 11: approach pickup face.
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

        # Phase 12: crouch & grasp IK with V7 FK-checked knots.
        grasp_targets = self._grasp_targets(obj_pos0, face, target_yaw_quat)
        lw_contact = np.asarray(grasp_targets["lw_contact"], dtype=np.float32).reshape(3)
        rw_contact = np.asarray(grasp_targets["rw_contact"], dtype=np.float32).reshape(3)

        q_phase11 = DEFAULT_JOINT_POS_MJ.copy()
        pelvis_contact, pelvis_quat_contact, q_contact = self._solve_fixed_feet_hand_ik(
            pelvis_pos=b.last("base_p"),
            pelvis_quat=b.last("base_q"),
            left_ankle_pos=b.last("la_p"),
            left_ankle_quat=b.last("la_q"),
            right_ankle_pos=b.last("ra_p"),
            right_ankle_quat=b.last("ra_q"),
            left_palm_pos=lw_contact,
            right_palm_pos=rw_contact,
            seed_joint_pos=q_phase11,
            object_pos=obj_pos0,
            object_quat=obj_quat0,
            **self.ik_params,
        )
        n12 = max(50, int(abs(pelvis_contact[2] - phase11_pelvis_pos[2]) * self.cfg["courch_vel"]))
        self._append_joint_fk_phase(
            b,
            12,
            obj_pos=obj_pos0,
            obj_quat=obj_quat0,
            qseq=self._joint_lerp(q_phase11, q_contact, n12),
            pelvis_seq=self._vec_lerp(phase11_pelvis_pos, pelvis_contact, n12),
            pelvis_quat_seq=self._quat_slerp_sequence(phase11_pelvis_quat, pelvis_quat_contact, n12),
            contact=self._contact0,
        )

        # Phase 21: lift box while maintaining bilateral palm contact.
        n21 = max(50, int(abs(pelvis_contact[2] - phase11_pelvis_pos[2]) * self.cfg["courch_vel"]))
        q21_target = q_contact.copy()
        q21_target[:15] = DEFAULT_JOINT_POS_MJ[:15]
        pelvis_p21_target = phase11_pelvis_pos.copy()
        pelvis_p21_target[2] = float(DEFAULT_PELVIS_Z)

        pelvis_quat_p21_seed = yaw_quat(pelvis_quat_contact).astype(np.float32)
        o21_target = pelvis_p21_target.copy()
        local_o21_xy = np.array([(2.0 * face["w"]), 0.0, 0.0], dtype=np.float32)
        o21_target[:2] = (pelvis_p21_target + quat_apply(pelvis_quat_p21_seed, local_o21_xy))[:2]
        o21_target[2] = float(self.cfg["phase21_carry_object_z"])
        hand_axis21 = (lw_contact - rw_contact).astype(np.float32)
        hand_axis21 /= max(float(np.linalg.norm(hand_axis21)), 1e-6)
        hand_half_width21 = float(face["w"])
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
        self._append_joint_fk_phase(
            b,
            21,
            obj_pos=self._vec_lerp(b.last("obj_p"), o21_target, n21),
            obj_quat=b.last("obj_q"),
            qseq=self._joint_lerp(q_contact, q21_target, n21),
            pelvis_seq=self._vec_lerp(pelvis_contact, pelvis_p21_target, n21),
            pelvis_quat_seq=self._quat_slerp_sequence(pelvis_quat_contact, pelvis_quat_p21_target, n21),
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
        pelvis_p24_1, pelvis_quat_p24_1, q24_1 = self._solve_fixed_feet_hand_ik(
            pelvis_pos=pelvis_p24_0,
            pelvis_quat=yaw24,
            left_ankle_pos=b.last("la_p"),
            left_ankle_quat=b.last("la_q"),
            right_ankle_pos=b.last("ra_p"),
            right_ankle_quat=b.last("ra_q"),
            left_palm_pos=lw24_1,
            left_palm_quat=None,
            right_palm_pos=rw24_1,
            right_palm_quat=None,
            seed_joint_pos=q24_0,
            object_pos=o24_1,
            object_quat=oq24_1,
            **self.ik_params,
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

        # Phase 25: recover to default pose while preserving ankle placements.
        _append_contactloco_recover(
            b,
            25,
            recover_frames=60,
            recover_contact=self._contact0,
            recover_pad=self.pad,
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
