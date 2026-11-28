#!/usr/bin/env python3
"""Evaluate carry-box obstacle avoidance (straight_v7 vs pelvis_pf_v8 vs coupled_pf_v8) in MuJoCo."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing as mp
from pathlib import Path
import sys
import time

import mujoco as mj
import numpy as np
import torch

EVAL_DIR = Path(__file__).resolve().parent
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from eval_official_carrybox import (  # noqa: E402
    OFFICIAL_GOAL_TOL_M,
    _V72ActorRunner,
    _box_hand_contacts,
    _clean_json,
    _is_fallen,
    _make_mj_env_consts,
    _setup_mj_state,
)
from carrywm.avoid_cfgen_v8 import _yaw_from_quat, generate_v8_avoid_clip  # noqa: E402
from carrywm.geometry_v7 import generate_v7_clip, valid_start_mask  # noqa: E402
from carrywm.obstacles_v8 import (  # noqa: E402
    ObstacleScene,
    _base_episode,
    compile_scene_with_obstacles,
    exact_obb_clearance_2d,
    load_cat_obs_npy,
    make_cat_randobs_episode,
    make_cat_side2_episode,
    make_cat_side4_episode,
    make_table_corner_episode,
)
from carrywm.potential_field_v8 import _body_clearance, _wrap_angle  # noqa: E402
from carrywm.sim import _matrix  # noqa: E402
from carrywm.train import _CpuEvalNet, _init_eval_worker  # noqa: E402


ALL_METHODS = ("straight_v7", "pelvis_pf_v8", "coupled_pf_v8")


def build_avoid_benchmark_suite(
    seed: int = 42,
    *,
    per_scene: int = 12,
    smoke: bool = False,
    cat_obs_npy: Path | None = None,
    cat_goal_xy: tuple[float, float] = (2.0, 0.0),
) -> list[tuple[dict, ObstacleScene]]:
    """Build deterministic obstacle-avoidance carry scenarios across 4 flat-ground categories."""
    if smoke:
        per_scene = 2
    rng = np.random.default_rng(seed)
    suite: list[tuple[dict, ObstacleScene]] = []
    ep_id = 0

    def sample_half(idx: int) -> np.ndarray:
        if idx % 3 == 0:
            return np.array([0.15, 0.15, 0.15], dtype=np.float32)
        dims = rng.uniform([0.28, 0.28, 0.24], [0.46, 0.46, 0.36]).astype(np.float32)
        return 0.5 * dims

    # 1. Table-corner 90-deg detour (emphasizes box-corner sweep around corner).
    for i in range(per_scene):
        half = sample_half(i)
        cx = float(rng.uniform(0.58, 0.80))
        cy = float(rng.uniform(-0.42, -0.28))
        gx = float(rng.uniform(2.15, 2.55))
        gy = float(rng.uniform(-1.45, -1.05))
        ep, scene = make_table_corner_episode(
            ep_id,
            half,
            corner_x=cx,
            corner_y=cy,
            goal_offset=(gx, gy),
            z1=float(half[2] + rng.uniform(0.35, 0.55)),
            z2=float(half[2] + rng.uniform(0.35, 0.55)),
        )
        ep["scene_type"] = "table_corner"
        suite.append((ep, scene))
        ep_id += 1

    # 2. CAT typical_obstacle side4 central pillar.
    for i in range(per_scene):
        half = sample_half(i)
        px = float(rng.uniform(1.20, 1.55))
        py = float(rng.uniform(-0.18, 0.18))
        pr = float(rng.uniform(0.20, 0.28))
        gx = float(rng.uniform(2.70, 3.10))
        gy = float(rng.uniform(-0.20, 0.20))
        ep, scene = make_cat_side4_episode(
            ep_id,
            half,
            pillar_x=px,
            pillar_y=py,
            pillar_r=pr,
            goal_x=gx,
            goal_y=gy,
            z1=float(half[2] + rng.uniform(0.35, 0.55)),
            z2=float(half[2] + rng.uniform(0.35, 0.55)),
        )
        ep["scene_type"] = "cat_side4"
        suite.append((ep, scene))
        ep_id += 1

    # 3. CAT typical_obstacle side2 staggered baffles (S-curve).
    for i in range(per_scene):
        half = sample_half(i)
        w1 = float(rng.uniform(0.92, 1.12))
        w2 = float(rng.uniform(2.15, 2.38))
        ov = float(rng.uniform(0.02, 0.14))
        gx = float(rng.uniform(3.35, 3.65))
        gy = float(rng.uniform(-0.15, 0.15))
        ep, scene = make_cat_side2_episode(
            ep_id,
            half,
            wall1_x=w1,
            wall2_x=w2,
            overlap_y=ov,
            goal_x=gx,
            goal_y=gy,
            z1=float(half[2] + rng.uniform(0.35, 0.55)),
            z2=float(half[2] + rng.uniform(0.35, 0.55)),
        )
        ep["scene_type"] = "cat_side2"
        suite.append((ep, scene))
        ep_id += 1

    # 4. CAT random_obstacle lateral clutter with carry-safe corridor.
    for i in range(per_scene):
        half = sample_half(i)
        diff = float(rng.uniform(0.35, 0.70))
        ep, scene = make_cat_randobs_episode(
            ep_id,
            half,
            seed=seed * 100 + i,
            difficulty=diff,
            goal_x=float(rng.uniform(3.05, 3.40)),
            z1=float(half[2] + rng.uniform(0.35, 0.55)),
            z2=float(half[2] + rng.uniform(0.35, 0.55)),
        )
        ep["scene_type"] = "cat_randobs"
        suite.append((ep, scene))
        ep_id += 1

    if cat_obs_npy is not None:
        half = np.array([0.15, 0.15, 0.15], dtype=np.float32)
        scene = load_cat_obs_npy(Path(cat_obs_npy))
        ep = _base_episode(
            ep_id,
            f"external_cat_{Path(cat_obs_npy).parent.name}",
            half,
            root_xy=(-0.45, 0.0),
            init_xy=(0.0, 0.0),
            goal_xy=cat_goal_xy,
        )
        ep["scene_type"] = "cat_obs_npy"
        suite.append((ep, scene))

    return suite


def _clip_reference_clearances(clip: np.ndarray, half: np.ndarray, scene: ObstacleScene) -> dict[str, float]:
    """Measure exact reference box & pelvis clearances during carry (when bilateral grasp is active)."""
    bilateral = (clip[:, 37:39] > 0.5).all(axis=1)
    idx = np.flatnonzero(bilateral)
    if not len(idx):
        idx = np.arange(len(clip))

    min_box = np.inf
    min_turn_box = np.inf
    min_body = np.inf
    prev_yaw = None
    for t in idx:
        pelvis_p = clip[t, 97:100]
        pelvis_q = clip[t, 100:104]
        pyaw = _yaw_from_quat(pelvis_q)
        bd = _body_clearance(scene, pelvis_p[:2].astype(np.float64), pyaw)
        min_body = min(min_body, bd)

        box_p = clip[t, 104:107]
        box_q = clip[t, 107:111]
        # Skip clearance check when box is still on pickup/target table (< 0.70 m or near endpoints).
        box_rot = _matrix(box_q)
        vert = int(np.argmax(np.abs(box_rot[2])))
        horiz = [a for a in range(3) if a != vert]
        ax0 = box_rot[:2, horiz[0]]
        byaw = float(math.atan2(float(ax0[1]), float(ax0[0])))
        half_xy = np.array([float(half[horiz[0]]), float(half[horiz[1]])], dtype=np.float64)
        bx = exact_obb_clearance_2d(scene, box_p[:2].astype(np.float64), byaw, half_xy)
        min_box = min(min_box, bx)
        if prev_yaw is not None:
            yaw_rate = abs(_wrap_angle(pyaw - prev_yaw)) / 0.02
            if yaw_rate > 0.15:
                min_turn_box = min(min_turn_box, bx)
        prev_yaw = pyaw

    if not math.isfinite(min_turn_box):
        min_turn_box = min_box
    return {
        "ref_min_box_clearance_m": float(min_box),
        "ref_min_turn_box_clearance_m": float(min_turn_box),
        "ref_min_body_clearance_m": float(min_body),
    }


def _plan_for_method(
    sim_root: Path,
    method: str,
    ep: dict,
    scene: ObstacleScene,
) -> tuple[np.ndarray | None, np.ndarray | None, dict]:
    root7 = np.array(ep["root_pos"] + ep["root_quat"], dtype=np.float32)
    box7 = np.array(ep["init_pos"] + ep["init_quat"], dtype=np.float32)
    half = np.asarray(ep["half"], dtype=np.float32)
    goal = np.asarray(ep["goal_pos"], dtype=np.float32)
    try:
        if method == "straight_v7":
            clip, phase = generate_v7_clip(sim_root, root7, box7, half, goal)
            diag = {"clip_frames": int(len(clip))}
        elif method == "pelvis_pf_v8":
            clip, phase, diag = generate_v8_avoid_clip(sim_root, root7, box7, half, goal, scene, mode="pelvis_only")
        elif method == "coupled_pf_v8":
            clip, phase, diag = generate_v8_avoid_clip(sim_root, root7, box7, half, goal, scene, mode="coupled")
        else:
            raise ValueError(method)
        ref_clr = _clip_reference_clearances(clip, half, scene)
        diag.update(ref_clr)
        return clip, phase, diag
    except Exception as exc:
        return None, None, {"error": repr(exc)}


def _run_avoid_episode(
    sim_root: Path,
    ep: dict,
    scene: ObstacleScene,
    consts: dict,
    runner: _V72ActorRunner,
    method: str,
    init_clip: np.ndarray | None,
    plan_diag: dict,
    *,
    allow_replan: bool = False,
    max_replans: int = 1,
) -> dict:
    half = tuple(float(x) for x in ep["half"])
    half_arr = np.asarray(half, dtype=np.float32)
    init_box = np.asarray(ep["init_pos"], dtype=np.float32)
    goal_box = np.asarray(ep["goal_pos"], dtype=np.float32)

    base_meta = {
        "ep_id": ep["ep_id"],
        "label": ep["label"],
        "scene_type": ep.get("scene_type", scene.name),
        "box_size_cm": [round(float(200.0 * x), 1) for x in half_arr],
        "max_box_cm": round(float(200.0 * max(half_arr)), 1),
        "travel_dist_m": round(float(np.linalg.norm(goal_box[:2] - init_box[:2])), 3),
        "ref_min_box_clearance_m": round(float(plan_diag["ref_min_box_clearance_m"]), 4)
        if "ref_min_box_clearance_m" in plan_diag
        else None,
        "ref_min_turn_box_clearance_m": round(float(plan_diag["ref_min_turn_box_clearance_m"]), 4)
        if "ref_min_turn_box_clearance_m" in plan_diag
        else None,
        "ref_min_body_clearance_m": round(float(plan_diag["ref_min_body_clearance_m"]), 4)
        if "ref_min_body_clearance_m" in plan_diag
        else None,
    }

    if init_clip is None:
        return {
            **base_meta,
            "plan_failed": True,
            "official_success": False,
            "collision_free_success": False,
            "strict_success": False,
            "final_goal_err_m": float(np.linalg.norm(init_box - goal_box)),
            "E_obj_m": None,
            "E_torso_m": None,
            "action_rate_rms_rad_s": None,
            "hand_contact_ratio": 0.0,
            "box_stable": False,
            "lifted": False,
            "fallen": False,
            "dropped": False,
            "box_obs_collision_steps": 0,
            "robot_obs_collision_steps": 0,
            "phys_min_box_clearance_m": None,
            "phys_min_robot_clearance_m": None,
            "corner_cut_m": None,
            "replans": 0,
            "steps": 0,
            "fail_reason": "plan_failed",
        }

    m, obs_geom_ids = compile_scene_with_obstacles(sim_root, half, scene, headless=True)
    d = mj.MjData(m)
    bp, bv, _ = _setup_mj_state(m, d, ep, consts["default_qpos_mj"])

    box_geom = m.geom("box_geom").id
    floor_geom = m.geom("floor").id
    tables_geom = [m.geom(f"plane_{j}").id for j in (1, 2)]
    wrist_ids = (m.body("left_wrist_yaw_link").id, m.body("right_wrist_yaw_link").id)
    torso_body_id = m.body("torso_link").id
    table_ids = [int(m.body(f"plane_{j}_holder").mocapid[0]) for j in (1, 2)]
    obs_set = set(obs_geom_ids)

    pelvis_id = m.body("pelvis").id
    robot_geom_ids = [
        g
        for g in range(m.ngeom)
        if int(m.body_rootid[m.geom_bodyid[g]]) == pelvis_id
        and (int(m.geom_contype[g]) != 0 or int(m.geom_conaffinity[g]) != 0)
    ]
    robot_geom_set = set(robot_geom_ids)

    ctx = np.concatenate(
        (
            half_arr,
            np.asarray(m.body("box").mass, dtype=np.float32),
            np.asarray(m.body("box").inertia, dtype=np.float32),
            np.asarray(m.geom_friction[box_geom], dtype=np.float32),
            np.asarray(d.mocap_pos[table_ids].ravel(), dtype=np.float32),
        )
    ).astype(np.float32)
    runner.reset_episode(init_clip, ctx)

    kp, kd, tau_lim = consts["kp_mj"], consts["kd_mj"], consts["tau_limit_mj"]
    lifted = False
    carried_steps = 0
    lost_steps = 0
    dropped = False
    fallen = False
    replans = 0
    cooldown = 0
    step_in_plan = 0
    total_steps = 0
    max_total_steps = max(2800, runner.plan_length() * (max_replans + 1) + 120)

    def read_state() -> np.ndarray:
        return np.concatenate((d.qpos[:36], d.qvel[:35], d.qpos[bp : bp + 7], d.qvel[bv : bv + 6])).astype(np.float32)

    prev_target_q = None
    act_sq_sum = 0.0
    act_samples = 0
    e_obj_sum = 0.0
    e_torso_sum = 0.0
    hand_steps = 0
    box_obs_hits = 0
    robot_obs_hits = 0
    phys_min_box = np.inf
    phys_min_robot = np.inf

    while total_steps < max_total_steps:
        state84 = read_state()
        target_q_mj = runner.act(state84, step_in_plan)
        if prev_target_q is not None:
            delta_rate = (target_q_mj - prev_target_q) / 0.02
            act_sq_sum += float(np.mean(delta_rate * delta_rate))
            act_samples += 1
        prev_target_q = target_q_mj.copy()

        for _ in range(4):
            tau = kp * (target_q_mj - d.qpos[7:36]) - kd * d.qvel[6:35]
            d.ctrl[:] = np.clip(tau, -tau_lim, tau_lim)
            mj.mj_step(m, d)
        mj.mj_forward(m, d)
        total_steps += 1
        state84 = read_state()

        hand = _box_hand_contacts(m, d, box_geom, wrist_ids)
        hand_steps += int(hand)
        box_pos = state84[71:74]
        torso_pos = np.asarray(d.xpos[torso_body_id], dtype=np.float32)
        e_obj_sum += float(np.linalg.norm(box_pos - runner.ref_obj_frame(step_in_plan + 1)))
        e_torso_sum += float(np.linalg.norm(torso_pos - runner.ref_torso_frame(step_in_plan + 1)))

        ground = False
        t1_hit = False
        t2_hit = False
        b_obs_hit = False
        r_obs_hit = False
        for c in d.contact:
            g1, g2 = int(c.geom1), int(c.geom2)
            if box_geom in (g1, g2):
                other = g2 if g1 == box_geom else g1
                if other == floor_geom:
                    ground = True
                elif other == tables_geom[0]:
                    t1_hit = True
                elif other == tables_geom[1]:
                    t2_hit = True
                elif other in obs_set:
                    b_obs_hit = True
            if (g1 in obs_set and g2 in robot_geom_set) or (g2 in obs_set and g1 in robot_geom_set):
                r_obs_hit = True

        box_obs_hits += int(b_obs_hit)
        robot_obs_hits += int(r_obs_hit)

        if scene.boxes or scene.cylinders:
            box_rot = _matrix(state84[74:78])
            vert = int(np.argmax(np.abs(box_rot[2])))
            horiz = [a for a in range(3) if a != vert]
            ax0 = box_rot[:2, horiz[0]]
            byaw = float(math.atan2(float(ax0[1]), float(ax0[0])))
            b_half_xy = np.array([float(half_arr[horiz[0]]), float(half_arr[horiz[1]])], dtype=np.float64)
            db = exact_obb_clearance_2d(scene, state84[71:73].astype(np.float64), byaw, b_half_xy)
            if db < phys_min_box:
                phys_min_box = float(db)
            dr = _body_clearance(scene, state84[:2].astype(np.float64), _yaw_from_quat(state84[3:7]))
            if dr < phys_min_robot:
                phys_min_robot = float(dr)

        disp = box_pos - init_box
        cleared = float(disp[2]) > 0.025 or float(np.linalg.norm(disp[:2])) > 0.10
        held_free = hand and not (ground or t1_hit or t2_hit) and cleared
        carried_steps = carried_steps + 1 if held_free else 0
        lifted = lifted or (carried_steps >= 2)
        lost_steps = lost_steps + 1 if (lifted and not hand) else 0

        goal_err_now = float(np.linalg.norm(box_pos - goal_box))
        lin_spd = float(np.linalg.norm(state84[78:81]))
        ang_spd = float(np.linalg.norm(state84[81:84]))
        if ((ground and float(disp[2]) < -0.08 and not hand) or (lost_steps >= 3 and (ground or t1_hit or t2_hit))) and goal_err_now >= OFFICIAL_GOAL_TOL_M:
            dropped = True

        fallen = _is_fallen(state84)
        plan_done = step_in_plan >= runner.plan_length() - 1
        if fallen:
            break

        if allow_replan and replans < max_replans:
            if cooldown > 0:
                cooldown -= 1
            else:
                obj_static = lin_spd <= 0.05 and ang_spd <= 0.05
                ref_dev = float(np.linalg.norm(box_pos - runner.ref_obj_at(step_in_plan + 1)))
                need_replan = obj_static and ((ref_dev > 1.5) or (plan_done and goal_err_now > OFFICIAL_GOAL_TOL_M))
                if need_replan:
                    try:
                        mode = "pelvis_only" if method == "pelvis_pf_v8" else "coupled"
                        new_clip, _, _ = generate_v8_avoid_clip(
                            sim_root, state84[:7], state84[71:78], half_arr, goal_box, scene, mode=mode
                        )
                        runner.set_plan(new_clip)
                        step_in_plan = 0
                        cooldown = 80
                        replans += 1
                        continue
                    except Exception:
                        break
                elif plan_done:
                    break
        elif plan_done:
            break

        step_in_plan += 1

    final_state = read_state()
    final_goal_err = float(np.linalg.norm(final_state[71:74] - goal_box))
    final_fallen = bool(fallen or _is_fallen(final_state))
    final_lin = float(np.linalg.norm(final_state[78:81]))
    final_ang = float(np.linalg.norm(final_state[81:84]))
    box_stable = bool(final_lin < 0.1 and final_ang < 0.2)

    off_succ = bool((not final_fallen) and (final_goal_err < OFFICIAL_GOAL_TOL_M))
    coll_free = bool(box_obs_hits == 0 and robot_obs_hits == 0)
    coll_free_succ = bool(off_succ and coll_free)
    strict_succ = bool(coll_free_succ and lifted and box_stable)

    if coll_free_succ:
        reason = "success"
    elif off_succ and not coll_free:
        reason = "success_with_collision"
    elif final_fallen and not lifted:
        reason = "approach_or_lift_fall"
    elif final_fallen:
        reason = "carry_fall"
    elif not lifted:
        reason = "never_lifted"
    elif dropped:
        reason = "carry_drop"
    elif not coll_free:
        reason = "obstacle_collision_miss"
    else:
        reason = "place_miss"

    ref_min_b = base_meta["ref_min_box_clearance_m"]
    phys_b = round(float(phys_min_box), 4) if math.isfinite(phys_min_box) else None
    phys_r = round(float(phys_min_robot), 4) if math.isfinite(phys_min_robot) else None
    corner_cut = round(float(ref_min_b - phys_b), 4) if (ref_min_b is not None and phys_b is not None) else None

    return {
        **base_meta,
        "plan_failed": False,
        "official_success": off_succ,
        "collision_free_success": coll_free_succ,
        "strict_success": strict_succ,
        "final_goal_err_m": round(final_goal_err, 4),
        "E_obj_m": round(float(e_obj_sum / max(total_steps, 1)), 4),
        "E_torso_m": round(float(e_torso_sum / max(total_steps, 1)), 4),
        "action_rate_rms_rad_s": round(math.sqrt(act_sq_sum / max(act_samples, 1)), 3) if act_samples else None,
        "hand_contact_ratio": round(float(hand_steps / max(total_steps, 1)), 4),
        "box_stable": box_stable,
        "lifted": bool(lifted),
        "fallen": final_fallen,
        "dropped": bool(dropped),
        "box_obs_collision_steps": int(box_obs_hits),
        "robot_obs_collision_steps": int(robot_obs_hits),
        "phys_min_box_clearance_m": phys_b,
        "phys_min_robot_clearance_m": phys_r,
        "corner_cut_m": corner_cut,
        "replans": int(replans),
        "steps": int(total_steps),
        "fail_reason": reason,
    }


def _worker_chunk(spec):
    (
        sim_root_str,
        actor_state,
        goal_mode,
        drop_penalty,
        enc_w,
        dec_w,
        methods,
        items,
        kinematic_only,
        allow_replan,
    ) = spec
    sim_root = Path(sim_root_str)
    if str(sim_root) not in sys.path:
        sys.path.insert(0, str(sim_root))

    runner = None
    consts = None
    if not kinematic_only:
        consts = _make_mj_env_consts(sim_root)
        net = _CpuEvalNet(sim_root, goal_mode, drop_penalty, enc_w, dec_w, actor_state)
        runner = _V72ActorRunner(net)

    out = {m: [] for m in methods}
    for ep, scene in items:
        for method in methods:
            clip, phase, diag = _plan_for_method(sim_root, method, ep, scene)
            if kinematic_only:
                valid_ratio = None
                if clip is not None:
                    try:
                        mask = valid_start_mask(sim_root, clip, ep["half"], "cfgen", phase)
                        grasp = (clip[:, 37:39] > 0.5).all(axis=1)
                        valid_ratio = round(float(mask[grasp].mean()), 4) if grasp.any() else round(float(mask.mean()), 4)
                    except Exception:
                        valid_ratio = 0.0
                out[method].append(
                    {
                        "ep_id": ep["ep_id"],
                        "label": ep["label"],
                        "scene_type": ep.get("scene_type", scene.name),
                        "box_size_cm": [round(200.0 * x, 1) for x in ep["half"]],
                        "plan_failed": clip is None,
                        "grasp_valid_ratio": valid_ratio,
                        **diag,
                    }
                )
            else:
                out[method].append(
                    _run_avoid_episode(
                        sim_root,
                        ep,
                        scene,
                        consts,
                        runner,
                        method,
                        clip,
                        diag,
                        allow_replan=allow_replan,
                    )
                )
    return out


def _summarize(recs: list[dict], *, kinematic_only: bool) -> dict:
    n = len(recs)
    if not n:
        return {}

    def mean_opt(key: str, digits: int = 4):
        vals = [r[key] for r in recs if r.get(key) is not None and math.isfinite(float(r[key]))]
        return round(float(np.mean(vals)), digits) if vals else None

    if kinematic_only:
        return {
            "episodes": n,
            "plan_fail_rate": round(sum(1 for r in recs if r["plan_failed"]) / n, 4),
            "ref_min_box_clearance_m": mean_opt("ref_min_box_clearance_m"),
            "ref_min_turn_box_clearance_m": mean_opt("ref_min_turn_box_clearance_m"),
            "ref_min_body_clearance_m": mean_opt("ref_min_body_clearance_m"),
            "grasp_valid_ratio": mean_opt("grasp_valid_ratio"),
        }

    reasons = {}
    for r in recs:
        reasons[r["fail_reason"]] = reasons.get(r["fail_reason"], 0) + 1

    return {
        "episodes": n,
        "plan_fail_rate": round(sum(1 for r in recs if r["plan_failed"]) / n, 4),
        "R_succ_pct": round(100.0 * sum(1 for r in recs if r["official_success"]) / n, 2),
        "collision_free_R_succ_pct": round(100.0 * sum(1 for r in recs if r["collision_free_success"]) / n, 2),
        "strict_succ_pct": round(100.0 * sum(1 for r in recs if r["strict_success"]) / n, 2),
        "box_collision_rate": round(sum(1 for r in recs if r["box_obs_collision_steps"] > 0) / n, 4),
        "robot_collision_rate": round(sum(1 for r in recs if r["robot_obs_collision_steps"] > 0) / n, 4),
        "any_collision_rate": round(
            sum(1 for r in recs if (r["box_obs_collision_steps"] > 0 or r["robot_obs_collision_steps"] > 0)) / n, 4
        ),
        "ref_min_box_clearance_m": mean_opt("ref_min_box_clearance_m"),
        "ref_min_turn_box_clearance_m": mean_opt("ref_min_turn_box_clearance_m"),
        "phys_min_box_clearance_m": mean_opt("phys_min_box_clearance_m"),
        "phys_min_robot_clearance_m": mean_opt("phys_min_robot_clearance_m"),
        "mean_corner_cut_m": mean_opt("corner_cut_m"),
        "lift_rate": round(sum(1 for r in recs if r["lifted"]) / n, 4),
        "drop_rate": round(sum(1 for r in recs if r["dropped"]) / n, 4),
        "fall_rate": round(sum(1 for r in recs if r["fallen"]) / n, 4),
        "E_obj_T_m": mean_opt("final_goal_err_m"),
        "E_obj_m": mean_opt("E_obj_m"),
        "E_torso_m": mean_opt("E_torso_m"),
        "hand_contact_ratio": mean_opt("hand_contact_ratio"),
        "action_rate_rms_rad_s": mean_opt("action_rate_rms_rad_s", 3),
        "fail_reasons": reasons,
    }


def _print_summary(tag: str, summary: dict, *, kinematic_only: bool):
    for m, s in summary.items():
        if kinematic_only:
            print(
                f"  {tag}[{m:14s}]: n={s['episodes']:3d} fail={100*s['plan_fail_rate']:4.1f}% "
                f"refBox={s['ref_min_box_clearance_m']}m refTurn={s['ref_min_turn_box_clearance_m']}m "
                f"refBody={s['ref_min_body_clearance_m']}m valid={s['grasp_valid_ratio']}",
                flush=True,
            )
        else:
            print(
                f"  {tag}[{m:14s}]: n={s['episodes']:3d} Rsucc={s['R_succ_pct']:5.1f}% "
                f"CF-Rsucc={s['collision_free_R_succ_pct']:5.1f}% "
                f"boxHit={100*s['box_collision_rate']:4.1f}% robHit={100*s['robot_collision_rate']:4.1f}% "
                f"refBox={s['ref_min_box_clearance_m']}m physBox={s['phys_min_box_clearance_m']}m "
                f"cut={s['mean_corner_cut_m']}m fall={100*s['fall_rate']:4.1f}% drop={100*s['drop_rate']:4.1f}%",
                flush=True,
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sim-root", required=True, type=Path)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--per-scene", type=int, default=12)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--methods", type=str, default=",".join(ALL_METHODS))
    p.add_argument("--cat-obs-npy", type=Path, default=None)
    p.add_argument("--kinematic-only", action="store_true")
    p.add_argument("--allow-replan", action="store_true")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    if not args.kinematic_only and args.checkpoint is None:
        raise ValueError("--checkpoint is required unless --kinematic-only is set")

    methods = tuple(x.strip() for x in args.methods.split(",") if x.strip())
    for m in methods:
        if m not in ALL_METHODS:
            raise ValueError(f"Unknown method {m!r}; expected subset of {ALL_METHODS}")

    suite = build_avoid_benchmark_suite(
        seed=args.seed,
        per_scene=args.per_scene,
        smoke=args.smoke,
        cat_obs_npy=args.cat_obs_npy,
    )

    actor_state = None
    cfg = {}
    iteration = None
    if not args.kinematic_only:
        ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
        cfg = dict(ck.get("config", {}))
        iteration = int(ck.get("iteration", -1))
        actor_state = {k: v.detach().cpu() for k, v in ck["models"][1].items()}
        del ck

    t0 = time.monotonic()
    n_workers = max(1, min(args.workers, len(suite)))
    chunks = [suite[i::n_workers] for i in range(n_workers)]
    specs = [
        (
            str(args.sim_root),
            actor_state,
            str(cfg.get("goal_mode", "full")),
            float(cfg.get("drop_penalty", 1.0)),
            int(cfg.get("encoder_width", 2048)),
            int(cfg.get("decoder_width", 2048)),
            methods,
            chunk,
            args.kinematic_only,
            args.allow_replan,
        )
        for chunk in chunks
    ]

    all_res = {m: [] for m in methods}
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=n_workers, mp_context=ctx, initializer=_init_eval_worker) as pool:
        for res in pool.map(_worker_chunk, specs):
            for m, lst in res.items():
                all_res[m].extend(lst)

    for m in methods:
        all_res[m].sort(key=lambda r: r["ep_id"])

    overall = {m: _summarize(all_res[m], kinematic_only=args.kinematic_only) for m in methods}
    scene_types = sorted({ep.get("scene_type", sc.name) for ep, sc in suite})
    by_scene = {
        st: {
            m: _summarize([r for r in all_res[m] if r["scene_type"] == st], kinematic_only=args.kinematic_only)
            for m in methods
        }
        for st in scene_types
    }

    print(f"=== V8 Carry Avoidance Eval ({len(suite)} episodes, kinematic_only={args.kinematic_only}) ===", flush=True)
    _print_summary("ALL", overall, kinematic_only=args.kinematic_only)
    for st in scene_types:
        print(f"--- Scene: {st} ---", flush=True)
        _print_summary(st, by_scene[st], kinematic_only=args.kinematic_only)

    out = {
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "iteration": iteration,
        "seed": args.seed,
        "kinematic_only": bool(args.kinematic_only),
        "allow_replan": bool(args.allow_replan),
        "episodes_total": len(suite),
        "overall": overall,
        "by_scene": by_scene,
        "episodes": all_res,
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(_clean_json(out), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.output)
    print(f"=== SAVED ({out['wall_seconds']}s): {args.output} ===", flush=True)


if __name__ == "__main__":
    main()
