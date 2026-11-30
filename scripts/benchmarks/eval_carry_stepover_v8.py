#!/usr/bin/env python3
"""Evaluate V2 carry-box step-over over CAT low ground hurdles (flat_v7 vs stepover_v8) in MuJoCo."""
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
from carrywm.avoid_cfgen_v8 import generate_v8_avoid_clip  # noqa: E402
from carrywm.geometry_v7 import generate_v7_clip, valid_start_mask  # noqa: E402
from carrywm.obstacles_v8 import (  # noqa: E402
    ObstacleScene,
    compile_scene_with_obstacles,
    make_cat_hurdle_episode,
    make_cat_side_hurdle_episode,
)
from carrywm.stepover_v8 import sole_hurdle_clearance_3d  # noqa: E402
from carrywm.train import _CpuEvalNet, _init_eval_worker  # noqa: E402


VARIANTS = ("hurdle0", "hurdle1", "hurdle2", "floor_bar", "side_hurdle")
ALL_METHODS = ("flat_v7", "stepover_v8")


def build_stepover_suite(
    seed: int = 42,
    *,
    per_variant: int = 4,
    box_size_cm: float | None = None,
) -> list[tuple[dict, ObstacleScene]]:
    rng = np.random.default_rng(seed)
    suite: list[tuple[dict, ObstacleScene]] = []
    ep_id = 0
    for variant in VARIANTS:
        for i in range(per_variant):
            if box_size_cm is not None:
                half = np.full(3, 0.5 * float(box_size_cm) / 100.0, dtype=np.float32)
            elif i % 2 == 0:
                half = np.array([0.15, 0.15, 0.15], dtype=np.float32)
            else:
                dims = rng.uniform([0.26, 0.26, 0.22], [0.40, 0.42, 0.34]).astype(np.float32)
                half = 0.5 * dims
            hx = float(rng.uniform(1.10, 1.40))
            gx = float(rng.uniform(2.50, 2.85))
            z1 = float(half[2] + rng.uniform(0.35, 0.52))
            z2 = float(half[2] + rng.uniform(0.35, 0.52))
            if variant == "side_hurdle":
                gw = 0.90 if (box_size_cm is not None and abs(float(box_size_cm) - 20.0) < 1e-3) else None
                ep, scene = make_cat_side_hurdle_episode(
                    ep_id, half, variant="hurdle1", gap_width=gw, hurdle_x=hx, goal_x=gx, z1=z1, z2=z2
                )
            else:
                ep, scene = make_cat_hurdle_episode(
                    ep_id, half, variant=variant, hurdle_x=hx, goal_x=gx, goal_y=0.0, z1=z1, z2=z2
                )
            suite.append((ep, scene))
            ep_id += 1
    return suite


def _clip_stepover_clearance(clip: np.ndarray, scene: ObstacleScene) -> float:
    """Exact 3D sole-to-hurdle clearance across the hurdle-crossing window of the reference clip."""
    if not scene.hurdles:
        return float("inf")
    h = scene.hurdles[0]
    x_lo, x_hi = h.x_span
    # Check bilateral carry frames where either ankle is horizontally within [x_lo - 0.18, x_hi + 0.18].
    bilateral = (clip[:, 37:39] > 0.5).all(axis=1)
    idx = np.flatnonzero(bilateral)
    if not len(idx):
        idx = np.arange(len(clip))
    min_clr = np.inf
    for t in idx:
        for pos_sl, quat_sl in ((slice(21, 24), slice(24, 28)), (slice(28, 31), slice(31, 35))):
            ap = clip[t, pos_sl].astype(np.float64)
            if x_lo - 0.18 <= ap[0] <= x_hi + 0.18:
                aq = clip[t, quat_sl].astype(np.float64)
                min_clr = min(min_clr, sole_hurdle_clearance_3d(scene.hurdles, ap, aq))
    return float(min_clr)


def _plan_method(sim_root: Path, method: str, ep: dict, scene: ObstacleScene):
    root7 = np.array(ep["root_pos"] + ep["root_quat"], dtype=np.float32)
    box7 = np.array(ep["init_pos"] + ep["init_quat"], dtype=np.float32)
    half = np.asarray(ep["half"], dtype=np.float32)
    goal = np.asarray(ep["goal_pos"], dtype=np.float32)
    try:
        if method == "flat_v7":
            clip, phase = generate_v7_clip(sim_root, root7, box7, half, goal)
            diag = {"clip_frames": int(len(clip))}
        elif method == "stepover_v8":
            clip, phase, diag = generate_v8_avoid_clip(sim_root, root7, box7, half, goal, scene, mode="coupled")
        else:
            raise ValueError(method)
        diag["ref_min_foot_hurdle_clearance_m"] = _clip_stepover_clearance(clip, scene)
        return clip, phase, diag
    except Exception as exc:
        return None, None, {"error": repr(exc)}


def _run_stepover_episode(
    sim_root: Path,
    ep: dict,
    scene: ObstacleScene,
    consts: dict,
    runner: _V72ActorRunner,
    init_clip: np.ndarray | None,
    plan_diag: dict,
) -> dict:
    half = tuple(float(x) for x in ep["half"])
    half_arr = np.asarray(half, dtype=np.float32)
    init_box = np.asarray(ep["init_pos"], dtype=np.float32)
    goal_box = np.asarray(ep["goal_pos"], dtype=np.float32)
    meta = {
        "ep_id": ep["ep_id"],
        "label": ep["label"],
        "scene_type": ep["scene_type"],
        "box_size_cm": [round(float(200.0 * x), 1) for x in half_arr],
        "ref_min_foot_hurdle_clearance_m": round(float(plan_diag["ref_min_foot_hurdle_clearance_m"]), 4)
        if "ref_min_foot_hurdle_clearance_m" in plan_diag and math.isfinite(plan_diag["ref_min_foot_hurdle_clearance_m"])
        else None,
    }
    if init_clip is None:
        return {
            **meta,
            "plan_failed": True,
            "official_success": False,
            "collision_free_success": False,
            "foot_hurdle_collision_steps": 0,
            "box_obs_collision_steps": 0,
            "phys_min_foot_hurdle_clearance_m": None,
            "final_goal_err_m": float(np.linalg.norm(init_box - goal_box)),
            "lifted": False,
            "fallen": False,
            "dropped": False,
            "fail_reason": "plan_failed",
        }

    m, obs_geom_ids = compile_scene_with_obstacles(sim_root, half, scene, headless=True)
    d = mj.MjData(m)
    bp, bv, _ = _setup_mj_state(m, d, ep, consts["default_qpos_mj"])

    box_geom = m.geom("box_geom").id
    floor_geom = m.geom("floor").id
    tables_geom = [m.geom(f"plane_{j}").id for j in (1, 2)]
    wrist_ids = (m.body("left_wrist_yaw_link").id, m.body("right_wrist_yaw_link").id)
    ankle_ids = (m.body("left_ankle_pitch_link").id, m.body("right_ankle_pitch_link").id)
    table_ids = [int(m.body(f"plane_{j}_holder").mocapid[0]) for j in (1, 2)]

    obs_set = set(obs_geom_ids)
    hurdle_set = {gid for gid in obs_geom_ids if m.geom(gid).name.startswith("v8_hurdle_")}
    pelvis_id = m.body("pelvis").id
    robot_geom_set = {
        g
        for g in range(m.ngeom)
        if int(m.body_rootid[m.geom_bodyid[g]]) == pelvis_id
        and (int(m.geom_contype[g]) != 0 or int(m.geom_conaffinity[g]) != 0)
    }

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
    foot_hurdle_hits = 0
    box_obs_hits = 0
    wall_hits = 0
    phys_min_foot = np.inf
    h0 = scene.hurdles[0]
    x_lo, x_hi = h0.x_span

    def read_state() -> np.ndarray:
        return np.concatenate((d.qpos[:36], d.qvel[:35], d.qpos[bp : bp + 7], d.qvel[bv : bv + 6])).astype(np.float32)

    for step in range(runner.plan_length()):
        state84 = read_state()
        tq = runner.act(state84, step)
        for _ in range(4):
            tau = kp * (tq - d.qpos[7:36]) - kd * d.qvel[6:35]
            d.ctrl[:] = np.clip(tau, -tau_lim, tau_lim)
            mj.mj_step(m, d)
        mj.mj_forward(m, d)
        state84 = read_state()

        hand = _box_hand_contacts(m, d, box_geom, wrist_ids)
        box_pos = state84[71:74]

        ground = t1_hit = t2_hit = b_hit = h_hit = w_hit = False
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
                    b_hit = True
            if (g1 in hurdle_set and g2 in robot_geom_set) or (g2 in hurdle_set and g1 in robot_geom_set):
                h_hit = True
            elif (g1 in obs_set and g2 in robot_geom_set) or (g2 in obs_set and g1 in robot_geom_set):
                w_hit = True

        foot_hurdle_hits += int(h_hit)
        box_obs_hits += int(b_hit)
        wall_hits += int(w_hit)

        for aid in ankle_ids:
            ap = d.xpos[aid]
            if x_lo - 0.18 <= ap[0] <= x_hi + 0.18:
                c_val = sole_hurdle_clearance_3d(scene.hurdles, ap, d.xquat[aid])
                if c_val < phys_min_foot:
                    phys_min_foot = float(c_val)

        disp = box_pos - init_box
        cleared = float(disp[2]) > 0.025 or float(np.linalg.norm(disp[:2])) > 0.10
        carried_steps = carried_steps + 1 if (hand and not (ground or t1_hit or t2_hit) and cleared) else 0
        lifted = lifted or (carried_steps >= 2)
        lost_steps = lost_steps + 1 if (lifted and not hand) else 0
        goal_err_now = float(np.linalg.norm(box_pos - goal_box))
        if ((ground and float(disp[2]) < -0.08 and not hand) or (lost_steps >= 3 and (ground or t1_hit or t2_hit))) and goal_err_now >= OFFICIAL_GOAL_TOL_M:
            dropped = True
        fallen = _is_fallen(state84)
        if fallen:
            break

    final_state = read_state()
    final_goal_err = float(np.linalg.norm(final_state[71:74] - goal_box))
    final_fallen = bool(fallen or _is_fallen(final_state))
    off_succ = bool((not final_fallen) and (final_goal_err < OFFICIAL_GOAL_TOL_M))
    coll_free = bool(foot_hurdle_hits == 0 and box_obs_hits == 0 and wall_hits == 0)
    coll_free_succ = bool(off_succ and coll_free)

    return {
        **meta,
        "plan_failed": False,
        "official_success": off_succ,
        "collision_free_success": coll_free_succ,
        "foot_hurdle_collision_steps": int(foot_hurdle_hits),
        "box_obs_collision_steps": int(box_obs_hits),
        "wall_collision_steps": int(wall_hits),
        "phys_min_foot_hurdle_clearance_m": round(float(phys_min_foot), 4) if math.isfinite(phys_min_foot) else None,
        "final_goal_err_m": round(final_goal_err, 4),
        "lifted": bool(lifted),
        "fallen": final_fallen,
        "dropped": bool(dropped),
        "fail_reason": "success" if coll_free_succ else ("success_with_collision" if off_succ else ("carry_fall" if final_fallen else ("carry_drop" if dropped else "miss"))),
    }


def _worker(spec):
    sim_root_str, actor_state, goal_mode, drop_penalty, enc_w, dec_w, methods, items, kinematic_only = spec
    sim_root = Path(sim_root_str)
    if str(sim_root) not in sys.path:
        sys.path.insert(0, str(sim_root))

    runner = consts = None
    if not kinematic_only:
        consts = _make_mj_env_consts(sim_root)
        net = _CpuEvalNet(sim_root, goal_mode, drop_penalty, enc_w, dec_w, actor_state)
        runner = _V72ActorRunner(net)

    out = {m: [] for m in methods}
    for ep, scene in items:
        for m in methods:
            clip, phase, diag = _plan_method(sim_root, m, ep, scene)
            if kinematic_only:
                valid_ratio = None
                if clip is not None:
                    mask = valid_start_mask(sim_root, clip, ep["half"], "cfgen", phase)
                    grasp = (clip[:, 37:39] > 0.5).all(axis=1)
                    valid_ratio = round(float(mask[grasp].mean()), 4) if grasp.any() else 0.0
                out[m].append(
                    {
                        "ep_id": ep["ep_id"],
                        "label": ep["label"],
                        "scene_type": ep["scene_type"],
                        "plan_failed": clip is None,
                        "grasp_valid_ratio": valid_ratio,
                        **diag,
                    }
                )
            else:
                out[m].append(_run_stepover_episode(sim_root, ep, scene, consts, runner, clip, diag))
    return out


def _summarize(recs: list[dict], *, kinematic_only: bool) -> dict:
    n = len(recs)
    if not n:
        return {}

    def mean_opt(k: str, d: int = 4):
        vals = [r[k] for r in recs if r.get(k) is not None and math.isfinite(float(r[k]))]
        return round(float(np.mean(vals)), d) if vals else None

    if kinematic_only:
        return {
            "episodes": n,
            "plan_fail_rate": round(sum(1 for r in recs if r["plan_failed"]) / n, 4),
            "ref_min_foot_hurdle_clearance_m": mean_opt("ref_min_foot_hurdle_clearance_m"),
            "ref_min_leg_box_clearance_m": mean_opt("ref_min_leg_box_clearance_m"),
            "max_palm_drift_m": mean_opt("max_palm_drift_m"),
            "grasp_valid_ratio": mean_opt("grasp_valid_ratio"),
        }
    return {
        "episodes": n,
        "plan_fail_rate": round(sum(1 for r in recs if r["plan_failed"]) / n, 4),
        "R_succ_pct": round(100.0 * sum(1 for r in recs if r["official_success"]) / n, 2),
        "collision_free_R_succ_pct": round(100.0 * sum(1 for r in recs if r["collision_free_success"]) / n, 2),
        "foot_hurdle_collision_rate": round(sum(1 for r in recs if r["foot_hurdle_collision_steps"] > 0) / n, 4),
        "box_collision_rate": round(sum(1 for r in recs if r["box_obs_collision_steps"] > 0) / n, 4),
        "ref_min_foot_hurdle_clearance_m": mean_opt("ref_min_foot_hurdle_clearance_m"),
        "phys_min_foot_hurdle_clearance_m": mean_opt("phys_min_foot_hurdle_clearance_m"),
        "drop_rate": round(sum(1 for r in recs if r["dropped"]) / n, 4),
        "fall_rate": round(sum(1 for r in recs if r["fallen"]) / n, 4),
        "E_obj_T_m": mean_opt("final_goal_err_m"),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sim-root", required=True, type=Path)
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--per-variant", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--box-size-cm", type=float, default=None)
    p.add_argument("--kinematic-only", action="store_true")
    args = p.parse_args()

    if not args.kinematic_only and args.checkpoint is None:
        raise ValueError("--checkpoint required unless --kinematic-only")

    suite = build_stepover_suite(seed=args.seed, per_variant=args.per_variant, box_size_cm=args.box_size_cm)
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
    nw = max(1, min(args.workers, len(suite)))
    chunks = [suite[i::nw] for i in range(nw)]
    specs = [
        (
            str(args.sim_root),
            actor_state,
            str(cfg.get("goal_mode", "full")),
            float(cfg.get("drop_penalty", 1.0)),
            int(cfg.get("encoder_width", 2048)),
            int(cfg.get("decoder_width", 2048)),
            ALL_METHODS,
            ch,
            args.kinematic_only,
        )
        for ch in chunks
    ]
    all_res = {m: [] for m in ALL_METHODS}
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=nw, mp_context=ctx, initializer=_init_eval_worker) as pool:
        for res in pool.map(_worker, specs):
            for m, lst in res.items():
                all_res[m].extend(lst)
    for m in ALL_METHODS:
        all_res[m].sort(key=lambda r: r["ep_id"])

    overall = {m: _summarize(all_res[m], kinematic_only=args.kinematic_only) for m in ALL_METHODS}
    scene_types = sorted({ep["scene_type"] for ep, _ in suite})
    by_scene = {
        st: {m: _summarize([r for r in all_res[m] if r["scene_type"] == st], kinematic_only=args.kinematic_only) for m in ALL_METHODS}
        for st in scene_types
    }

    print(f"=== V2 Carry Step-Over Eval ({len(suite)} eps, kinematic_only={args.kinematic_only}) ===", flush=True)
    for m, s in overall.items():
        print(f"  ALL[{m:12s}]: {s}", flush=True)
    for st in scene_types:
        print(f"--- {st} ---", flush=True)
        for m, s in by_scene[st].items():
            print(f"  {st}[{m:12s}]: {s}", flush=True)

    out = {
        "checkpoint": str(args.checkpoint) if args.checkpoint else None,
        "iteration": iteration,
        "seed": args.seed,
        "box_size_cm": args.box_size_cm,
        "kinematic_only": bool(args.kinematic_only),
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
