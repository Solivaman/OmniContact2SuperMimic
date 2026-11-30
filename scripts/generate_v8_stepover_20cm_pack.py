#!/usr/bin/env python3
"""Generate fixed 20x20x20 cm CF-Gen packs combining CAT step-over hurdles, detours, and straight carry."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

from carrywm.avoid_cfgen_v8 import generate_v8_avoid_clip
from carrywm.data import RAW_DIM
from carrywm.geometry_v7 import generate_v7_clip, valid_start_mask
from carrywm.obstacles_v8 import (
    DEFAULT_PELVIS_INIT_Z,
    ObstacleScene,
    _base_episode,
    add_solid_tables_to_scene,
    exact_point_sdf_2d,
    make_cat_hurdle_episode,
    make_cat_randobs_episode,
    make_cat_side2_episode,
    make_cat_side4_episode,
    make_cat_side_hurdle_episode,
    make_s_curve_obstacles_episode,
    make_s_curve_stepover_combo_episode,
    make_table_corner_episode,
)
from carrywm.sim import _scene as _sim_scene
from carrywm.official_pool import (
    TABLE_HALF_SIZES,
    OfficialPackClip,
    _init_cpu_worker,
    _quantile_summary,
    geometry_v7_sha256,
    interleave_specs,
    save_official_pack,
)
from carrywm.stages_v7 import STAGES, _clip_box_metadata, _stage_labels


FORBIDDEN_SEEDS = frozenset({42, 1042, 5302, 20261, 20262, 73001, 73002})
HALF_20CM = np.array([0.10, 0.10, 0.10], dtype=np.float32)

STEPOVER_CATEGORIES = ("cat_hurdle0", "cat_hurdle1", "cat_hurdle2", "cat_floor_bar", "cat_side_hurdle")
DETOUR_CATEGORIES = ("cat_side4", "cat_side2", "table_corner", "cat_randobs")
FUSED_CATEGORIES = ("s_curve_obs", "s_curve_stepover")
STRAIGHT_CATEGORIES = ("straight_20cm",)


def _train_quotas(n_stepover: int, n_detour: int, n_fused: int, n_straight: int) -> dict[str, int]:
    # Distribute step-over across 5 CAT hurdle types weighted slightly toward taller hurdles.
    w_step = {"cat_hurdle0": 80, "cat_hurdle1": 100, "cat_hurdle2": 100, "cat_floor_bar": 60, "cat_side_hurdle": 60}
    w_sum = sum(w_step.values())
    q = {}
    rem = int(n_stepover)
    for idx, name in enumerate(STEPOVER_CATEGORIES):
        if idx == len(STEPOVER_CATEGORIES) - 1:
            q[name] = rem
        else:
            cnt = int(round(n_stepover * (w_step[name] / w_sum)))
            q[name] = cnt
            rem -= cnt

    # Equal split for detours
    base_d = int(n_detour) // len(DETOUR_CATEGORIES)
    rem_d = int(n_detour) % len(DETOUR_CATEGORIES)
    for idx, name in enumerate(DETOUR_CATEGORIES):
        q[name] = base_d + (1 if idx < rem_d else 0)

    # Equal split for fused S-curve scenes
    base_f = int(n_fused) // len(FUSED_CATEGORIES)
    rem_f = int(n_fused) % len(FUSED_CATEGORIES)
    for idx, name in enumerate(FUSED_CATEGORIES):
        q[name] = base_f + (1 if idx < rem_f else 0)

    q["straight_20cm"] = int(n_straight)
    return q


def _sample_candidate(
    rng: np.random.Generator,
    category: str,
    draw_idx: int,
    *,
    solid_tables: bool = False,
) -> tuple[dict, ObstacleScene, str]:
    z1 = float(rng.uniform(0.40, 0.70) if solid_tables else rng.uniform(0.25, 0.72))
    z2 = float(rng.uniform(0.40, 0.70) if solid_tables else rng.uniform(0.25, 0.72))
    obs_h = float(rng.uniform(0.58, 0.70)) if solid_tables else 0.65
    mirror = bool(draw_idx % 2 == 1)

    if category in STEPOVER_CATEGORIES:
        hx = float(rng.uniform(1.55, 1.90) if solid_tables else rng.uniform(1.05, 1.45))
        gx = float(hx + (rng.uniform(1.35, 1.75) if solid_tables else rng.uniform(1.20, 1.65)))
        if category == "cat_side_hurdle":
            ep, scene = make_cat_side_hurdle_episode(
                draw_idx,
                HALF_20CM,
                variant="hurdle1",
                gap_width=float(rng.uniform(0.88, 1.08)),
                hurdle_x=hx,
                goal_x=gx,
                obs_h=obs_h,
                z1=z1,
                z2=z2,
            )
        else:
            variant = category.removeprefix("cat_")
            ep, scene = make_cat_hurdle_episode(
                draw_idx,
                HALF_20CM,
                variant=variant,
                hurdle_x=hx,
                goal_x=gx,
                goal_y=0.0,
                z1=z1,
                z2=z2,
            )
        # Mild start pose randomization before walking up to table1 / hurdle.
        rx = float(rng.uniform(-1.05, -0.70))
        ry = float(rng.uniform(-0.18, 0.18))
        ryaw = float(rng.uniform(-0.35, 0.35))
        ep["root_pos"] = [rx, ry, DEFAULT_PELVIS_INIT_Z]
        ep["root_quat"] = [float(math.cos(0.5 * ryaw)), 0.0, 0.0, float(math.sin(0.5 * ryaw))]

    elif category == "cat_side4":
        ep, scene = make_cat_side4_episode(
            draw_idx,
            HALF_20CM,
            pillar_x=float(rng.uniform(1.15, 1.55) if solid_tables else rng.uniform(0.95, 1.45)),
            pillar_y=float(rng.uniform(-0.18, 0.18)),
            pillar_r=float(rng.uniform(0.18, 0.24)),
            goal_x=float(rng.uniform(2.25, 2.95) if solid_tables else rng.uniform(2.00, 2.80)),
            goal_y=float(rng.uniform(-0.25, 0.25)),
            obs_h=obs_h,
            z1=z1,
            z2=z2,
        )
    elif category == "cat_side2":
        ep, scene = make_cat_side2_episode(
            draw_idx,
            HALF_20CM,
            wall1_x=float(rng.uniform(1.05, 1.30) if solid_tables else rng.uniform(0.90, 1.15)),
            wall2_x=float(rng.uniform(2.25, 2.55) if solid_tables else rng.uniform(2.15, 2.45)),
            overlap_y=float(rng.uniform(0.02, 0.12)),
            obs_h=obs_h,
            goal_x=float(rng.uniform(3.35, 3.75) if solid_tables else rng.uniform(3.25, 3.65)),
            goal_y=float(rng.uniform(-0.22, 0.22)),
            z1=z1,
            z2=z2,
            mirror_y=mirror,
        )
    elif category == "table_corner":
        ep, scene = make_table_corner_episode(
            draw_idx,
            HALF_20CM,
            corner_x=float(rng.uniform(0.65, 0.90) if solid_tables else rng.uniform(0.52, 0.80)),
            corner_y=float(rng.uniform(-0.42, -0.26)),
            goal_offset=(float(rng.uniform(2.10, 2.60)), float(rng.uniform(-1.50, -0.95))),
            obs_h=obs_h,
            z1=z1,
            z2=z2,
            mirror_y=mirror,
        )
    elif category == "cat_randobs":
        ep, scene = make_cat_randobs_episode(
            draw_idx,
            HALF_20CM,
            seed=int(rng.integers(0, 2**31 - 1)),
            difficulty=float(rng.uniform(0.20, 0.80)),
            obs_h=obs_h,
            goal_x=float(rng.uniform(2.60, 3.30)),
            z1=z1,
            z2=z2,
        )
    elif category == "s_curve_obs":
        w1 = float(rng.uniform(1.15, 1.35))
        w2 = float(rng.uniform(2.45, 2.70))
        ep, scene = make_s_curve_obstacles_episode(
            draw_idx,
            HALF_20CM,
            wall1_x=w1,
            wall2_x=w2,
            overlap_y=float(rng.uniform(0.02, 0.10)),
            pillar_x=float(0.5 * (w1 + w2) + rng.uniform(-0.08, 0.08)),
            pillar_y=float(rng.uniform(0.32, 0.48)),
            pillar_r=float(rng.uniform(0.16, 0.21)),
            obs_h=obs_h,
            goal_x=float(rng.uniform(3.70, 4.10)),
            goal_y=float(rng.uniform(-0.18, 0.18)),
            z1=z1,
            z2=z2,
            mirror_y=mirror,
            solid_tables=False,
        )
    elif category == "s_curve_stepover":
        w1 = float(rng.uniform(1.10, 1.30))
        w2 = float(rng.uniform(2.25, 2.48))
        hx = float(w2 + rng.uniform(0.90, 1.15))
        h_var = ("hurdle0", "hurdle1", "hurdle2", "floor_bar")[draw_idx % 4]
        ep, scene = make_s_curve_stepover_combo_episode(
            draw_idx,
            HALF_20CM,
            wall1_x=w1,
            wall2_x=w2,
            overlap_y=float(rng.uniform(0.02, 0.10)),
            hurdle_x=hx,
            hurdle_variant=h_var,
            obs_h=obs_h,
            goal_x=float(hx + rng.uniform(1.25, 1.50)),
            goal_y=0.0,
            z1=z1,
            z2=z2,
            mirror_y=mirror,
            solid_tables=False,
        )
    elif category == "straight_20cm":
        gx = float(rng.uniform(1.80, 2.80) if solid_tables else rng.uniform(1.40, 2.80))
        gy = float(rng.uniform(-0.80, 0.80))
        ep = _base_episode(
            draw_idx,
            f"straight_20cm_{draw_idx:04d}",
            HALF_20CM,
            root_xy=(-0.75, 0.0),
            init_xy=(0.0, 0.0),
            goal_xy=(gx, gy),
            z1=z1,
            z2=z2,
        )
        scene = ObstacleScene(
            name="straight_20cm",
            boxes=(),
            cylinders=(),
            hurdles=(),
            grid_origin_xy=(-1.60, -1.60),
            grid_size_xy=(5.20, 3.20),
            voxel=0.04,
            source="empty",
        )
    else:
        raise ValueError(category)

    if solid_tables:
        scene = add_solid_tables_to_scene(ep, scene)

    if category not in STEPOVER_CATEGORIES:
        robot_clear = 0.72
        for _ in range(25):
            rx = float(rng.uniform(-1.10, -0.68))
            ry = float(rng.uniform(-0.25, 0.25))
            if math.hypot(rx, ry) >= robot_clear and float(exact_point_sdf_2d(scene, np.array([rx, ry]), include_tables=solid_tables)) >= 0.35:
                ryaw = float(rng.uniform(-0.45, 0.45))
                ep["root_pos"] = [rx, ry, DEFAULT_PELVIS_INIT_Z]
                ep["root_quat"] = [float(math.cos(0.5 * ryaw)), 0.0, 0.0, float(math.sin(0.5 * ryaw))]
                break

    ep["label"] = f"v8_20cm_{category}_{draw_idx:04d}"
    return ep, scene, category


def _check_solid_table_penetration(
    sim_root: Path,
    frames: np.ndarray,
    half: np.ndarray,
    tables: np.ndarray,
    *,
    phase: np.ndarray | None = None,
) -> tuple[float, float]:
    """Return (min_strict_dist, min_wrist_top_dist) MuJoCo robot-to-table signed distances across sampled frames."""
    import mujoco as mj

    m = _sim_scene(sim_root, tuple(float(x) for x in half), headless=True, solid_tables=True)
    d = mj.MjData(m)
    bp = int(m.joint("box").qposadr[0])
    box_geom = int(m.geom("box_geom").id)
    floor_geom = int(m.geom("floor").id)
    table_ids = [int(m.body(f"plane_{j}_holder").mocapid[0]) for j in (1, 2)]
    top_geoms = {int(m.geom(name).id) for name in ("plane_1", "plane_2")}
    pillar_geoms = {int(m.geom(name).id) for name in ("plane_1_pillar", "plane_2_pillar")}
    table_geoms = top_geoms | pillar_geoms
    wrist_body_ids = {int(m.body(name).id) for name in ("left_wrist_yaw_link", "right_wrist_yaw_link")}
    grasp_release_phases = {12, 21, 24, 25}

    d.mocap_pos[table_ids] = tables
    min_strict_dist = np.inf
    min_wrist_top_dist = np.inf
    for idx in range(0, len(frames), 4):
        f = frames[idx]
        d.qpos[:3] = f[97:100]
        d.qpos[3:7] = f[100:104]
        d.qpos[7:36] = f[39:68]
        d.qpos[bp : bp + 7] = f[104:111]
        mj.mj_forward(m, d)
        in_grasp_release = phase is not None and int(phase[idx]) in grasp_release_phases
        for c in d.contact:
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in table_geoms and g2 not in table_geoms and g2 not in (box_geom, floor_geom):
                tg, rg = g1, g2
            elif g2 in table_geoms and g1 not in table_geoms and g1 not in (box_geom, floor_geom):
                tg, rg = g2, g1
            else:
                continue
            dist = float(c.dist)
            if tg in top_geoms and in_grasp_release and int(m.geom_bodyid[rg]) in wrist_body_ids:
                if dist < min_wrist_top_dist:
                    min_wrist_top_dist = dist
            elif dist < min_strict_dist:
                min_strict_dist = dist
    return float(min_strict_dist), float(min_wrist_top_dist)


def _plan_worker(task: tuple[str, dict, ObstacleScene, str, float, float, float, bool]) -> dict:
    sim_root_str, ep, scene, category, min_sole_clr, min_leg_box_clr, min_box_clr, solid_tables = task
    sim_root = Path(sim_root_str)
    root7 = np.array(ep["root_pos"] + ep["root_quat"], dtype=np.float32)
    box7 = np.array(ep["init_pos"] + ep["init_quat"], dtype=np.float32)
    half = np.asarray(ep["half"], dtype=np.float64)
    goal = np.asarray(ep["goal_pos"], dtype=np.float32)
    tables = np.stack((ep["table1_pos"], ep["table2_pos"]), axis=0).astype(np.float64)

    try:
        if category == "straight_20cm" and not solid_tables:
            frames, phase = generate_v7_clip(sim_root, root7, box7, half, goal)
            diag = {"mode": "straight_v7", "reached_goal": True}
        else:
            frames, phase, diag = generate_v8_avoid_clip(sim_root, root7, box7, half, goal, scene, mode="coupled")
        frames = np.ascontiguousarray(frames, dtype=np.float32)
        phase = np.ascontiguousarray(phase, dtype=np.int32)
    except Exception as exc:
        return {"ok": False, "reason": f"exception:{type(exc).__name__}:{exc}"}

    if frames.ndim != 2 or frames.shape[1] != RAW_DIM or len(frames) < 2 or not np.isfinite(frames).all():
        return {"ok": False, "reason": "invalid_shape"}
    if not diag.get("reached_goal", False):
        return {"ok": False, "reason": "not_reached"}
    if float(np.linalg.norm(frames[-1, 104:107] - goal)) >= 0.04:
        return {"ok": False, "reason": "goal_mismatch"}

    if scene.hurdles:
        if float(diag.get("ref_min_foot_hurdle_clearance_m", -1.0)) < min_sole_clr:
            return {"ok": False, "reason": "low_sole_clearance"}
        if float(diag.get("ref_min_leg_box_clearance_m", -1.0)) < min_leg_box_clr:
            return {"ok": False, "reason": "low_leg_box_clearance"}
    if scene.boxes or scene.cylinders:
        if float(diag.get("ref_min_box_clearance_m", -1.0)) < min_box_clr:
            return {"ok": False, "reason": "low_box_clearance"}
        if float(diag.get("ref_min_turn_box_clearance_m", -1.0)) < min_box_clr:
            return {"ok": False, "reason": "low_turn_clearance"}
    if solid_tables:
        min_strict_dist, min_wrist_top_dist = _check_solid_table_penetration(
            sim_root, frames, half, tables, phase=phase
        )
        if min_strict_dist < -0.018 or min_wrist_top_dist < -0.045:
            return {"ok": False, "reason": "table_robot_penetration"}

    valid_mask = np.ascontiguousarray(valid_start_mask(sim_root, frames, half, "cfgen", phase), dtype=bool)
    grasp = (frames[:, 37:39] > 0.5).all(axis=1)
    if not grasp.any() or float(valid_mask[grasp].mean()) < 0.85:
        return {"ok": False, "reason": "low_grasp_valid_ratio"}

    support_valid, _, _ = _clip_box_metadata(frames, half, tables, TABLE_HALF_SIZES)
    labels, final_grasp = _stage_labels(frames)
    eligible = valid_mask & support_valid
    eligible[min(final_grasp + 1, max(0, len(frames) - 8)):] = False
    stage_counts = {name: int((eligible & (labels == idx)).sum()) for idx, name in enumerate(STAGES)}
    if not bool(eligible.any()) or stage_counts["carry"] < 40 or any(stage_counts[s] == 0 for s in ("approach", "pregrasp", "lift", "carry")):
        return {"ok": False, "reason": "insufficient_stage_starts"}

    bench_type = "v8_stepover" if scene.hurdles else ("v8_avoid" if (scene.boxes or scene.cylinders) else "a")
    return {
        "ok": True,
        "category": category,
        "bench_type": bench_type,
        "ep": ep,
        "frames": frames,
        "phase": phase,
        "valid_mask": valid_mask,
        "tables": tables,
        "half": half.astype(np.float32),
        "goal": goal,
        "diag": diag,
        "stage_counts": stage_counts,
        "stats": {
            "max_box_cm": float(200.0 * np.max(half)),
            "travel_dist_m": float(math.hypot(goal[0] - box7[0], goal[1] - box7[1])),
            "num_frames": int(len(frames)),
            "grasp_valid_ratio": float(valid_mask[grasp].mean()),
            "ref_min_foot_hurdle_clearance_m": float(diag["ref_min_foot_hurdle_clearance_m"])
            if "ref_min_foot_hurdle_clearance_m" in diag
            else None,
            "ref_min_leg_box_clearance_m": float(diag["ref_min_leg_box_clearance_m"])
            if "ref_min_leg_box_clearance_m" in diag
            else None,
        },
    }


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sim-root", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--mode", choices=("train", "val"), default="train")
    p.add_argument("--n-stepover", type=int, default=None)
    p.add_argument("--n-detour", type=int, default=None)
    p.add_argument("--n-fused", type=int, default=None)
    p.add_argument("--n-straight", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--solid-tables", action="store_true")
    p.add_argument("--min-sole-clearance", type=float, default=0.045)
    p.add_argument("--min-leg-box-clearance", type=float, default=0.02)
    p.add_argument("--min-box-clearance", type=float, default=0.05)
    args = p.parse_args(argv)

    if args.mode == "train":
        if args.solid_tables:
            n_step = 280 if args.n_stepover is None else args.n_stepover
            n_det = 240 if args.n_detour is None else args.n_detour
            n_fus = 200 if args.n_fused is None else args.n_fused
            n_str = 80 if args.n_straight is None else args.n_straight
            seed = 86001 if args.seed is None else args.seed
        else:
            n_step = 400 if args.n_stepover is None else args.n_stepover
            n_det = 320 if args.n_detour is None else args.n_detour
            n_fus = 0 if args.n_fused is None else args.n_fused
            n_str = 80 if args.n_straight is None else args.n_straight
            seed = 85001 if args.seed is None else args.seed
        quotas = _train_quotas(n_step, n_det, n_fus, n_str)
    else:
        if args.solid_tables:
            n_step = 28 if args.n_stepover is None else args.n_stepover
            n_det = 24 if args.n_detour is None else args.n_detour
            n_fus = 20 if args.n_fused is None else args.n_fused
            n_str = 8 if args.n_straight is None else args.n_straight
            seed = 86002 if args.seed is None else args.seed
        else:
            n_step = 40 if args.n_stepover is None else args.n_stepover
            n_det = 32 if args.n_detour is None else args.n_detour
            n_fus = 0 if args.n_fused is None else args.n_fused
            n_str = 8 if args.n_straight is None else args.n_straight
            seed = 85002 if args.seed is None else args.seed
        quotas = {c: n_step // len(STEPOVER_CATEGORIES) for c in STEPOVER_CATEGORIES}
        for idx in range(n_step % len(STEPOVER_CATEGORIES)):
            quotas[STEPOVER_CATEGORIES[idx]] += 1
        for idx, c in enumerate(DETOUR_CATEGORIES):
            quotas[c] = (n_det // len(DETOUR_CATEGORIES)) + (1 if idx < (n_det % len(DETOUR_CATEGORIES)) else 0)
        for idx, c in enumerate(FUSED_CATEGORIES):
            quotas[c] = (n_fus // len(FUSED_CATEGORIES)) + (1 if idx < (n_fus % len(FUSED_CATEGORIES)) else 0)
        quotas["straight_20cm"] = n_str

    if seed in FORBIDDEN_SEEDS:
        raise ValueError(f"seed={seed} conflicts with reserved seeds {sorted(FORBIDDEN_SEEDS)}")

    all_cats = tuple(k for k, v in quotas.items() if v > 0)
    total_target = sum(quotas.values())
    if total_target < 1:
        raise ValueError("Total pack size must be positive")

    t0 = time.monotonic()
    sim_root = Path(args.sim_root).resolve()
    rng = np.random.default_rng(seed)
    accepted: dict[str, list[dict]] = {c: [] for c in all_cats}
    rejected_reasons: dict[str, int] = {}
    drawn = {c: 0 for c in all_cats}
    max_attempts = max(4 * total_target + 80, 200)
    total_attempts = 0

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=max(1, min(args.workers, total_target)),
        mp_context=ctx,
        initializer=_init_cpu_worker,
    ) as pool:
        while any(len(accepted[c]) < quotas[c] for c in all_cats):
            pending = []
            for c in all_cats:
                need = quotas[c] - len(accepted[c])
                for _ in range(need):
                    ep, scene, cat = _sample_candidate(rng, c, drawn[c], solid_tables=args.solid_tables)
                    drawn[c] += 1
                    pending.append(
                        (
                            str(sim_root),
                            ep,
                            scene,
                            cat,
                            args.min_sole_clearance,
                            args.min_leg_box_clearance,
                            args.min_box_clearance,
                            bool(args.solid_tables),
                        )
                    )
            if total_attempts + len(pending) > max_attempts:
                raise RuntimeError(
                    f"Exceeded replacement budget ({max_attempts}): "
                    f"counts={ {k: len(v) for k, v in accepted.items()} }, rejected={rejected_reasons}"
                )
            total_attempts += len(pending)
            for res in pool.map(_plan_worker, pending):
                if res["ok"]:
                    c = res["category"]
                    if len(accepted[c]) < quotas[c]:
                        accepted[c].append(res)
                else:
                    r = res["reason"]
                    rejected_reasons[r] = rejected_reasons.get(r, 0) + 1

    step_items = []
    max_s = max((len(accepted.get(c, [])) for c in STEPOVER_CATEGORIES), default=0)
    for i in range(max_s):
        for c in STEPOVER_CATEGORIES:
            if i < len(accepted.get(c, [])):
                step_items.append(accepted[c][i])

    other_items = []
    other_cats = DETOUR_CATEGORIES + FUSED_CATEGORIES + STRAIGHT_CATEGORIES
    max_o = max((len(accepted.get(c, [])) for c in other_cats), default=0)
    for i in range(max_o):
        for c in other_cats:
            if i < len(accepted.get(c, [])):
                other_items.append(accepted[c][i])

    def to_clips(items: list[dict]) -> list[OfficialPackClip]:
        return [
            OfficialPackClip(
                ep_id=idx,
                label=it["ep"]["label"],
                bench_type=it["bench_type"],
                frames=it["frames"],
                phase=it["phase"],
                half=it["half"],
                tables=it["tables"],
                goal=it["goal"],
                valid_mask=it["valid_mask"],
            )
            for idx, it in enumerate(items)
        ]

    combined = interleave_specs(to_clips(other_items), to_clips(step_items))
    final_clips = [
        OfficialPackClip(
            ep_id=ep_id,
            label=clip.label,
            bench_type=clip.bench_type,
            frames=clip.frames,
            phase=clip.phase,
            half=clip.half,
            tables=clip.tables,
            goal=clip.goal,
            valid_mask=clip.valid_mask,
        )
        for ep_id, clip in enumerate(combined)
    ]

    all_items = step_items + other_items
    step_clr = [it["stats"]["ref_min_foot_hurdle_clearance_m"] for it in step_items if it["stats"]["ref_min_foot_hurdle_clearance_m"] is not None]
    step_leg = [it["stats"]["ref_min_leg_box_clearance_m"] for it in step_items if it["stats"]["ref_min_leg_box_clearance_m"] is not None]
    stage_summary = {
        name: {
            "clips_with_stage": int(sum(1 for it in all_items if it["stage_counts"][name] > 0)),
            "mean_eligible_frames": round(float(np.mean([it["stage_counts"][name] for it in all_items])), 2),
        }
        for name in STAGES
    }
    metadata = {
        "prefix": f"v8_mixed_20cm_{args.mode}",
        "mode": args.mode,
        "box_size_cm": [20.0, 20.0, 20.0],
        "seed": int(seed),
        "total_clips": len(final_clips),
        "quotas": quotas,
        "total_attempts": int(total_attempts),
        "rejected_reasons": rejected_reasons,
        "compute_valid_mask": True,
        "require_valid_starts": True,
        "geometry_v7_sha256": geometry_v7_sha256(),
        "stats": {
            "travel_dist_m": _quantile_summary([it["stats"]["travel_dist_m"] for it in all_items]),
            "num_frames": _quantile_summary([it["stats"]["num_frames"] for it in all_items]),
            "grasp_valid_ratio": _quantile_summary([it["stats"]["grasp_valid_ratio"] for it in all_items]),
            "stepover_min_sole_clearance_m": _quantile_summary(step_clr) if step_clr else None,
            "stepover_min_leg_box_clearance_m": _quantile_summary(step_leg) if step_leg else None,
        },
        "stage_feasibility": stage_summary,
        "wall_seconds": round(time.monotonic() - t0, 2),
    }

    save_official_pack(args.output, final_clips, metadata)
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
