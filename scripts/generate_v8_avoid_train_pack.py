#!/usr/bin/env python3
"""Generate combined 600 official + 360 V8 coupled obstacle-avoidance CF-Gen training pack."""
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
from carrywm.geometry_v7 import valid_start_mask
from carrywm.obstacles_v8 import (
    DEFAULT_PELVIS_INIT_Z,
    exact_point_sdf_2d,
    make_cat_randobs_episode,
    make_cat_side2_episode,
    make_cat_side4_episode,
    make_table_corner_episode,
)
from carrywm.official_pool import (
    TABLE_HALF_SIZES,
    OfficialPackClip,
    _init_cpu_worker,
    _quantile_summary,
    geometry_v7_sha256,
    interleave_specs,
    load_official_pack,
    save_official_pack,
)
from carrywm.stages_v7 import STAGES, _clip_box_metadata, _stage_labels


FORBIDDEN_SEEDS = frozenset({42, 1042, 5302, 20261, 20262, 73001, 73002})
SCENE_TYPES = ("table_corner", "cat_side4", "cat_side2", "cat_randobs")


def _sample_avoid_candidate(rng: np.random.Generator, scene_type: str, draw_idx: int, seed_base: int) -> tuple[dict, object, str]:
    # 2/3 randomized Bench A dimensions, 1/3 30 cm cube.
    if draw_idx % 3 == 0:
        half = np.array([0.15, 0.15, 0.15], dtype=np.float32)
    else:
        lo_xy = 0.20
        hi_xy = 0.46 if scene_type == "cat_side2" else 0.50
        dims = rng.uniform([lo_xy, lo_xy, 0.20], [hi_xy, hi_xy, 0.50]).astype(np.float32)
        half = 0.5 * dims

    z1 = float(rng.uniform(float(half[2]) + 0.12, 0.80))
    z2 = float(rng.uniform(float(half[2]) + 0.12, 0.80))
    mirror = bool(draw_idx % 2 == 1)

    if scene_type == "table_corner":
        ep, scene = make_table_corner_episode(
            draw_idx,
            half,
            corner_x=float(rng.uniform(0.55, 0.85)),
            corner_y=float(rng.uniform(-0.44, -0.26)),
            goal_offset=(float(rng.uniform(2.05, 2.65)), float(rng.uniform(-1.55, -1.00))),
            z1=z1,
            z2=z2,
            mirror_y=mirror,
        )
    elif scene_type == "cat_side4":
        ep, scene = make_cat_side4_episode(
            draw_idx,
            half,
            pillar_x=float(rng.uniform(1.15, 1.65)),
            pillar_y=float(rng.uniform(-0.22, 0.22)),
            pillar_r=float(rng.uniform(0.18, 0.28)),
            goal_x=float(rng.uniform(2.60, 3.20)),
            goal_y=float(rng.uniform(-0.30, 0.30)),
            z1=z1,
            z2=z2,
        )
    elif scene_type == "cat_side2":
        ep, scene = make_cat_side2_episode(
            draw_idx,
            half,
            wall1_x=float(rng.uniform(0.90, 1.15)),
            wall2_x=float(rng.uniform(2.20, 2.50)),
            overlap_y=float(rng.uniform(0.0, 0.12)),
            goal_x=float(rng.uniform(3.35, 3.75)),
            goal_y=float(rng.uniform(-0.25, 0.25)),
            z1=z1,
            z2=z2,
            mirror_y=mirror,
        )
    elif scene_type == "cat_randobs":
        ep, scene = make_cat_randobs_episode(
            draw_idx,
            half,
            seed=int(seed_base) * 1000 + draw_idx,
            difficulty=float(rng.uniform(0.25, 0.75)),
            goal_x=float(rng.uniform(2.90, 3.45)),
            z1=z1,
            z2=z2,
        )
    else:
        raise ValueError(scene_type)

    # Randomize initial robot pose around pickup while keeping clear of box and obstacles.
    foot_r = float(max(half[0], half[1]))
    robot_clear = foot_r + 0.65
    for _ in range(25):
        rx = float(rng.uniform(-1.15, -0.68))
        ry = float(rng.uniform(-0.25, 0.25))
        if math.hypot(rx, ry) >= robot_clear and float(exact_point_sdf_2d(scene, np.array([rx, ry]))) >= 0.35:
            ryaw = float(rng.uniform(-0.45, 0.45))
            ep["root_pos"] = [rx, ry, DEFAULT_PELVIS_INIT_Z]
            ep["root_quat"] = [float(math.cos(0.5 * ryaw)), 0.0, 0.0, float(math.sin(0.5 * ryaw))]
            break

    label = f"v8_avoid_{scene_type}_{draw_idx:04d}"
    ep["label"] = label
    return ep, scene, scene_type


def _plan_avoid_worker(task: tuple[str, dict, object, str, float]) -> dict:
    sim_root_str, ep, scene, scene_type, min_box_clearance = task
    sim_root = Path(sim_root_str)
    root7 = np.array(ep["root_pos"] + ep["root_quat"], dtype=np.float32)
    box7 = np.array(ep["init_pos"] + ep["init_quat"], dtype=np.float32)
    half = np.asarray(ep["half"], dtype=np.float64)
    goal = np.asarray(ep["goal_pos"], dtype=np.float32)
    tables = np.stack((ep["table1_pos"], ep["table2_pos"]), axis=0).astype(np.float64)

    try:
        frames, phase, diag = generate_v8_avoid_clip(sim_root, root7, box7, half, goal, scene, mode="coupled")
        frames = np.ascontiguousarray(frames, dtype=np.float32)
        phase = np.ascontiguousarray(phase, dtype=np.int32)
    except Exception as exc:
        return {"ok": False, "reason": f"exception:{type(exc).__name__}:{exc}"}

    if frames.ndim != 2 or frames.shape[1] != RAW_DIM or len(frames) < 2 or not np.isfinite(frames).all():
        return {"ok": False, "reason": "invalid_shape"}
    if not diag.get("reached_goal", False):
        return {"ok": False, "reason": "not_reached"}
    if float(diag.get("ref_min_box_clearance_m", -1.0)) < min_box_clearance:
        return {"ok": False, "reason": "low_box_clearance"}
    if float(diag.get("ref_min_turn_box_clearance_m", -1.0)) < min_box_clearance:
        return {"ok": False, "reason": "low_turn_clearance"}
    if float(np.linalg.norm(frames[-1, 104:107] - goal)) >= 0.04:
        return {"ok": False, "reason": "goal_mismatch"}

    valid_mask = np.ascontiguousarray(valid_start_mask(sim_root, frames, half, "cfgen", phase), dtype=bool)
    support_valid, _, _ = _clip_box_metadata(frames, half, tables, TABLE_HALF_SIZES)
    labels, final_grasp = _stage_labels(frames)
    eligible = valid_mask & support_valid
    eligible[min(final_grasp + 1, max(0, len(frames) - 8)):] = False
    carry_frames = int((eligible & (labels == STAGES.index("carry"))).sum())
    if not bool(eligible.any()) or carry_frames < 40:
        return {"ok": False, "reason": "insufficient_valid_starts"}

    stage_counts = {name: int((eligible & (labels == idx)).sum()) for idx, name in enumerate(STAGES)}
    return {
        "ok": True,
        "scene_type": scene_type,
        "ep": ep,
        "frames": frames,
        "phase": phase,
        "valid_mask": valid_mask,
        "tables": tables,
        "half": half,
        "goal": goal,
        "diag": diag,
        "stage_counts": stage_counts,
        "stats": {
            "max_box_cm": float(200.0 * np.max(half)),
            "travel_dist_m": float(math.hypot(goal[0] - box7[0], goal[1] - box7[1])),
            "num_frames": int(len(frames)),
            "ref_min_box_clearance_m": float(diag["ref_min_box_clearance_m"]),
            "ref_min_turn_box_clearance_m": float(diag["ref_min_turn_box_clearance_m"]),
        },
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sim-root", required=True, type=Path)
    p.add_argument("--base-pack", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--n-avoid", type=int, default=360)
    p.add_argument("--seed", type=int, default=83001)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--min-box-clearance", type=float, default=0.045)
    args = p.parse_args(argv)

    if args.seed in FORBIDDEN_SEEDS:
        raise ValueError(f"seed={args.seed} conflicts with reserved seeds {sorted(FORBIDDEN_SEEDS)}")
    if args.n_avoid < len(SCENE_TYPES):
        raise ValueError(f"n_avoid must be >= {len(SCENE_TYPES)}")

    t0 = time.monotonic()
    sim_root = Path(args.sim_root).resolve()
    base_clips, base_meta = load_official_pack(args.base_pack)

    # Equal quota across the 4 scene types.
    base_quota = args.n_avoid // len(SCENE_TYPES)
    rem = args.n_avoid % len(SCENE_TYPES)
    quotas = {st: base_quota + (1 if idx < rem else 0) for idx, st in enumerate(SCENE_TYPES)}

    rng = np.random.default_rng(args.seed)
    accepted: dict[str, list[dict]] = {st: [] for st in SCENE_TYPES}
    rejected_reasons: dict[str, int] = {}
    drawn = {st: 0 for st in SCENE_TYPES}
    max_attempts = max(4 * args.n_avoid + 80, 200)
    total_attempts = 0

    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=max(1, min(args.workers, args.n_avoid)),
        mp_context=ctx,
        initializer=_init_cpu_worker,
    ) as pool:
        while any(len(accepted[st]) < quotas[st] for st in SCENE_TYPES):
            pending_tasks = []
            for st in SCENE_TYPES:
                need = quotas[st] - len(accepted[st])
                for _ in range(need):
                    ep, scene, st_name = _sample_avoid_candidate(rng, st, drawn[st], args.seed)
                    drawn[st] += 1
                    pending_tasks.append((str(sim_root), ep, scene, st_name, args.min_box_clearance))
            if total_attempts + len(pending_tasks) > max_attempts:
                raise RuntimeError(
                    f"Exceeded replacement budget ({max_attempts}): "
                    f"counts={ {k: len(v) for k, v in accepted.items()} }, rejected={rejected_reasons}"
                )
            total_attempts += len(pending_tasks)
            for res in pool.map(_plan_avoid_worker, pending_tasks):
                if res["ok"]:
                    st = res["scene_type"]
                    if len(accepted[st]) < quotas[st]:
                        accepted[st].append(res)
                else:
                    r = res["reason"]
                    rejected_reasons[r] = rejected_reasons.get(r, 0) + 1

    # Interleave the 4 scene types uniformly, then interleave with the 600 base clips.
    avoid_items = []
    for i in range(max(len(accepted[st]) for st in SCENE_TYPES)):
        for st in SCENE_TYPES:
            if i < len(accepted[st]):
                avoid_items.append(accepted[st][i])

    avoid_clips: list[OfficialPackClip] = []
    for idx, item in enumerate(avoid_items):
        avoid_clips.append(
            OfficialPackClip(
                ep_id=idx,
                label=item["ep"]["label"],
                bench_type="v8_avoid",
                frames=item["frames"],
                phase=item["phase"],
                half=item["half"],
                tables=item["tables"],
                goal=item["goal"],
                valid_mask=item["valid_mask"],
            )
        )

    combined = interleave_specs(list(base_clips), avoid_clips)
    final_clips: list[OfficialPackClip] = []
    for ep_id, clip in enumerate(combined):
        final_clips.append(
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
        )

    avoid_stats = [it["stats"] for it in avoid_items]
    stage_summary = {
        name: {
            "clips_with_stage": int(sum(1 for it in avoid_items if it["stage_counts"][name] > 0)),
            "mean_eligible_frames": round(float(np.mean([it["stage_counts"][name] for it in avoid_items])), 2),
        }
        for name in STAGES
    }
    metadata = {
        "prefix": "v8_avoid_combined",
        "base_pack": str(args.base_pack),
        "base_count": len(base_clips),
        "avoid_count": len(avoid_clips),
        "avoid_seed": int(args.seed),
        "quotas": quotas,
        "total_avoid_attempts": int(total_attempts),
        "rejected_reasons": rejected_reasons,
        "compute_valid_mask": True,
        "require_valid_starts": True,
        "geometry_v7_sha256": geometry_v7_sha256(),
        "avoid_stats": {
            key: _quantile_summary([s[key] for s in avoid_stats])
            for key in ("max_box_cm", "travel_dist_m", "num_frames", "ref_min_box_clearance_m", "ref_min_turn_box_clearance_m")
        },
        "avoid_stage_feasibility": stage_summary,
        "base_meta_summary": {
            "prefix": base_meta.get("prefix"),
            "count": base_meta.get("count"),
            "seed_a": base_meta.get("seed_a"),
            "seed_b": base_meta.get("seed_b"),
        },
        "wall_seconds": round(time.monotonic() - t0, 2),
    }

    save_official_pack(args.output, final_clips, metadata)
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
