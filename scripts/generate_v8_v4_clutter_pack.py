#!/usr/bin/env python3
"""Generate fixed V4 multi-size (<= 40 cm) CF-Gen packs: 60% sealed-clutter+farspawn, 30% indoor, 10% anchors."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np

from carrywm.clutter_scenes_v8 import CLUTTER_COMPLEX_CATEGORIES, sample_clutter_complex_candidate
from carrywm.indoor_scenes_v8 import (
    ANCHOR_CATEGORIES,
    INDOOR_CATEGORIES,
    sample_indoor_multisize_candidate,
)
from carrywm.official_pool import (
    OfficialPackClip,
    _init_cpu_worker,
    _quantile_summary,
    geometry_v7_sha256,
    interleave_specs,
    save_official_pack,
)
from carrywm.stages_v7 import STAGES
from scripts.generate_v8_stepover_20cm_pack import _plan_worker

FORBIDDEN_SEEDS = frozenset({42, 1042, 5302, 20261, 20262, 73001, 73002, 85001, 85002, 86001, 86002})


def _split_even(total: int, cats: tuple[str, ...]) -> dict[str, int]:
    base, rem = divmod(int(total), len(cats))
    return {c: base + (1 if idx < rem else 0) for idx, c in enumerate(cats)}


def _quotas_for_mode(mode: str, n_clutter: int | None, n_indoor: int | None, n_anchor: int | None) -> dict[str, int]:
    if mode == "train":
        nc = 480 if n_clutter is None else int(n_clutter)
        ni = 240 if n_indoor is None else int(n_indoor)
        na = 80 if n_anchor is None else int(n_anchor)
    else:
        nc = 48 if n_clutter is None else int(n_clutter)
        ni = 24 if n_indoor is None else int(n_indoor)
        na = 8 if n_anchor is None else int(n_anchor)
    quotas: dict[str, int] = {}
    quotas.update(_split_even(nc, CLUTTER_COMPLEX_CATEGORIES))
    quotas.update(_split_even(ni, INDOOR_CATEGORIES))
    quotas.update(_split_even(na, ANCHOR_CATEGORIES))
    return quotas


def _sample_category(rng: np.random.Generator, cat: str, draw_idx: int, *, solid_tables: bool):
    if cat in CLUTTER_COMPLEX_CATEGORIES:
        return sample_clutter_complex_candidate(rng, cat, draw_idx, solid_tables=solid_tables)
    return sample_indoor_multisize_candidate(rng, cat, draw_idx, solid_tables=solid_tables)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sim-root", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--mode", choices=("train", "val"), default="train")
    p.add_argument("--n-clutter", type=int, default=None)
    p.add_argument("--n-indoor", type=int, default=None)
    p.add_argument("--n-anchor", type=int, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--solid-tables", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--min-sole-clearance", type=float, default=0.045)
    p.add_argument("--min-leg-box-clearance", type=float, default=0.02)
    p.add_argument("--min-box-clearance", type=float, default=0.04)
    args = p.parse_args(argv)

    seed = (94001 if args.mode == "train" else 94002) if args.seed is None else int(args.seed)
    if seed in FORBIDDEN_SEEDS:
        raise ValueError(f"seed={seed} conflicts with reserved seeds {sorted(FORBIDDEN_SEEDS)}")

    quotas = _quotas_for_mode(args.mode, args.n_clutter, args.n_indoor, args.n_anchor)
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
    max_attempts = max(4 * total_target + 120, 240)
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
                    ep, scene, cat = _sample_category(rng, c, drawn[c], solid_tables=bool(args.solid_tables))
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
            print(
                f"[v4_pack] accepted={sum(len(v) for v in accepted.values())}/{total_target} "
                f"attempts={total_attempts} rejected={rejected_reasons}",
                file=sys.stderr,
                flush=True,
            )

    clutter_indoor_items: list[dict] = []
    main_cats = CLUTTER_COMPLEX_CATEGORIES + INDOOR_CATEGORIES
    max_m = max((len(accepted.get(c, [])) for c in main_cats), default=0)
    for i in range(max_m):
        for c in main_cats:
            if i < len(accepted.get(c, [])):
                clutter_indoor_items.append(accepted[c][i])

    anchor_items: list[dict] = []
    max_a = max((len(accepted.get(c, [])) for c in ANCHOR_CATEGORIES), default=0)
    for i in range(max_a):
        for c in ANCHOR_CATEGORIES:
            if i < len(accepted.get(c, [])):
                anchor_items.append(accepted[c][i])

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

    combined = interleave_specs(to_clips(clutter_indoor_items), to_clips(anchor_items))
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

    all_items = clutter_indoor_items + anchor_items
    step_clr = [
        it["stats"]["ref_min_foot_hurdle_clearance_m"]
        for it in all_items
        if it["stats"]["ref_min_foot_hurdle_clearance_m"] is not None
    ]
    step_leg = [
        it["stats"]["ref_min_leg_box_clearance_m"]
        for it in all_items
        if it["stats"]["ref_min_leg_box_clearance_m"] is not None
    ]
    stage_summary = {
        name: {
            "clips_with_stage": int(sum(1 for it in all_items if it["stage_counts"][name] > 0)),
            "mean_eligible_frames": round(float(np.mean([it["stage_counts"][name] for it in all_items])), 2),
        }
        for name in STAGES
    }
    halves = np.stack([np.asarray(it["half"], dtype=np.float64) for it in all_items], axis=0)
    metadata = {
        "prefix": f"v8_v4_clutter_farspawn_40cm_{args.mode}",
        "mode": args.mode,
        "solid_tables": bool(args.solid_tables),
        "max_box_cm": 40.0,
        "categories": list(all_cats),
        "seed": int(seed),
        "total_clips": len(final_clips),
        "quotas": quotas,
        "total_attempts": int(total_attempts),
        "rejected_reasons": rejected_reasons,
        "compute_valid_mask": True,
        "require_valid_starts": True,
        "geometry_v7_sha256": geometry_v7_sha256(),
        "stats": {
            "box_x_cm": _quantile_summary((200.0 * halves[:, 0]).tolist()),
            "box_y_cm": _quantile_summary((200.0 * halves[:, 1]).tolist()),
            "box_z_cm": _quantile_summary((200.0 * halves[:, 2]).tolist()),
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
