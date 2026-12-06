#!/usr/bin/env python3
"""Evaluate multi-size (<= 40 cm) solid-table policy on HOSIG/SceneMI indoor scenes + step-over anchors."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np
import torch

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parents[1]
for p in (str(REPO_ROOT), str(EVAL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_official_carrybox import _V72ActorRunner, _clean_json, _make_mj_env_consts  # noqa: E402
from scripts.benchmarks.eval_solidtable_v8_20cm import (  # noqa: E402
    _eval_worker,
    _load_font,
    _render_mp4,
    _save_overview_grid,
    _select_two_videos,
    _summarize_group,
)
from carrywm.indoor_scenes_v8 import (  # noqa: E402
    ALL_INDOOR_MULTISIZE_CATEGORIES,
    INDOOR_CATEGORIES,
    sample_indoor_multisize_candidate,
)
from carrywm.train import _CpuEvalNet, _init_eval_worker  # noqa: E402


def _cam_for_indoor_terrain(terrain: str) -> dict[str, float]:
    if terrain in ("scenemi_l_corridor_stepover", "scenemi_l_corridor"):
        return {"distance": 3.85, "elevation": -38.0, "azimuth": 135.0}
    if terrain in ("scenemi_cluttered_studio", "hosig_living_stepover", "hosig_narrow_corridor_hurdle", "scenemi_narrow_s_hurdle"):
        return {"distance": 3.75, "elevation": -36.0, "azimuth": 128.0}
    if terrain in INDOOR_CATEGORIES:
        return {"distance": 3.45, "elevation": -34.0, "azimuth": 124.0}
    if terrain == "cat_hurdle_multi":
        return {"distance": 2.45, "elevation": -18.0, "azimuth": 108.0}
    return {"distance": 2.75, "elevation": -24.0, "azimuth": 130.0}


def build_indoor_multisize_suite(*, seed: int = 99101, per_terrain: int = 8) -> list[dict]:
    """Build deterministic unseen <=40 cm solid-table suite across all 12 indoor & anchor categories."""
    rng = np.random.default_rng(seed)
    suite: list[dict] = []
    ep_id = 0
    for terrain in ALL_INDOOR_MULTISIZE_CATEGORIES:
        for draw_idx in range(per_terrain):
            ep, scene, cat = sample_indoor_multisize_candidate(rng, terrain, draw_idx, solid_tables=True)
            ep = dict(ep)
            ep["ep_id"] = ep_id
            ep["terrain"] = cat
            ep["draw_idx"] = draw_idx
            ep["label"] = f"test_{cat}_{draw_idx:02d}_ep{ep_id:03d}"
            suite.append({"ep": ep, "scene": scene, "terrain": cat})
            ep_id += 1
    return suite


def _size_bucket(box_cm: list[float]) -> str:
    m = max(float(x) for x in box_cm)
    if m <= 26.0:
        return "small_le_26cm"
    if m <= 33.0:
        return "medium_26_33cm"
    return "large_33_40cm"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sim-root", required=True, type=Path)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--seed", type=int, default=99101)
    p.add_argument("--per-terrain", type=int, default=8)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--policy-label", type=str, default="Indoor MultiSize<=40cm StandHold")
    args = p.parse_args()

    t0 = time.monotonic()
    sim_root = args.sim_root.resolve()
    if str(sim_root) not in sys.path:
        sys.path.insert(0, str(sim_root))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    cfg = dict(ck.get("config", {}))
    ckpt_iter = int(ck.get("iteration", -1))
    actor_state = {k: v.detach().cpu() for k, v in ck["models"][1].items()}
    goal_mode = str(cfg.get("goal_mode", "full"))
    drop_penalty = float(cfg.get("drop_penalty", 1.0))
    enc_w = int(cfg.get("encoder_width", 2048))
    dec_w = int(cfg.get("decoder_width", 2048))
    del ck

    suite = build_indoor_multisize_suite(seed=args.seed, per_terrain=args.per_terrain)
    n_workers = max(1, min(args.workers, len(suite)))
    shards = [suite[i::n_workers] for i in range(n_workers)]
    worker_specs = [
        (str(sim_root), actor_state, goal_mode, drop_penalty, enc_w, dec_w, shard)
        for shard in shards
        if shard
    ]

    print(
        f"[EVAL] Running {len(suite)} unseen indoor multi-size (<=40cm) episodes "
        f"({len(ALL_INDOOR_MULTISIZE_CATEGORIES)} categories x {args.per_terrain}, seed={args.seed}, workers={len(worker_specs)})...",
        flush=True,
    )
    ctx = mp.get_context("spawn")
    all_records: list[dict] = []
    with ProcessPoolExecutor(max_workers=len(worker_specs), mp_context=ctx, initializer=_init_eval_worker) as pool:
        for chunk in pool.map(_eval_worker, worker_specs):
            all_records.extend(chunk)
    all_records.sort(key=lambda r: int(r["ep_id"]))

    by_terrain: dict[str, dict] = {}
    for terrain in ALL_INDOOR_MULTISIZE_CATEGORIES:
        t_recs = [r for r in all_records if r["terrain"] == terrain]
        by_terrain[terrain] = _summarize_group(t_recs)
        st = by_terrain[terrain]
        print(
            f"  {terrain:26s}: off={st['official_success_count']}/{st['episodes']} ({st['official_success_pct']:5.1f}%) | "
            f"strict={st['strict_collision_free_success_count']}/{st['episodes']} | "
            f"hits(h={st['hurdle_hit_count']}, w={st['wall_hit_count']}, b={st['box_obs_hit_count']}, tbl={st['table_pillar_hit_count']})",
            flush=True,
        )

    by_box_size: dict[str, dict] = {}
    for bucket in ("small_le_26cm", "medium_26_33cm", "large_33_40cm"):
        b_recs = [r for r in all_records if _size_bucket(r["box_size_cm"]) == bucket]
        if b_recs:
            by_box_size[bucket] = _summarize_group(b_recs)
    print(f"[EVAL] BY_BOX_SIZE: {by_box_size}", flush=True)

    overall = _summarize_group(all_records)
    print(f"[EVAL] OVERALL: {overall}", flush=True)

    consts = _make_mj_env_consts(sim_root)
    net = _CpuEvalNet(sim_root, goal_mode, drop_penalty, enc_w, dec_w, actor_state)
    runner = _V72ActorRunner(net)
    font_hdr = _load_font(16)
    font_sub = _load_font(13)

    suite_by_id = {int(item["ep"]["ep_id"]): item for item in suite}
    exported_videos: list[dict] = []
    strips: list[list[np.ndarray]] = []
    for t_idx, terrain in enumerate(ALL_INDOOR_MULTISIZE_CATEGORIES, start=1):
        t_recs = [r for r in all_records if r["terrain"] == terrain]
        picks = _select_two_videos(t_recs, t_idx, terrain)
        for rec, out_name in picks:
            item = suite_by_id[int(rec["ep_id"])]
            info, frames = _render_mp4(
                sim_root,
                item,
                rec,
                out_name,
                consts,
                runner,
                args.output_dir,
                font_hdr,
                font_sub,
                policy_label=args.policy_label,
                cam_fn=_cam_for_indoor_terrain,
                visual_style=True,
            )
            exported_videos.append(info)
            strips.append(frames)
            print(
                f"[VIS] Exported {out_name} ({info['outcome']}, reason={info['fail_reason']}, "
                f"box={rec['box_size_cm']}, frames={info['rendered_frames']})",
                flush=True,
            )

    _save_overview_grid(strips, args.output_dir / "overview_grid.png", cols=4)

    summary = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_iter": ckpt_iter,
        "policy_label": args.policy_label,
        "seed": int(args.seed),
        "per_terrain": int(args.per_terrain),
        "solid_tables": True,
        "max_box_cm": 40.0,
        "overall": overall,
        "by_terrain": by_terrain,
        "by_box_size": by_box_size,
        "exported_videos": exported_videos,
        "episodes": all_records,
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    with open(args.output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(_clean_json(summary), f, indent=2, ensure_ascii=False)
    print(f"EVAL_RENDER_DONE output_dir={args.output_dir} videos={len(exported_videos)} wall_s={summary['wall_seconds']}", flush=True)


if __name__ == "__main__":
    main()
