#!/usr/bin/env python3
"""Evaluate solid-table 20x20x20 cm policy across all 12 terrains and export 2 MP4 videos per terrain."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing as mp
from pathlib import Path
import subprocess
import sys
import time

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parents[1]
for p in (str(REPO_ROOT), str(EVAL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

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
from carrywm.obstacles_v8 import ObstacleScene, compile_scene_with_obstacles  # noqa: E402
from carrywm.stepover_v8 import sole_hurdle_clearance_3d  # noqa: E402
from carrywm.train import _CpuEvalNet, _init_eval_worker  # noqa: E402
from scripts.generate_v8_stepover_20cm_pack import (  # noqa: E402
    DETOUR_CATEGORIES,
    FUSED_CATEGORIES,
    STEPOVER_CATEGORIES,
    STRAIGHT_CATEGORIES,
    _sample_candidate,
)

ALL_TERRAINS = STEPOVER_CATEGORIES + DETOUR_CATEGORIES + FUSED_CATEGORIES + STRAIGHT_CATEGORIES
HALF_20CM = np.array([0.10, 0.10, 0.10], dtype=np.float32)

PANEL_W = 576
PANEL_H = 384
HEADER_H = 36
CANVAS_W = PANEL_W * 2
CANVAS_H = PANEL_H + HEADER_H  # 1152 x 420
RENDER_STRIDE = 2  # 50 Hz -> 25 fps
RENDER_FPS = 25
POST_FALL_STEPS = 30

PHASE_LABELS = {
    11: "approach",
    12: "pregrasp",
    21: "lift",
    22: "carry",
    23: "preplace",
    24: "place",
    25: "recover",
}


def _cam_for_terrain(terrain: str) -> dict[str, float]:
    if terrain == "cat_side_hurdle":
        return {"distance": 2.65, "elevation": -24.0, "azimuth": 122.0}
    if terrain in STEPOVER_CATEGORIES:
        return {"distance": 2.45, "elevation": -18.0, "azimuth": 108.0}
    if terrain in DETOUR_CATEGORIES or terrain in FUSED_CATEGORIES:
        return {"distance": 3.05, "elevation": -32.0, "azimuth": 125.0}
    return {"distance": 2.75, "elevation": -24.0, "azimuth": 130.0}


def build_solidtable_test_suite(*, seed: int = 99001, per_terrain: int = 8) -> list[dict]:
    """Build deterministic unseen 20x20x20 cm solid-table suite covering all 12 terrains."""
    rng = np.random.default_rng(seed)
    suite: list[dict] = []
    ep_id = 0
    for terrain in ALL_TERRAINS:
        for draw_idx in range(per_terrain):
            ep, scene, cat = _sample_candidate(rng, terrain, draw_idx, solid_tables=True)
            ep = dict(ep)
            ep["ep_id"] = ep_id
            ep["terrain"] = cat
            ep["draw_idx"] = draw_idx
            ep["label"] = f"test_{cat}_{draw_idx:02d}_ep{ep_id:03d}"
            suite.append({"ep": ep, "scene": scene, "terrain": cat})
            ep_id += 1
    return suite


def _clip_stepover_clearance(clip: np.ndarray, scene: ObstacleScene) -> float:
    if not scene.hurdles:
        return float("inf")
    x_spans = [h.x_span for h in scene.hurdles]
    bilateral = (clip[:, 37:39] > 0.5).all(axis=1)
    idx = np.flatnonzero(bilateral)
    if not len(idx):
        idx = np.arange(len(clip))
    min_clr = np.inf
    for t in idx:
        for pos_sl, quat_sl in ((slice(21, 24), slice(24, 28)), (slice(28, 31), slice(31, 35))):
            ap = clip[t, pos_sl].astype(np.float64)
            if any(x_lo - 0.18 <= ap[0] <= x_hi + 0.18 for x_lo, x_hi in x_spans):
                aq = clip[t, quat_sl].astype(np.float64)
                min_clr = min(min_clr, sole_hurdle_clearance_3d(scene.hurdles, ap, aq))
    return float(min_clr)


def _plan_episode(sim_root: Path, ep: dict, scene: ObstacleScene):
    root7 = np.array(ep["root_pos"] + ep["root_quat"], dtype=np.float32)
    box7 = np.array(ep["init_pos"] + ep["init_quat"], dtype=np.float32)
    half = np.asarray(ep["half"], dtype=np.float32)
    goal = np.asarray(ep["goal_pos"], dtype=np.float32)
    try:
        clip, phase, diag = generate_v8_avoid_clip(sim_root, root7, box7, half, goal, scene, mode="coupled")
        if scene.hurdles:
            diag["ref_min_foot_hurdle_clearance_m"] = _clip_stepover_clearance(clip, scene)
        return clip, phase, diag
    except Exception as exc:
        return None, None, {"error": repr(exc)}


def _run_episode(
    sim_root: Path,
    ep: dict,
    scene: ObstacleScene,
    consts: dict,
    runner: _V72ActorRunner,
    clip: np.ndarray | None,
    plan_diag: dict,
) -> dict:
    half = tuple(float(x) for x in ep["half"])
    half_arr = np.asarray(half, dtype=np.float32)
    init_box = np.asarray(ep["init_pos"], dtype=np.float32)
    goal_box = np.asarray(ep["goal_pos"], dtype=np.float32)
    meta = {
        "ep_id": int(ep["ep_id"]),
        "draw_idx": int(ep["draw_idx"]),
        "terrain": ep["terrain"],
        "label": ep["label"],
        "scene_type": ep.get("scene_type", ep["terrain"]),
        "box_size_cm": [round(float(200.0 * x), 1) for x in half_arr],
        "plan_diag": _clean_json(plan_diag),
    }
    if clip is None:
        return {
            **meta,
            "plan_failed": True,
            "official_success": False,
            "collision_free_success": False,
            "strict_collision_free_success": False,
            "foot_hurdle_collision_steps": 0,
            "wall_collision_steps": 0,
            "box_obs_collision_steps": 0,
            "table_pillar_collision_steps": 0,
            "table_pillar_min_dist_m": None,
            "phys_min_foot_hurdle_clearance_m": None,
            "final_goal_err_m": float(np.linalg.norm(init_box - goal_box)),
            "lifted": False,
            "dropped": False,
            "fallen": False,
            "fail_reason": "plan_failed",
        }

    m, obs_geom_ids = compile_scene_with_obstacles(sim_root, half, scene, headless=True, solid_tables=True)
    d = mj.MjData(m)
    bp, bv, _ = _setup_mj_state(m, d, ep, consts["default_qpos_mj"])

    box_geom = m.geom("box_geom").id
    floor_geom = m.geom("floor").id
    tables_geom = [m.geom(f"plane_{j}").id for j in (1, 2)]
    pillar_set = {int(m.geom(f"plane_{j}_pillar").id) for j in (1, 2)}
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
    runner.reset_episode(clip, ctx)

    kp, kd, tau_lim = consts["kp_mj"], consts["kd_mj"], consts["tau_limit_mj"]
    lifted = False
    carried_steps = 0
    lost_steps = 0
    dropped = False
    fallen = False
    foot_hurdle_hits = 0
    box_obs_hits = 0
    wall_hits = 0
    table_pillar_hits = 0
    min_pillar_dist = np.inf
    phys_min_foot = np.inf
    h_spans = [h.x_span for h in scene.hurdles]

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

        ground = t1_hit = t2_hit = b_hit = h_hit = w_hit = tp_hit = False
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
            if (g1 in pillar_set and g2 in robot_geom_set) or (g2 in pillar_set and g1 in robot_geom_set):
                dist = float(c.dist)
                if dist < min_pillar_dist:
                    min_pillar_dist = dist
                if dist < -0.010:
                    tp_hit = True

        foot_hurdle_hits += int(h_hit)
        box_obs_hits += int(b_hit)
        wall_hits += int(w_hit)
        table_pillar_hits += int(tp_hit)

        if h_spans:
            for aid in ankle_ids:
                ap = d.xpos[aid]
                if any(x_lo - 0.18 <= ap[0] <= x_hi + 0.18 for x_lo, x_hi in h_spans):
                    c_val = sole_hurdle_clearance_3d(scene.hurdles, ap, d.xquat[aid])
                    if c_val < phys_min_foot:
                        phys_min_foot = float(c_val)

        disp = box_pos - init_box
        cleared = float(disp[2]) > 0.025 or float(np.linalg.norm(disp[:2])) > 0.10
        carried_steps = carried_steps + 1 if (hand and not (ground or t1_hit or t2_hit) and cleared) else 0
        lifted = lifted or (carried_steps >= 2)
        lost_steps = lost_steps + 1 if (lifted and not hand) else 0
        goal_err_now = float(np.linalg.norm(box_pos - goal_box))
        if (
            (ground and float(disp[2]) < -0.08 and not hand)
            or (lost_steps >= 3 and (ground or t1_hit or t2_hit))
        ) and goal_err_now >= OFFICIAL_GOAL_TOL_M:
            dropped = True
        fallen = _is_fallen(state84)
        if fallen:
            break

    final_state = read_state()
    final_goal_err = float(np.linalg.norm(final_state[71:74] - goal_box))
    final_fallen = bool(fallen or _is_fallen(final_state))
    off_succ = bool((not final_fallen) and (final_goal_err < OFFICIAL_GOAL_TOL_M))
    coll_free = bool(foot_hurdle_hits == 0 and wall_hits == 0 and box_obs_hits == 0)
    coll_free_succ = bool(off_succ and coll_free)
    strict_succ = bool(coll_free_succ and table_pillar_hits == 0)

    if strict_succ:
        reason = "success"
    elif coll_free_succ:
        reason = "success_with_table_hit"
    elif off_succ:
        reason = "success_with_collision"
    elif final_fallen:
        reason = "carry_fall"
    elif dropped:
        reason = "carry_drop"
    else:
        reason = "miss"

    return {
        **meta,
        "plan_failed": False,
        "official_success": off_succ,
        "collision_free_success": coll_free_succ,
        "strict_collision_free_success": strict_succ,
        "foot_hurdle_collision_steps": int(foot_hurdle_hits),
        "wall_collision_steps": int(wall_hits),
        "box_obs_collision_steps": int(box_obs_hits),
        "table_pillar_collision_steps": int(table_pillar_hits),
        "table_pillar_min_dist_m": round(float(min_pillar_dist), 4) if math.isfinite(min_pillar_dist) else None,
        "phys_min_foot_hurdle_clearance_m": round(float(phys_min_foot), 4) if math.isfinite(phys_min_foot) else None,
        "final_goal_err_m": round(final_goal_err, 4),
        "lifted": bool(lifted),
        "dropped": bool(dropped),
        "fallen": final_fallen,
        "fail_reason": reason,
    }


def _eval_worker(spec) -> list[dict]:
    sim_root_str, actor_state, goal_mode, drop_penalty, enc_w, dec_w, items = spec
    sim_root = Path(sim_root_str)
    for p in (str(REPO_ROOT), str(sim_root)):
        if p not in sys.path:
            sys.path.insert(0, p)

    consts = _make_mj_env_consts(sim_root)
    net = _CpuEvalNet(sim_root, goal_mode, drop_penalty, enc_w, dec_w, actor_state)
    runner = _V72ActorRunner(net)

    results = []
    for item in items:
        ep, scene = item["ep"], item["scene"]
        clip, _, diag = _plan_episode(sim_root, ep, scene)
        results.append(_run_episode(sim_root, ep, scene, consts, runner, clip, diag))
    return results


def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
    ):
        if Path(candidate).exists():
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def _render_view(renderer: mj.Renderer, d: mj.MjData, cam: mj.MjvCamera, cam_cfg: dict[str, float]) -> np.ndarray:
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.lookat[0] = float(d.qpos[0])
    cam.lookat[1] = float(d.qpos[1])
    cam.lookat[2] = 0.68
    cam.distance = float(cam_cfg["distance"])
    cam.elevation = float(cam_cfg["elevation"])
    cam.azimuth = float(cam_cfg["azimuth"])
    renderer.update_scene(d, camera=cam)
    return renderer.render().copy()


def _compose_frame(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    *,
    title: str,
    step: int,
    total_steps: int,
    phase_id: int,
    policy_label: str,
    status_text: str,
    status_color: tuple[int, int, int],
    font_hdr: ImageFont.ImageFont,
    font_sub: ImageFont.ImageFont,
) -> np.ndarray:
    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), (22, 24, 28))
    canvas.paste(Image.fromarray(left_rgb), (0, HEADER_H))
    canvas.paste(Image.fromarray(right_rgb), (PANEL_W, HEADER_H))

    draw = ImageDraw.Draw(canvas)
    draw.line([(PANEL_W, 0), (PANEL_W, CANVAS_H)], fill=(65, 70, 80), width=2)
    phase_name = PHASE_LABELS.get(int(phase_id), f"p{int(phase_id)}")
    hdr = f"{title}  |  t={step * 0.02:.2f}/{total_steps * 0.02:.2f}s  [{phase_name}]"
    draw.text((10, 9), hdr, fill=(235, 240, 245), font=font_hdr)

    draw.rectangle([(10, HEADER_H + 8), (228, HEADER_H + 30)], fill=(18, 22, 28))
    draw.text((16, HEADER_H + 11), "CF-Gen Reference (Kinematic)", fill=(140, 215, 255), font=font_sub)

    badge_text = f"{policy_label} | {status_text}"
    badge_w = max(300, min(PANEL_W - 20, 16 + len(badge_text) * 8))
    draw.rectangle([(PANEL_W + 10, HEADER_H + 8), (PANEL_W + badge_w, HEADER_H + 30)], fill=(18, 22, 28))
    draw.text((PANEL_W + 16, HEADER_H + 11), badge_text, fill=status_color, font=font_sub)
    return np.asarray(canvas, dtype=np.uint8)


def _render_mp4(
    sim_root: Path,
    item: dict,
    rec: dict,
    out_name: str,
    consts: dict,
    runner: _V72ActorRunner,
    out_dir: Path,
    font_hdr: ImageFont.ImageFont,
    font_sub: ImageFont.ImageFont,
    *,
    policy_label: str,
    cam_fn=None,
    visual_style: bool | None = None,
) -> tuple[dict, list[np.ndarray]]:
    ep, scene, terrain = item["ep"], item["scene"], item["terrain"]
    half_arr = np.asarray(ep.get("half", HALF_20CM), dtype=np.float32)
    clip, phase, _ = _plan_episode(sim_root, ep, scene)
    if clip is None:
        raise RuntimeError(f"Cannot render {out_name}: planning failed")

    use_visual = bool(getattr(scene, "visuals", ())) if visual_style is None else bool(visual_style)
    m, obs_geom_ids = compile_scene_with_obstacles(
        sim_root, half_arr, scene, headless=True, solid_tables=True, visual_style=use_visual
    )
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), PANEL_W)
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), PANEL_H)

    d_ref = mj.MjData(m)
    d_phys = mj.MjData(m)
    bp, bv, _ = _setup_mj_state(m, d_ref, ep, consts["default_qpos_mj"])
    _setup_mj_state(m, d_phys, ep, consts["default_qpos_mj"])

    box_geom = m.geom("box_geom").id
    floor_geom = m.geom("floor").id
    tables_geom = [m.geom(f"plane_{j}").id for j in (1, 2)]
    pillar_set = {int(m.geom(f"plane_{j}_pillar").id) for j in (1, 2)}
    wrist_ids = (m.body("left_wrist_yaw_link").id, m.body("right_wrist_yaw_link").id)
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

    init_box = np.asarray(ep["init_pos"], dtype=np.float32)
    goal_box = np.asarray(ep["goal_pos"], dtype=np.float32)
    ctx = np.concatenate(
        (
            half_arr,
            np.asarray(m.body("box").mass, dtype=np.float32),
            np.asarray(m.body("box").inertia, dtype=np.float32),
            np.asarray(m.geom_friction[box_geom], dtype=np.float32),
            np.asarray(d_phys.mocap_pos[table_ids].ravel(), dtype=np.float32),
        )
    ).astype(np.float32)
    runner.reset_episode(clip, ctx)

    kp, kd, tau_lim = consts["kp_mj"], consts["kd_mj"], consts["tau_limit_mj"]
    lifted = False
    carried_steps = 0
    lost_steps = 0
    dropped = False
    fallen = False
    fallen_step = None
    foot_hurdle_hits = 0
    box_obs_hits = 0
    wall_hits = 0
    table_pillar_hits = 0

    def read_phys_state() -> np.ndarray:
        return np.concatenate(
            (d_phys.qpos[:36], d_phys.qvel[:35], d_phys.qpos[bp : bp + 7], d_phys.qvel[bv : bv + 6])
        ).astype(np.float32)

    renderer = mj.Renderer(m, height=PANEL_H, width=PANEL_W)
    cam = mj.MjvCamera()
    cam_cfg = _cam_for_terrain(terrain) if cam_fn is None else cam_fn(terrain)
    mp4_path = out_dir / out_name
    ffmpeg_cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        f"{CANVAS_W}x{CANVAS_H}",
        "-pix_fmt",
        "rgb24",
        "-r",
        str(RENDER_FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "22",
        str(mp4_path),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    rendered_frames: list[np.ndarray] = []
    n_steps = runner.plan_length()
    title = f"{terrain} | ep{ep['ep_id']:03d} ({rec['fail_reason']})"

    try:
        for step in range(n_steps):
            d_ref.qpos[:3] = clip[step, 97:100]
            d_ref.qpos[3:7] = clip[step, 100:104]
            d_ref.qpos[7:36] = clip[step, 39:68]
            d_ref.qpos[bp : bp + 7] = clip[step, 104:111]
            mj.mj_forward(m, d_ref)

            state84 = read_phys_state()
            tq = runner.act(state84, step)
            for _ in range(4):
                tau = kp * (tq - d_phys.qpos[7:36]) - kd * d_phys.qvel[6:35]
                d_phys.ctrl[:] = np.clip(tau, -tau_lim, tau_lim)
                mj.mj_step(m, d_phys)
            mj.mj_forward(m, d_phys)
            state84 = read_phys_state()

            hand = _box_hand_contacts(m, d_phys, box_geom, wrist_ids)
            box_pos = state84[71:74]

            ground = t1_hit = t2_hit = b_hit = h_hit = w_hit = tp_hit = False
            for c in d_phys.contact:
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
                if (g1 in pillar_set and g2 in robot_geom_set) or (g2 in pillar_set and g1 in robot_geom_set):
                    if float(c.dist) < -0.010:
                        tp_hit = True

            foot_hurdle_hits += int(h_hit)
            box_obs_hits += int(b_hit)
            wall_hits += int(w_hit)
            table_pillar_hits += int(tp_hit)

            disp = box_pos - init_box
            cleared = float(disp[2]) > 0.025 or float(np.linalg.norm(disp[:2])) > 0.10
            carried_steps = carried_steps + 1 if (hand and not (ground or t1_hit or t2_hit) and cleared) else 0
            lifted = lifted or (carried_steps >= 2)
            lost_steps = lost_steps + 1 if (lifted and not hand) else 0
            goal_err_now = float(np.linalg.norm(box_pos - goal_box))
            if (
                (ground and float(disp[2]) < -0.08 and not hand)
                or (lost_steps >= 3 and (ground or t1_hit or t2_hit))
            ) and goal_err_now >= OFFICIAL_GOAL_TOL_M:
                dropped = True
            if (not fallen) and _is_fallen(state84):
                fallen = True
                fallen_step = step

            if (step % RENDER_STRIDE == 0) or (step == n_steps - 1) or (fallen_step is not None and step == min(n_steps - 1, fallen_step + POST_FALL_STEPS)):
                if fallen:
                    status_text = f"FALLEN @{fallen_step * 0.02:.2f}s"
                    status_color = (255, 95, 95)
                elif h_hit or foot_hurdle_hits > 0:
                    status_text = f"HURDLE HIT ({foot_hurdle_hits}f)"
                    status_color = (255, 165, 70)
                elif w_hit or b_hit or wall_hits > 0 or box_obs_hits > 0:
                    status_text = f"OBS HIT (r={wall_hits}f, b={box_obs_hits}f)"
                    status_color = (255, 165, 70)
                elif tp_hit or table_pillar_hits > 0:
                    status_text = f"TABLE HIT ({table_pillar_hits}f)"
                    status_color = (255, 185, 80)
                elif dropped:
                    status_text = f"DROPPED | err={goal_err_now:.2f}m"
                    status_color = (255, 200, 80)
                elif goal_err_now < OFFICIAL_GOAL_TOL_M:
                    status_text = f"GOAL REACHED ({goal_err_now:.2f}m)"
                    status_color = (110, 240, 140)
                else:
                    status_text = f"{'HOLDING' if hand else 'FREE'} | err={goal_err_now:.2f}m"
                    status_color = (140, 235, 175) if hand else (210, 220, 230)

                left_rgb = _render_view(renderer, d_ref, cam, cam_cfg)
                right_rgb = _render_view(renderer, d_phys, cam, cam_cfg)
                frame = _compose_frame(
                    left_rgb,
                    right_rgb,
                    title=title,
                    step=step,
                    total_steps=n_steps,
                    phase_id=int(phase[step]),
                    policy_label=policy_label,
                    status_text=status_text,
                    status_color=status_color,
                    font_hdr=font_hdr,
                    font_sub=font_sub,
                )
                rendered_frames.append(frame)
                assert proc.stdin is not None
                proc.stdin.write(frame.tobytes())

            if fallen_step is not None and step >= fallen_step + POST_FALL_STEPS:
                break
    finally:
        if proc.stdin is not None and not proc.stdin.closed:
            proc.stdin.close()
        proc.wait()
        stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()
        renderer.close()

    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {stderr_bytes.decode(errors='replace')}")

    info = {
        "mp4_file": out_name,
        "terrain": terrain,
        "ep_id": int(ep["ep_id"]),
        "outcome": "success" if rec["strict_collision_free_success"] else "failure",
        "fail_reason": rec["fail_reason"],
        "official_success": bool(rec["official_success"]),
        "strict_collision_free_success": bool(rec["strict_collision_free_success"]),
        "final_goal_err_m": rec["final_goal_err_m"],
        "rendered_frames": int(len(rendered_frames)),
    }
    return info, rendered_frames


def _save_overview_grid(all_strips: list[list[np.ndarray]], out_path: Path, cols: int = 4) -> None:
    if not all_strips:
        return
    thumb_w = 420
    thumb_h = int(round(thumb_w * (CANVAS_H / CANVAS_W)))
    grid = Image.new("RGB", (thumb_w * cols, thumb_h * len(all_strips)), (18, 20, 24))
    for row_i, frames in enumerate(all_strips):
        n = len(frames)
        if n == 0:
            continue
        idxs = [int(round(x)) for x in np.linspace(0, n - 1, cols)]
        for col_i, idx in enumerate(idxs):
            im = Image.fromarray(frames[idx]).resize((thumb_w, thumb_h), Image.Resampling.BILINEAR)
            grid.paste(im, (col_i * thumb_w, row_i * thumb_h))
    grid.save(out_path)


def _summarize_group(recs: list[dict]) -> dict:
    n = len(recs)
    if n == 0:
        return {}

    def pct(cnt: int) -> float:
        return round(100.0 * cnt / n, 2)

    mean_err = round(float(np.mean([r["final_goal_err_m"] for r in recs if r["final_goal_err_m"] is not None])), 4)
    return {
        "episodes": n,
        "plan_failed": sum(1 for r in recs if r["plan_failed"]),
        "official_success_count": sum(1 for r in recs if r["official_success"]),
        "official_success_pct": pct(sum(1 for r in recs if r["official_success"])),
        "collision_free_success_count": sum(1 for r in recs if r["collision_free_success"]),
        "collision_free_success_pct": pct(sum(1 for r in recs if r["collision_free_success"])),
        "strict_collision_free_success_count": sum(1 for r in recs if r["strict_collision_free_success"]),
        "strict_collision_free_success_pct": pct(sum(1 for r in recs if r["strict_collision_free_success"])),
        "hurdle_hit_count": sum(1 for r in recs if r["foot_hurdle_collision_steps"] > 0),
        "wall_hit_count": sum(1 for r in recs if r["wall_collision_steps"] > 0),
        "box_obs_hit_count": sum(1 for r in recs if r["box_obs_collision_steps"] > 0),
        "table_pillar_hit_count": sum(1 for r in recs if r["table_pillar_collision_steps"] > 0),
        "drop_count": sum(1 for r in recs if r["dropped"]),
        "fall_count": sum(1 for r in recs if r["fallen"]),
        "mean_final_goal_err_m": mean_err,
    }


def _select_two_videos(terrain_recs: list[dict], terrain_idx: int, terrain: str) -> list[tuple[dict, str]]:
    clean_succ = [r for r in terrain_recs if r["strict_collision_free_success"] and not r["plan_failed"]]
    clean_succ.sort(
        key=lambda r: (
            int(r.get("table_pillar_collision_steps", 0)),
            -(float(r["table_pillar_min_dist_m"]) if r.get("table_pillar_min_dist_m") is not None else 1.0),
            int(r["ep_id"]),
        )
    )
    fails = [r for r in terrain_recs if not r["strict_collision_free_success"]]
    # Prefer severe physical failures that still have a valid kinematic clip to render.
    fails.sort(
        key=lambda r: (
            1 if r["plan_failed"] else 0,
            0 if not r["official_success"] else (1 if not r["collision_free_success"] else 2),
            int(r["ep_id"]),
        )
    )
    renderable_fails = [r for r in fails if not r["plan_failed"]]

    picks: list[tuple[dict, str]] = []
    if len(fails) == 0 and len(clean_succ) >= 2:
        picks.append((clean_succ[0], f"{terrain_idx:02d}_{terrain}_succ1_ep{clean_succ[0]['ep_id']:03d}.mp4"))
        picks.append((clean_succ[1], f"{terrain_idx:02d}_{terrain}_succ2_ep{clean_succ[1]['ep_id']:03d}.mp4"))
    elif len(clean_succ) > 0 and len(renderable_fails) > 0:
        picks.append((clean_succ[0], f"{terrain_idx:02d}_{terrain}_succ_ep{clean_succ[0]['ep_id']:03d}.mp4"))
        picks.append((renderable_fails[0], f"{terrain_idx:02d}_{terrain}_fail_ep{renderable_fails[0]['ep_id']:03d}.mp4"))
    elif len(renderable_fails) >= 2:
        picks.append((renderable_fails[0], f"{terrain_idx:02d}_{terrain}_fail1_ep{renderable_fails[0]['ep_id']:03d}.mp4"))
        picks.append((renderable_fails[1], f"{terrain_idx:02d}_{terrain}_fail2_ep{renderable_fails[1]['ep_id']:03d}.mp4"))
    else:
        for idx, r in enumerate(clean_succ[:2], start=1):
            picks.append((r, f"{terrain_idx:02d}_{terrain}_succ{idx}_ep{r['ep_id']:03d}.mp4"))
    return picks


def _recompute_table_hit_threshold(records: list[dict], thresh_m: float = -0.010) -> list[dict]:
    """Recompute strict table-pillar hit flags on cached episode records using thresh_m."""
    out = []
    for rec in records:
        r = dict(rec)
        min_d = r.get("table_pillar_min_dist_m")
        if min_d is None or float(min_d) >= thresh_m:
            r["table_pillar_collision_steps"] = 0
        strict = bool(r["collision_free_success"] and int(r.get("table_pillar_collision_steps", 0)) == 0)
        r["strict_collision_free_success"] = strict
        if not r.get("plan_failed", False):
            if strict:
                r["fail_reason"] = "success"
            elif r["collision_free_success"]:
                r["fail_reason"] = "success_with_table_hit"
            elif r["official_success"]:
                r["fail_reason"] = "success_with_collision"
            elif r["fallen"]:
                r["fail_reason"] = "carry_fall"
            elif r["dropped"]:
                r["fail_reason"] = "carry_drop"
            else:
                r["fail_reason"] = "miss"
        out.append(r)
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sim-root", required=True, type=Path)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--seed", type=int, default=99001)
    p.add_argument("--per-terrain", type=int, default=8)
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--from-summary", type=Path, default=None)
    p.add_argument("--policy-label", type=str, default="SolidTable 10k (iter10000)")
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

    suite = build_solidtable_test_suite(seed=args.seed, per_terrain=args.per_terrain)
    if args.from_summary is not None:
        cached = json.loads(args.from_summary.read_text(encoding="utf-8"))
        all_records = _recompute_table_hit_threshold(list(cached["episodes"]), thresh_m=-0.010)
        all_records.sort(key=lambda r: int(r["ep_id"]))
        print(f"[EVAL] Loaded {len(all_records)} cached episodes from {args.from_summary} (table threshold=-0.010m).", flush=True)
    else:
        n_workers = max(1, min(args.workers, len(suite)))
        shards = [suite[i::n_workers] for i in range(n_workers)]
        worker_specs = [
            (str(sim_root), actor_state, goal_mode, drop_penalty, enc_w, dec_w, shard)
            for shard in shards
            if shard
        ]

        print(
            f"[EVAL] Running {len(suite)} unseen solid-table 20cm episodes "
            f"({len(ALL_TERRAINS)} terrains x {args.per_terrain}, seed={args.seed}, workers={len(worker_specs)})...",
            flush=True,
        )
        ctx = mp.get_context("spawn")
        all_records = []
        with ProcessPoolExecutor(max_workers=len(worker_specs), mp_context=ctx, initializer=_init_eval_worker) as pool:
            for chunk in pool.map(_eval_worker, worker_specs):
                all_records.extend(chunk)
        all_records.sort(key=lambda r: int(r["ep_id"]))

    by_terrain = {}
    for terrain in ALL_TERRAINS:
        t_recs = [r for r in all_records if r["terrain"] == terrain]
        by_terrain[terrain] = _summarize_group(t_recs)
        st = by_terrain[terrain]
        print(
            f"  {terrain:18s}: off={st['official_success_count']}/{st['episodes']} ({st['official_success_pct']:5.1f}%) | "
            f"coll_free={st['collision_free_success_count']}/{st['episodes']} | "
            f"strict={st['strict_collision_free_success_count']}/{st['episodes']} | "
            f"hits(h={st['hurdle_hit_count']}, w={st['wall_hit_count']}, b={st['box_obs_hit_count']}, tbl={st['table_pillar_hit_count']})",
            flush=True,
        )

    overall = _summarize_group(all_records)
    print(f"[EVAL] OVERALL: {overall}", flush=True)

    # Sequential EGL rendering for 2 MP4s per terrain.
    consts = _make_mj_env_consts(sim_root)
    net = _CpuEvalNet(sim_root, goal_mode, drop_penalty, enc_w, dec_w, actor_state)
    runner = _V72ActorRunner(net)
    font_hdr = _load_font(16)
    font_sub = _load_font(13)

    suite_by_id = {int(item["ep"]["ep_id"]): item for item in suite}
    exported_videos: list[dict] = []
    strips: list[list[np.ndarray]] = []
    for t_idx, terrain in enumerate(ALL_TERRAINS, start=1):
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
            )
            exported_videos.append(info)
            strips.append(frames)
            print(f"[VIS] Exported {out_name} ({info['outcome']}, reason={info['fail_reason']}, frames={info['rendered_frames']})", flush=True)

    _save_overview_grid(strips, args.output_dir / "overview_grid.png", cols=4)

    summary = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_iter": ckpt_iter,
        "policy_label": args.policy_label,
        "seed": int(args.seed),
        "per_terrain": int(args.per_terrain),
        "solid_tables": True,
        "box_size_cm": [20.0, 20.0, 20.0],
        "overall": overall,
        "by_terrain": by_terrain,
        "exported_videos": exported_videos,
        "episodes": all_records,
        "wall_seconds": round(time.monotonic() - t0, 2),
    }
    with open(args.output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(_clean_json(summary), f, indent=2, ensure_ascii=False)
    print(f"EVAL_RENDER_DONE output_dir={args.output_dir} videos={len(exported_videos)} wall_s={summary['wall_seconds']}", flush=True)


if __name__ == "__main__":
    main()
