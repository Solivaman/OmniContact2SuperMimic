#!/usr/bin/env python3
"""Render side-by-side MuJoCo videos (CF-Gen ref vs zero-shot Ultra 16k) for a 20x20x20 cm box."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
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
from carrywm.geometry_v7 import generate_v7_clip  # noqa: E402
from carrywm.obstacles_v8 import (  # noqa: E402
    ObstacleScene,
    _base_episode,
    compile_scene_with_obstacles,
    make_cat_hurdle_episode,
    make_cat_side2_episode,
    make_cat_side4_episode,
    make_cat_side_hurdle_episode,
)
from carrywm.stepover_v8 import sole_hurdle_clearance_3d  # noqa: E402
from carrywm.train import _CpuEvalNet  # noqa: E402

PANEL_W = 576
PANEL_H = 384
HEADER_H = 36
CANVAS_W = PANEL_W * 2
CANVAS_H = PANEL_H + HEADER_H  # 1152 x 420 (even dimensions for yuv420p)
RENDER_STRIDE = 2  # 50 Hz -> 25 fps
RENDER_FPS = 25
POST_FALL_STEPS = 30
HALF_20CM = np.array([0.10, 0.10, 0.10], dtype=np.float32)

PHASE_LABELS = {
    11: "approach",
    12: "pregrasp",
    21: "lift",
    22: "carry",
    23: "preplace",
    24: "place",
}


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


def build_vis_scenarios(*, include_hurdle2: bool = False) -> list[dict]:
    """Build the 5 representative 20x20x20 cm scenarios (straight, CAT detours, CAT hurdles)."""
    scenarios: list[dict] = []

    ep_straight = _base_episode(
        0,
        "01_straight_20cm",
        HALF_20CM,
        root_xy=(-0.75, 0.0),
        init_xy=(0.0, 0.0),
        goal_xy=(2.20, 0.0),
        z1=0.55,
        z2=0.55,
    )
    ep_straight["scene_type"] = "straight_empty"
    sc_straight = ObstacleScene(
        name="straight_empty",
        boxes=(),
        cylinders=(),
        hurdles=(),
        grid_origin_xy=(-1.60, -1.60),
        grid_size_xy=(5.00, 3.20),
        voxel=0.04,
        source="empty",
    )
    scenarios.append(
        {
            "name": "01_straight_20cm",
            "title": "01 Straight Carry (20x20x20 cm, No Obstacle)",
            "kind": "straight",
            "ep": ep_straight,
            "scene": sc_straight,
            "cam": {"distance": 2.75, "elevation": -24.0, "azimuth": 130.0},
        }
    )

    ep_s4, sc_s4 = make_cat_side4_episode(
        1,
        HALF_20CM,
        pillar_x=1.00,
        pillar_y=0.00,
        pillar_r=0.20,
        goal_x=2.00,
        goal_y=0.00,
        z1=0.55,
        z2=0.55,
    )
    ep_s4["scene_type"] = "cat_side4"
    scenarios.append(
        {
            "name": "02_cat_side4_20cm",
            "title": "02 CAT side4 Pillar Detour (r=0.20 m, 20x20x20 cm)",
            "kind": "avoid",
            "ep": ep_s4,
            "scene": sc_s4,
            "cam": {"distance": 2.85, "elevation": -26.0, "azimuth": 130.0},
        }
    )

    ep_s2, sc_s2 = make_cat_side2_episode(
        2,
        HALF_20CM,
        wall1_x=1.00,
        wall2_x=2.25,
        overlap_y=0.08,
        goal_x=3.45,
        goal_y=0.00,
        z1=0.55,
        z2=0.55,
    )
    ep_s2["scene_type"] = "cat_side2"
    scenarios.append(
        {
            "name": "03_cat_side2_20cm",
            "title": "03 CAT side2 Staggered Baffles (20x20x20 cm)",
            "kind": "avoid",
            "ep": ep_s2,
            "scene": sc_s2,
            "cam": {"distance": 3.05, "elevation": -28.0, "azimuth": 132.0},
        }
    )

    ep_h1, sc_h1 = make_cat_hurdle_episode(
        3,
        HALF_20CM,
        variant="hurdle1",
        hurdle_x=1.20,
        goal_x=2.60,
        goal_y=0.00,
        z1=0.55,
        z2=0.55,
    )
    scenarios.append(
        {
            "name": "04_cat_hurdle1_20cm",
            "title": "04 CAT hurdle1 Step-Over (z_top=0.13 m, 20x20x20 cm)",
            "kind": "stepover",
            "ep": ep_h1,
            "scene": sc_h1,
            "cam": {"distance": 2.35, "elevation": -14.0, "azimuth": 98.0},
        }
    )

    ep_sh, sc_sh = make_cat_side_hurdle_episode(
        4,
        HALF_20CM,
        variant="hurdle1",
        gap_width=0.90,
        hurdle_x=1.25,
        goal_x=2.65,
        z1=0.55,
        z2=0.55,
    )
    scenarios.append(
        {
            "name": "05_cat_side_hurdle_20cm",
            "title": "05 CAT side-hurdle Doorway (gw=0.90 m, 20x20x20 cm)",
            "kind": "stepover",
            "ep": ep_sh,
            "scene": sc_sh,
            "cam": {"distance": 2.40, "elevation": -16.0, "azimuth": 102.0},
        }
    )
    if include_hurdle2:
        ep_h2, sc_h2 = make_cat_hurdle_episode(
            5,
            HALF_20CM,
            variant="hurdle2",
            hurdle_x=1.20,
            goal_x=2.60,
            goal_y=0.00,
            z1=0.55,
            z2=0.55,
        )
        scenarios.append(
            {
                "name": "06_cat_hurdle2_20cm",
                "title": "06 CAT hurdle2 Tall Bar (z_top=0.18 m, 20x20x20 cm)",
                "kind": "stepover",
                "ep": ep_h2,
                "scene": sc_h2,
                "cam": {"distance": 2.35, "elevation": -14.0, "azimuth": 98.0},
            }
        )
    return scenarios


def _plan_scenario(sim_root: Path, item: dict) -> tuple[np.ndarray, np.ndarray, dict]:
    ep, scene, kind = item["ep"], item["scene"], item["kind"]
    root7 = np.array(ep["root_pos"] + ep["root_quat"], dtype=np.float32)
    box7 = np.array(ep["init_pos"] + ep["init_quat"], dtype=np.float32)
    half = np.asarray(ep["half"], dtype=np.float32)
    goal = np.asarray(ep["goal_pos"], dtype=np.float32)
    if kind == "straight":
        clip, phase = generate_v7_clip(sim_root, root7, box7, half, goal)
        return clip, phase, {"mode": "straight_v7", "clip_frames": int(len(clip))}
    clip, phase, diag = generate_v8_avoid_clip(sim_root, root7, box7, half, goal, scene, mode="coupled")
    return clip, phase, diag


def _render_view(
    renderer: mj.Renderer,
    d: mj.MjData,
    cam: mj.MjvCamera,
    cam_cfg: dict,
) -> np.ndarray:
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
    t_sec = step * 0.02
    tot_sec = total_steps * 0.02
    hdr = f"{title}  |  t={t_sec:.2f}/{tot_sec:.2f}s  [{phase_name}]"
    draw.text((10, 9), hdr, fill=(235, 240, 245), font=font_hdr)

    # Panel badges
    draw.rectangle([(10, HEADER_H + 8), (228, HEADER_H + 30)], fill=(18, 22, 28))
    draw.text((16, HEADER_H + 11), "CF-Gen Reference (Kinematic)", fill=(140, 215, 255), font=font_sub)

    badge_text = f"{policy_label} | {status_text}"
    badge_w = max(290, min(PANEL_W - 20, 16 + len(badge_text) * 8))
    draw.rectangle([(PANEL_W + 10, HEADER_H + 8), (PANEL_W + badge_w, HEADER_H + 30)], fill=(18, 22, 28))
    draw.text((PANEL_W + 16, HEADER_H + 11), badge_text, fill=status_color, font=font_sub)
    return np.asarray(canvas, dtype=np.uint8)


def _save_keyframe_strip(frames: list[np.ndarray], out_path: Path, count: int = 5) -> None:
    n = len(frames)
    if n == 0:
        return
    idxs = np.unique(np.round(np.linspace(0, n - 1, min(count, n))).astype(int))
    thumb_w = 576
    thumb_h = int(round(thumb_w * (CANVAS_H / CANVAS_W)))
    strip = Image.new("RGB", (thumb_w * len(idxs), thumb_h), (20, 22, 26))
    for i, idx in enumerate(idxs):
        im = Image.fromarray(frames[int(idx)]).resize((thumb_w, thumb_h), Image.Resampling.BILINEAR)
        strip.paste(im, (i * thumb_w, 0))
    strip.save(out_path)


def _save_overview_grid(all_strips: list[tuple[str, list[np.ndarray]]], out_path: Path, cols: int = 4) -> None:
    thumb_w = 520
    thumb_h = int(round(thumb_w * (CANVAS_H / CANVAS_W)))
    grid = Image.new("RGB", (thumb_w * cols, thumb_h * len(all_strips)), (18, 20, 24))
    for row_i, (_, frames) in enumerate(all_strips):
        n = len(frames)
        if n == 0:
            continue
        idxs = [int(round(x)) for x in np.linspace(0, n - 1, cols)]
        for col_i, idx in enumerate(idxs):
            im = Image.fromarray(frames[idx]).resize((thumb_w, thumb_h), Image.Resampling.BILINEAR)
            grid.paste(im, (col_i * thumb_w, row_i * thumb_h))
    grid.save(out_path)


def render_scenario(
    sim_root: Path,
    item: dict,
    consts: dict,
    runner: _V72ActorRunner,
    out_dir: Path,
    font_hdr: ImageFont.ImageFont,
    font_sub: ImageFont.ImageFont,
    *,
    policy_label: str = "Zero-Shot Ultra 16k",
) -> tuple[dict, list[np.ndarray]]:
    ep, scene = item["ep"], item["scene"]
    clip, phase, plan_diag = _plan_scenario(sim_root, item)

    m, obs_geom_ids = compile_scene_with_obstacles(sim_root, HALF_20CM, scene, headless=True)
    m.vis.global_.offwidth = max(int(m.vis.global_.offwidth), PANEL_W)
    m.vis.global_.offheight = max(int(m.vis.global_.offheight), PANEL_H)

    d_ref = mj.MjData(m)
    d_phys = mj.MjData(m)
    bp, bv, _ = _setup_mj_state(m, d_ref, ep, consts["default_qpos_mj"])
    _setup_mj_state(m, d_phys, ep, consts["default_qpos_mj"])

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

    init_box = np.asarray(ep["init_pos"], dtype=np.float32)
    goal_box = np.asarray(ep["goal_pos"], dtype=np.float32)
    ctx = np.concatenate(
        (
            HALF_20CM,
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
    first_drop_step = None
    first_obs_hit_step = None
    foot_hurdle_hits = 0
    box_obs_hits = 0
    wall_hits = 0
    phys_min_foot = np.inf
    h_span = scene.hurdles[0].x_span if scene.hurdles else None

    def read_phys_state() -> np.ndarray:
        return np.concatenate(
            (d_phys.qpos[:36], d_phys.qvel[:35], d_phys.qpos[bp : bp + 7], d_phys.qvel[bv : bv + 6])
        ).astype(np.float32)

    renderer = mj.Renderer(m, height=PANEL_H, width=PANEL_W)
    cam = mj.MjvCamera()
    mp4_path = out_dir / f"{item['name']}.mp4"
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
    steps_run = 0
    try:
        for step in range(n_steps):
            steps_run = step + 1
            # Update reference pose.
            d_ref.qpos[:3] = clip[step, 97:100]
            d_ref.qpos[3:7] = clip[step, 100:104]
            d_ref.qpos[7:36] = clip[step, 39:68]
            d_ref.qpos[bp : bp + 7] = clip[step, 104:111]
            mj.mj_forward(m, d_ref)

            # Step physics closed-loop policy.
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

            ground = t1_hit = t2_hit = b_hit = h_hit = w_hit = False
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

            foot_hurdle_hits += int(h_hit)
            box_obs_hits += int(b_hit)
            wall_hits += int(w_hit)
            if (h_hit or w_hit or b_hit) and first_obs_hit_step is None:
                first_obs_hit_step = step

            if h_span is not None:
                x_lo, x_hi = h_span
                for aid in ankle_ids:
                    ap = d_phys.xpos[aid]
                    if x_lo - 0.18 <= ap[0] <= x_hi + 0.18:
                        c_val = sole_hurdle_clearance_3d(scene.hurdles, ap, d_phys.xquat[aid])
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
                if not dropped:
                    first_drop_step = step
                dropped = True
            if (not fallen) and _is_fallen(state84):
                fallen = True
                fallen_step = step

            if (step % RENDER_STRIDE == 0) or (step == n_steps - 1) or (fallen_step is not None and step == min(n_steps - 1, fallen_step + POST_FALL_STEPS)):
                if fallen:
                    status_text = f"FALLEN @{fallen_step*0.02:.2f}s"
                    status_color = (255, 95, 95)
                elif h_hit or foot_hurdle_hits > 0:
                    status_text = f"HURDLE HIT ({foot_hurdle_hits}f)"
                    status_color = (255, 165, 70)
                elif w_hit or b_hit or wall_hits > 0 or box_obs_hits > 0:
                    status_text = f"OBS HIT (r={wall_hits}f, b={box_obs_hits}f)"
                    status_color = (255, 165, 70)
                elif dropped:
                    status_text = f"DROPPED | err={goal_err_now:.2f}m"
                    status_color = (255, 200, 80)
                elif goal_err_now < OFFICIAL_GOAL_TOL_M:
                    status_text = f"GOAL REACHED ({goal_err_now:.2f}m)"
                    status_color = (110, 240, 140)
                else:
                    status_text = f"{'HOLDING' if hand else 'FREE'} | err={goal_err_now:.2f}m"
                    status_color = (140, 235, 175) if hand else (210, 220, 230)

                left_rgb = _render_view(renderer, d_ref, cam, item["cam"])
                right_rgb = _render_view(renderer, d_phys, cam, item["cam"])
                frame = _compose_frame(
                    left_rgb,
                    right_rgb,
                    title=item["title"],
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

    _save_keyframe_strip(rendered_frames, out_dir / f"{item['name']}_keyframes.png", count=5)

    final_state = read_phys_state()
    final_goal_err = float(np.linalg.norm(final_state[71:74] - goal_box))
    final_fallen = bool(fallen or _is_fallen(final_state))
    off_succ = bool((not final_fallen) and (final_goal_err < OFFICIAL_GOAL_TOL_M))
    coll_free = bool(foot_hurdle_hits == 0 and box_obs_hits == 0 and wall_hits == 0)
    coll_free_succ = bool(off_succ and coll_free)

    record = {
        "name": item["name"],
        "scene_type": ep["scene_type"],
        "box_size_cm": [20.0, 20.0, 20.0],
        "plan_frames": int(n_steps),
        "steps_run": int(steps_run),
        "rendered_frames": int(len(rendered_frames)),
        "mp4_file": mp4_path.name,
        "official_success": off_succ,
        "collision_free_success": coll_free_succ,
        "lifted": bool(lifted),
        "dropped": bool(dropped),
        "fallen": final_fallen,
        "fallen_time_s": round(fallen_step * 0.02, 2) if fallen_step is not None else None,
        "first_drop_time_s": round(first_drop_step * 0.02, 2) if first_drop_step is not None else None,
        "first_obs_hit_time_s": round(first_obs_hit_step * 0.02, 2) if first_obs_hit_step is not None else None,
        "foot_hurdle_collision_steps": int(foot_hurdle_hits),
        "box_obs_collision_steps": int(box_obs_hits),
        "wall_collision_steps": int(wall_hits),
        "phys_min_foot_hurdle_clearance_m": round(float(phys_min_foot), 4) if math.isfinite(phys_min_foot) else None,
        "final_goal_err_m": round(final_goal_err, 4),
        "plan_diag": _clean_json(plan_diag),
    }
    return record, rendered_frames


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sim-root", required=True, type=Path)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--policy-label", type=str, default="Zero-Shot Ultra 16k")
    p.add_argument("--include-hurdle2", action="store_true")
    p.add_argument("--overview-name", type=str, default="overview_20cm_zeroshot.png")
    args = p.parse_args()

    sim_root_str = str(args.sim_root.resolve())
    if sim_root_str not in sys.path:
        sys.path.insert(0, sim_root_str)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    consts = _make_mj_env_consts(args.sim_root)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False, mmap=True)
    cfg = dict(ck.get("config", {}))
    iteration = int(ck.get("iteration", -1))
    actor_state = {k: v.detach().cpu() for k, v in ck["models"][1].items()}
    del ck

    net = _CpuEvalNet(
        args.sim_root,
        str(cfg.get("goal_mode", "full")),
        float(cfg.get("drop_penalty", 1.0)),
        int(cfg.get("encoder_width", 2048)),
        int(cfg.get("decoder_width", 2048)),
        actor_state,
    )
    runner = _V72ActorRunner(net)

    font_hdr = _load_font(16)
    font_sub = _load_font(13)

    records: list[dict] = []
    strips: list[tuple[str, list[np.ndarray]]] = []
    for item in build_vis_scenarios(include_hurdle2=args.include_hurdle2):
        rec, frames = render_scenario(
            args.sim_root,
            item,
            consts,
            runner,
            args.output_dir,
            font_hdr,
            font_sub,
            policy_label=args.policy_label,
        )
        records.append(rec)
        strips.append((item["name"], frames))
        print(
            f"[VIS] {rec['name']}: succ={rec['official_success']} coll_free={rec['collision_free_success']} "
            f"lifted={rec['lifted']} dropped={rec['dropped']} fallen={rec['fallen']} "
            f"hits=(h={rec['foot_hurdle_collision_steps']}, w={rec['wall_collision_steps']}, b={rec['box_obs_collision_steps']}) "
            f"err={rec['final_goal_err_m']:.3f}m",
            flush=True,
        )

    _save_overview_grid(strips, args.output_dir / args.overview_name, cols=4)
    summary = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_iter": iteration,
        "policy_label": args.policy_label,
        "box_size_cm": [20.0, 20.0, 20.0],
        "render_fps": RENDER_FPS,
        "scenarios": records,
    }
    with open(args.output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(_clean_json(summary), f, indent=2, ensure_ascii=False)
    print(f"Saved videos and summary to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
