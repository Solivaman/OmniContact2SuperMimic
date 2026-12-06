"""Tests for <=40 cm multi-size boxes and 8 HOSIG/SceneMI indoor furniture carry scenes."""
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from carrywm.avoid_cfgen_v8 import generate_v8_avoid_clip
from carrywm.geometry_v7 import valid_start_mask
from carrywm.indoor_scenes_v8 import (
    ALL_INDOOR_MULTISIZE_CATEGORIES,
    INDOOR_CATEGORIES,
    sample_box_half_upto_40cm,
    sample_indoor_multisize_candidate,
)
from carrywm.obstacles_v8 import compile_scene_with_obstacles
from scripts.generate_v8_stepover_20cm_pack import _check_solid_table_penetration

REPO_ROOT = Path(__file__).resolve().parents[1]


def _find_sim_root() -> Path | None:
    for cand in (
        REPO_ROOT.parent / "OmniContact_sim2sim",
        Path("/home/bygpu/projects/huweihang/omnicontact-carry/OmniContact_sim2sim"),
    ):
        if (cand / "g1_description" / "omnicontact_carry_box.xml").is_file():
            return cand
    return None


def test_sample_box_half_upto_40cm_bounds():
    rng = np.random.default_rng(123)
    samples = np.stack([sample_box_half_upto_40cm(rng) for _ in range(100)], axis=0)
    full = 2.0 * samples
    assert np.all(full[:, :2] >= 0.199) and np.all(full[:, :2] <= 0.381)
    assert np.all(full[:, 2] >= 0.179) and np.all(full[:, 2] <= 0.401)
    assert np.all(full.max(axis=1) / full.min(axis=1) <= 2.001)
    # Must span small (<24 cm) through large (>=34 cm) boxes.
    assert float(full.min()) <= 0.22
    assert float(full[:, 2].max()) >= 0.36


@pytest.mark.parametrize("category", INDOOR_CATEGORIES)
def test_hosig_scenemi_indoor_scenes_multisize_cfgen(category: str):
    sim_root = _find_sim_root()
    if sim_root is None:
        pytest.skip("OmniContact_sim2sim assets not found")

    # Deterministically verify small (20cm), medium (30x26x24cm), and large (38x34x36cm) on each scene.
    rng = np.random.default_rng(700 + INDOOR_CATEGORIES.index(category))
    for draw_idx in range(2):
        ep, scene, cat = sample_indoor_multisize_candidate(rng, category, draw_idx, solid_tables=True)
        assert cat == category
        half = np.asarray(ep["half"], dtype=np.float64)
        root7 = np.array(ep["root_pos"] + ep["root_quat"], dtype=np.float32)
        box7 = np.array(ep["init_pos"] + ep["init_quat"], dtype=np.float32)
        goal = np.asarray(ep["goal_pos"], dtype=np.float32)
        tables = np.stack((ep["table1_pos"], ep["table2_pos"]), axis=0).astype(np.float64)

        frames, phase, diag = generate_v8_avoid_clip(sim_root, root7, box7, half, goal, scene, mode="coupled")
        assert diag["reached_goal"] is True, f"{category} draw={draw_idx} did not reach goal: {diag}"
        assert float(np.linalg.norm(frames[-1, 104:107] - goal)) < 0.04
        assert int((phase == 25).sum()) >= 135

        if scene.boxes or scene.cylinders:
            assert float(diag["ref_min_box_clearance_m"]) >= 0.04, f"{category} low box clearance: {diag}"
        if scene.hurdles:
            assert float(diag["ref_min_foot_hurdle_clearance_m"]) >= 0.04

        min_strict, min_wrist = _check_solid_table_penetration(sim_root, frames, half, tables, phase=phase)
        assert min_strict >= -0.018 and min_wrist >= -0.045, f"{category} table hit: {min_strict}, {min_wrist}"

        mask = valid_start_mask(sim_root, frames, half, "cfgen", phase)
        grasp = (frames[:, 37:39] > 0.5).all(axis=1)
        assert grasp.any() and float(mask[grasp].mean()) >= 0.85

        m, obs_ids = compile_scene_with_obstacles(sim_root, half, scene, headless=True, solid_tables=True)
        assert m.nu == 29 and len(obs_ids) > 0


def test_large_38cm_box_across_indoor_and_anchor_categories():
    sim_root = _find_sim_root()
    if sim_root is None:
        pytest.skip("OmniContact_sim2sim assets not found")

    from carrywm.indoor_scenes_v8 import (
        make_hosig_doorway_threshold_episode,
        make_hosig_living_room_episode,
        make_hosig_narrow_corridor_hurdle_episode,
        make_scenemi_bedroom_episode,
        make_scenemi_l_corridor_stepover_episode,
        make_scenemi_narrow_s_hurdle_episode,
    )

    large_half = np.array([0.19, 0.17, 0.18], dtype=np.float64)  # 38 x 34 x 36 cm
    for fn in (
        make_hosig_living_room_episode,
        make_hosig_doorway_threshold_episode,
        make_scenemi_bedroom_episode,
        make_scenemi_l_corridor_stepover_episode,
        make_hosig_narrow_corridor_hurdle_episode,
        make_scenemi_narrow_s_hurdle_episode,
    ):
        ep, scene = fn(0, large_half, z1=0.48 + 0.18, z2=0.50 + 0.18, solid_tables=True)
        frames, phase, diag = generate_v8_avoid_clip(
            sim_root,
            np.array(ep["root_pos"] + ep["root_quat"], dtype=np.float32),
            np.array(ep["init_pos"] + ep["init_quat"], dtype=np.float32),
            large_half,
            np.asarray(ep["goal_pos"], dtype=np.float32),
            scene,
            mode="coupled",
        )
        assert diag["reached_goal"] is True
        assert int((phase == 25).sum()) >= 135
        tables = np.stack((ep["table1_pos"], ep["table2_pos"]), axis=0).astype(np.float64)
        min_strict, min_wrist = _check_solid_table_penetration(sim_root, frames, large_half, tables, phase=phase)
        assert min_strict >= -0.018 and min_wrist >= -0.045


def test_indoor_multisize_cli_help():
    import os

    env = dict(os.environ)
    env["PYTHONPATH"] = f"{REPO_ROOT}{os.pathsep}{env.get('PYTHONPATH', '')}".rstrip(os.pathsep)
    for rel in ("scripts/generate_v8_indoor_multisize_pack.py", "scripts/benchmarks/eval_indoor_multisize_v8.py"):
        res = subprocess.run(
            [sys.executable, str(REPO_ROOT / rel), "--help"],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert res.returncode == 0, f"{rel} --help failed: {res.stderr}"
    assert len(ALL_INDOOR_MULTISIZE_CATEGORIES) == 12


def test_archive_weights_every_default_1000():
    import argparse
    from carrywm import train_v4

    parser = argparse.ArgumentParser()
    train_v4.configure(parser)
    defaults = parser.parse_args([])
    assert int(defaults.archive_weights_every) == 1000


def test_visual_style_physics_equivalence_and_render():
    sim_root = _find_sim_root()
    if sim_root is None:
        pytest.skip("OmniContact_sim2sim assets not found")

    import mujoco as mj
    from carrywm.indoor_scenes_v8 import make_hosig_living_room_episode

    half = np.array([0.16, 0.14, 0.17], dtype=np.float64)
    ep, scene = make_hosig_living_room_episode(0, half, solid_tables=True)
    assert len(scene.visuals) >= 20

    m_plain, obs_plain = compile_scene_with_obstacles(sim_root, half, scene, headless=True, solid_tables=True, visual_style=False)
    m_vis, obs_vis = compile_scene_with_obstacles(sim_root, half, scene, headless=True, solid_tables=True, visual_style=True)

    assert len(obs_plain) == len(obs_vis)
    assert [m_plain.geom(i).name for i in obs_plain] == [m_vis.geom(i).name for i in obs_vis]
    assert m_plain.nq == m_vis.nq and m_plain.nv == m_vis.nv
    assert np.isclose(m_plain.body("box").mass, m_vis.body("box").mass, atol=1e-12)
    assert np.allclose(m_plain.body("box").inertia, m_vis.body("box").inertia, atol=1e-12)

    d0 = mj.MjData(m_plain)
    d1 = mj.MjData(m_vis)
    for d in (d0, d1):
        d.qpos[:3] = ep["root_pos"]
        d.qpos[3:7] = ep["root_quat"]
        bp = int(m_plain.jnt_qposadr[m_plain.body("box").jntadr[0]])
        d.qpos[bp : bp + 3] = ep["init_pos"]
        d.qpos[bp + 3 : bp + 7] = ep["init_quat"]
        mj.mj_forward(m_plain if d is d0 else m_vis, d)

    for _ in range(20):
        mj.mj_step(m_plain, d0)
        mj.mj_step(m_vis, d1)
    assert float(np.max(np.abs(d0.qpos - d1.qpos))) < 1e-10
    assert float(np.max(np.abs(d0.qvel - d1.qvel))) < 1e-10

    m_vis.vis.global_.offwidth = max(int(m_vis.vis.global_.offwidth), 576)
    m_vis.vis.global_.offheight = max(int(m_vis.vis.global_.offheight), 384)
    renderer = mj.Renderer(m_vis, height=384, width=576)
    try:
        cam = mj.MjvCamera()
        cam.type = mj.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [1.4, 0.0, 0.68]
        cam.distance = 3.5
        cam.elevation = -34.0
        cam.azimuth = 124.0
        renderer.update_scene(d1, camera=cam)
        rgb = renderer.render()
    finally:
        renderer.close()
    assert rgb.shape == (384, 576, 3)
    assert float(rgb.mean()) > 20.0 and float(rgb.std()) > 10.0


def test_low_short_box_level_grasp_and_waist_carry():
    sim_root = _find_sim_root()
    if sim_root is None:
        pytest.skip("OmniContact_sim2sim assets not found")

    from carrywm.geometry_v7 import _probe
    from carrywm.indoor_scenes_v8 import make_hosig_living_room_episode

    short_half = np.array([0.16, 0.15, 0.09], dtype=np.float64)  # 32 x 30 x 18 cm
    ep, scene = make_hosig_living_room_episode(0, short_half, z1=0.42 + 0.09, z2=0.42 + 0.09, solid_tables=True)
    frames, phase, diag = generate_v8_avoid_clip(
        sim_root,
        np.array(ep["root_pos"] + ep["root_quat"], dtype=np.float32),
        np.array(ep["init_pos"] + ep["init_quat"], dtype=np.float32),
        short_half,
        np.asarray(ep["goal_pos"], dtype=np.float32),
        scene,
        mode="coupled",
    )
    assert diag["reached_goal"] is True
    pr = _probe(sim_root, tuple(float(x) for x in short_half))
    for pid in (12, 24):
        idx = np.flatnonzero(phase == pid)
        t = int(idx[-1])
        pr.pose(frames[t, 97:100], frames[t, 100:104], frames[t, 39:68])
        pads = pr.pad_positions()
        wrists = pr.data.xpos[pr.wrists]
        pad_z = float(0.5 * (pads[0, 2] + pads[1, 2]))
        wrist_z = float(0.5 * (wrists[0, 2] + wrists[1, 2]))
        obj_z = float(frames[t, 106])
        assert abs(pad_z - obj_z) <= 0.015, f"phase {pid}: pad_z={pad_z:.3f} vs obj_z={obj_z:.3f}"
        assert wrist_z - pad_z <= 0.060, f"phase {pid}: wrist too high wrist_z={wrist_z:.3f}, pad_z={pad_z:.3f}"

    carry_idx = np.flatnonzero(phase == 23)
    carry_obj_z = float(np.median(frames[carry_idx, 106]))
    assert carry_obj_z <= 0.75, f"carry_obj_z={carry_obj_z:.3f} should be near waist (<=0.75m)"

    tables = np.stack((ep["table1_pos"], ep["table2_pos"]), axis=0).astype(np.float64)
    min_strict, min_wrist = _check_solid_table_penetration(sim_root, frames, short_half, tables, phase=phase)
    assert min_strict >= -0.018 and min_wrist >= -0.045, f"table penetration: {(min_strict, min_wrist)}"

    mask = valid_start_mask(sim_root, frames, short_half, "cfgen", phase)
    grasp = (frames[:, 37:39] > 0.5).all(axis=1)
    assert grasp.any() and float(mask[grasp].mean()) >= 0.90
