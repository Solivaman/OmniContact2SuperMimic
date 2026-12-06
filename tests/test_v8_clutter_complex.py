"""Tests for wall-to-wall sealed floor-clutter step-overs, far random spawns, and Phase 11 obstacle avoidance."""
import math
from pathlib import Path

import numpy as np
import pytest

from carrywm.avoid_cfgen_v8 import generate_v8_avoid_clip
from carrywm.clutter_scenes_v8 import (
    CLUTTER_COMPLEX_CATEGORIES,
    check_initial_visibility,
    sample_clutter_complex_candidate,
)
from carrywm.geometry_v7 import valid_start_mask
from carrywm.obstacles_v8 import compile_scene_with_obstacles, exact_point_sdf_2d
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


def _assert_lateral_seals(scene, category: str) -> None:
    ys = np.arange(-1.95, 1.951, 0.05, dtype=np.float64)
    for h_idx, h in enumerate(scene.hurdles):
        flank = ys[(ys < h.center[1] - h.half_y - 0.01) | (ys > h.center[1] + h.half_y + 0.01)]
        assert len(flank) > 0, f"{category} hurdle {h_idx} missing flank region"
        pts = np.column_stack((np.full(len(flank), float(h.center[0])), flank))
        max_flank_sdf = float(exact_point_sdf_2d(scene, pts).max())
        assert max_flank_sdf <= 0.12, f"{category} hurdle {h_idx} bypass gap: max_sdf={max_flank_sdf:.3f}"


@pytest.mark.parametrize("category", CLUTTER_COMPLEX_CATEGORIES)
def test_clutter_complex_scenes_multisize_cfgen_and_invariants(category: str):
    sim_root = _find_sim_root()
    if sim_root is None:
        pytest.skip("OmniContact_sim2sim assets not found")

    rng = np.random.default_rng(1500 + CLUTTER_COMPLEX_CATEGORIES.index(category))
    for draw_idx in range(2):
        ep, scene, cat = sample_clutter_complex_candidate(rng, category, draw_idx, solid_tables=True)
        assert cat == category
        assert len(scene.hurdles) >= 2
        for a, b in zip(scene.hurdles[:-1], scene.hurdles[1:]):
            assert b.center[0] - a.center[0] >= 1.40
        _assert_lateral_seals(scene, category)

        half = np.asarray(ep["half"], dtype=np.float64)
        root7 = np.array(ep["root_pos"] + ep["root_quat"], dtype=np.float32)
        box7 = np.array(ep["init_pos"] + ep["init_quat"], dtype=np.float32)
        goal = np.asarray(ep["goal_pos"], dtype=np.float32)
        tables = np.stack((ep["table1_pos"], ep["table2_pos"]), axis=0).astype(np.float64)

        assert float(np.linalg.norm(root7[:2] - box7[:2])) >= 1.25, f"{category} spawn too close: {root7[:2]}"
        root_yaw = float(2.0 * math.atan2(float(ep["root_quat"][3]), float(ep["root_quat"][0])))
        vis_ok, vis_diag = check_initial_visibility(
            ep["root_pos"][:2],
            root_yaw,
            ep["init_pos"],
            ep["goal_pos"],
            half,
            scene.boxes,
            scene.cylinders,
            visuals=scene.visuals,
        )
        assert vis_ok, f"{category} draw={draw_idx} initial visibility failed: {vis_diag}"

        frames, phase, diag = generate_v8_avoid_clip(sim_root, root7, box7, half, goal, scene, mode="coupled")
        assert diag["reached_goal"] is True, f"{category} draw={draw_idx}: {diag}"
        assert diag.get("phase11_reached_goal") is True, f"{category} phase11 failed: {diag}"
        assert float(diag.get("phase11_min_body_clearance_m", 0.0)) >= 0.035, f"{category} phase11 clr: {diag}"
        assert int(diag.get("num_hurdles_crossed", 0)) == len(scene.hurdles), (
            f"{category} draw={draw_idx}: crossed {diag.get('num_hurdles_crossed')} vs {len(scene.hurdles)}"
        )
        assert float(diag["ref_min_foot_hurdle_clearance_m"]) >= 0.040, f"{category}: {diag}"
        assert float(diag["ref_min_leg_box_clearance_m"]) >= 0.020, f"{category} leg_box_clr: {diag}"
        assert float(diag.get("ref_min_box_clearance_m", 1.0)) >= 0.025, f"{category}: {diag}"
        assert float(np.linalg.norm(frames[-1, 104:107] - goal)) < 0.04

        min_strict, min_wrist = _check_solid_table_penetration(sim_root, frames, half, tables, phase=phase)
        assert min_strict >= -0.018 and min_wrist >= -0.045

        mask = valid_start_mask(sim_root, frames, half, "cfgen", phase)
        grasp = (frames[:, 37:39] > 0.5).all(axis=1)
        assert grasp.any() and float(mask[grasp].mean()) >= 0.85

        m, obs_ids = compile_scene_with_obstacles(sim_root, half, scene, headless=True, solid_tables=True, visual_style=True)
        assert m.nu == 29 and len(obs_ids) > 0


@pytest.mark.parametrize("category", CLUTTER_COMPLEX_CATEGORIES)
def test_clutter_complex_large_36cm_and_low_18cm_boxes(category: str):
    sim_root = _find_sim_root()
    if sim_root is None:
        pytest.skip("OmniContact_sim2sim assets not found")

    from carrywm import clutter_scenes_v8 as cs

    fn = getattr(cs, f"make_{category}_episode")
    for half, z1, z2 in (
        (np.array([0.18, 0.18, 0.17], dtype=np.float64), 0.44 + 0.17, 0.44 + 0.17),
        (np.array([0.15, 0.14, 0.09], dtype=np.float64), 0.43 + 0.09, 0.43 + 0.09),
    ):
        ep, scene = fn(0, half, z1=z1, z2=z2, solid_tables=True)
        _assert_lateral_seals(scene, category)
        root_yaw = float(2.0 * math.atan2(float(ep["root_quat"][3]), float(ep["root_quat"][0])))
        vis_ok, vis_diag = check_initial_visibility(
            ep["root_pos"][:2],
            root_yaw,
            ep["init_pos"],
            ep["goal_pos"],
            half,
            scene.boxes,
            scene.cylinders,
            visuals=scene.visuals,
        )
        assert vis_ok, f"{category} default initial visibility failed: {vis_diag}"
        frames, phase, diag = generate_v8_avoid_clip(
            sim_root,
            np.array(ep["root_pos"] + ep["root_quat"], dtype=np.float32),
            np.array(ep["init_pos"] + ep["init_quat"], dtype=np.float32),
            half,
            np.asarray(ep["goal_pos"], dtype=np.float32),
            scene,
            mode="coupled",
        )
        assert diag["reached_goal"] is True, f"{category} half={half}: {diag}"
        assert diag.get("phase11_reached_goal") is True
        assert int(diag.get("num_hurdles_crossed", 0)) == len(scene.hurdles)
        assert float(diag["ref_min_foot_hurdle_clearance_m"]) >= 0.040
        assert float(diag["ref_min_leg_box_clearance_m"]) >= 0.020
        assert float(diag.get("ref_min_box_clearance_m", 1.0)) >= 0.025


def test_clutter_complex_visual_render_equivalence():
    sim_root = _find_sim_root()
    if sim_root is None:
        pytest.skip("OmniContact_sim2sim assets not found")

    import mujoco as mj
    from carrywm.clutter_scenes_v8 import make_clutter_apartment_two_room_episode

    half = np.array([0.15, 0.14, 0.12], dtype=np.float64)
    _, scene = make_clutter_apartment_two_room_episode(0, half, solid_tables=True)
    m_plain, ids_plain = compile_scene_with_obstacles(sim_root, half, scene, headless=True, solid_tables=True, visual_style=False)
    m_vis, ids_vis = compile_scene_with_obstacles(sim_root, half, scene, headless=False, solid_tables=True, visual_style=True)
    assert len(ids_plain) == len(ids_vis)
    r = mj.Renderer(m_vis, height=240, width=320)
    d = mj.MjData(m_vis)
    mj.mj_forward(m_vis, d)
    cam = mj.MjvCamera()
    cam.lookat[:] = [1.5, 0.0, 0.45]
    cam.distance = 5.4
    cam.elevation = -38.0
    cam.azimuth = 128.0
    r.update_scene(d, camera=cam)
    img = r.render()
    r.close()
    assert img.shape == (240, 320, 3) and float(img.std()) > 5.0
