"""Unit and integration tests for V8 flat-ground carry-box obstacle avoidance."""
import math
import os
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from carrywm.avoid_cfgen_v8 import generate_v8_avoid_clip
from carrywm.data import load_demo
from carrywm.geometry_v7 import valid_start_mask
from carrywm.obstacles_v8 import (
    BoxObstacle,
    CylinderObstacle,
    ObstacleScene,
    _merge_mask_to_boxes,
    compile_scene_with_obstacles,
    exact_obb_clearance_2d,
    load_cat_obs_npy,
    make_cat_randobs_episode,
    make_cat_side2_episode,
    make_cat_side4_episode,
    make_table_corner_episode,
)
from carrywm.potential_field_v8 import PotentialField2D, plan_carry_se2_path


def _find_sim_root():
    locations = (
        os.environ.get("SIM2SIM_ROOT"),
        os.environ.get("CARRY_SIM_ROOT"),
        os.environ.get("OMNICONTACT_SIM2SIM"),
        "../OmniContact_sim2sim",
        "../papers/OmniContact/code-sim2sim",
    )
    for loc in filter(None, locations):
        root = Path(loc).resolve()
        if (root / "g1_description/g1_29dof.xml").is_file():
            return root
    return None


@pytest.fixture(scope="module")
def sim_root():
    root = _find_sim_root()
    if root is None:
        pytest.skip("Set SIM2SIM_ROOT to OmniContact_sim2sim")
    return root


def test_greedy_rect_merge_and_cat_obs_npy(tmp_path):
    # L-shaped obstacle grid on a 20x20 2D slice; interior corridor must remain unblocked.
    vox = 0.04
    occ3d = np.zeros((20, 20, 30), dtype=np.uint8)
    occ3d[5:15, 3:6, 2:25] = 1
    occ3d[12:15, 6:14, 2:25] = 1
    npy_path = tmp_path / "obs.npy"
    np.save(npy_path, occ3d)

    scene = load_cat_obs_npy(npy_path, origin_xy=(0.0, 0.0), voxel=vox)
    assert len(scene.boxes) == 2  # L-shape decomposes cleanly into 2 rectangles

    # Verify voxel occupancy matches exact point SDF <= 0 at all cell centers.
    xv = (np.arange(20) + 0.5) * vox
    yv = (np.arange(20) + 0.5) * vox
    xx, yy = np.meshgrid(xv, yv, indexing="ij")
    pts = np.stack((xx, yy), axis=-1)
    occ2d_expected = occ3d[:, :, 2:25].any(axis=2)
    merged = _merge_mask_to_boxes(occ2d_expected, xv, yv, vox)
    assert len(merged) == 2

    from carrywm.obstacles_v8 import exact_point_sdf_2d

    sdf = exact_point_sdf_2d(scene, pts)
    np.testing.assert_array_equal(sdf <= 0.0, occ2d_expected)
    # Free corner pocket inside the L must have positive clearance.
    assert sdf[8, 10] > 0.10


def test_exact_obb_clearance_aabb_and_cylinder():
    scene_box = ObstacleScene(
        name="aabb",
        boxes=(BoxObstacle(center=(1.0, 0.0, 0.5), half=(0.5, 0.5, 0.5)),),
        cylinders=(),
        grid_origin_xy=(-1.0, -1.0),
        grid_size_xy=(4.0, 2.0),
    )
    # Separated axis-aligned box: [1-0.5, 1+0.5] vs [0.1-0.2, 0.1+0.2] -> gap = 0.5 - 0.3 = 0.20 m.
    d_sep = exact_obb_clearance_2d(scene_box, np.array([0.1, 0.0]), 0.0, np.array([0.2, 0.15]))
    assert d_sep == pytest.approx(0.20, abs=1e-6)

    # 45-deg rotated square half=0.20 -> corner reaches x = c_x + 0.2*sqrt(2).
    cx = 0.5 - 0.2 * math.sqrt(2.0) - 0.05
    d_rot = exact_obb_clearance_2d(scene_box, np.array([cx, 0.0]), math.pi / 4.0, np.array([0.2, 0.2]))
    assert d_rot == pytest.approx(0.05, abs=1e-5)

    # Overlapping box returns negative penetration.
    d_ov = exact_obb_clearance_2d(scene_box, np.array([0.45, 0.0]), 0.0, np.array([0.15, 0.15]))
    assert d_ov == pytest.approx(-0.10, abs=1e-6)

    scene_cyl = ObstacleScene(
        name="cyl",
        boxes=(),
        cylinders=(CylinderObstacle(center=(1.0, 0.0, 0.5), radius=0.25, half_height=0.5),),
        grid_origin_xy=(-1.0, -1.0),
        grid_size_xy=(4.0, 2.0),
    )
    d_cyl = exact_obb_clearance_2d(scene_cyl, np.array([0.4, 0.0]), 0.0, np.array([0.2, 0.15]))
    assert d_cyl == pytest.approx(0.15, abs=1e-6)


def test_eikonal_geodesic_monotone_around_corner():
    _, scene = make_table_corner_episode(0, np.array([0.15, 0.15, 0.15]))
    goal_xy = np.array([2.2, -1.2])
    start_xy = np.array([0.0, 0.0])
    pf = PotentialField2D(scene, goal_xy, start_xy=start_xy, inflate_radius=0.32)

    # Follow -gf from start_xy; T must decrease toward goal without getting trapped behind the wall.
    p = start_xy.copy()
    t_prev = pf.query_guidance(p)[1]
    for _ in range(250):
        g, t_now = pf.query_guidance(p)
        p = p + 0.03 * g
        if np.linalg.norm(p - goal_xy) < 0.15:
            break
    assert np.linalg.norm(p - goal_xy) < 0.25
    assert t_prev > 1.5


def test_coupled_vs_pelvis_only_corner_clearance():
    # Tight corner with wide carried box (0.44m x 0.44m): coupled mode must preserve >= 5cm box clearance.
    half = np.array([0.22, 0.22, 0.15])
    ep, scene = make_table_corner_episode(0, half, corner_x=0.60, corner_y=-0.32, goal_offset=(2.30, -1.25))
    res_coupled = plan_carry_se2_path(
        start_xy=np.array([-0.35, 0.0]),
        start_yaw=0.0,
        goal_obj_xy=np.array(ep["goal_pos"][:2]),
        local_box_xy=np.array([0.44, 0.0]),
        local_box_yaw=0.0,
        box_half_xy=half[:2],
        scene=scene,
        mode="coupled",
    )
    assert res_coupled.diagnostics["reached_goal"]
    assert res_coupled.diagnostics["ref_min_box_clearance_m"] >= 0.049
    assert res_coupled.diagnostics["ref_min_turn_box_clearance_m"] >= 0.049

    res_pelvis = plan_carry_se2_path(
        start_xy=np.array([-0.35, 0.0]),
        start_yaw=0.0,
        goal_obj_xy=np.array(ep["goal_pos"][:2]),
        local_box_xy=np.array([0.44, 0.0]),
        local_box_yaw=0.0,
        box_half_xy=half[:2],
        scene=scene,
        mode="pelvis_only",
    )
    assert res_coupled.diagnostics["ref_min_box_clearance_m"] >= res_pelvis.diagnostics["ref_min_box_clearance_m"]


def test_compile_scene_with_obstacles_bitmasks(sim_root):
    half = np.array([0.15, 0.15, 0.15])
    _, scene = make_cat_side4_episode(0, half)
    m, obs_ids = compile_scene_with_obstacles(sim_root, half, scene, headless=True)
    assert len(obs_ids) == 1
    obs_id = obs_ids[0]
    box_geom = m.geom("box_geom").id
    plane1 = m.geom("plane_1").id
    # Obstacle collides with box_geom (4/3) and G1 (1/1), skips table_plane (2/4).
    assert (m.geom_contype[obs_id] & m.geom_conaffinity[box_geom]) or (
        m.geom_conaffinity[obs_id] & m.geom_contype[box_geom]
    )
    assert not ((m.geom_contype[obs_id] & m.geom_conaffinity[plane1]) or (
        m.geom_conaffinity[obs_id] & m.geom_contype[plane1]
    ))


@pytest.mark.parametrize(
    "builder",
    [make_table_corner_episode, make_cat_side4_episode, make_cat_side2_episode, make_cat_randobs_episode],
)
def test_end_to_end_v8_cfgen_across_scenes(sim_root, builder):
    half = np.array([0.16, 0.18, 0.14], dtype=np.float32)
    ep, scene = builder(0, half)
    root7 = np.array(ep["root_pos"] + ep["root_quat"], dtype=np.float32)
    box7 = np.array(ep["init_pos"] + ep["init_quat"], dtype=np.float32)
    goal = np.array(ep["goal_pos"], dtype=np.float32)

    frames, phase, diag = generate_v8_avoid_clip(sim_root, root7, box7, half, goal, scene, mode="coupled")
    assert frames.ndim == 2 and frames.shape[1] == 111
    assert np.isfinite(frames).all()
    assert diag["reached_goal"]
    assert diag["ref_min_box_clearance_m"] >= 0.045
    assert diag["ref_min_turn_box_clearance_m"] >= 0.045

    mask = valid_start_mask(sim_root, frames, half, "cfgen", phase)
    grasp = (frames[:, 37:39] > 0.5).all(axis=1)
    assert grasp.any()
    assert mask[grasp].mean() >= 0.85
    # End object pose matches goal within 2 cm.
    assert np.linalg.norm(frames[-1, 104:107] - goal) < 0.02


@pytest.mark.parametrize("builder", [make_table_corner_episode, make_cat_side2_episode])
def test_mirrored_y_scenes_plan_cleanly(sim_root, builder):
    half = np.array([0.15, 0.15, 0.15], dtype=np.float32)
    ep, scene = builder(0, half, mirror_y=True)
    root7 = np.array(ep["root_pos"] + ep["root_quat"], dtype=np.float32)
    box7 = np.array(ep["init_pos"] + ep["init_quat"], dtype=np.float32)
    goal = np.array(ep["goal_pos"], dtype=np.float32)

    frames, _, diag = generate_v8_avoid_clip(sim_root, root7, box7, half, goal, scene, mode="coupled")
    assert diag["reached_goal"]
    assert diag["ref_min_box_clearance_m"] >= 0.045
    assert diag["ref_min_turn_box_clearance_m"] >= 0.045
    assert np.linalg.norm(frames[-1, 104:107] - goal) < 0.02
