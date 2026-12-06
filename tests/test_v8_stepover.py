"""Unit and integration tests for V2 carry-box step-over over CAT low ground obstacles."""
import os
from pathlib import Path

import mujoco as mj
import numpy as np
import pytest

from carrywm.avoid_cfgen_v8 import generate_v8_avoid_clip
from carrywm.geometry_v7 import valid_start_mask
from carrywm.obstacles_v8 import (
    HurdleObstacle,
    compile_scene_with_obstacles,
    exact_hurdle_sdf_3d,
    make_cat_hurdle_episode,
    make_cat_side_hurdle_episode,
)
from carrywm.stepover_v8 import build_swing_foot_arc, sole_hurdle_clearance_3d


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


def test_cat_hurdle_3d_sdf_and_swing_arc():
    h_cyl = HurdleObstacle(center=(1.20, 0.0, 0.05), shape="cylinder_y", radius_or_hx=0.08, half_y=1.0, half_z=0.08)
    # Directly above cylinder top (z_top = 0.13) at z = 0.20 -> sdf = 0.07.
    sdf_top = exact_hurdle_sdf_3d((h_cyl,), np.array([[1.20, 0.0, 0.20], [1.20, 1.5, 0.05]]))
    assert sdf_top[0] == pytest.approx(0.07, abs=1e-6)
    assert sdf_top[1] == pytest.approx(0.50, abs=1e-6)

    arc, min_clr = build_swing_foot_arc(
        np.array([0.92, 0.12, 0.0526]),
        np.array([1.42, 0.12, 0.0526]),
        h_cyl,
        n_frames=42,
        min_sole_clearance=0.045,
    )
    assert arc.shape == (42, 3)
    assert min_clr >= 0.044
    assert sole_hurdle_clearance_3d((h_cyl,), arc[1:-1]) >= 0.044


def test_compile_hurdle_xml_orientation_and_bitmasks(sim_root):
    half = np.array([0.15, 0.15, 0.15])
    _, scene = make_cat_side_hurdle_episode(0, half, variant="hurdle1")
    m, obs_ids = compile_scene_with_obstacles(sim_root, half, scene, headless=True)
    assert len(obs_ids) == 3  # 2 side walls + 1 horizontal hurdle
    hurdle_id = [gid for gid in obs_ids if m.geom(gid).name.startswith("v8_hurdle_")][0]
    assert int(m.geom_type[hurdle_id]) == int(mj.mjtGeom.mjGEOM_CYLINDER)
    d = mj.MjData(m)
    mj.mj_forward(m, d)
    # Cylinder rotated 90 deg around X -> its local Z axis aligns with world Y ([0, +/-1, 0]).
    axis_y = d.geom_xmat[hurdle_id].reshape(3, 3)[:, 2]
    assert abs(axis_y[1]) > 0.99


@pytest.mark.parametrize("variant", ["hurdle0", "hurdle1", "hurdle2", "floor_bar", "side_hurdle"])
def test_end_to_end_v8_stepover_cat_hurdles(sim_root, variant):
    half = np.array([0.15, 0.15, 0.15], dtype=np.float32)
    if variant == "side_hurdle":
        ep, scene = make_cat_side_hurdle_episode(0, half, variant="hurdle1")
    else:
        ep, scene = make_cat_hurdle_episode(0, half, variant=variant)

    root7 = np.array(ep["root_pos"] + ep["root_quat"], dtype=np.float32)
    box7 = np.array(ep["init_pos"] + ep["init_quat"], dtype=np.float32)
    goal = np.array(ep["goal_pos"], dtype=np.float32)

    frames, phase, diag = generate_v8_avoid_clip(sim_root, root7, box7, half, goal, scene, mode="coupled")
    assert frames.ndim == 2 and frames.shape[1] == 111
    assert np.isfinite(frames).all()
    assert diag["mode"] == "stepover"
    assert diag["num_hurdles_crossed"] == 1
    assert diag["ref_min_foot_hurdle_clearance_m"] >= 0.040
    assert diag["ref_min_leg_box_clearance_m"] >= 0.0
    assert diag["max_palm_drift_m"] < 0.025

    mask = valid_start_mask(sim_root, frames, half, "cfgen", phase)
    grasp = (frames[:, 37:39] > 0.5).all(axis=1)
    assert grasp.any()
    assert mask[grasp].mean() >= 0.85
    assert np.linalg.norm(frames[-1, 104:107] - goal) < 0.02


def test_init_weights_cli_parsing_and_mutual_exclusion(tmp_path):
    from carrywm.train_v7 import args_from_cli

    ckpt = tmp_path / "weights.pt"
    out_dir = tmp_path / "run"
    base_args = [
        "--sim-root",
        str(tmp_path),
        "--motion-dir",
        str(tmp_path),
        "--output-dir",
        str(out_dir),
        "--device",
        "cuda:0",
        "--ultra",
    ]
    parsed = args_from_cli([*base_args, "--init-weights", str(ckpt)])
    assert parsed.init_weights == ckpt

    with pytest.raises(ValueError, match="mutually exclusive"):
        args_from_cli([*base_args, "--init-weights", str(ckpt), "--resume", str(ckpt)])


def test_scheme_a_ankle_reward_and_swing_penalty(sim_root):
    import torch
    from carrywm.model import CarryGeometry, DT
    from carrywm.v5 import soft_termination_probability

    geo = CarryGeometry(sim_root, ankle_pos_weight=1.0, swing_z_penalty_weight=4.0)
    base_state = torch.zeros(1, 84, dtype=torch.float32)
    base_state[0, 2] = 0.79
    base_state[0, 3] = 1.0
    base_state[0, 7:36] = geo.default
    base_state[0, 73] = 0.80
    base_state[0, 74] = 1.0

    with torch.no_grad():
        fk_init = geo.forward_kinematics(base_state)
        flow_init = fk_init.index_select(-3, geo.flow_ids)
        target = torch.zeros(1, 111, dtype=torch.float32)
        target[0, 39:68] = geo.default
        target[0, 99] = 0.79
        target[0, 100] = 1.0
        target[0, 104:107] = base_state[0, 71:74]
        target[0, 107] = 1.0
        target_flow = target[:, :35].view(1, 5, 7)
        target_flow[:, :, :3] = flow_init[..., :3, 3]
        target_flow[:, :, 3] = 1.0

    prev_action = torch.zeros(1, 29, dtype=torch.float32)
    action = torch.zeros(1, 29, dtype=torch.float32)
    contacts = torch.zeros(1, 6, dtype=torch.float32)

    # Flat walking: ref_az <= 0.14 should incur zero swing_z_under penalty.
    flat_target = target.clone()
    flat_target[0, 23] = 0.08
    flat_target[0, 30] = 0.08
    terms_flat = geo.reward_terms(base_state, base_state, prev_action, action, flat_target, contacts)
    assert float(terms_flat["swing_z_under"].item()) == pytest.approx(0.0, abs=1e-7)
    assert float(terms_flat["ankle_pos"].item()) > 0.0

    # High swing deficit: ref_az = 0.40 while actual ankle z ~ 0.05 -> strong penalty + finite leg grad.
    swing_target = target.clone()
    swing_target[0, 23] = 0.40
    state_grad = base_state.clone().requires_grad_(True)
    terms_swing = geo.reward_terms(base_state, state_grad, prev_action, action, swing_target, contacts)
    assert float(terms_swing["swing_z_under"].item()) < -0.5 * DT
    total_reward = sum(terms_swing.values()).sum()
    assert torch.isfinite(total_reward)
    total_reward.backward()
    assert torch.isfinite(state_grad.grad).all()
    assert float(state_grad.grad[0, 7:19].abs().sum().item()) > 0.0

    # Regression check: flow_init has shape (1, 5, 4, 4), so ankle z is [..., 3:5, 2, 3] -> (1, 2).
    ankle_z = flow_init[..., 3:5, 2, 3]
    assert ankle_z.shape == (1, 2)
    assert torch.allclose(ankle_z, flow_init[..., :3, 3][..., 3:5, 2])
    p_swing = soft_termination_probability(base_state, swing_target, ankle_z=ankle_z, swing_z_term_m=0.14)
    assert p_swing.shape == (1,) and float(p_swing.item()) > 0.90


def test_scheme_a_soft_termination():
    import torch
    from carrywm.v5 import soft_termination_probability

    after = torch.zeros(3, 84, dtype=torch.float32)
    after[:, 2] = 0.79
    after[:, 3] = 1.0
    target = torch.zeros(3, 111, dtype=torch.float32)
    target[:, 99] = 0.79
    target[:, 100] = 1.0
    # Case 0: high swing well tracked (deficit = 0.03 < 0.14)
    # Case 1: flat walking (ref_az = 0.12 <= 0.20)
    # Case 2: high swing failing to lift (deficit = 0.25 > 0.14)
    target[:, 23] = torch.tensor([0.40, 0.12, 0.40])
    target[:, 30] = torch.tensor([0.05, 0.05, 0.05])
    ankle_z = torch.tensor([[0.37, 0.05], [0.05, 0.05], [0.15, 0.05]], dtype=torch.float32)

    p = soft_termination_probability(after, target, ankle_z=ankle_z, swing_z_term_m=0.14)
    assert float(p[0].item()) < 0.01
    assert float(p[1].item()) < 0.01
    assert float(p[2].item()) > 0.90


def test_scheme_a_finish_step_gpu():
    pytest.importorskip("mujoco_warp")
    import torch
    from carrywm.warp_sim import finish_step_gpu

    state = torch.zeros(2, 84, dtype=torch.float32)
    state[:, 2] = 0.79
    state[:, 3] = 1.0
    state[:, 73] = 0.80
    contacts = torch.zeros(2, 6, dtype=torch.float32)
    support = torch.zeros(2, 3, dtype=torch.bool)
    init_box = torch.tensor([[0.0, 0.0, 0.80], [0.0, 0.0, 0.80]], dtype=torch.float32)
    goal = torch.tensor([[2.0, 0.0, 0.80], [2.0, 0.0, 0.80]], dtype=torch.float32)
    goal_on_floor = torch.zeros(2, dtype=torch.bool)
    env_index = torch.tensor([10, 10], dtype=torch.int32)
    clip_len = torch.tensor([200, 200], dtype=torch.int32)
    lifted = torch.ones(2, dtype=torch.bool)
    zeros_i = torch.zeros(2, dtype=torch.int32)
    ref_z = torch.tensor([0.79, 0.79], dtype=torch.float32)
    ref_r22 = torch.tensor([1.0, 1.0], dtype=torch.float32)
    ref_az = torch.tensor([[0.40, 0.05], [0.40, 0.05]], dtype=torch.float32)
    act_az = torch.tensor([[0.12, 0.05], [0.35, 0.05]], dtype=torch.float32)

    out = finish_step_gpu(
        state, contacts, support, init_box, goal, goal_on_floor,
        env_index, clip_len, lifted, zeros_i, zeros_i, zeros_i,
        ref_z=ref_z, ref_r22=ref_r22,
        ref_ankle_z=ref_az, act_ankle_z=act_az, swing_z_term_m=0.14,
    )
    fallen = out[9]
    assert bool(fallen[0].item()) is True
    assert bool(fallen[1].item()) is False


def test_scheme_a_cli_and_value_max(tmp_path):
    from carrywm.model import DT
    from carrywm.train import GAMMA
    from carrywm.train_v7 import args_from_cli
    from carrywm.v6 import v6_value_max

    base_args = [
        "--sim-root",
        str(tmp_path),
        "--motion-dir",
        str(tmp_path),
        "--output-dir",
        str(tmp_path / "run"),
        "--device",
        "cuda:0",
        "--ultra",
    ]
    parsed = args_from_cli([
        *base_args,
        "--ankle-pos-weight", "1.0",
        "--swing-z-penalty-weight", "4.0",
        "--swing-z-term-m", "0.14",
    ])
    expected_vmax = v6_value_max(parsed.balance_reward_weight) + DT * 1.0 / (1.0 - GAMMA)
    assert parsed.ankle_pos_weight == pytest.approx(1.0)
    assert parsed.swing_z_penalty_weight == pytest.approx(4.0)
    assert parsed.swing_z_term_m == pytest.approx(0.14)
    assert parsed.critic_value_max == pytest.approx(expected_vmax)

    with pytest.raises(ValueError, match="nonnegative"):
        args_from_cli([*base_args, "--swing-z-term-m", "-0.1"])


def test_solid_tables_xml_bitmasks():
    sim_root = _find_sim_root()
    if sim_root is None:
        pytest.skip("OmniContact_sim2sim assets not found")

    from carrywm.sim import _scene

    m = _scene(sim_root, (0.10, 0.10, 0.10), headless=True, solid_tables=True)
    d = mj.MjData(m)
    floor_id = int(mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "floor"))
    p1_id = int(mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "plane_1"))
    p2_id = int(mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "plane_2"))
    pil1_id = int(mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "plane_1_pillar"))
    pil2_id = int(mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "plane_2_pillar"))
    box_id = int(mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "box_geom"))
    assert min(floor_id, p1_id, p2_id, pil1_id, pil2_id, box_id) >= 0

    assert int(m.geom_contype[floor_id]) == 8
    assert int(m.geom_conaffinity[floor_id]) == 5
    for gid in (p1_id, p2_id, pil1_id, pil2_id):
        assert int(m.geom_contype[gid]) == 2
        assert int(m.geom_conaffinity[gid]) == 5

    # Floor and solid table pillars must never generate MuJoCo contacts with each other.
    d.mocap_pos[int(m.body("plane_1_holder").mocapid[0])] = np.array([2.0, 0.0, 0.50])
    d.mocap_pos[int(m.body("plane_2_holder").mocapid[0])] = np.array([3.5, 0.0, 0.50])
    d.qpos[:3] = np.array([0.0, 0.0, 0.79])
    bp = int(m.joint("box").qposadr[0])
    d.qpos[bp : bp + 3] = np.array([2.0, 0.0, 0.30])
    mj.mj_forward(m, d)
    pairs = {(min(int(c.geom1), int(c.geom2)), max(int(c.geom1), int(c.geom2))) for c in d.contact}
    for gid in (p1_id, p2_id, pil1_id, pil2_id):
        assert (min(floor_id, gid), max(floor_id, gid)) not in pairs
    # Box overlapping solid pillar should generate a contact with plane_1_pillar.
    assert (min(box_id, pil1_id), max(box_id, pil1_id)) in pairs

    # Robot base/foot placed overlapping plane_2_pillar should contact plane_2_pillar.
    d.qpos[:3] = np.array([3.5, 0.0, 0.30])
    mj.mj_forward(m, d)
    table_robot_hits = [
        c for c in d.contact
        if pil2_id in (int(c.geom1), int(c.geom2))
        and box_id not in (int(c.geom1), int(c.geom2))
        and floor_id not in (int(c.geom1), int(c.geom2))
    ]
    assert len(table_robot_hits) > 0


def test_two_layer_potential_field_consistency():
    from carrywm.obstacles_v8 import (
        exact_obb_clearance_2d,
        make_s_curve_obstacles_episode,
    )
    from carrywm.potential_field_v8 import PotentialField2D

    half = np.array([0.10, 0.10, 0.10], dtype=np.float64)
    ep, scene = make_s_curve_obstacles_episode(0, half, obs_h=0.65, solid_tables=True)
    assert len(scene.tables) == 2
    assert len(scene.boxes) == 2
    assert len(scene.cylinders) == 1
    assert all(pytest.approx(0.65) == 2.0 * b.half[2] for b in scene.boxes)
    assert all(pytest.approx(0.65) == 2.0 * c.half_height for c in scene.cylinders)

    t1_xy = np.asarray(ep["table1_pos"][:2], dtype=np.float64)
    t1_top = float(ep["table1_pos"][2])
    pillar_xy = np.asarray(scene.cylinders[0].center[:2], dtype=np.float64)

    # Low z (below table_top + 0.05): both solid tables and 0.65 m pillar block the OBB.
    assert exact_obb_clearance_2d(scene, t1_xy, 0.0, half[:2], include_tables=True, box_bottom_z=t1_top - 0.15) < 0.0
    assert exact_obb_clearance_2d(scene, pillar_xy, 0.0, half[:2], include_tables=True, box_bottom_z=t1_top - 0.15) < 0.0

    # High z (lifted above table_top + 0.05): table is ignored for box clearance,
    # but the 0.65 m transit pillar/walls STILL block both lower body and box.
    assert exact_obb_clearance_2d(scene, t1_xy, 0.0, half[:2], include_tables=True, box_bottom_z=t1_top + 0.12) > 0.0
    assert exact_obb_clearance_2d(scene, pillar_xy, 0.0, half[:2], include_tables=True, box_bottom_z=t1_top + 0.12) < 0.0

    pf = PotentialField2D(scene, np.asarray(ep["goal_pos"][:2], dtype=np.float64))
    pts = np.stack([t1_xy, pillar_xy], axis=0)
    sdf_body, _ = pf.query_repulsion(pts, include_tables=True)
    sdf_box, _ = pf.query_repulsion(pts, include_tables=False)
    assert float(sdf_body[0]) < 0.0 and float(sdf_body[1]) < 0.0
    assert float(sdf_box[0]) > 0.0 and float(sdf_box[1]) < 0.0


def test_solid_table_cfgen_scenes_and_fused():
    sim_root = _find_sim_root()
    if sim_root is None:
        pytest.skip("OmniContact_sim2sim assets not found")

    import math
    from carrywm.obstacles_v8 import (
        add_solid_tables_to_scene,
        make_s_curve_obstacles_episode,
        make_s_curve_stepover_combo_episode,
    )
    from carrywm.sim import _scene

    half = np.array([0.10, 0.10, 0.10], dtype=np.float64)
    ep_hurdle, sc_hurdle = make_cat_hurdle_episode(0, half, variant="hurdle1", hurdle_x=1.65, z1=0.55, z2=0.55)
    sc_hurdle = add_solid_tables_to_scene(ep_hurdle, sc_hurdle)
    ep_sobs, sc_sobs = make_s_curve_obstacles_episode(0, half, obs_h=0.65, z1=0.55, z2=0.55, solid_tables=True)
    ep_combo, sc_combo = make_s_curve_stepover_combo_episode(0, half, obs_h=0.65, z1=0.55, z2=0.55, solid_tables=True)

    m = _scene(sim_root, (0.10, 0.10, 0.10), headless=True, solid_tables=True)
    d = mj.MjData(m)
    bp = int(m.joint("box").qposadr[0])
    box_id = int(m.geom("box_geom").id)
    floor_id = int(mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "floor"))
    table_ids = [int(m.body(f"plane_{j}_holder").mocapid[0]) for j in (1, 2)]
    table_geoms = {int(m.geom(n).id) for n in ("plane_1", "plane_1_pillar", "plane_2", "plane_2_pillar")}

    for ep, scene in ((ep_hurdle, sc_hurdle), (ep_sobs, sc_sobs), (ep_combo, sc_combo)):
        root7 = np.array(ep["root_pos"] + ep["root_quat"], dtype=np.float32)
        box7 = np.array(ep["init_pos"] + ep["init_quat"], dtype=np.float32)
        goal = np.asarray(ep["goal_pos"], dtype=np.float32)
        frames, phase, diag = generate_v8_avoid_clip(sim_root, root7, box7, half, goal, scene, mode="coupled")
        assert diag["reached_goal"] is True
        if scene.boxes or scene.cylinders:
            assert float(diag["ref_min_box_clearance_m"]) >= 0.01
        else:
            assert math.isfinite(float(diag["ref_min_box_clearance_m"])) or float(diag["ref_min_box_clearance_m"]) >= 0.01
        assert float(diag["ref_min_body_clearance_m"]) >= 0.04
        if "ref_min_leg_box_clearance_m" in diag:
            assert float(diag["ref_min_leg_box_clearance_m"]) >= 0.01
        if "ref_min_foot_hurdle_clearance_m" in diag:
            assert float(diag["ref_min_foot_hurdle_clearance_m"]) >= 0.03
        mask = valid_start_mask(sim_root, frames, half, "cfgen", phase)
        grasp = (frames[:, 37:39] > 0.5).all(axis=1)
        assert grasp.any()
        assert float(mask[grasp].mean()) >= 0.85

        d.mocap_pos[table_ids] = np.stack((ep["table1_pos"], ep["table2_pos"]), axis=0)
        min_tbl_dist = np.inf
        for f in frames[::4]:
            d.qpos[:3] = f[97:100]
            d.qpos[3:7] = f[100:104]
            d.qpos[7:36] = f[39:68]
            d.qpos[bp : bp + 7] = f[104:111]
            mj.mj_forward(m, d)
            for c in d.contact:
                g1, g2 = int(c.geom1), int(c.geom2)
                if (g1 in table_geoms and g2 not in table_geoms and g2 not in (box_id, floor_id)) or (
                    g2 in table_geoms and g1 not in table_geoms and g1 not in (box_id, floor_id)
                ):
                    min_tbl_dist = min(min_tbl_dist, float(c.dist))
        assert float(min_tbl_dist) >= -0.018


def test_solid_tables_cli_parsing(tmp_path):
    from carrywm.train_v7 import args_from_cli

    base_args = [
        "--sim-root",
        str(tmp_path),
        "--motion-dir",
        str(tmp_path),
        "--output-dir",
        str(tmp_path / "run"),
        "--device",
        "cuda:0",
        "--ultra",
    ]
    assert args_from_cli(base_args).solid_tables is False
    assert args_from_cli([*base_args, "--solid-tables"]).solid_tables is True
    assert args_from_cli([*base_args, "--no-solid-tables"]).solid_tables is False


def test_solid_table_high_pickup_no_wrist_hit_and_steady_lift():
    sim_root = _find_sim_root()
    if sim_root is None:
        pytest.skip("OmniContact_sim2sim assets not found")

    from carrywm.obstacles_v8 import add_solid_tables_to_scene
    from carrywm.sim import _scene

    half = np.array([0.10, 0.10, 0.10], dtype=np.float64)
    ep, scene = make_cat_hurdle_episode(0, half, variant="hurdle1", hurdle_x=1.65, z1=0.69, z2=0.69)
    scene = add_solid_tables_to_scene(ep, scene)
    root7 = np.array(ep["root_pos"] + ep["root_quat"], dtype=np.float32)
    box7 = np.array(ep["init_pos"] + ep["init_quat"], dtype=np.float32)
    goal = np.asarray(ep["goal_pos"], dtype=np.float32)

    frames, phase, diag = generate_v8_avoid_clip(sim_root, root7, box7, half, goal, scene, mode="coupled")
    assert diag["reached_goal"] is True

    m = _scene(sim_root, (0.10, 0.10, 0.10), headless=True, solid_tables=True)
    d = mj.MjData(m)
    bp = int(m.joint("box").qposadr[0])
    box_id = int(m.geom("box_geom").id)
    floor_id = int(mj.mj_name2id(m, mj.mjtObj.mjOBJ_GEOM, "floor"))
    table_ids = [int(m.body(f"plane_{j}_holder").mocapid[0]) for j in (1, 2)]
    table_geoms = {int(m.geom(n).id) for n in ("plane_1", "plane_1_pillar", "plane_2", "plane_2_pillar")}
    d.mocap_pos[table_ids] = np.stack((ep["table1_pos"], ep["table2_pos"]), axis=0)

    min_tbl_dist = np.inf
    for f in frames[::2]:
        d.qpos[:3], d.qpos[3:7], d.qpos[7:36], d.qpos[bp : bp + 7] = f[97:100], f[100:104], f[39:68], f[104:111]
        mj.mj_forward(m, d)
        for c in d.contact:
            g1, g2 = int(c.geom1), int(c.geom2)
            if (g1 in table_geoms and g2 not in table_geoms and g2 not in (box_id, floor_id)) or (
                g2 in table_geoms and g1 not in table_geoms and g1 not in (box_id, floor_id)
            ):
                min_tbl_dist = min(min_tbl_dist, float(c.dist))
    assert float(min_tbl_dist) >= -0.008

    # Phase 21 must start with >= 10 stationary dwell frames, followed by pure vertical lift-off, then ~0.83 m carry.
    p21_idx = np.flatnonzero(phase == 21)
    assert len(p21_idx) >= 40
    obj_p0 = frames[p21_idx[0], 104:107]
    obj_p21 = frames[p21_idx, 104:107]
    dwell_disp = np.linalg.norm(obj_p21 - obj_p0[None, :], axis=1)
    assert int(np.sum(dwell_disp < 0.005)) >= 10

    dz = obj_p21[:, 2] - obj_p0[2]
    dxy = np.linalg.norm(obj_p21[:, :2] - obj_p0[None, :2], axis=1)
    vert_idx = np.flatnonzero(dxy < 0.015)
    assert float(dz[vert_idx].max()) >= 0.07

    p23_idx = np.flatnonzero(phase == 23)
    assert 0.80 <= float(frames[p23_idx[0], 106]) <= 0.86
    assert int((phase == 25).sum()) >= 135

    mask = valid_start_mask(sim_root, frames, half, "cfgen", phase)
    grasp = (frames[:, 37:39] > 0.5).all(axis=1)
    assert grasp.any() and float(mask[grasp].mean()) >= 0.90


def test_place_hold_steps_requires_standing_hold():
    pytest.importorskip("mujoco_warp")
    import torch
    from carrywm.warp_sim import finish_step_gpu

    state = torch.zeros((1, 84), dtype=torch.float32)
    state[0, 2] = 0.78
    state[0, 3] = 1.0  # upright identity quat wxyz
    state[0, 71:74] = torch.tensor([1.0, 0.0, 0.70], dtype=torch.float32)
    contacts = torch.zeros((1, 6), dtype=torch.float32)
    support = torch.tensor([[False, True, False]], dtype=torch.bool)
    initial_box = torch.tensor([[0.0, 0.0, 0.70]], dtype=torch.float32)
    goal = torch.tensor([[1.0, 0.0, 0.70]], dtype=torch.float32)
    goal_on_floor = torch.tensor([False], dtype=torch.bool)
    clip_len = torch.tensor([200], dtype=torch.long)
    lifted = torch.tensor([True], dtype=torch.bool)
    zeros_i = torch.tensor([0], dtype=torch.long)
    ref_z = torch.tensor([0.78], dtype=torch.float32)
    ref_r22 = torch.tensor([1.0], dtype=torch.float32)

    # Mid-clip at stable_steps=5 should NOT terminate early when place_hold_steps=100.
    _, _, _, _, next_stable, done, success, _, _, fallen, _ = finish_step_gpu(
        state, contacts, support, initial_box, goal, goal_on_floor,
        torch.tensor([120]), clip_len, lifted, zeros_i, zeros_i, torch.tensor([5]),
        ref_z=ref_z, ref_r22=ref_r22, place_hold_steps=100,
    )
    assert int(next_stable[0]) == 6
    assert bool(success[0]) is False and bool(done[0]) is False and bool(fallen[0]) is False

    # Holding 100 steps mid-clip triggers success=True.
    _, _, _, _, next_stable, done, success, _, _, fallen, _ = finish_step_gpu(
        state, contacts, support, initial_box, goal, goal_on_floor,
        torch.tensor([120]), clip_len, lifted, zeros_i, zeros_i, torch.tensor([99]),
        ref_z=ref_z, ref_r22=ref_r22, place_hold_steps=100,
    )
    assert int(next_stable[0]) == 100
    assert bool(success[0]) is True and bool(done[0]) is True

    # At clip end (next_index == clip_len - 1), supported_goal with >= 5 stable steps still succeeds.
    _, _, _, _, _, done, success, _, timeout, _, _ = finish_step_gpu(
        state, contacts, support, initial_box, goal, goal_on_floor,
        torch.tensor([198]), clip_len, lifted, zeros_i, zeros_i, torch.tensor([5]),
        ref_z=ref_z, ref_r22=ref_r22, place_hold_steps=100,
    )
    assert bool(success[0]) is True and bool(done[0]) is True and bool(timeout[0]) is False

    # Falling during post-release hold immediately flags fallen=True & done=True.
    bad_state = state.clone()
    bad_state[0, 2] = 0.20
    _, _, _, _, _, done, success, _, _, fallen, _ = finish_step_gpu(
        bad_state, contacts, support, initial_box, goal, goal_on_floor,
        torch.tensor([120]), clip_len, lifted, zeros_i, zeros_i, torch.tensor([20]),
        ref_z=ref_z, ref_r22=ref_r22, place_hold_steps=100,
    )
    assert bool(fallen[0]) is True and bool(done[0]) is True and bool(success[0]) is False
