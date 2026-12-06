"""50 Hz CPU MuJoCo collection with a free box and the official CF-Gen planner."""
import copy
from functools import lru_cache
from itertools import product
from pathlib import Path
import sys
import tempfile
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import yaml

from .stages_v7 import NoStageStart, ReturnSamplerCfg, STAGES, StageSampler
from .data import OFFSETS, LAB2MJ, MJ2LAB, LINKS, generate_clip, load_demo, split_paths


DEFAULT_CFGEN_GOAL_NOISE_STD_M = 0.005
FALL_MIN_HEIGHT_M = 0.15
FALL_HEIGHT_ERR_M = 0.30
FALL_TILT_ERR = 0.60


def validate_box_dr(box_mass_scale_range=(1.0, 1.0), box_friction_range=None):
    """Validate light box mass-scale and friction domain randomization bounds."""
    if len(box_mass_scale_range) != 2:
        raise ValueError("box_mass_scale_range must have two endpoints (min, max)")
    m_lo, m_hi = float(box_mass_scale_range[0]), float(box_mass_scale_range[1])
    if not (np.isfinite(m_lo) and np.isfinite(m_hi)) or m_lo <= 0.0 or m_lo > m_hi:
        raise ValueError(f"Invalid box_mass_scale_range {(m_lo, m_hi)!r}")
    if box_friction_range is None:
        return (m_lo, m_hi), None
    if len(box_friction_range) != 2:
        raise ValueError("box_friction_range must have two endpoints (min, max)")
    f_lo, f_hi = float(box_friction_range[0]), float(box_friction_range[1])
    if not (np.isfinite(f_lo) and np.isfinite(f_hi)) or f_lo <= 0.0 or f_lo > f_hi:
        raise ValueError(f"Invalid box_friction_range {(f_lo, f_hi)!r}")
    return (m_lo, m_hi), (f_lo, f_hi)


def _matrix(quat):
    # MuJoCo and the motion archives use scalar-first quaternions.
    quat = np.asarray(quat)
    w,x,y,z = np.moveaxis(quat/np.linalg.norm(quat, axis=-1, keepdims=True), -1, 0)
    values = (1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
              2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
              2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y))
    return np.stack(values,axis=-1).reshape(*quat.shape[:-1],3,3)


def apply_solid_tables_xml(xml: ET.ElementTree) -> None:
    """Patch MJCF XML in-memory to make pickup/place tables floor-reaching solid obstacles collidable with G1."""
    floor = xml.find(".//geom[@name='floor']")
    if floor is not None:
        # Floor collides with G1 (1/1) and box_geom (4/3), skipping tables (2/5).
        floor.set("contype", "8")
        floor.set("conaffinity", "5")
    table_def = xml.find(".//default[@class='table_plane']/geom")
    if table_def is not None:
        # Tables collide with G1 (1/1) and box_geom (4/3), skipping floor (8/5).
        table_def.set("contype", "2")
        table_def.set("conaffinity", "5")
    pillar_specs = (
        ("plane_1_holder", "plane_1_pillar", "0.55 0.14 0.14 1"),
        ("plane_2_holder", "plane_2_pillar", "0.14 0.55 0.14 1"),
    )
    for holder_name, geom_name, rgba in pillar_specs:
        holder = xml.find(f".//body[@name='{holder_name}']")
        if holder is not None and holder.find(f"./geom[@name='{geom_name}']") is None:
            ET.SubElement(
                holder,
                "geom",
                {
                    "name": geom_name,
                    "type": "box",
                    "pos": "0 0 -0.45",
                    "size": "0.20 0.20 0.44",
                    "friction": "1.0 0.02 0.001",
                    "contype": "2",
                    "conaffinity": "5",
                    "rgba": rgba,
                },
            )


@lru_cache(maxsize=4)
def _compile_scene(root, half, headless=False, solid_tables=False):
    """Compile actual collision geometry, broadphase, mass and inertia per size."""
    scene = Path(root).resolve() / "g1_description" / "omnicontact_carry_box.xml"
    xml = ET.parse(scene)
    size = " ".join(str(v) for v in half)
    for name in ("box_geom", "ghost_box_geom"):
        xml.find(f".//geom[@name='{name}']").set("size", size)
    if solid_tables:
        apply_solid_tables_xml(xml)
    if headless:
        # The reference bodies and ghost G1 are visual overlays with no contacts.
        world = xml.find("worldbody")
        xml.getroot().remove(xml.find("include[@file='g1_ghost.xml']"))
        for body in list(world.findall("body")):
            if body.get("name").startswith(("ghost_", "ref_")):
                world.remove(body)
    i = xml.find(".//body[@name='box']/inertial")
    x, y, z = np.asarray(half) * 2
    inertia = float(i.get("mass")) / 12 * np.asarray([y*y+z*z, x*x+z*z, x*x+y*y])
    i.set("diaginertia", " ".join(str(v) for v in inertia))
    with tempfile.TemporaryDirectory(prefix="carry-scene-") as tmp:
        work = Path(tmp)
        for asset in scene.parent.iterdir():
            if asset != scene:
                (work / asset.name).symlink_to(asset)
        xml.write(work / scene.name, encoding="utf-8")
        model = mj.MjModel.from_xml_path(str(work / scene.name))
    model.opt.timestep = .005
    if model.nu != 29 or not np.array_equal(model.jnt_qposadr[model.actuator_trnid[:, 0]], np.arange(7,36)):
        raise ValueError("Scene actuator order differs from the released G1 29-DoF carry scene")
    return model


@lru_cache(maxsize=4)
def _scene(root, half, headless=False, solid_tables=False):
    """Return a cached MjModel for the given box half-extents via fast base-model scaling."""
    root = Path(root).resolve()
    half_tup = tuple(float(v) for v in half)
    base_half = (0.15, 0.15, 0.15)
    if half_tup == base_half:
        return _compile_scene(root, base_half, headless=headless, solid_tables=solid_tables)
    base = _compile_scene(root, base_half, headless=headless, solid_tables=solid_tables)
    model = copy.copy(base)
    half_arr = np.asarray(half_tup, dtype=np.float64)
    x, y, z = 2.0 * half_arr
    inertia_unit = np.array([y * y + z * z, x * x + z * z, x * x + y * y], dtype=np.float64) / 12.0

    def _resize_box(geom_name, body_name, *, update_mass):
        gid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, geom_name)
        bid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_BODY, body_name)
        if gid < 0 or bid < 0:
            return
        model.geom_size[gid] = half_arr
        model.geom_aabb[gid, :3] = 0.0
        model.geom_aabb[gid, 3:] = half_arr
        model.geom_rbound[gid] = float(np.linalg.norm(half_arr))
        bvh_adr = int(model.body_bvhadr[bid])
        bvh_num = int(model.body_bvhnum[bid])
        if bvh_num > 0:
            model.bvh_aabb[bvh_adr : bvh_adr + bvh_num, :3] = 0.0
            model.bvh_aabb[bvh_adr : bvh_adr + bvh_num, 3:] = half_arr
        if update_mass:
            mass = 1000.0 * (x * y * z)
            model.body_mass[bid] = mass
            model.body_subtreemass[bid] = mass
        model.body_inertia[bid] = model.body_mass[bid] * inertia_unit

    _resize_box("box_geom", "box", update_mass=False)
    if not headless:
        _resize_box("ghost_box_geom", "ghost_box", update_mass=True)
    mj.mj_setConst(model, mj.MjData(model))
    model.stat.extent = base.stat.extent
    return model


@lru_cache(maxsize=2)
def _generator(root):
    sys.path.insert(0, str(root))
    from policy.omnicontact.CFgen_meta2_carrybox import CfGenCarryBox
    return CfGenCarryBox()


@lru_cache(maxsize=2)
def _teacher(root):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = opts.inter_op_num_threads = 1
    path = root / "policy/omnicontact/model/omnicontact_mlp.onnx"
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def _valid_recovery_grasp(root, frames, half, phase):
    """Evaluate the full-clip admission rule at the first held grasp (bilateral or unilateral)."""
    from .geometry_v7 import valid_start_mask

    grasp = np.flatnonzero((frames[:, 37:39] > .5).any(axis=1))
    if not len(grasp):
        return False
    index = int(grasp[0])
    if phase is None:
        return bool(valid_start_mask(root, frames[index:index + 1], half, "recovery")[0])

    phase = np.asarray(phase).ravel()
    # Keep the original face-selection frame, and the foot anchor for a planted
    # phase. All remaining checks use only the state at the tested frame.
    rows = [0, index]
    if phase[index] in (21, 24):
        rows.append(np.flatnonzero(phase == phase[index])[0])
    rows = np.unique(rows)  # both anchors are at or before the first grasp
    return bool(valid_start_mask(root, frames[rows], half, "recovery", phase[rows])[-1])


def _v7_recovery_plan(sim_root, root, box, half, goal):
    from .recovery_fk_v7 import generate_recovery_clip

    try:
        frames, phase = generate_recovery_clip(sim_root, root, box, half, goal)
        if _valid_recovery_grasp(sim_root, frames, half, phase):
            return frames, phase
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        pass
    return None


class CarryEnv:
    """One physical simulator. step() never resets or replaces the target clip."""

    def __init__(self, sim_root, motion_dir, seed=42, split="train", cfgen_ratio=.1,
                 cfgen_goal_noise_std_m=None, v7=False, *, motion_split=None, cfgen_pool=None,
                 reset_sampling="failure", return_sampler_cfg=None, return_num_envs=1,
                 return_max_step_reward=1.0, return_device="cpu",
                 box_mass_scale_range=(1.0, 1.0), box_friction_range=None,
                 solid_tables=False, place_hold_steps=5):
        self.solid_tables = bool(solid_tables)
        self.place_hold_steps = int(place_hold_steps)
        if self.place_hold_steps < 5:
            raise ValueError("place_hold_steps must be at least 5")
        if not 0 <= cfgen_ratio <= 1:
            raise ValueError("cfgen_ratio must be a probability")
        if cfgen_goal_noise_std_m is None:
            cfgen_goal_noise_std_m = 0. if v7 else DEFAULT_CFGEN_GOAL_NOISE_STD_M
        if not np.isfinite(cfgen_goal_noise_std_m) or cfgen_goal_noise_std_m < 0:
            raise ValueError("CF-Gen goal noise standard deviation must be finite and nonnegative")
        self.box_mass_scale_range, self.box_friction_range = validate_box_dr(
            box_mass_scale_range, box_friction_range
        )
        self.split, self.cfgen_ratio = split, cfgen_ratio
        self._has_box_dr = (self.split == "train") and (
            self.box_mass_scale_range != (1.0, 1.0) or self.box_friction_range is not None
        )
        self._box_friction_dr = (self.split == "train") and (self.box_friction_range is not None)
        self._warp_owned = False
        self.box_mass_scale = 1.0
        self.box_friction = None
        self.v7 = v7
        self.stage_sampler = (
            StageSampler(
                sampling_mode=reset_sampling,
                return_cfg=return_sampler_cfg,
                num_envs=return_num_envs,
                max_step_reward=return_max_step_reward,
                device=return_device,
            )
            if v7 and split == "train"
            else None
        )
        self.cfgen_goal_noise_std_m = cfgen_goal_noise_std_m
        self.root = Path(sim_root).resolve()
        self.motion_split = motion_split or split
        self.paths = split_paths(motion_dir, self.motion_split) if motion_dir is not None else ()
        self.cfgen_pool = tuple(cfgen_pool) if cfgen_pool is not None else None
        if not self.paths and self.cfgen_pool is None:
            raise ValueError("Provide motion_dir or cfgen_pool")
        if cfgen_ratio < 1.0 and not self.paths:
            raise ValueError("cfgen_ratio < 1 requires motion_dir clips")
        self.bench_type = None
        self.rng = np.random.default_rng(seed)
        self.cfg = yaml.safe_load((self.root / "policy/omnicontact/config/OmniContact.yaml").read_text())
        if not np.array_equal(self.cfg["lab2mj"], LAB2MJ):
            raise ValueError("Upstream action permutation no longer matches the carry data layout")
        self.default, self.scale, self.kp, self.kd, self.limit = [
            np.array(self.cfg[k])[LAB2MJ] for k in ("default_angles_lab", "action_scale_lab",
                                                     "kp_lab", "kd_lab", "tau_limit_lab")]
        self.pending_recovery = False
        self.episode = 0
        self.recovery_rejected = 0
        self._done = True

    def _bind_scene(self, half):
        model = _scene(self.root, tuple(half), solid_tables=self.solid_tables)
        if self._has_box_dr:
            model = copy.copy(model)
            for field in (
                "body_mass", "body_subtreemass", "body_inertia",
                "body_invweight0", "dof_invweight0", "geom_friction", "geom_priority",
            ):
                setattr(model, field, getattr(model, field).copy())
            if self._box_friction_dr:
                gid = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "box_geom")
                model.geom_priority[gid] = 1
        self._set_scene(model, mj.MjData(model), half)

    def _set_scene(self, model, data, half):
        self.m, self.d = model, data
        self.half = np.asarray(half, dtype=float)
        self.bp = int(self.m.joint("box").qposadr[0])
        self.bv = int(self.m.joint("box").dofadr[0])
        self._box_body_id = int(self.m.body("box").id)
        self.box_geom = self.m.geom("box_geom").id
        self._base_box_mass = float(self.m.body_mass[self._box_body_id])
        self._base_box_inertia = self.m.body_inertia[self._box_body_id].copy()
        self._base_box_invweight0 = self.m.body_invweight0[self._box_body_id].copy()
        self._base_box_dof_invweight0 = self.m.dof_invweight0[self.bv:self.bv + 6].copy()
        self._base_box_friction = self.m.geom_friction[self.box_geom].copy()
        self.floor_geom = self.m.geom("floor").id
        self.tables_geom = [self.m.geom(f"plane_{j}").id for j in (1, 2)]
        self.table_ids = [int(self.m.body(f"plane_{j}_holder").mocapid[0]) for j in (1,2)]
        self.body_ids = [self.m.body(n).id for n in (*LINKS, "mid360_link")]
        contact_bodies = ("left_ankle_roll_link", "right_ankle_roll_link",
                          "left_wrist_yaw_link", "right_wrist_yaw_link")
        self._limb = {self.m.body(n).id: j for j,n in enumerate(contact_bodies)}

    def _forward_reset(self):
        mj.mj_forward(self.m, self.d)

    def _load_scene(self, path):
        return load_demo(path, staged=True) if self.v7 else load_demo(path)

    def _generate_reference(self, scene):
        if self.v7:
            from .geometry_v7 import generate_v7_clip
            # Phase diagnostics reuse one scene/target for every requested start.
            key = (self.name, self.goal.tobytes())
            if self.split != "train" and getattr(self, "_last_plan_key", None) == key:
                return self._last_plan
            result = generate_v7_clip(self.root, scene.frames[0, 97:104], scene.frames[0, 104:111],
                                      self.half, self.goal)
            if self.split != "train":
                self._last_plan_key, self._last_plan = key, result
            return result
        return generate_clip(_generator(self.root), scene.frames[0,97:104],
                             scene.frames[0,104:111], self.half, self.goal)

    def _try_recovery(self):
        """Verify the solved IK actually places both fingertips on the requested faces."""
        root = self.d.qpos[:7].copy()
        box = self.d.qpos[self.bp:self.bp+7].copy()
        if self.v7:
            plan = _v7_recovery_plan(self.root, root, box, self.half, self.goal)
            if plan is None:
                return False
            self.clip, self.phase = plan
            return True
        gen = _generator(self.root)
        try:
            frames, phase = generate_clip(gen, root, box, self.half, self.goal)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            return False
        grasp = np.flatnonzero((frames[:, 37:39] > .5).any(axis=1))
        if not len(grasp):
            return False
        first = frames[grasp[0]]
        if (first[37:39] > .5).all():
            face, heading, _ = gen._get_target_face_info(box[:3], box[3:7], root[:3], self.half)
            targets = gen._grasp_targets(box[:3], face, heading)
            for i, name in enumerate(("lw_contact", "rw_contact")):
                palm = first[i*7:i*7+7]
                # IK uses the pad center; ref frames store the palm-link origin.
                offset = np.array([.1285, .012 if i == 0 else -.012, 0.])
                pad = palm[:3] + _matrix(palm[3:]) @ offset
                if np.linalg.norm(pad-targets[name]) > .05:
                    return False
        self.clip, self.phase = frames, phase
        return True

    def _sample_box_dr(self):
        if not self._has_box_dr:
            self.box_mass_scale = 1.0
            self.box_friction = None
            return
        m_lo, m_hi = self.box_mass_scale_range
        self.box_mass_scale = float(self.rng.uniform(m_lo, m_hi)) if m_hi > m_lo else m_lo
        if self.box_friction_range is not None:
            f_lo, f_hi = self.box_friction_range
            slide = float(self.rng.uniform(f_lo, f_hi)) if f_hi > f_lo else f_lo
            self.box_friction = (
                self._base_box_friction * (slide / self._base_box_friction[0])
            ).astype(np.float64)
        else:
            self.box_friction = None

    def _apply_cpu_box_dr(self):
        if not self._has_box_dr or self._warp_owned:
            return
        m_scale = float(self.box_mass_scale)
        bid = self._box_body_id
        self.m.body_mass[bid] = self._base_box_mass * m_scale
        self.m.body_subtreemass[bid] = self._base_box_mass * m_scale
        self.m.body_inertia[bid] = self._base_box_inertia * m_scale
        self.m.body_invweight0[bid] = self._base_box_invweight0 / m_scale
        self.m.dof_invweight0[self.bv:self.bv + 6] = self._base_box_dof_invweight0 / m_scale
        if self.box_friction is not None:
            self.m.geom_friction[self.box_geom] = self.box_friction

    def _load_main_episode(self, path, source, stage):
        self._clip_catalogue = None
        scene = self._load_scene(path)
        self._bind_scene(scene.half)
        self.source, self.name, self.bench_type = source, path.stem, None
        self.d.mocap_pos[self.table_ids] = scene.tables
        self.goal = scene.frames[-1, 104:107].copy()
        self.clip, self.phase = scene.frames, None
        self._teacher_ankles = scene.teacher_ankles if source == "npz" else None
        if source == "cfgen":
            # Use scene geometry and the requested goal. The demonstration's
            # future poses and contacts do not condition the generator.
            if self.split == "train":
                # Draw at zero scale too so the ablation preserves the scene RNG stream.
                noise = self.rng.normal(0, self.cfgen_goal_noise_std_m, 2)
                # Retain full footprint support on the target table.
                reach = np.maximum(self.m.geom_size[self.tables_geom[1],:2] - np.linalg.norm(self.half[:2]), 0)
                center = scene.tables[1,:2]
                self.goal[:2] = np.clip(self.goal[:2] + noise, center-reach, center+reach)
            self.clip, self.phase = self._generate_reference(scene)
        self.index = 0
        twists = scene.twists if source == "npz" else np.zeros_like(scene.twists)
        self.start_stage = "approach"
        if self.stage_sampler is not None:
            catalogue = self.stage_sampler.catalogue(self.root, self.clip, self.half, source, self.phase,
                                                    scene.tables, self.m.geom_size[self.tables_geom])
            self._clip_catalogue = catalogue
            self.index = self.stage_sampler.choose(catalogue, source, self.rng, stage)
            self.start_stage = STAGES[catalogue.labels[self.index]]
            if source == "npz":
                twists = scene.frame_twists[self.index]
            elif self.index:
                twists = catalogue.twists[self.index]
        self._set_main_pose(self.clip[self.index], twists)

    def _load_cfgen_pool_episode(self, entry, stage):
        self._clip_catalogue = None
        self._bind_scene(entry.half)
        self.source, self.name, self.bench_type = "cfgen", entry.label, entry.bench_type
        self.d.mocap_pos[self.table_ids] = entry.tables
        self.goal = entry.goal.copy()
        self.clip, self.phase = entry.frames, entry.phase
        self._teacher_ankles = None
        self.index = 0
        twists = np.zeros((4, 3), dtype=np.float32)
        self.start_stage = "approach"
        if self.stage_sampler is not None:
            catalogue = self.stage_sampler.catalogue(
                self.root, self.clip, self.half, "cfgen", self.phase,
                entry.tables, self.m.geom_size[self.tables_geom],
                precomputed_valid=entry.valid_mask,
            )
            self._clip_catalogue = catalogue
            self.index = self.stage_sampler.choose(catalogue, "cfgen", self.rng, stage)
            self.start_stage = STAGES[catalogue.labels[self.index]]
            if self.index:
                twists = catalogue.twists[self.index]
        self._set_main_pose(self.clip[self.index], twists)

    def _set_main_pose(self, f, twists):
        self.d.qpos[:7] = f[97:104]
        self.d.qpos[7:36] = f[39:68]
        self.d.qvel[:3] = twists[0]
        self.d.qvel[3:6] = _matrix(f[100:104]).T @ twists[1]
        self.d.qvel[6:35] = f[68:97]
        self.d.qpos[self.bp:self.bp+7] = f[104:111]
        self.d.qvel[self.bv:self.bv+3] = twists[2]
        self.d.qvel[self.bv+3:self.bv+6] = _matrix(f[107:111]).T @ twists[3]
        self._forward_reset()

    def _starts_holding(self):
        cat = getattr(self, "_clip_catalogue", None)
        if cat is not None and cat.starts_holding is not None:
            return bool(cat.starts_holding[self.index])
        # A held suffix needs a carry/drop history, but a box resting on either
        # support must earn its first lift in physical simulation.
        f = self.clip[self.index]
        if not (f[37:39] > .5).any():
            return False
        center = f[104:107]
        extent = np.abs(_matrix(f[107:111])) @ self.half
        bottom = center[2] - extent[2]
        if bottom <= .005:
            return False
        for table, geom in zip(self.table_ids, self.tables_geom):
            position = self.d.mocap_pos[table]
            size = self.m.geom_size[geom]
            overlaps = (abs(center[:2] - position[:2]) < extent[:2] + size[:2]).all()
            if overlaps and bottom <= position[2] + size[2] + .005:
                return False
        return True

    def reset(self, source=None, *, stage=None):
        if stage is not None and (self.stage_sampler is None or stage not in STAGES):
            raise ValueError("A V7 stage reset requires an active sampler and a known stage")
        self.start_stage = "approach"
        attempt = self.pending_recovery and source is None
        self.pending_recovery = False
        if attempt and self._try_recovery():
            self._clip_catalogue = None
            self._teacher_ankles = None
            self.source = "recovery"
            self.name = f"{self.name}/recovery"
            self.index = 0
        else:
            self._clip_gpu = None
            self.recovery_rejected += int(attempt)
            if source is None:
                source = "cfgen" if self.rng.random() < self.cfgen_ratio else "npz"
            if source not in {"npz", "cfgen"}:
                raise ValueError(f"Unknown reference source {source}")
            if source == "cfgen" and self.cfgen_pool is not None:
                pool = self.cfgen_pool
                idx = int(self.rng.integers(len(pool)))
                try:
                    self._load_cfgen_pool_episode(pool[idx], stage)
                except NoStageStart:
                    others = [j for j in range(len(pool)) if j != idx]
                    for j in self.rng.permutation(others):
                        try:
                            self._load_cfgen_pool_episode(pool[int(j)], stage)
                            break
                        except NoStageStart:
                            continue
                    else:
                        raise
            else:
                if not self.paths:
                    raise ValueError(f"No MoCap paths available for source {source!r}")
                path = self.paths[self.rng.integers(len(self.paths))]
                try:
                    self._load_main_episode(path, source, stage)
                except NoStageStart:
                    # Keep reference source/ratio intact if a scene has no eligible frame.
                    others = [candidate for candidate in self.paths if candidate != path]
                    for i in self.rng.permutation(len(others)):
                        try:
                            self._load_main_episode(others[int(i)], source, stage)
                            break
                        except NoStageStart:
                            continue
                    else:
                        raise
            self._sample_box_dr()
            if not self._warp_owned and self._has_box_dr:
                self._apply_cpu_box_dr()
                self._forward_reset()
            self.episode += 1
        self.start_index = self.index
        box_mass = np.array([self._base_box_mass * self.box_mass_scale], dtype=np.float32)
        box_inertia = (self._base_box_inertia * self.box_mass_scale).astype(np.float32)
        box_friction = (
            np.asarray(self.box_friction, dtype=np.float32)
            if self.box_friction is not None
            else np.asarray(self._base_box_friction, dtype=np.float32)
        )
        self.context = np.concatenate((self.half, box_mass, box_inertia, box_friction,
                                       self.d.mocap_pos[self.table_ids].ravel())).astype(np.float32)
        self._done = False
        self._lifted = self._starts_holding() if self.v7 else False
        self.started_holding = self._lifted
        self._lost_steps = self._stable_steps = 0
        self._carried_steps = 2 if self._lifted else 0
        # For a deferred ordinary frame-zero reset the new box pose is still in the
        # reference. Recovery at frame zero retains the current physical box.
        deferred = getattr(self, "_defer_main_pose", False) and self.source != "recovery"
        self._initial_box = (self.clip[0, 104:107] if self.start_index or deferred else self.state[71:74]).copy()
        self._teacher_hist = np.zeros((5,141), np.float32)
        self.last_action = np.zeros(29, np.float32)
        if not getattr(self, "v7", False):
            self._update_teacher_history()

    @property
    def state(self):
        return np.concatenate((self.d.qpos[:36], self.d.qvel[:35], self.d.qpos[self.bp:self.bp+7],
                               self.d.qvel[self.bv:self.bv+6])).astype(np.float32)

    def _contact(self):
        force = np.zeros((6,3))
        grounded = on_target = other_support = False
        wrench = np.empty(6)
        for ci, con in enumerate(self.d.contact):
            g1, g2 = int(con.geom1), int(con.geom2)
            mj.mj_contactForce(self.m, self.d, ci, wrench)
            normal = max(wrench[0], 0.)
            if normal <= 0.:
                continue
            world_force = np.asarray(con.frame).reshape(3,3).T @ wrench[:3]
            for sign, geom in ((-1,g1), (1,g2)):
                limb = self._limb.get(self.m.geom_bodyid[geom])
                if limb in (0,1):
                    force[4+limb] += sign * world_force
            if self.box_geom in (g1, g2):
                g = g2 if g1 == self.box_geom else g1
                grounded |= g == self.floor_geom
                on_target |= g == self.tables_geom[1]
                other_support |= g == self.tables_geom[0]
                idx = self._limb.get(self.m.geom_bodyid[g])
                if idx is not None:
                    force[idx] += world_force if g == g2 else -world_force
        labels = np.linalg.norm(force, axis=1) > [0,0,5,5,1,1]
        return labels.astype(np.float32), grounded, on_target, other_support

    def _update_teacher_history(self):
        s = self.state
        ids = self.body_ids
        pos = self.d.xpos[ids]
        torso = self.d.xmat[ids[2]].reshape(3,3)
        yaw = np.arctan2(torso[1,0],torso[0,0])
        c, sn = np.cos(yaw), np.sin(yaw)
        self.heading = np.array([[c,-sn,0],[sn,c,0],[0,0,1]])
        ee = (pos[[0,1,3,4,5]] - pos[2]) @ torso
        boxpos = (s[71:74] - pos[2]) @ self.heading
        boxrot = _matrix(s[74:78])
        corners = np.asarray(list(product([1,-1],repeat=3))) * self.half
        corners = ((corners @ boxrot.T + s[71:74])-pos[2]) @ self.heading
        boxpos *= min(1.,4./max(np.linalg.norm(boxpos),1e-7))
        corners *= np.minimum(1.,4./np.maximum(np.linalg.norm(corners,axis=-1,keepdims=True),1e-7))
        frame = np.concatenate((ee.ravel(),s[39:42],-_matrix(s[3:7])[2],(s[7:36]-self.default)[MJ2LAB],
                                s[42:71][MJ2LAB],self.last_action[MJ2LAB],boxpos,
                                (self.heading.T @ boxrot)[:,:2].ravel(),corners.ravel()))
        self._teacher_hist[:-1] = self._teacher_hist[1:].copy()
        self._teacher_hist[-1] = frame

    def teacher_action(self):
        """Original ONNX MLP, driven by the executed observation history."""
        sess = _teacher(self.root)
        raw = raw_window(self.clip, self.index)
        targets = raw[:,:35].reshape(11,5,7).copy()
        if self._teacher_ankles is not None:
            times = np.minimum(self.index+OFFSETS, len(self.clip)-1)
            targets[:, 3:5] = self._teacher_ankles[times]
        p = (targets[:,:,:3] - self.d.xpos[self.body_ids[2]]) @ self.heading
        R = _matrix(targets[:,:,3:].reshape(-1,4)).reshape(11,5,3,3)
        r6 = (self.heading.T @ R)[:,:,:,:2].reshape(11,5,6)
        track = np.concatenate((p,r6),axis=-1).ravel()
        bounds = (0,15,18,21,50,79,108,111,117,141)
        hist = [self._teacher_hist[:,a:b].ravel() for a,b in zip(bounds,bounds[1:])]
        x = np.concatenate((track,raw[:,35:39].ravel(),*hist)).astype(np.float32)[None]
        inputs = sess.get_inputs()
        feed = {inputs[0].name:x}
        if len(inputs) > 1:
            feed[inputs[1].name] = np.zeros((1,1),np.float32)
        return sess.run(None,feed)[0].reshape(29)[LAB2MJ]

    def step(self, action):
        if self._done:
            raise RuntimeError("reset() required before the next action")
        action = np.asarray(action,dtype=np.float32).reshape(29)
        if not np.isfinite(action).all():
            raise ValueError("Non-finite executed action")
        target = self.default + self.scale*action
        for _ in range(4):
            tau = self.kp*(target-self.d.qpos[7:36]) - self.kd*self.d.qvel[6:35]
            self.d.ctrl[:] = np.clip(tau,-self.limit,self.limit)
            mj.mj_step(self.m,self.d)
        mj.mj_forward(self.m,self.d)
        return self._finish_step(action, self._contact())

    def _finish_step(self, action, contacts):
        self.last_action = action.copy()
        self.index = min(self.index+1,len(self.clip)-1)
        if not getattr(self, "v7", False):
            self._update_teacher_history()
        state = self.state
        labels, ground, dest, origin = contacts
        hand = labels[2:4].any()
        # A box on its original support before grasp is not a dropped box.
        displacement = state[71:74] - self._initial_box
        cleared_initial_pose = displacement[2] > .025 or np.linalg.norm(displacement[:2]) > .1
        held_free = hand and not (ground or dest or origin) and cleared_initial_pose
        self._carried_steps = self._carried_steps + 1 if held_free else 0
        self._lifted |= self._carried_steps >= 2
        self._lost_steps = self._lost_steps+1 if self._lifted and not hand else 0
        err = float(np.linalg.norm(state[71:74]-self.goal))
        speed = np.linalg.norm(state[78:81])
        stable = speed < .1 and np.linalg.norm(state[81:84]) < .2
        goal_bottom = self.goal[2] - np.abs(_matrix(self.clip[-1,107:111])[2]) @ self.half
        tabletop = self.d.mocap_pos[self.table_ids[1],2] + self.m.geom_size[self.tables_geom[1],2]
        on_goal_support = ground if abs(goal_bottom) < abs(goal_bottom-tabletop) else dest
        supported_goal = self._lifted and on_goal_support and err < .2 and stable and not hand
        self._stable_steps = self._stable_steps+1 if supported_goal else 0
        at_clip_end = self.index == len(self.clip) - 1
        success = (self._stable_steps >= self.place_hold_steps) or (
            at_clip_end and supported_goal and self._stable_steps >= 5
        )
        off_table = ground and displacement[2] < -.08 and not hand
        lost_grasp = self._lost_steps >= 3 and (ground or origin or dest)
        drop = bool((off_table or lost_grasp) and (err >= .2 or not on_goal_support) and stable)
        ref = self.clip[self.index]
        r22 = float(_matrix(state[3:7])[2, 2])
        ref_r22 = float(_matrix(ref[100:104])[2, 2])
        fallen = bool(
            state[2] < FALL_MIN_HEIGHT_M
            or abs(float(state[2]) - float(ref[99])) > FALL_HEIGHT_ERR_M
            or abs(r22 - ref_r22) > FALL_TILT_ERR
        )
        timeout = self.index == len(self.clip)-1 and not (fallen or drop or success)
        self._done = bool(drop or fallen or timeout or success)
        self.pending_recovery = drop and not fallen and self.source != "recovery"
        if self._done and getattr(self, "stage_sampler", None) is not None and self.split == "train":
            self.stage_sampler.finish(self.source, self.start_index, self.index, len(self.clip), success)
        info = dict(success=bool(success), drop=drop, timeout=timeout, fallen=fallen,
                    recovered=bool(success and self.source=="recovery"), goal_error=err,
                    box_error=float(np.linalg.norm(state[71:74]-self.clip[self.index,104:107])),
                    source=self.source, recovery_rejected=self.recovery_rejected,
                    grounded=bool(ground), supported=bool(ground or dest or origin), lifted=self._lifted)
        return state, labels, self._done, info
