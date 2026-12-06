"""Train CF-Track in a learned differentiable model of a MuJoCo carry scene."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, nullcontext
import fcntl
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import random
import time
import warnings

import numpy as np
import torch

from .data import split_paths
from .model import Actor, Critic, WorldModel, CarryGeometry, GOAL_DIM, BOX_GOAL_DIM, world_loss
from .replay import Replay, array
from .sim import CarryEnv, DEFAULT_CFGEN_GOAL_NOISE_STD_M


OFFSETS = (0, 1, 2, 3, 4, 8, 12, 16, 24, 32, 50)
WM_STEPS = 8
HORIZON = 32
ROLLOUT_CHUNK = 4
GAMMA = 0.99
LAMBDA = 0.95
DEFAULT_LR_FINAL_FRAC = 0.03
DEFAULT_LR_COSINE_FRAC = 250_000 / 320_000
# Per-channel proprioception/box observation noise scales matching CarryGeometry.observation (141-dim).
OBS_NOISE_BASE = (
    (0.01,) * 15   # ee_local_pos (5 x 3)
    + (0.15,) * 3  # root_ang_vel
    + (0.03,) * 3  # projected_gravity
    + (0.02,) * 29 # joint_pos
    + (0.30,) * 29 # joint_vel
    + (0.0,) * 29  # prev_action
    + (0.01,) * 3  # rel_box_pos
    + (0.02,) * 6  # rel_box_rot6d
    + (0.01,) * 24 # local_box_corners (8 x 3)
)


def args_from_cli(argv=None, *, configure=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sim-root", required=True, type=Path)
    p.add_argument("--motion-dir", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--resume", type=Path, help="Trusted local checkpoint written by this program")
    p.add_argument("--device", default="cuda")
    p.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    p.add_argument("--iterations", type=int, default=6000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--wm-batch-size", type=int, default=512)
    p.add_argument("--auto-batch", action="store_true")
    p.add_argument("--target-memory-fraction", type=float, default=.85)
    p.add_argument("--max-batch-size", type=int, default=4096)
    p.add_argument("--collect-steps", type=int, default=32)
    p.add_argument("--warmup-steps", type=int, default=512)
    p.add_argument("--wm-pretrain", type=int, default=64)
    p.add_argument("--warmup-teacher", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--teacher-probability", type=float, default=0.)
    p.add_argument("--cfgen-ratio", type=float, default=.1)
    p.add_argument("--action-noise", type=float, default=.1)
    p.add_argument("--capacity", type=int, default=65536)
    p.add_argument("--goal-mode",choices=("full","flow"),default="full",
                   help="Keep 49 original reference fields only for a constant-width ablation")
    p.add_argument("--encoder-width", type=int, default=2048)
    p.add_argument("--decoder-width", type=int, default=2048)
    p.add_argument("--wm-width", type=int, default=2048)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--optimizer", choices=("adam", "muon"), default="adam",
                   help="Parameter optimizer: Adam everywhere, or Muon on hidden Linear matrices + Adam elsewhere")
    p.add_argument("--muon-weight-decay", type=float, default=0.1,
                   help="Decoupled weight decay for Muon hidden matrices (PyTorch Muon default: 0.1)")
    p.add_argument("--actor-beta2", type=float, default=0.999,
                   help="Adam beta2 for Actor optimizer (SuperMimic Table A.5: 0.95)")
    p.add_argument("--actor-grad-clip-value", type=float, default=0.0,
                   help="Optional element-wise Actor gradient clip after norm clip (SuperMimic: 0.1)")
    p.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant",
                   help="Shared LR schedule across WM, actor, and critic")
    p.add_argument("--lr-final-frac", type=float, default=DEFAULT_LR_FINAL_FRAC,
                   help="Final LR multiplier after cosine decay (SuperMimic Table A.5: 0.03)")
    p.add_argument("--lr-cosine-frac", type=float, default=DEFAULT_LR_COSINE_FRAC,
                   help="Fraction of --iterations over which LR decays (250k / 320k = 0.78125)")
    p.add_argument("--lr-cosine-iters", type=int, default=None,
                   help="Optional explicit cosine decay length in iterations")
    p.add_argument("--drop-penalty", type=float, default=1.)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-episodes", type=int, default=1, help="per primary reference source")
    p.add_argument("--motion-split", choices=("train", "all"), default="train",
                   help="Partition of --motion-dir used for MoCap training clips")
    p.add_argument("--cfgen-train-pack", type=Path, default=None,
                   help="Optional offline official V7 CF-Gen training pack (.npz)")
    p.add_argument("--val-pack", type=Path, default=None,
                   help="Optional fixed offline official V7 CF-Gen validation pack (.npz)")
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--log-every", type=int, default=10)
    if configure is not None:
        configure(p)
    a = p.parse_args(argv)
    for key in ("iterations", "batch_size", "wm_batch_size", "max_batch_size",
                "collect_steps", "capacity", "encoder_width", "decoder_width",
                "wm_width", "save_every", "log_every", "eval_episodes"):
        if getattr(a, key) < 1:
            p.error(f"{key} must be positive")
    if not 0 < a.target_memory_fraction < 1:
        p.error("target-memory-fraction must be between zero and one")
    if not (0 <= a.cfgen_ratio <= 1 and 0 <= a.teacher_probability <= 1):
        p.error("sampling probabilities must be in [0, 1]")
    if a.warmup_steps < WM_STEPS or a.capacity < WM_STEPS:
        p.error("warmup-steps and capacity must cover at least eight transitions")
    if not math.isfinite(a.lr) or a.lr <= 0:
        p.error("lr must be positive and finite")
    if not math.isfinite(a.muon_weight_decay) or a.muon_weight_decay < 0:
        p.error("muon-weight-decay must be finite and nonnegative")
    if not math.isfinite(a.actor_beta2) or not 0 < a.actor_beta2 < 1:
        p.error("actor-beta2 must be in (0, 1)")
    if not math.isfinite(a.actor_grad_clip_value) or a.actor_grad_clip_value < 0:
        p.error("actor-grad-clip-value must be finite and nonnegative")
    if not math.isfinite(a.lr_final_frac) or not 0 < a.lr_final_frac <= 1:
        p.error("lr-final-frac must be in (0, 1]")
    if not math.isfinite(a.lr_cosine_frac) or not 0 < a.lr_cosine_frac <= 1:
        p.error("lr-cosine-frac must be in (0, 1]")
    if a.lr_cosine_iters is not None and a.lr_cosine_iters < 1:
        p.error("lr-cosine-iters must be positive")
    return a


def resolve_lr_cosine_iters(iterations, lr_cosine_frac=DEFAULT_LR_COSINE_FRAC, lr_cosine_iters=None):
    """Return the positive number of iterations spanned by the cosine decay segment."""
    if lr_cosine_iters is not None:
        return max(1, int(lr_cosine_iters))
    return max(1, round(float(lr_cosine_frac) * int(iterations)))


def lr_schedule_factor(
    iteration,
    *,
    iterations,
    schedule="constant",
    lr_final_frac=DEFAULT_LR_FINAL_FRAC,
    lr_cosine_frac=DEFAULT_LR_COSINE_FRAC,
    lr_cosine_iters=None,
):
    """SuperMimic Table A.5 shared schedule: cosine decay 1 -> final_frac, then constant."""
    if schedule == "constant":
        return 1.0
    if schedule != "cosine":
        raise ValueError(f"Unknown lr_schedule {schedule!r}")
    span = resolve_lr_cosine_iters(iterations, lr_cosine_frac, lr_cosine_iters)
    step_zero_based = max(0, int(iteration) - 1)
    progress = min(step_zero_based, span) / span
    final_frac = float(lr_final_frac)
    return final_frac + (1.0 - final_frac) * 0.5 * (1.0 + math.cos(math.pi * progress))


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def tensor(x, device):
    return torch.as_tensor(x, device=device, dtype=torch.float32)


@contextmanager
def frozen(*models):
    params = [p for m in models for p in m.parameters()]
    flags = [p.requires_grad for p in params]
    try:
        for p in params:
            p.requires_grad_(False)
        yield
    finally:
        for p, flag in zip(params, flags):
            p.requires_grad_(flag)


def update(optimizer, model, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)


def lambda_returns(rewards, next_values, continues, gamma=GAMMA, lam=LAMBDA):
    running = next_values[-1]
    targets = []
    for r, v, c in zip(reversed(rewards.unbind()), reversed(next_values.unbind()),
                       reversed(continues.unbind())):
        running = r + gamma * c * ((1 - lam) * v + lam * running)
        targets.append(running)
    return torch.stack(targets[::-1])


class Learner:
    box_features = False

    def __init__(self, args, context_dim=16):
        self.args = args
        self.device = torch.device(args.device)
        self.offsets = torch.tensor(OFFSETS, device=self.device)
        self.geo = CarryGeometry(
            args.sim_root,
            tracking_weights=getattr(args, "tracking_weights", None),
            action_rate_weight=getattr(args, "action_rate_weight", -0.1),
            action_l2_weight=getattr(args, "action_l2_weight", 0.0),
            ankle_pos_weight=getattr(args, "ankle_pos_weight", 0.0),
            swing_z_penalty_weight=getattr(args, "swing_z_penalty_weight", 0.0),
            box_goal=self.box_features,
            fused_rotations=self.box_features and getattr(args, "fused_rotations", False),
        ).to(self.device)
        goal_dim = BOX_GOAL_DIM if self.box_features else GOAL_DIM
        self.actor = Actor(first_width=args.encoder_width, decoder_width=args.decoder_width,
                           goal_dim=goal_dim).to(self.device)
        self.wm = WorldModel(context_dim, width=args.wm_width,
                             palm_geometry=self.geo if self.box_features else None).to(self.device)
        self.critic = Critic(context_dim, normalize=getattr(args, "critic_norm", False),
                             goal_dim=goal_dim).to(self.device)
        self.models = [self.wm, self.actor, self.critic]
        adam_kw = {"fused": True} if self.device.type == "cuda" else {}
        self.base_lr = float(args.lr)
        self.lr_factor = 1.0
        actor_beta2 = float(getattr(args, "actor_beta2", 0.999))
        opt_kind = getattr(args, "optimizer", "adam")
        muon_wd = float(getattr(args, "muon_weight_decay", 0.1))
        from .muon import build_module_optimizer
        self.optimizers = [
            build_module_optimizer(
                m,
                self.base_lr,
                betas=(0.9, actor_beta2 if m is self.actor else 0.999),
                optimizer=opt_kind,
                muon_weight_decay=muon_wd,
                adam_kwargs=adam_kw,
            )
            for m in self.models
        ]
        obs_noise_scale = float(getattr(args, "obs_noise_scale", 0.0))
        self._obs_noise_std = (
            torch.tensor(OBS_NOISE_BASE, dtype=torch.float32, device=self.device) * obs_noise_scale
            if obs_noise_scale > 0.0 else None
        )
        self._step_offsets = torch.arange(1, HORIZON + 1, device=self.device)[:, None] + self.offsets[None, :]
        self._step_numbers = torch.arange(1, HORIZON + 1, dtype=torch.float32, device=self.device)
        self._gamma_pows = torch.tensor([GAMMA**j for j in range(HORIZON)], dtype=torch.float32, device=self.device)
        self._compiled_wm_features = self.wm._features
        self._compiled_wm_loss = self._wm_rollout_loss
        self._compiled_imagine_step = self._imagine_step
        self._compiled_imagine_chunk = self._imagine_chunk
        self._compiled_critic = self.critic
        self._compiled_collect_act = self._collect_act_impl
        self._compiled_step_rewards = self._step_rewards_impl
        if getattr(args, "compile", False) and self.device.type == "cuda":
            try:
                self._compiled_wm_features = torch.compile(self.wm._features)
                self._compiled_wm_loss = torch.compile(self._wm_rollout_loss)
                self._compiled_imagine_step = torch.compile(self._imagine_step)
                self._compiled_imagine_chunk = torch.compile(self._imagine_chunk)
                self._compiled_critic = torch.compile(self.critic, dynamic=True)
                self._compiled_collect_act = torch.compile(self._collect_act_impl)
                self._compiled_step_rewards = torch.compile(self._step_rewards_impl)
            except Exception as exc:
                warnings.warn(f"torch.compile unavailable, running eager mode: {exc}", RuntimeWarning)

    def _clip_actor_gradients(self):
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.actor.parameters(), 1.0, error_if_nonfinite=True
        )
        clip_value = float(getattr(self.args, "actor_grad_clip_value", 0.0))
        if clip_value > 0.0:
            torch.nn.utils.clip_grad_value_(self.actor.parameters(), clip_value)
        return grad_norm

    def set_lr(self, iteration):
        """Update WM, actor, and critic optimizer LRs for the 1-based global iteration."""
        factor = lr_schedule_factor(
            iteration,
            iterations=self.args.iterations,
            schedule=getattr(self.args, "lr_schedule", "constant"),
            lr_final_frac=getattr(self.args, "lr_final_frac", DEFAULT_LR_FINAL_FRAC),
            lr_cosine_frac=getattr(self.args, "lr_cosine_frac", DEFAULT_LR_COSINE_FRAC),
            lr_cosine_iters=getattr(self.args, "lr_cosine_iters", None),
        )
        lr_value = self.base_lr * factor
        for opt in self.optimizers:
            for group in opt.param_groups:
                if torch.is_tensor(group.get("lr")):
                    group["lr"].fill_(lr_value)
                else:
                    group["lr"] = lr_value
        self.lr_factor = factor
        return factor

    def autocast(self):
        if self.args.precision == "bf16":
            return torch.autocast(device_type=self.device.type, dtype=torch.bfloat16)
        return nullcontext()

    def reference(self, state, raw, fk=None):
        goal = self.geo.reference(state, raw, fk=fk)
        if self.args.goal_mode == "flow":
            goal = torch.cat((goal[..., :49], torch.zeros_like(goal[..., 49:])), dim=-1)
        return goal

    def _collect_act_impl(self, state, prev, ctx, raw_win, hist, fresh_mask):
        # V7 needs FK for both the current observation and the box-conditioned reference.
        fk = self.geo.forward_kinematics(state) if self.box_features else None
        obs = (self.geo.observation(state, prev, ctx, fk=fk) if self.box_features
               else self.geo.observation(state, prev, ctx))
        shifted = torch.cat((hist[:, 1:], obs[:, None]), dim=1)
        new_hist = torch.where(fresh_mask[:, None, None], obs[:, None].expand(-1, 10, -1), shifted)
        goal = self.reference(state, raw_win, fk=fk)
        with self.autocast():
            actions = self.actor(goal, new_hist).float()
        return obs, new_hist, actions

    def collect_act(self, state, prev, ctx, raw_win, hist, fresh_mask):
        fn = getattr(self, "_compiled_collect_act", self._collect_act_impl)
        return fn(state, prev, ctx, raw_win, hist, fresh_mask)

    def _step_rewards_impl(self, prev_state, state, prev_action, action, target, contacts):
        return self.geo.reward(prev_state, state, prev_action, action, target, contacts)

    def step_rewards(self, prev_state, state, prev_action, action, target, contacts):
        fn = getattr(self, "_compiled_step_rewards", self._step_rewards_impl)
        return fn(prev_state, state, prev_action, action, target, contacts)

    def _wm_rollout_loss(self, s, a, c, ctx):
        state = s[:, 0]
        loss = torch.zeros((), device=s.device)
        for j in range(WM_STEPS):
            with self.autocast():
                state, logits = self.wm(state, a[:, j], ctx)
            state = state.float()
            loss = loss + world_loss(state, s[:, j+1], logits.float(), c[:, j])
        loss = loss / WM_STEPS
        return loss, state

    def wm_update(self, replay, batch_size, *, update_stats=True, defer_metrics=False):
        s, a, c, ctx = (tensor(v, self.device) for v in replay.wm(batch_size, WM_STEPS))
        if update_stats:
            self.wm.update_stats(
                s[:, :-1].reshape(-1, 84),
                a.reshape(-1, 29),
                ctx[:, None].expand(-1, WM_STEPS, -1).reshape(-1, ctx.shape[-1]),
                features_fn=getattr(self, "_compiled_wm_features", None),
            )
        fn = getattr(self, "_compiled_wm_loss", self._wm_rollout_loss)
        loss, state = fn(s, a, c, ctx)
        update(self.optimizers[0], self.wm, loss)
        loss_d = loss.detach()
        box_err = (state[:, 71:74] - s[:, -1, 71:74]).norm(dim=-1).mean().detach()
        if defer_metrics:
            return {"wm/loss": loss_d, "wm/box_8step_m": box_err}
        return {"wm/loss": float(loss_d), "wm/box_8step_m": float(box_err)}

    def _value(self, states, goals, contexts):
        critic_fn = getattr(self, "_compiled_critic", self.critic)
        with self.autocast():
            return critic_fn(states, goals, contexts).reshape(-1).float()

    def _continuation(self, after, target, task_alive, ankle_z=None):
        fallen = (after[:, 2] - target[:, 99]).abs() > .5
        valid = task_alive & ~fallen
        return valid.float(), valid

    def _limit_return(self, value):
        return value

    def _imagine_step(self, state, prev, ctx, hist, goal, fk, target, raw_next_win,
                      target_fk_j, slip_frames, step_num_next, remaining, checkpoint_encoder=False):
        with self.autocast():
            action = self.actor(goal, hist, checkpoint_encoder=checkpoint_encoder).float().clamp(-10, 10)
            if self.box_features:
                after, logits = self.wm(state, action, ctx, fk=fk)
            else:
                after, logits = self.wm(state, action, ctx)
        after = after.float()
        contacts = logits.float().sigmoid()
        next_fk = self.geo.forward_kinematics(after)
        reward = self.geo.reward(state, after, prev, action, target, contacts,
                                 prev_fk=fk, fk=next_fk, target_fk=target_fk_j).reshape(-1)
        # Consecutive inferred hand loss and a substantially descended box
        # distinguish a confirmed drop from brief loss of a contact.
        req_hands = target[:, 37:39] > .5
        expects_hold = req_hands.any(-1)
        hand_match = (contacts[:, 2:4] * req_hands.float()).sum(-1) / req_hands.float().sum(-1).clamp_min(1.0)
        lost = expects_hold & (hand_match < .5)
        slip_frames = torch.where(lost, slip_frames+1, 0.)
        dropped = (slip_frames >= 3) & (after[:, 73] < target[:, 106]-.15)
        bad_box = (after[:, 73] - target[:, 106]).abs() > .5
        task_alive = ~(dropped | bad_box) & (remaining > step_num_next)
        ankle_z = next_fk.index_select(-3, self.geo.flow_ids)[..., 3:5, 2, 3]
        cont, within_boundary = self._continuation(after, target, task_alive, ankle_z=ankle_z)
        reward = reward - self.args.drop_penalty * dropped.float()
        obs = self.geo.observation(after, action, ctx, fk=next_fk)
        noise_std = getattr(self, "_obs_noise_std", None)
        obs_in = obs + torch.randn_like(obs) * noise_std if noise_std is not None else obs
        next_hist = torch.cat([hist[:, 1:], obs_in[:, None]], dim=1)
        next_goal = self.reference(after, raw_next_win, fk=next_fk)
        return after, action, next_fk, next_goal, next_hist, reward, cont, within_boundary, slip_frames

    def _imagine_chunk(self, state, prev, ctx, hist, goal, fk, raw, target_next,
                       raw_offsets_chunk, target_fk_chunk, step_nums_chunk, gammas_chunk,
                       slip_frames, mask, in_episode, ret, remaining, checkpoint_encoder=False):
        states, goals, rewards, continuations, valid_rows = [], [], [], [], []
        for k in range(ROLLOUT_CHUNK):
            states.append(state.detach())
            goals.append(goal.detach())
            valid_rows.append(in_episode)
            raw_next_win = raw.index_select(1, raw_offsets_chunk[k])
            (after, action, next_fk, next_goal, next_hist,
             reward, cont, within_boundary, slip_frames) = self._imagine_step(
                state, prev, ctx, hist, goal, fk, target_next[:, k], raw_next_win,
                target_fk_chunk[:, k], slip_frames, step_nums_chunk[k], remaining, checkpoint_encoder
            )
            rewards.append(reward.detach())
            continuations.append(cont.detach())
            ret = ret + gammas_chunk[k] * mask * reward
            mask = mask * cont
            in_episode = in_episode & within_boundary
            state, prev, fk, goal, hist = after, action, next_fk, next_goal, next_hist
        return (state, prev, fk, goal, hist, slip_frames, mask, in_episode, ret,
                torch.stack(states), torch.stack(goals), torch.stack(rewards),
                torch.stack(continuations), torch.stack(valid_rows))

    def _rollout(self, inputs, *, update_stats=False, checkpoint_encoder=False):
        """Closed-loop imagination; caller owns freezing and optimizer steps."""
        state, prev, ctx, hist, raw, remaining = inputs
        batch_size = len(state)
        target_fk = self.geo.fk_from_target(raw[:, 1:HORIZON+1].reshape(-1, 111))
        target_fk = target_fk.reshape(batch_size, HORIZON, *target_fk.shape[1:])
        fk = self.geo.forward_kinematics(state)
        goal = self.reference(state, raw[:, self.offsets], fk=fk)
        if update_stats:
            self.actor.update_stats(goal.detach(), hist)
        noise_std = getattr(self, "_obs_noise_std", None)
        if noise_std is not None:
            hist = hist + torch.randn_like(hist) * noise_std
        states, goals, rewards, continuations, valid_rows = [], [], [], [], []
        mask = torch.ones_like(remaining)
        in_episode = torch.ones_like(remaining, dtype=torch.bool)
        slip_frames = torch.zeros_like(remaining)
        ret = torch.zeros_like(remaining)
        step_offsets = getattr(self, "_step_offsets", None)
        if step_offsets is None:
            step_offsets = torch.arange(1, HORIZON + 1, device=state.device)[:, None] + self.offsets[None, :]
        step_numbers = getattr(self, "_step_numbers", None)
        if step_numbers is None:
            step_numbers = torch.arange(1, HORIZON + 1, dtype=torch.float32, device=state.device)
        gamma_pows = getattr(self, "_gamma_pows", None)
        if gamma_pows is None:
            gamma_pows = torch.tensor([GAMMA**j for j in range(HORIZON)], dtype=torch.float32, device=state.device)
        if HORIZON % ROLLOUT_CHUNK == 0:
            chunk_fn = getattr(self, "_compiled_imagine_chunk", self._imagine_chunk)
            for j in range(0, HORIZON, ROLLOUT_CHUNK):
                end = j + ROLLOUT_CHUNK
                (state, prev, fk, goal, hist, slip_frames, mask, in_episode, ret,
                 c_states, c_goals, c_rewards, c_conts, c_valid) = chunk_fn(
                    state, prev, ctx, hist, goal, fk, raw, raw[:, j+1:end+1],
                    step_offsets[j:end], target_fk[:, j:end], step_numbers[j:end], gamma_pows[j:end],
                    slip_frames, mask, in_episode, ret, remaining, checkpoint_encoder
                )
                states.extend(c_states.unbind(0))
                goals.extend(c_goals.unbind(0))
                rewards.extend(c_rewards.unbind(0))
                continuations.extend(c_conts.unbind(0))
                valid_rows.extend(c_valid.unbind(0))
        else:
            step_fn = getattr(self, "_compiled_imagine_step", self._imagine_step)
            for j in range(HORIZON):
                states.append(state.detach())
                goals.append(goal.detach())
                valid_rows.append(in_episode)
                target = raw[:, j+1]
                raw_next_win = raw.index_select(1, step_offsets[j])
                (after, action, next_fk, next_goal, next_hist,
                 reward, cont, within_boundary, slip_frames) = step_fn(
                    state, prev, ctx, hist, goal, fk, target, raw_next_win,
                    target_fk[:, j], slip_frames, step_numbers[j], remaining, checkpoint_encoder
                )
                rewards.append(reward.detach())
                continuations.append(cont.detach())
                ret = ret + gamma_pows[j] * mask * reward
                mask = mask * cont
                in_episode = in_episode & within_boundary
                state, prev, fk, goal, hist = after, action, next_fk, next_goal, next_hist
        terminal = self._limit_return(self._value(state, goal, ctx))
        ret = ret + (GAMMA**HORIZON)*mask*terminal
        states.append(state.detach())
        goals.append(goal.detach())
        return ret, mask, states, goals, rewards, continuations, valid_rows

    def policy_update(self, replay, batch_size):
        inputs = tuple(tensor(v, self.device) for v in replay.actor(batch_size, HORIZON))
        ctx = inputs[2]
        with frozen(self.wm, self.critic):
            ret, mask, states, goals, rewards, continuations, weights = self._rollout(
                inputs, update_stats=True)
            self.optimizers[1].zero_grad(set_to_none=True)
            (-ret.mean()).backward()
            self._clip_actor_gradients()
        # Critic targets are fixed before any critic update; use detached rollouts.
        contexts = ctx.expand(HORIZON+1, -1, -1).reshape(-1, ctx.shape[-1])
        sf = torch.stack(states).flatten(0, 1)
        gf = torch.stack(goals).flatten(0, 1)
        # Bound critic activation memory independently of the 32 imagined steps.
        chunk = min(2048, batch_size * 4)
        with torch.no_grad():
            old = torch.cat([self._value(sf[i:i+chunk], gf[i:i+chunk], contexts[i:i+chunk])
                             for i in range(0, len(sf), chunk)]).view(HORIZON+1,-1)
            targets = lambda_returns(torch.stack(rewards), old[1:], torch.stack(continuations)).flatten()
        valid = torch.stack(weights).flatten()
        denominator = valid.sum().clamp(min=1)
        total_loss = torch.zeros((), device=self.device)
        self.optimizers[2].zero_grad(set_to_none=True)
        for i in range(0, len(targets), chunk):
            end = min(i+chunk, len(targets))
            value = self._value(sf[i:end], gf[i:end], contexts[i:end])
            loss = ((value-targets[i:end]).square()*valid[i:end]).sum()/denominator
            loss.backward()
            total_loss += loss.detach()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1., error_if_nonfinite=True)
        # Hold both sets of parameters fixed until both backward passes succeed.
        for opt in self.optimizers[1:]:
            opt.step()
            opt.zero_grad(set_to_none=True)
        return {"actor/return": ret.detach().mean().item(), "critic/loss": total_loss.item(),
                "actor/alive32": mask.mean().item()}


class Collector:
    def __init__(self, env, learner, replay, rng):
        self.env, self.net, self.replay, self.rng = env, learner, replay, rng
        self.seg = self.hist = None
        self.episodes = Counter()
        self.steps = 0

    def reset(self, source=None):
        if source is None:
            self.env.reset()
        else:
            self.env.reset(source=source)
        self.seg = self.replay.begin(self.env)
        self.hist = None
        self.prev = np.zeros(29, np.float32)
        self.episodes[f"{self.env.source}/started"] += 1

    @torch.no_grad()
    def collect(self, n, teacher_prob=0., noise=0., stop_at_done=False, update_normalizers=False):
        geo, device = self.net.geo, self.net.device
        collected = []
        teacher_count = 0
        for _ in range(n):
            if self.seg is None:
                self.reset()
            e, seg = self.env, self.seg
            frame = e.index
            state, ctx = tensor(e.state, device)[None], tensor(e.context, device)[None]
            obs = geo.observation(state, tensor(self.prev, device)[None], ctx)
            if self.hist is None:
                self.hist = obs[:, None].expand(-1, 10, -1).clone()
            else:
                self.hist = torch.cat((self.hist[:, 1:], obs[:, None]), dim=1)
            using_teacher = teacher_prob > 0 and self.rng.random() < teacher_prob
            if not using_teacher or update_normalizers:
                idx = np.minimum(frame+np.asarray(OFFSETS), len(seg.clip)-1)
                goal = self.net.reference(state, tensor(seg.clip[idx], device)[None])
            if using_teacher:
                action = array(e.teacher_action())
                teacher_count += 1
            else:
                with self.net.autocast():
                    action = self.net.actor(goal, self.hist)[0].float().cpu().numpy()
            if noise:
                action = action + self.rng.normal(0, noise, 29)
            action = np.clip(action, -10, 10).astype(np.float32)
            after, contact, done, info = e.step(action)
            action = array(info.get("executed_action", action))
            if update_normalizers:
                # Real executed transitions seed the first imagined update.
                self.net.actor.update_stats(goal, self.hist)
                self.net.wm.update_stats(state, tensor(action, device)[None], ctx)
            ev = {k: bool(info.get(k, False)) for k in ("success", "drop", "timeout", "recovered", "fallen")}
            ev.update({k: bool(info.get(k, False)) for k in ("grounded", "supported", "lifted")})
            ev["done"] = bool(done)
            seg.append(frame, obs[0].cpu().numpy(), self.prev, action, contact, after, ev)
            collected.append((seg, len(seg)-1))
            self.prev = action
            self.replay.added()
            self.steps += 1
            if done:
                for k in ("success", "drop", "timeout", "recovered", "fallen", "done"):
                    self.episodes[f"{seg.source}/{k}"] += int(ev[k])
                self.seg = None
                if stop_at_done:
                    break
        # Evaluate the original reward components on measured transitions in one batch.
        states, next_states, previous, actions, targets, contacts = zip(*[
            (s.states[i], s.states[i+1], s.previous[i], s.actions[i],
             s.clip[min(s.frames[i]+1,len(s.clip)-1)], s.contacts[i]) for s,i in collected])
        args = [tensor(np.asarray(x), device) for x in (states,next_states,previous,actions,targets,contacts)]
        terms = geo.reward_terms(*args)
        names = list(terms)
        rows = torch.stack([terms[k].reshape(-1) for k in names], dim=1).cpu().numpy()
        for (s,i), row in zip(collected,rows):
            entry = dict(zip(names,row.tolist()))
            entry["drop_event"] = -self.net.args.drop_penalty * s.events[i]["drop"]
            s.rewards.append(entry)
        return {"sim/teacher_fraction":teacher_count/len(collected),
                "sim/reward":float(rows.sum(1).mean()-self.net.args.drop_penalty*
                                   np.mean([s.events[i]["drop"] for s,i in collected]))}


def _init_eval_worker():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    torch.set_num_threads(1)


class _CpuEvalNet:
    def __init__(self, sim_root, goal_mode, drop_penalty, encoder_width, decoder_width, actor_state):
        self.device = torch.device("cpu")
        goal_dim = actor_state["goals.mean"].numel()
        self.box_features = goal_dim == BOX_GOAL_DIM
        self.geo = CarryGeometry(sim_root, box_goal=self.box_features)
        self.actor = Actor(first_width=encoder_width, decoder_width=decoder_width, goal_dim=goal_dim)
        self.actor.load_state_dict(actor_state)
        self.args = type("Args", (), {"goal_mode": goal_mode, "drop_penalty": drop_penalty})()

    def autocast(self):
        return nullcontext()

    def reference(self, state, raw, fk=None):
        goal = self.geo.reference(state, raw, fk=fk)
        if self.args.goal_mode == "flow":
            goal = torch.cat((goal[..., :49], torch.zeros_like(goal[..., 49:])), dim=-1)
        return goal


def _run_eval_episode(env, collector, source):
    """Run one primary evaluation episode plus at most one online recovery attempt."""
    collector.reset(source)
    main_seg = rec_seg = None
    for attempt_idx in range(2):
        seg = collector.seg
        if attempt_idx == 0:
            main_seg = seg
        else:
            rec_seg = seg
        while collector.seg is not None:
            collector.collect(64, stop_at_done=True)
        if not seg.events[-1]["drop"] or seg.source == "recovery":
            break
        if not getattr(env, "pending_recovery", False):
            break
        collector.reset()
        if collector.seg.source != "recovery":
            break
    return main_seg, rec_seg


def _pack_segments(replay):
    segments = []
    for seg in replay.segments:
        if not len(seg):
            continue
        indices = [*seg.frames, min(seg.frames[-1] + 1, len(seg.clip) - 1)]
        segments.append((
            seg.source,
            np.asarray(seg.states, dtype=np.float32),
            np.asarray(seg.actions, dtype=np.float32),
            np.asarray(seg.context, dtype=np.float32),
            np.asarray(seg.contacts, dtype=np.float32),
            np.asarray(seg.clip[indices], dtype=np.float32),
            np.asarray([x["done"] for x in seg.events], dtype=bool),
            seg.events,
            len(seg.clip),
        ))
    return segments


def _eval_episode_worker(spec):
    (sim_root, motion_dir, seed, cfgen_ratio, cfgen_goal_noise_std_m,
     goal_mode, drop_penalty, encoder_width, decoder_width, actor_state, jobs,
     solid_tables, place_hold_steps) = spec
    net = _CpuEvalNet(sim_root, goal_mode, drop_penalty, encoder_width, decoder_width, actor_state)
    env = CarryEnv(sim_root, motion_dir, seed=seed, split="val", cfgen_ratio=cfgen_ratio,
                   cfgen_goal_noise_std_m=cfgen_goal_noise_std_m, v7=net.box_features,
                   solid_tables=solid_tables, place_hold_steps=place_hold_steps)
    all_paths = list(env.paths)
    replay = Replay(65536, seed)
    collector = Collector(env, net, replay, np.random.default_rng(seed))
    for source, path_idx in jobs:
        env.paths = [all_paths[path_idx]]
        _run_eval_episode(env, collector, source)
        env.paths = all_paths
    return dict(collector.episodes), _pack_segments(replay)


def _record_val_pack_episode(clip, main_seg, rec_seg):
    main_last = main_seg.events[-1]
    main_succ = bool(main_last["success"])
    rec_succ = bool(rec_seg is not None and rec_seg.events and rec_seg.events[-1]["success"])
    return {
        "bench_type": clip.bench_type,
        "success": main_succ,
        "e2e_success": bool(main_succ or rec_succ),
        "drop": bool(main_last["drop"]),
        "fallen": bool(main_last["fallen"]),
        "timeout": bool(main_last["timeout"]),
        "lifted": any(x.get("lifted", False) for x in main_seg.events),
        "steps": len(main_seg.events),
        "survival_pct": 100.0 * len(main_seg.events) / max(len(main_seg.clip), 1),
    }


def _eval_val_pack_worker(spec):
    from .official_pool import load_official_pack

    (sim_root, val_pack_path, seed, goal_mode, drop_penalty,
     encoder_width, decoder_width, actor_state, job_indices,
     solid_tables, place_hold_steps) = spec
    val_clips, _ = load_official_pack(val_pack_path)
    subset = tuple(val_clips[i] for i in job_indices)
    del val_clips
    net = _CpuEvalNet(sim_root, goal_mode, drop_penalty, encoder_width, decoder_width, actor_state)
    env = CarryEnv(sim_root, None, seed=seed, split="val", cfgen_ratio=1.0,
                   cfgen_goal_noise_std_m=0.0, v7=net.box_features, cfgen_pool=subset,
                   solid_tables=solid_tables, place_hold_steps=place_hold_steps)
    replay = Replay(max(8192, len(subset) * 2000), seed)
    collector = Collector(env, net, replay, np.random.default_rng(seed))
    ep_records = []
    for clip in subset:
        env.cfgen_pool = (clip,)
        main_seg, rec_seg = _run_eval_episode(env, collector, "cfgen")
        ep_records.append(_record_val_pack_episode(clip, main_seg, rec_seg))
    env.cfgen_pool = subset
    return dict(collector.episodes), _pack_segments(replay), ep_records


def _summarize_eval_results(episodes, segments, net, *, ep_records=None, sources=("npz", "cfgen", "recovery")):
    results = {f"eval/{k}": v for k, v in episodes.items()}
    ep_groups = {}
    for item in segments:
        ep_groups.setdefault(item[0], []).append((item[7], item[8]))
    for source in sources:
        n = episodes[f"{source}/done"]
        if n:
            for key in ("success", "drop", "fallen"):
                results[f"eval/{source}/{key}_rate"] = episodes[f"{source}/{key}"] / n
        if source in ep_groups:
            grp = ep_groups[source]
            results[f"eval/{source}/mean_steps"] = float(np.mean([len(ev) for ev, _ in grp]))
            results[f"eval/{source}/mean_survival_pct"] = float(np.mean([
                100.0 * len(ev) / max(clen, 1) for ev, clen in grp
            ]))
            results[f"eval/{source}/lift_rate"] = float(np.mean([
                any(x.get("lifted", False) for x in ev) for ev, _ in grp
            ]))
    if ep_records:
        results["eval/cfgen/end_to_end_success_rate"] = float(np.mean([r["e2e_success"] for r in ep_records]))
        for bench_key, metric_prefix in (("bench_a", "cfgen_a"), ("bench_b", "cfgen_b")):
            sub = [r for r in ep_records if r["bench_type"] == bench_key]
            if not sub:
                continue
            results[f"eval/{metric_prefix}/done"] = len(sub)
            results[f"eval/{metric_prefix}/success_rate"] = float(np.mean([r["success"] for r in sub]))
            results[f"eval/{metric_prefix}/end_to_end_success_rate"] = float(np.mean([r["e2e_success"] for r in sub]))
            results[f"eval/{metric_prefix}/lift_rate"] = float(np.mean([r["lifted"] for r in sub]))
            results[f"eval/{metric_prefix}/drop_rate"] = float(np.mean([r["drop"] for r in sub]))
            results[f"eval/{metric_prefix}/fallen_rate"] = float(np.mean([r["fallen"] for r in sub]))
            results[f"eval/{metric_prefix}/mean_steps"] = float(np.mean([r["steps"] for r in sub]))
            results[f"eval/{metric_prefix}/mean_survival_pct"] = float(np.mean([r["survival_pct"] for r in sub]))
    from .validation import validate_dynamics, aggregate_dynamics
    evaluated = []
    by_source = {}
    for source, states, actions, context, contacts, targets, dones, events, _ in segments:
        args_wm = (states, actions, context, contacts, targets, dones)
        held = [tensor(np.asarray(x), net.device) for x in args_wm]
        held[-1] = held[-1].bool()
        wm_metrics = validate_dynamics(net.wm, *held, events=events)
        evaluated.append(wm_metrics)
        by_source.setdefault(source, []).append(wm_metrics)
    results.update({f"eval/dynamics/{k}": v for k, v in aggregate_dynamics(evaluated).items()})
    for source, ep_metrics in by_source.items():
        results.update({f"eval/{source}/dynamics/{k}": v for k, v in aggregate_dynamics(ep_metrics).items()})
    return results


@torch.no_grad()
def validate(net, args):
    eval_workers = getattr(args, "eval_workers", 1)
    solid_tables = bool(getattr(args, "solid_tables", False))
    place_hold_steps = int(getattr(args, "place_hold_steps", 5))
    val_pack = getattr(args, "val_pack", None)
    if val_pack is not None:
        from .official_pool import load_official_pack

        val_clips, _ = load_official_pack(val_pack)
        n_eval = min(args.eval_episodes, len(val_clips))
        job_indices = list(range(n_eval))
        if eval_workers > 1 and n_eval > 1 and hasattr(net.actor, "state_dict"):
            n_workers = min(eval_workers, n_eval)
            buckets = [job_indices[i::n_workers] for i in range(n_workers)]
            actor_state = {k: v.detach().cpu() for k, v in net.actor.state_dict().items()}
            specs = [
                (args.sim_root, val_pack, args.seed + 811 + idx, args.goal_mode, args.drop_penalty,
                 args.encoder_width, args.decoder_width, actor_state, bucket, solid_tables, place_hold_steps)
                for idx, bucket in enumerate(buckets) if bucket
            ]
            episodes = Counter()
            segments = []
            ep_records = []
            ctx = mp.get_context("spawn")
            with ProcessPoolExecutor(max_workers=len(specs), mp_context=ctx,
                                     initializer=_init_eval_worker) as pool:
                for ep_counts, segs, recs in pool.map(_eval_val_pack_worker, specs):
                    episodes.update(ep_counts)
                    segments.extend(segs)
                    ep_records.extend(recs)
        else:
            env = CarryEnv(args.sim_root, None, seed=args.seed + 811, split="val",
                           cfgen_ratio=1.0, cfgen_goal_noise_std_m=0.0,
                           v7=getattr(net, "box_features", False), cfgen_pool=val_clips,
                           solid_tables=solid_tables, place_hold_steps=place_hold_steps)
            all_pool = env.cfgen_pool
            replay = Replay(max(65536, n_eval * 2000), args.seed + 811)
            collector = Collector(env, net, replay, np.random.default_rng(args.seed + 811))
            ep_records = []
            for clip_idx in job_indices:
                clip = all_pool[clip_idx]
                env.cfgen_pool = (clip,)
                main_seg, rec_seg = _run_eval_episode(env, collector, "cfgen")
                env.cfgen_pool = all_pool
                ep_records.append(_record_val_pack_episode(clip, main_seg, rec_seg))
            episodes = collector.episodes
            segments = _pack_segments(replay)
        return _summarize_eval_results(
            episodes, segments, net, ep_records=ep_records, sources=("cfgen", "recovery")
        )

    cfgen_std = getattr(args, "cfgen_goal_noise_std_m", DEFAULT_CFGEN_GOAL_NOISE_STD_M)
    total_episodes = 2 * args.eval_episodes
    if eval_workers > 1 and total_episodes > 1 and hasattr(net.actor, "state_dict"):
        all_paths = split_paths(args.motion_dir, "val")
        env_rng = np.random.default_rng(args.seed + 811)
        jobs = [(source, int(env_rng.integers(len(all_paths))))
                for source in ("npz", "cfgen") for _ in range(args.eval_episodes)]
        n_workers = min(eval_workers, len(jobs))
        buckets = [jobs[i::n_workers] for i in range(n_workers)]
        actor_state = {k: v.detach().cpu() for k, v in net.actor.state_dict().items()}
        specs = [
            (args.sim_root, args.motion_dir, args.seed + 811 + idx, args.cfgen_ratio, cfgen_std,
             args.goal_mode, args.drop_penalty, args.encoder_width, args.decoder_width,
             actor_state, bucket, solid_tables, place_hold_steps)
            for idx, bucket in enumerate(buckets) if bucket
        ]
        episodes = Counter()
        segments = []
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=len(specs), mp_context=ctx,
                                 initializer=_init_eval_worker) as pool:
            for ep_counts, segs in pool.map(_eval_episode_worker, specs):
                episodes.update(ep_counts)
                segments.extend(segs)
    else:
        env = CarryEnv(args.sim_root, args.motion_dir, seed=args.seed+811, split="val",
                       cfgen_ratio=args.cfgen_ratio, cfgen_goal_noise_std_m=cfgen_std,
                       v7=getattr(net, "box_features", False), solid_tables=solid_tables,
                       place_hold_steps=place_hold_steps)
        replay = Replay(max(65536, args.capacity), args.seed+811)
        collector = Collector(env, net, replay, np.random.default_rng(args.seed+811))
        for source in ("npz", "cfgen"):
            for _ in range(args.eval_episodes):
                _run_eval_episode(env, collector, source)
        episodes = collector.episodes
        segments = _pack_segments(replay)

    return _summarize_eval_results(episodes, segments, net)


def atomic_save(payload, path):
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def train(args, *, version=2, learner_type=Learner, wm_iteration=None):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _train_locked(args, version, learner_type, wm_iteration)


def _train_locked(args, version, learner_type, wm_iteration):
    device = torch.device(args.device)
    gpu = device.type=="cuda"
    if gpu:
        torch.cuda.set_device(device if device.index is not None else 0)
        torch.backends.cuda.matmul.allow_tf32 = True
    if args.precision=="bf16" and gpu and not torch.cuda.is_bf16_supported():
        raise RuntimeError("bf16 unavailable on requested device, use --precision fp32")
    torch.set_num_threads(1)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    start = time.perf_counter()
    if not args.resume and any((args.output_dir / n).exists() for n in ("latest.pt","metrics.jsonl","config.json")):
        raise FileExistsError("output directory already contains a run; choose another or pass --resume")
    env = CarryEnv(args.sim_root, args.motion_dir, seed=args.seed, split="train", cfgen_ratio=args.cfgen_ratio,
                   cfgen_goal_noise_std_m=getattr(args, "cfgen_goal_noise_std_m", DEFAULT_CFGEN_GOAL_NOISE_STD_M))
    net = learner_type(args)
    replay = Replay(args.capacity, args.seed)
    collector = Collector(env, net, replay, rng)
    first, elapsed, old_steps = 1, 0., 0
    batch, wm_batch = args.batch_size, args.wm_batch_size
    peak_alloc = peak_reserved = 0
    if args.resume:
        ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        saved_version = ck["version"]
        if saved_version != version:
            raise ValueError(f"Cannot resume V{saved_version} using V{version}")
        if version == 3:
            saved_std = ck["config"].get("cfgen_goal_noise_std_m", DEFAULT_CFGEN_GOAL_NOISE_STD_M)
            if saved_std != args.cfgen_goal_noise_std_m:
                raise ValueError(f"Resume this checkpoint with --cfgen-goal-noise-std-m {saved_std}")
            if ck["iteration"] >= args.iterations:
                raise ValueError("--iterations must exceed the saved global iteration")
        for model, state in zip(net.models,ck["models"]):
            model.load_state_dict(state)
        for opt, state in zip(net.optimizers,ck["optimizers"]):
            opt.load_state_dict(state)
        replay = collector.replay = ck["replay"]
        first,elapsed,old_steps = ck["iteration"]+1,ck["elapsed"],ck["real_steps"]
        if version == 2:
            batch,wm_batch = ck["batch"],ck["wm_batch"]
        collector.episodes.update(ck["episodes"])
        rng.bit_generator.state = ck["rng"]
        torch.set_rng_state(ck["torch_rng"])
        if gpu and ck.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ck["cuda_rng"],device)
        if hasattr(env,"rng") and ck.get("env_rng"):
            env.rng.bit_generator.state = ck["env_rng"]
        peak_alloc,peak_reserved = ck.get("peak_bytes",(0,0))
        del ck
    config = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    config["hardware"] = torch.cuda.get_device_name(device) if gpu else str(device)
    config["torch"] = str(torch.__version__)
    config["version"] = version
    (args.output_dir/("resume-config.json" if args.resume else "config.json")).write_text(
        json.dumps(config,indent=2)+"\n",encoding="utf-8")
    def record(data):
        with (args.output_dir/"metrics.jsonl").open("a", encoding="utf-8") as log:
            msg=json.dumps(data,allow_nan=False)
            log.write(msg+"\n")
        print(msg,flush=True)
    def save(iteration):
        atomic_save(dict(version=version,
                         iteration=iteration,elapsed=elapsed+time.perf_counter()-start,
                         real_steps=collector.steps+old_steps,batch=batch,wm_batch=wm_batch,
                         models=[m.state_dict() for m in net.models],
                         optimizers=[o.state_dict() for o in net.optimizers],replay=replay,
                         rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state(device) if gpu else None,
                         env_rng=env.rng.bit_generator.state if hasattr(env,"rng") else None,
                         episodes=collector.episodes,config=config,peak_bytes=(peak_alloc,peak_reserved)),
                    args.output_dir/"latest.pt")
    if first==1 and not args.resume:
        todo=args.warmup_steps
        while todo:
            n=min(todo,128)
            collector.collect(n,float(args.warmup_teacher),args.action_noise,
                              update_normalizers=version == 3)
            todo-=n
        if version == 3 and not any(len(s) >= WM_STEPS for s in replay.segments):
            raise RuntimeError("Warmup did not produce an eight-step window; inspect reset conditions")
        for _ in range(args.wm_pretrain):
            net.wm_update(replay,wm_batch)
        sync(device)
        record({"stage":"warmup","real_steps":collector.steps,"seconds":time.perf_counter()-start,
                "warmup/teacher":args.warmup_teacher, "warmup/wm_updates":args.wm_pretrain,
                "warmup/actor_updates":0, "warmup/critic_updates":0,
                "warmup/valid_windows":sum(max(0,len(s)-WM_STEPS+1) for s in replay.segments)})
    for it in range(first,args.iterations+1):
        sync(device)
        tick=time.perf_counter()
        lr_factor = net.set_lr(it)
        if gpu:
            torch.cuda.reset_peak_memory_stats(device)
        stats = collector.collect(args.collect_steps,args.teacher_probability,args.action_noise)
        sync(device)
        after_collect=time.perf_counter()
        if wm_iteration is None:
            stats.update(net.wm_update(replay,wm_batch))
        else:
            stats.update(wm_iteration(net,replay,wm_batch))
        sync(device)
        after_wm=time.perf_counter()
        while True:
            try:
                stats.update(net.policy_update(replay,batch))
                break
            except torch.cuda.OutOfMemoryError:
                if not args.auto_batch or not gpu or batch<=1:
                    raise
            # Leave the exception scope before releasing tensors in its traceback.
            for opt in net.optimizers:
                opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            batch=max(1,batch//2)
            args.max_batch_size=min(args.max_batch_size,batch)
        sync(device)
        after_policy=time.perf_counter()
        stats.update({"iteration":it,"batch_size":batch,"real_steps":collector.steps+old_steps,
                      "lr_factor":lr_factor,"lr":net.base_lr*lr_factor,
                      "timing/collect_sec":after_collect-tick,"timing/wm_sec":after_wm-after_collect,
                      "timing/policy_sec":after_policy-after_wm})
        if gpu:
            alloc=torch.cuda.max_memory_allocated(device)
            reserved=torch.cuda.max_memory_reserved(device)
            peak_alloc=max(peak_alloc,alloc)
            peak_reserved=max(peak_reserved,reserved)
            free,total=torch.cuda.mem_get_info(device)
            stats.update({"gpu/total_bytes":total,"gpu/peak_allocated_bytes":peak_alloc,
                          "gpu/peak_reserved_bytes":peak_reserved,
                          "gpu/peak_process_reserved_pct":100*peak_reserved/total})
            if args.auto_batch and it%5==1:
                # Exclude other processes' occupied memory from this job's budget.
                available=free+torch.cuda.memory_reserved(device)
                budget=min(args.target_memory_fraction*total,available-.05*total)
                if alloc>0 and budget>alloc*1.14:
                    new=min(args.max_batch_size, int(batch*min(1.5,.97*budget/alloc)))
                    batch=max(batch,new)
        if args.eval_every and (it%args.eval_every==0 or it==args.iterations):
            stats.update(validate(net,args))
        if it%args.save_every==0 or it==args.iterations or (version==3 and it==first):
            save(it)
        if it%args.log_every==0 or it in (first,args.iterations) or (
            args.eval_every and it%args.eval_every==0):
            stats["wall_seconds"]=elapsed+time.perf_counter()-start
            stats.update({f"collect/{k}":v for k,v in collector.episodes.items()})
            record(stats)
    sync(device)
    summary={"completed_iterations":max(first-1,args.iterations),
             "wall_seconds":elapsed+time.perf_counter()-start,
             "real_steps":collector.steps+old_steps,"peak_allocated_bytes":peak_alloc,
             "peak_reserved_bytes":peak_reserved,"hardware":config["hardware"]}
    (args.output_dir/"summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary),flush=True)


if __name__=="__main__":
    train(args_from_cli())
