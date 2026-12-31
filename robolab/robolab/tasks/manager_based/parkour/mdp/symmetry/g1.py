# Copyright (c) 2025-2026, The RoboLab Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Left-right symmetry for Unitree G1 29-DoF Parkour (depth & Stage-2 ExplicitBEV)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from robolab.tasks.direct.base.mdp.symmetry.g1 import mirror_joints

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = ["compute_symmetric_states", "compute_symmetric_states_bev"]


@torch.no_grad()
def compute_symmetric_states(
    env: ManagerBasedRLEnv,
    obs: TensorDict | None = None,
    actions: torch.Tensor | None = None,
):
    joint_names = _joint_names(env)
    if obs is not None:
        batch_size = obs.batch_size[0]
        obs_aug = obs.repeat(2, *([1] * (obs.batch_dims - 1)))
        obs_aug["policy"][:batch_size] = obs["policy"][:]
        obs_aug["policy"][batch_size : 2 * batch_size] = _transform_policy_obs_left_right(
            env, obs["policy"], joint_names
        )
        obs_aug["critic"][:batch_size] = obs["critic"][:]
        obs_aug["critic"][batch_size : 2 * batch_size] = _transform_critic_obs_left_right(
            env, obs["critic"], joint_names
        )
        obs_aug["depth"][:batch_size] = obs["depth"][:]
        obs_aug["depth"][batch_size : 2 * batch_size] = torch.flip(obs["depth"], dims=(-1,))
    else:
        obs_aug = None

    if actions is not None:
        batch_size = actions.shape[0]
        actions_aug = torch.empty((batch_size * 2, *actions.shape[1:]), device=actions.device, dtype=actions.dtype)
        actions_aug[:batch_size] = actions[:]
        actions_aug[batch_size : 2 * batch_size] = mirror_joints(actions, joint_names)
    else:
        actions_aug = None

    return obs_aug, actions_aug


@torch.no_grad()
def compute_symmetric_states_bev(
    env: ManagerBasedRLEnv,
    obs: TensorDict | None = None,
    actions: torch.Tensor | None = None,
):
    """Left-right symmetry augmentation for Stage-2 ExplicitBEV (flips BEV y-axis and negates terrain yaw)."""
    joint_names = _joint_names(env)
    if obs is not None:
        batch_size = obs.batch_size[0]
        obs_aug = obs.repeat(2, *([1] * (obs.batch_dims - 1)))
        obs_aug["policy"][:batch_size] = obs["policy"][:]
        obs_aug["policy"][batch_size : 2 * batch_size] = _transform_policy_obs_left_right(
            env, obs["policy"], joint_names
        )
        obs_aug["critic"][:batch_size] = obs["critic"][:]
        obs_aug["critic"][batch_size : 2 * batch_size] = _transform_critic_obs_left_right(
            env, obs["critic"], joint_names
        )
        obs_aug["bev"][:batch_size] = obs["bev"][:]
        obs_aug["bev"][batch_size : 2 * batch_size] = torch.flip(obs["bev"], dims=(-1,))
        if "terrain_gt" in obs.keys():
            t_gt = obs["terrain_gt"].clone()
            t_gt[..., 3] = -t_gt[..., 3]  # mirror theta_yaw
            obs_aug["terrain_gt"][:batch_size] = obs["terrain_gt"][:]
            obs_aug["terrain_gt"][batch_size : 2 * batch_size] = t_gt
    else:
        obs_aug = None

    if actions is not None:
        batch_size = actions.shape[0]
        actions_aug = torch.empty((batch_size * 2, *actions.shape[1:]), device=actions.device, dtype=actions.dtype)
        actions_aug[:batch_size] = actions[:]
        actions_aug[batch_size : 2 * batch_size] = mirror_joints(actions, joint_names)
    else:
        actions_aug = None

    return obs_aug, actions_aug


def _joint_names(env: ManagerBasedRLEnv) -> tuple[str, ...]:
    return tuple(getattr(env, "unwrapped", env).scene["robot"].joint_names)


def _history_length(env: ManagerBasedRLEnv, group_name: str) -> int:
    cfg = getattr(env, "unwrapped", env).cfg
    return getattr(cfg.observations, group_name).base_ang_vel.history_length


def _apply_xyz_sign(obs: torch.Tensor, signs: list[int]) -> torch.Tensor:
    shape = obs.shape
    out = obs.reshape(*shape[:-1], -1, 3) * obs.new_tensor(signs)
    return out.reshape(shape)


def _mirror_joints_flat(joint_data: torch.Tensor, joint_names: tuple[str, ...]) -> torch.Tensor:
    shape = joint_data.shape
    out = mirror_joints(joint_data.reshape(*shape[:-1], -1, len(joint_names)), joint_names)
    return out.reshape(shape)


def _transform_height_scan_left_right(env: ManagerBasedRLEnv, hs: torch.Tensor) -> torch.Tensor:
    cfg = getattr(env, "unwrapped", env).cfg
    pat = cfg.scene.height_scanner.pattern_cfg
    if pat.ordering != "xy":
        raise NotImplementedError(f"Unsupported height_scan ordering: {pat.ordering!r}")
    hist = cfg.observations.critic.height_scan.history_length
    res = float(pat.resolution)
    s0, s1 = float(pat.size[0]), float(pat.size[1])
    nx = int(torch.arange(-s0 / 2, s0 / 2 + 1.0e-9, res).numel())
    ny = int(torch.arange(-s1 / 2, s1 / 2 + 1.0e-9, res).numel())
    return hs.reshape(*hs.shape[:-1], hist, ny, nx).flip(dims=[-2]).reshape(hs.shape)


def _transform_policy_obs_left_right(
    env: ManagerBasedRLEnv, obs: torch.Tensor, joint_names: tuple[str, ...]
) -> torch.Tensor:
    history = _history_length(env, "policy")
    n = len(joint_names)
    out = obs.clone()
    offset = 0
    for signs in ([-1, 1, -1], [1, -1, 1], [1, -1, -1]):
        w = history * 3
        out[..., offset : offset + w] = _apply_xyz_sign(out[..., offset : offset + w], signs)
        offset += w
    for _ in range(3):
        w = history * n
        out[..., offset : offset + w] = _mirror_joints_flat(out[..., offset : offset + w], joint_names)
        offset += w
    return out


def _transform_critic_obs_left_right(
    env: ManagerBasedRLEnv, obs: torch.Tensor, joint_names: tuple[str, ...]
) -> torch.Tensor:
    history = _history_length(env, "critic")
    n = len(joint_names)
    out = obs.clone()
    offset = 0
    for signs in ([1, -1, 1], [-1, 1, -1], [1, -1, 1], [1, -1, -1]):
        w = history * 3
        out[..., offset : offset + w] = _apply_xyz_sign(out[..., offset : offset + w], signs)
        offset += w
    for _ in range(3):
        w = history * n
        out[..., offset : offset + w] = _mirror_joints_flat(out[..., offset : offset + w], joint_names)
        offset += w
    out[..., offset:] = _transform_height_scan_left_right(env, out[..., offset:])
    return out
