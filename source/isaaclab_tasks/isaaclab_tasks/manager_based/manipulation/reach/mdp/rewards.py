# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

import warp as wp

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import combine_frame_transforms, quat_apply, quat_error_magnitude, quat_mul

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def position_command_error(env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize tracking of the position error using L2-norm.

    The function computes the position error between the desired position (from the command) and the
    current position of the asset's body (in world frame). The position error is computed as the L2-norm
    of the difference between the desired and current positions.
    """
    # extract the asset (to enable type hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    # obtain the desired and current positions
    des_pos_b = command[:, :3]
    des_pos_w, _ = combine_frame_transforms(
        wp.to_torch(asset.data.root_pos_w), wp.to_torch(asset.data.root_quat_w), des_pos_b
    )
    curr_pos_w = wp.to_torch(asset.data.body_pos_w)[:, asset_cfg.body_ids[0]]  # type: ignore
    return torch.norm(curr_pos_w - des_pos_w, dim=1)


def position_command_error_tanh(
    env: ManagerBasedRLEnv, std: float, command_name: str, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    """Reward tracking of the position using the tanh kernel.

    The function computes the position error between the desired position (from the command) and the
    current position of the asset's body (in world frame) and maps it with a tanh kernel.
    """
    # extract the asset (to enable type hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    # obtain the desired and current positions
    des_pos_b = command[:, :3]
    des_pos_w, _ = combine_frame_transforms(
        wp.to_torch(asset.data.root_pos_w), wp.to_torch(asset.data.root_quat_w), des_pos_b
    )
    curr_pos_w = wp.to_torch(asset.data.body_pos_w)[:, asset_cfg.body_ids[0]]  # type: ignore
    distance = torch.norm(curr_pos_w - des_pos_w, dim=1)
    return 1 - torch.tanh(distance / std)


def orientation_command_error(env: ManagerBasedRLEnv, command_name: str, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize tracking orientation error using shortest path.

    The function computes the orientation error between the desired orientation (from the command) and the
    current orientation of the asset's body (in world frame). The orientation error is computed as the shortest
    path between the desired and current orientations.
    """
    # extract the asset (to enable type hinting)
    asset: Articulation = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    # obtain the desired and current orientations
    des_quat_b = command[:, 3:7]
    des_quat_w = quat_mul(wp.to_torch(asset.data.root_quat_w), des_quat_b)
    curr_quat_w = wp.to_torch(asset.data.body_quat_w)[:, asset_cfg.body_ids[0]]  # type: ignore
    return quat_error_magnitude(curr_quat_w, des_quat_w)


def joint_pos_target_error(env: ManagerBasedRLEnv, target: float, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Penalize squared error to a target joint position."""
    asset: Articulation = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids if asset_cfg.joint_ids is not None else slice(None)
    joint_pos = wp.to_torch(asset.data.joint_pos)[:, joint_ids]
    return torch.sum(torch.square(joint_pos - target), dim=1)


def body_to_body_offset_distance_tanh(
    env: ManagerBasedRLEnv,
    std: float,
    source_asset_cfg: SceneEntityCfg,
    target_asset_cfg: SceneEntityCfg,
    target_offset_b: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> torch.Tensor:
    """Reward source body approaching a target body point (body frame offset) with tanh kernel."""
    source_asset: Articulation = env.scene[source_asset_cfg.name]
    target_asset: Articulation = env.scene[target_asset_cfg.name]

    source_pos_w = wp.to_torch(source_asset.data.body_pos_w)[:, source_asset_cfg.body_ids[0]]
    target_body_pos_w = wp.to_torch(target_asset.data.body_pos_w)[:, target_asset_cfg.body_ids[0]]
    target_body_quat_w = wp.to_torch(target_asset.data.body_quat_w)[:, target_asset_cfg.body_ids[0]]
    offset_b = source_pos_w.new_tensor(target_offset_b).unsqueeze(0).repeat(source_pos_w.shape[0], 1)
    target_point_w = target_body_pos_w + quat_apply(target_body_quat_w, offset_b)

    distance = torch.norm(source_pos_w - target_point_w, dim=1)
    return 1 - torch.tanh(distance / std)


def joint_pos_target_error_when_near_bodies(
    env: ManagerBasedRLEnv,
    target: float,
    source_asset_cfg_a: SceneEntityCfg,
    target_asset_cfg_a: SceneEntityCfg,
    target_offset_b_a: tuple[float, float, float],
    source_asset_cfg_b: SceneEntityCfg,
    target_asset_cfg_b: SceneEntityCfg,
    target_offset_b_b: tuple[float, float, float],
    near_distance: float,
    asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Penalize joint target error only when both source bodies are close to their target points."""

    def _distance_to_target_point(
        source_asset_cfg: SceneEntityCfg,
        target_asset_cfg: SceneEntityCfg,
        target_offset_b: tuple[float, float, float],
    ) -> torch.Tensor:
        source_asset: Articulation = env.scene[source_asset_cfg.name]
        target_asset: Articulation = env.scene[target_asset_cfg.name]
        source_pos_w = wp.to_torch(source_asset.data.body_pos_w)[:, source_asset_cfg.body_ids[0]]
        target_body_pos_w = wp.to_torch(target_asset.data.body_pos_w)[:, target_asset_cfg.body_ids[0]]
        target_body_quat_w = wp.to_torch(target_asset.data.body_quat_w)[:, target_asset_cfg.body_ids[0]]
        offset_b = source_pos_w.new_tensor(target_offset_b).unsqueeze(0).repeat(source_pos_w.shape[0], 1)
        target_point_w = target_body_pos_w + quat_apply(target_body_quat_w, offset_b)
        return torch.norm(source_pos_w - target_point_w, dim=1)

    dist_a = _distance_to_target_point(source_asset_cfg_a, target_asset_cfg_a, target_offset_b_a)
    dist_b = _distance_to_target_point(source_asset_cfg_b, target_asset_cfg_b, target_offset_b_b)
    near_mask = torch.logical_and(dist_a < near_distance, dist_b < near_distance).float()

    asset: Articulation = env.scene[asset_cfg.name]
    joint_ids = asset_cfg.joint_ids if asset_cfg.joint_ids is not None else slice(None)
    joint_pos = wp.to_torch(asset.data.joint_pos)[:, joint_ids]
    joint_err = torch.sum(torch.square(joint_pos - target), dim=1)
    return near_mask * joint_err
