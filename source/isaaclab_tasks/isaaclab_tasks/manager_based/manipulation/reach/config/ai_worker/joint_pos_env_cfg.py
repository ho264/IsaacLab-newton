# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import SceneEntityCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim._impl.newton_manager_cfg import NewtonCfg
from isaaclab.sim._impl.solvers_cfg import MJWarpSolverCfg
from isaaclab.utils import configclass

import isaaclab_tasks.manager_based.manipulation.reach.mdp as mdp
from isaaclab_tasks.manager_based.manipulation.reach.reach_env_cfg import (
    ActionsCfg,
    CommandsCfg,
    CurriculumCfg,
    EventCfg,
    ObservationsCfg,
    ReachSceneCfg,
    RewardsCfg,
    TerminationsCfg,
)

##
# Pre-defined configs
##
from isaaclab_assets import AI_WORKER_URDF_CFG, FOLD_BOX_URDF_CFG, STAND_URDF_CFG  # isort: skip


##
# Environment configuration
##


@configclass
class AIWorkerReachEnvCfg(ManagerBasedRLEnvCfg):
    # Base settings (independent copy from ReachEnvCfg to avoid inheritance coupling)
    scene: ReachSceneCfg = ReachSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: ObservationsCfg = ObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()

    sim: SimulationCfg = SimulationCfg(
        newton_cfg=NewtonCfg(
            solver_cfg=MJWarpSolverCfg(
                njmax=4096,
                nconmax=4096,
                ls_iterations=50,
                cone="pyramidal",
                impratio=1,
                ls_parallel=True,
                integrator="implicit",
                use_mujoco_contacts=False,
                disable_contacts=False,
            ),
            num_substeps=1,
            debug_mode=True,
        ),
        enable_physx=False,
    )

    def __post_init__(self):
        # independent env defaults (same intent as ReachEnvCfg, without inheritance)
        self.decimation = 2
        self.sim.render_interval = self.decimation
        self.episode_length_s = 12.0
        self.viewer.eye = (3.5, 3.5, 3.5)
        self.sim.dt = 1.0 / 60.0

        # ---------------------------------------------------------------------
        # [Core-5] High-level task configuration
        # 1) robot control      : arm_scale, enable_gripper_action
        # 2) objects/layout     : fold_box/stand scene placement from asset cfg
        # 3) observation/reward : ee_std, near_distance, reward weights below
        # 4) staged training    : stage_mode (posture -> grasp -> fold)
        # 5) Newton constraints : use_newton_multi_env_workaround
        # ---------------------------------------------------------------------
        stage_mode = "posture"  # "posture" | "grasp" | "fold"
        arm_scale = 0.2
        ee_std = 0.3
        near_distance = 0.08
        gripper_close_target = 0.9
        use_newton_multi_env_workaround = True

        # switch robot to AI worker URDF (Newton-only)
        self.scene.robot = AI_WORKER_URDF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # add fold-box assets for manipulation
        self.scene.fold_box = FOLD_BOX_URDF_CFG.replace(prim_path="{ENV_REGEX_NS}/FoldBox")
        self.scene.stand = STAND_URDF_CFG.replace(prim_path="{ENV_REGEX_NS}/Stand")
        # remove table from scene
        self.scene.table = None
        # Newton workaround: multi-articulation + multi-env can break world ordering when physics is replicated.
        if use_newton_multi_env_workaround:
            self.scene.replicate_physics = False

        # keep reset stable for this large URDF while debugging/contact tuning
        self.events.reset_robot_joints.params["position_range"] = (1.0, 1.0)
        self.events.reset_robot_joints.params["velocity_range"] = (0.0, 0.0)

        # override rewards: dual-arm approach + gripper closing + motion regularization.
        self.rewards.end_effector_position_tracking.func = mdp.body_to_body_offset_distance_tanh
        self.rewards.end_effector_position_tracking.weight = 1.0
        self.rewards.end_effector_position_tracking.params = {
            "std": ee_std,
            "source_asset_cfg": SceneEntityCfg("robot", body_names=["eepoint_l"]),
            "target_asset_cfg": SceneEntityCfg("fold_box", body_names=["flap_left"]),
            "target_offset_b": (0.0, 0.175, 0.0),
        }
        self.rewards.end_effector_position_tracking_fine_grained.func = mdp.body_to_body_offset_distance_tanh
        self.rewards.end_effector_position_tracking_fine_grained.weight = 1.0
        self.rewards.end_effector_position_tracking_fine_grained.params = {
            "std": ee_std,
            "source_asset_cfg": SceneEntityCfg("robot", body_names=["eepoint_r"]),
            "target_asset_cfg": SceneEntityCfg("fold_box", body_names=["flap_back"]),
            "target_offset_b": (0.0, -0.175, 0.0),
        }

        if stage_mode == "posture":
            # Stage-1: posture/approach only.
            self.rewards.end_effector_orientation_tracking.func = mdp.orientation_command_error
            self.rewards.end_effector_orientation_tracking.weight = 0.0
            self.rewards.end_effector_orientation_tracking.params = {
                "asset_cfg": SceneEntityCfg("robot", body_names=["eepoint_l"]),
                "command_name": "ee_pose",
            }
        else:
            # Stage-2/3: enable gripper-close objective only when both EEs are close.
            self.rewards.end_effector_orientation_tracking.func = mdp.joint_pos_target_error_when_near_bodies
            self.rewards.end_effector_orientation_tracking.weight = -0.02
            self.rewards.end_effector_orientation_tracking.params = {
                "target": gripper_close_target,
                "source_asset_cfg_a": SceneEntityCfg("robot", body_names=["eepoint_l"]),
                "target_asset_cfg_a": SceneEntityCfg("fold_box", body_names=["flap_left"]),
                "target_offset_b_a": (0.0, 0.175, 0.0),
                "source_asset_cfg_b": SceneEntityCfg("robot", body_names=["eepoint_r"]),
                "target_asset_cfg_b": SceneEntityCfg("fold_box", body_names=["flap_right"]),
                "target_offset_b_b": (0.0, -0.175, 0.0),
                "near_distance": near_distance,
                "asset_cfg": SceneEntityCfg("robot", joint_names=["gripper_l_joint1", "gripper_r_joint1"]),
            }

            if stage_mode == "fold":
                # Stage-3: add fold joint objective once grasp behavior is available.
                self.rewards.joint_vel.func = mdp.joint_pos_target_error
                self.rewards.joint_vel.weight = -0.2
                self.rewards.joint_vel.params = {
                    "target": 1.0,
                    "asset_cfg": SceneEntityCfg("fold_box", joint_names=["fold_left_joint"]),
                }

        # regularize robot joint motion.
        if stage_mode in ("posture", "grasp"):
            self.rewards.joint_vel.func = mdp.joint_vel_l2
            self.rewards.joint_vel.weight = -0.0003
            self.rewards.joint_vel.params = {"asset_cfg": SceneEntityCfg("robot")}
        # reduce movement suppression from action-rate term in early learning.
        self.rewards.action_rate.weight = 0.0
        self.curriculum.action_rate = None

        # override actions
        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot", joint_names=["arm_[lr]_joint[1-7]"], scale=arm_scale, use_default_offset=True
        )
        if stage_mode == "posture":
            self.actions.gripper_action = None
        else:
            self.actions.gripper_action = mdp.BinaryJointPositionActionCfg(
                asset_name="robot",
                joint_names=["gripper_l_joint[1-4]", "gripper_r_joint[1-4]"],
                open_command_expr={"gripper_l_joint[1-4]": 0.0, "gripper_r_joint[1-4]": 0.0},
                close_command_expr={
                    "gripper_l_joint[1-4]": gripper_close_target,
                    "gripper_r_joint[1-4]": gripper_close_target,
                },
            )

        # command term kept only to satisfy default observation structure.
        self.commands.ee_pose.body_name = "eepoint_l"
        self.commands.ee_pose.ranges.pos_x = (0.65, 0.65)
        self.commands.ee_pose.ranges.pos_y = (0.12, 0.12)
        self.commands.ee_pose.ranges.pos_z = (0.35, 0.35)
        self.commands.ee_pose.ranges.pitch = (math.pi, math.pi)
        self.commands.ee_pose.compute_orientation_error = False
        # remove mismatch: policy should not observe ee_pose command while rewards use flap-relative targets.
        self.observations.policy.pose_command = None


@configclass
class AIWorkerReachEnvCfg_PLAY(AIWorkerReachEnvCfg):
    def __post_init__(self):
        # post init of parent
        super().__post_init__()
        # make a smaller scene for play
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        # disable randomization for play
        self.observations.policy.enable_corruption = False
