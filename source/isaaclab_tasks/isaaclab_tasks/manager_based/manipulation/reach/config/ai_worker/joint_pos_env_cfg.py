# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import math

from isaaclab.assets import AssetBaseCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim._impl.newton_manager_cfg import NewtonCfg
from isaaclab.sim._impl.solvers_cfg import MJWarpSolverCfg
from isaaclab.utils import configclass

import isaaclab_tasks.manager_based.manipulation.reach.mdp as mdp
from isaaclab_tasks.manager_based.manipulation.reach.reach_env_cfg import ReachEnvCfg

##
# Pre-defined configs
##
from isaaclab_assets import AI_WORKER_URDF_CFG  # isort: skip


##
# Environment configuration
##


@configclass
class AIWorkerReachEnvCfg(ReachEnvCfg):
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
        # post init of parent
        super().__post_init__()

        # switch robot to AI worker URDF (Newton-only)
        self.scene.robot = AI_WORKER_URDF_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        # remove table from scene
        self.scene.table = None

        # override rewards
        self.rewards.end_effector_position_tracking.params["asset_cfg"].body_names = ["eepoint_l"]
        self.rewards.end_effector_position_tracking_fine_grained.params["asset_cfg"].body_names = [
            "eepoint_l"
        ]
        self.rewards.end_effector_orientation_tracking.params["asset_cfg"].body_names = ["eepoint_l"]
        # disable orientation reward for AI Worker (temporary)
        self.rewards.end_effector_orientation_tracking.weight = 0.0

        # override actions
        self.actions.arm_action = mdp.JointPositionActionCfg(
            asset_name="robot", joint_names=["arm_l_joint[1-7]"], scale=0.5, use_default_offset=True
        )
        # override command generator body
        # end-effector is along z-direction
        self.commands.ee_pose.body_name = "eepoint_l"
        self.commands.ee_pose.ranges.pitch = (math.pi, math.pi)
        # disable orientation error computation (temporary)
        self.commands.ee_pose.compute_orientation_error = False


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
