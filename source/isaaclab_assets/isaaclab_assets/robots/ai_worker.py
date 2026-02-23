# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the AI Worker URDF robot (Newton-only)."""

import os

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

_ROS_PACKAGE_PATHS = [p for p in os.environ.get("ROS_PACKAGE_PATH", "").split(":") if p]
if not _ROS_PACKAGE_PATHS:
    _ROS_PACKAGE_PATHS = ["/home/roro/git/ai_worker"]

AI_WORKER_URDF_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=None,
    urdf_path="spring_mass_models/cloth/ai_worker.urdf",
    urdf_kwargs={
        "floating": False,
        "scale": 1.0,
        "up_axis": "Z",
        "enable_self_collisions": False,
        "collapse_fixed_joints": False,
        "strip_world": True,
        "add_ground_plane": True,
        "resolve_packages": True,
        "package_path_env": "ROS_PACKAGE_PATH",
        "package_paths": _ROS_PACKAGE_PATHS,
        "parse_visuals_as_colliders": True,
        "force_show_colliders": True,
    },
    newton_articulation_key="ffw_sg2_follower",
    init_state=ArticulationCfg.InitialStateCfg(
        joint_pos={".*": 0.0},
        joint_vel={".*": 0.0},
    ),
    actuators={
        "arm_left": ImplicitActuatorCfg(
            joint_names_expr=["arm_l_joint[1-7]"],
            effort_limit_sim=150.0,
            stiffness=60.0,
            damping=120.0,
            armature=2e-2,
            viscous_friction=1.0,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)
"""Configuration of AI worker URDF robot (Newton-only)."""
