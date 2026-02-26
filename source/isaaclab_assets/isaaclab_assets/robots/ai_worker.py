# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the AI Worker URDF robot (Newton-only)."""

import os

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets.articulation import ArticulationCfg

_ROS_PACKAGE_PATHS = [p for p in os.environ.get("ROS_PACKAGE_PATH", "").split(":") if p]
_AI_WORKER_WS = "/home/youngho/git/ai-worker"
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../"))
if _AI_WORKER_WS not in _ROS_PACKAGE_PATHS:
    _ROS_PACKAGE_PATHS.append(_AI_WORKER_WS)
if _REPO_ROOT not in _ROS_PACKAGE_PATHS:
    _ROS_PACKAGE_PATHS.append(_REPO_ROOT)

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
        "add_ground_plane": False,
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
        "lift_lock": ImplicitActuatorCfg(
            joint_names_expr=["lift_joint"],
            effort_limit_sim=5000.0,
            stiffness=5000.0,
            damping=1000.0,
            armature=0.0,
            viscous_friction=10.0,
        ),
        "arm_left": ImplicitActuatorCfg(
            joint_names_expr=["arm_l_joint[1-7]"],
            effort_limit_sim=150.0,
            stiffness=60.0,
            damping=120.0,
            armature=2e-2,
            viscous_friction=1.0,
        ),
        "arm_right": ImplicitActuatorCfg(
            joint_names_expr=["arm_r_joint[1-7]"],
            effort_limit_sim=150.0,
            stiffness=60.0,
            damping=120.0,
            armature=2e-2,
            viscous_friction=1.0,
        ),
        "gripper_left": ImplicitActuatorCfg(
            joint_names_expr=["gripper_l_joint[1-4]"],
            effort_limit_sim=80.0,
            stiffness=50.0,
            damping=10.0,
            armature=1e-3,
            viscous_friction=0.2,
        ),
        "gripper_right": ImplicitActuatorCfg(
            joint_names_expr=["gripper_r_joint[1-4]"],
            effort_limit_sim=80.0,
            stiffness=50.0,
            damping=10.0,
            armature=1e-3,
            viscous_friction=0.2,
        ),
    },
    soft_joint_pos_limit_factor=1.0,
)
"""Configuration of AI worker URDF robot (Newton-only)."""


FOLD_BOX_URDF_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/FoldBox",
    spawn=None,
    urdf_path="spring_mass_models/cloth/fold_box.urdf",
    urdf_kwargs={
        "floating": False,
        "scale": 1.0,
        "up_axis": "Z",
        "enable_self_collisions": True,
        "collapse_fixed_joints": False,
        "strip_world": True,
        "add_ground_plane": False,
        "resolve_packages": True,
        "package_path_env": "ROS_PACKAGE_PATH",
        "package_paths": _ROS_PACKAGE_PATHS,
        "parse_visuals_as_colliders": True,
        "force_show_colliders": True,
    },
    newton_articulation_key="fold_box_4flap",
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.68, 0.0, 0.90),
        rot=(0.0, 0.0, 0.3826834, 0.9238795),
        joint_pos={
            "fold_front_joint": 0.0,
            "fold_back_joint": 0.0,
            "fold_left_joint": 0.0,
            "fold_right_joint": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    actuators={},
    soft_joint_pos_limit_factor=1.0,
)
"""Configuration of foldable 4-flap box URDF (Newton-only)."""


STAND_URDF_CFG = ArticulationCfg(
    prim_path="{ENV_REGEX_NS}/Stand",
    spawn=None,
    urdf_path="spring_mass_models/cloth/stand.urdf",
    urdf_kwargs={
        "floating": False,
        "scale": 1.0,
        "up_axis": "Z",
        "enable_self_collisions": False,
        "collapse_fixed_joints": False,
        "strip_world": True,
        "add_ground_plane": False,
        "resolve_packages": True,
        "package_path_env": "ROS_PACKAGE_PATH",
        "package_paths": _ROS_PACKAGE_PATHS,
        "parse_visuals_as_colliders": True,
        "force_show_colliders": True,
    },
    newton_articulation_key="training_stand",
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.68, 0.0, 0.3),
        joint_pos={".*": 0.0},
        joint_vel={".*": 0.0},
    ),
    actuators={},
    soft_joint_pos_limit_factor=1.0,
)
"""Configuration of stand URDF (Newton-only)."""
