# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to play a checkpoint with optional fixed target pose for RSL-RL."""

"""Launch Isaac Sim Simulator first."""

import argparse
import json
import pickle
import sys

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Play an RSL-RL checkpoint with optional fixed target pose.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, required=True, help="Name of the task.")
parser.add_argument(
    "--agent", type=str, default="rsl_rl_cfg_entry_point", help="Name of the RL agent configuration entry point."
)
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument(
    "--use_pretrained_checkpoint",
    action="store_true",
    help="Use the pre-trained checkpoint from Nucleus.",
)
parser.add_argument("--real-time", action="store_true", default=False, help="Run in real-time, if possible.")
parser.add_argument(
    "--target_pos",
    type=float,
    nargs=3,
    default=None,
    metavar=("X", "Y", "Z"),
    help="Fixed end-effector target position (meters) for reach tasks.",
)
parser.add_argument(
    "--target_rpy",
    type=float,
    nargs=3,
    default=None,
    metavar=("ROLL", "PITCH", "YAW"),
    help="Fixed end-effector target orientation in radians (roll, pitch, yaw) for reach tasks.",
)
parser.add_argument(
    "--object_pkl",
    type=str,
    default=None,
    help="Path to PKL containing object/cloth points. Object center is used as target.",
)
parser.add_argument(
    "--spring_mass_model_json",
    type=str,
    default=None,
    help="Path to Newton model.json containing spring-mass particles/springs.",
)
parser.add_argument(
    "--spring_mass_scale",
    type=float,
    default=1.0,
    help="Scale applied to spring-mass points loaded from model.json.",
)
parser.add_argument(
    "--spring_mass_offset",
    type=float,
    nargs=3,
    default=(0.0, 0.0, 0.0),
    metavar=("X", "Y", "Z"),
    help="Additional offset applied to spring-mass points before table snapping.",
)
parser.add_argument(
    "--spring_mass_z_offset",
    type=float,
    default=0.0,
    help="Base z-offset applied after scale/reverse-z and optional auto z-shift for spring-mass points.",
)
parser.add_argument(
    "--spring_mass_auto_z_shift",
    action="store_true",
    default=False,
    help="Shift spring-mass object up when min-z <= 0 (match spring-mass loader behavior).",
)
parser.add_argument(
    "--spring_mass_reverse_z",
    action="store_true",
    default=False,
    help="Flip Z-axis sign after spring-mass scaling.",
)
parser.add_argument(
    "--spring_mass_snap_to_table",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Snap spring-mass points so min-Z rests on table top (default: enabled).",
)
parser.add_argument(
    "--debug_newton_collisions",
    action="store_true",
    default=False,
    help="Print Newton collision/particle settings after model creation.",
)
parser.add_argument(
    "--best_params_pkl",
    type=str,
    default=None,
    help="Path to best_params.pkl. If provided, its values are used to configure object creation/targeting.",
)
parser.add_argument(
    "--object_frame",
    type=int,
    default=0,
    help="Frame index in object PKL to compute object center from.",
)
parser.add_argument(
    "--object_scale",
    type=float,
    default=1.0,
    help="Scale applied to object points loaded from PKL.",
)
parser.add_argument(
    "--object_z_offset",
    type=float,
    default=0.0,
    help="Base z-offset applied after scale/reverse-z and optional auto z-shift.",
)
parser.add_argument(
    "--object_auto_z_shift",
    action="store_true",
    default=False,
    help="Match spring-mass loader behavior: shift object up when min-z <= 0.",
)
parser.add_argument(
    "--object_reverse_z",
    action="store_true",
    default=False,
    help="Flip Z-axis sign after object scaling (useful for some cloth datasets).",
)
parser.add_argument(
    "--object_filter_visibility",
    action="store_true",
    default=False,
    help="Filter object points by object_visibilities[frame] when present in PKL.",
)
parser.add_argument(
    "--object_filter_motion_valid",
    action="store_true",
    default=False,
    help="Filter object points by object_motions_valid[frame] when present in PKL.",
)
parser.add_argument(
    "--object_offset",
    type=float,
    nargs=3,
    default=(0.0, 0.0, 0.0),
    metavar=("OX", "OY", "OZ"),
    help="Offset added to object position after loading from PKL.",
)
parser.add_argument(
    "--spawn_object",
    action="store_true",
    default=False,
    help="Spawn a visual/physical target object at the computed target position.",
)
parser.add_argument(
    "--spawn_object_on_table",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="When spawning a PKL object, snap its center Z to the table top (default: enabled).",
)
parser.add_argument(
    "--render_object_points",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Render PKL object points as visualization markers (default: enabled).",
)
parser.add_argument(
    "--object_point_radius",
    type=float,
    default=0.01,
    help="Radius for rendered object points (meters).",
)
parser.add_argument(
    "--spawn_object_as_table",
    action="store_true",
    default=False,
    help="Spawn the object box as the table using table_* settings (ignores PKL center for spawning).",
)
parser.add_argument(
    "--snap_object_to_table",
    action="store_true",
    default=False,
    help="Snap object center Z so the object rests on top of the table.",
)
parser.add_argument(
    "--table_top_z",
    type=float,
    default=0.82,
    help="Estimated world-frame table top Z position used for snapping.",
)
parser.add_argument(
    "--table_clearance",
    type=float,
    default=0.002,
    help="Extra clearance above table when snapping object (meters).",
)
parser.add_argument(
    "--snap_object_xy_to_table",
    action="store_true",
    default=False,
    help="Snap object XY to table center (plus optional offset).",
)
parser.add_argument(
    "--table_center_xy",
    type=float,
    nargs=2,
    default=(0.0, 0.0),
    metavar=("TX", "TY"),
    help="Table center XY in world frame (default 0,0; matches unshifted Franka base).",
)
parser.add_argument(
    "--table_xy_offset",
    type=float,
    nargs=2,
    default=(0.0, 0.0),
    metavar=("OX", "OY"),
    help="XY offset from table center when snapping object XY.",
)
parser.add_argument(
    "--snap_object_xy_to_robot",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Snap object XY to robot base XY (enabled by default).",
)
parser.add_argument(
    "--robot_xy_offset",
    type=float,
    nargs=2,
    default=(0.0, 0.0),
    metavar=("RX", "RY"),
    help="XY offset from robot base when snapping object XY to robot.",
)
parser.add_argument(
    "--table_pos",
    type=float,
    nargs=3,
    default=None,
    metavar=("PX", "PY", "PZ"),
    help="Override table world position in the scene (PX PY PZ).",
)
parser.add_argument(
    "--solver_njmax",
    type=int,
    default=64,
    help="Override Newton/MJWarp solver njmax to avoid nefc overflow.",
)
parser.add_argument(
    "--solver_nconmax",
    type=int,
    default=64,
    help="Override Newton/MJWarp solver nconmax to avoid contact overflow.",
)
parser.add_argument(
    "--object_size",
    type=float,
    nargs=3,
    default=(2.0, 2.0, 2.0),
    metavar=("SX", "SY", "SZ"),
    help="Spawned object box size in meters.",
)
parser.add_argument(
    "--target_from_object",
    action="store_true",
    default=False,
    help="Use object position as ee target position.",
)
parser.add_argument(
    "--target_point_index",
    type=int,
    default=None,
    help="Use a fixed point index from PKL as ee target when --target_from_object is set.",
)
parser.add_argument(
    "--target_object_offset",
    type=float,
    nargs=3,
    default=(0.0, 0.0, 0.0),
    metavar=("TX", "TY", "TZ"),
    help="Offset added to object position when converting to ee target.",
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, hydra_args = parser.parse_known_args()
# always enable cameras to record video
if args_cli.video:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args


# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import os
import time
import torch
import numpy as np

from rsl_rl.runners import DistillationRunner, OnPolicyRunner

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
from isaaclab.sim._impl.newton_manager import NewtonManager
from isaaclab.utils import close_simulation, is_simulation_running
from isaaclab.utils.pretrained_checkpoint import get_published_pretrained_checkpoint
from isaaclab.utils.timer import Timer

Timer.enable = False
Timer.enable_display_output = False

try:
    import isaaclab_tasks_experimental  # noqa: F401
except ModuleNotFoundError:
    # Experimental tasks package is optional.
    pass

from isaaclab.envs import DirectRLEnvCfg, ManagerBasedRLEnvCfg
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR, retrieve_file_path
from isaaclab.utils.dict import print_dict

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg, RslRlVecEnvWrapper, export_policy_as_jit, export_policy_as_onnx

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

# PLACEHOLDER: Extension template (do not remove this comment)


def _extract_object_points_from_payload(payload):
    if payload is None:
        return None
    if hasattr(payload, "object_points"):
        return getattr(payload, "object_points")
    if isinstance(payload, dict):
        if "object_points" in payload:
            return payload["object_points"]
        if "predict" in payload:
            predict = payload["predict"]
            if hasattr(predict, "object_points"):
                return getattr(predict, "object_points")
            if isinstance(predict, dict) and "object_points" in predict:
                return predict["object_points"]
    return None


def _extract_attr(payload, name: str):
    if payload is None:
        return None
    if hasattr(payload, name):
        return getattr(payload, name)
    if isinstance(payload, dict):
        if name in payload:
            return payload[name]
        if "predict" in payload:
            predict = payload["predict"]
            if hasattr(predict, name):
                return getattr(predict, name)
            if isinstance(predict, dict) and name in predict:
                return predict[name]
    return None


def _load_pickle_dict(path: str | None) -> dict:
    if path is None:
        return {}
    with open(path, "rb") as f:
        data = pickle.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict in pickle: {path}")
    return data


def _first_present_value(data: dict, keys: tuple[str, ...], default):
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return default


def _load_object_center_from_pkl(
    pkl_path: str,
    frame_idx: int,
    scale: float,
    reverse_z: bool,
    z_offset: float,
    auto_z_shift: bool,
    offset: tuple[float, float, float],
    filter_visibility: bool,
    filter_motion_valid: bool,
) -> np.ndarray:
    with open(pkl_path, "rb") as f:
        payload = pickle.load(f)

    object_points = _extract_object_points_from_payload(payload)
    if object_points is None:
        raise ValueError(f"Could not find `object_points` in PKL: {pkl_path}")

    points = np.asarray(object_points, dtype=np.float32)
    if points.ndim != 3 or points.shape[2] != 3:
        raise ValueError(f"Expected object points shape (T, N, 3), got {points.shape}")

    frame_idx = max(0, min(frame_idx, points.shape[0] - 1))
    frame_points = points[frame_idx].astype(np.float32) * scale

    vis = _extract_attr(payload, "object_visibilities")
    if filter_visibility and vis is not None:
        vis_arr = np.asarray(vis)
        if vis_arr.ndim >= 2 and frame_idx < vis_arr.shape[0]:
            frame_points = frame_points[vis_arr[frame_idx].astype(bool)]

    motion = _extract_attr(payload, "object_motions_valid")
    if filter_motion_valid and motion is not None:
        motion_arr = np.asarray(motion)
        if motion_arr.ndim >= 2 and frame_idx < motion_arr.shape[0]:
            frame_points = frame_points[motion_arr[frame_idx].astype(bool)]

    if frame_points.size == 0:
        raise ValueError("No object points left after applying filters.")

    if reverse_z:
        frame_points[:, 2] *= -1.0

    z_shift = float(z_offset)
    if auto_z_shift:
        min_z = float(frame_points[:, 2].min())
        if min_z <= 0.0:
            z_shift = -min_z + z_shift
    frame_points[:, 2] += z_shift

    center = frame_points.mean(axis=0) + np.asarray(offset, dtype=np.float32)
    return center


def _load_object_points_from_pkl(
    pkl_path: str,
    frame_idx: int,
    scale: float,
    reverse_z: bool,
    z_offset: float,
    auto_z_shift: bool,
    offset: tuple[float, float, float],
    filter_visibility: bool,
    filter_motion_valid: bool,
) -> np.ndarray:
    with open(pkl_path, "rb") as f:
        payload = pickle.load(f)

    object_points = _extract_object_points_from_payload(payload)
    if object_points is None:
        raise ValueError(f"Could not find `object_points` in PKL: {pkl_path}")

    points = np.asarray(object_points, dtype=np.float32)
    if points.ndim != 3 or points.shape[2] != 3:
        raise ValueError(f"Expected object points shape (T, N, 3), got {points.shape}")

    frame_idx = max(0, min(frame_idx, points.shape[0] - 1))
    frame_points = points[frame_idx].astype(np.float32) * scale

    vis = _extract_attr(payload, "object_visibilities")
    if filter_visibility and vis is not None:
        vis_arr = np.asarray(vis)
        if vis_arr.ndim >= 2 and frame_idx < vis_arr.shape[0]:
            frame_points = frame_points[vis_arr[frame_idx].astype(bool)]

    motion = _extract_attr(payload, "object_motions_valid")
    if filter_motion_valid and motion is not None:
        motion_arr = np.asarray(motion)
        if motion_arr.ndim >= 2 and frame_idx < motion_arr.shape[0]:
            frame_points = frame_points[motion_arr[frame_idx].astype(bool)]

    if frame_points.size == 0:
        raise ValueError("No object points left after applying filters.")

    if reverse_z:
        frame_points[:, 2] *= -1.0

    z_shift = float(z_offset)
    if auto_z_shift:
        min_z = float(frame_points[:, 2].min())
        if min_z <= 0.0:
            z_shift = -min_z + z_shift
    frame_points[:, 2] += z_shift

    frame_points = frame_points + np.asarray(offset, dtype=np.float32)
    return frame_points


def _load_spring_mass_from_model_json(path: str) -> dict[str, np.ndarray]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    items = data.get("items") or {}
    model = (items.get("model") or {}).get("attributes") or {}

    def _decode_array(name: str, dtype: type) -> np.ndarray | None:
        entry = model.get(name)
        if not isinstance(entry, dict):
            return None
        blob = entry.get("data")
        shape = None
        if isinstance(blob, dict) and "data" in blob:
            shape = blob.get("shape")
            blob = blob.get("data")
        if isinstance(blob, str):
            try:
                blob = json.loads(blob)
            except json.JSONDecodeError:
                return None
        if blob is None:
            return None
        arr = np.asarray(blob, dtype=dtype)
        if shape:
            arr = arr.reshape(shape)
        return arr

    particle_q = _decode_array("particle_q", np.float32)
    spring_indices = _decode_array("spring_indices", np.int32)
    spring_stiffness = _decode_array("spring_stiffness", np.float32)
    spring_damping = _decode_array("spring_damping", np.float32)
    particle_mass = _decode_array("particle_mass", np.float32)
    particle_radius = _decode_array("particle_radius", np.float32)

    if particle_q is None or spring_indices is None:
        raise ValueError(f"Invalid model.json (missing particle_q or spring_indices): {path}")
    if spring_indices.ndim == 1:
        spring_indices = spring_indices.reshape(-1, 2)

    return {
        "particle_q": particle_q,
        "spring_indices": spring_indices,
        "spring_stiffness": spring_stiffness,
        "spring_damping": spring_damping,
        "particle_mass": particle_mass,
        "particle_radius": particle_radius,
    }


def _align_points_to_table(
    points: np.ndarray,
    args_cli,
    env_cfg,
    snap_xy_to_robot: bool,
    snap_xy_to_table: bool,
    snap_to_table: bool,
) -> np.ndarray:
    if points.size == 0:
        return points
    points = points.copy()

    center_xy = points.mean(axis=0)[:2]
    if snap_xy_to_robot:
        robot_xy = np.asarray(_get_robot_base_xy_from_cfg(env_cfg), dtype=np.float32)
        robot_xy_offset = np.asarray(args_cli.robot_xy_offset, dtype=np.float32)
        target_xy = robot_xy + robot_xy_offset
        points[:, 0] += float(target_xy[0] - center_xy[0])
        points[:, 1] += float(target_xy[1] - center_xy[1])
        center_xy = target_xy
    if snap_xy_to_table:
        table_xy = np.asarray(args_cli.table_center_xy, dtype=np.float32)
        table_xy_offset = np.asarray(args_cli.table_xy_offset, dtype=np.float32)
        target_xy = table_xy + table_xy_offset
        points[:, 0] += float(target_xy[0] - center_xy[0])
        points[:, 1] += float(target_xy[1] - center_xy[1])
        center_xy = target_xy

    if snap_to_table:
        min_z = float(points[:, 2].min())
        target_min_z = float(args_cli.table_top_z) + float(args_cli.table_clearance)
        points[:, 2] += target_min_z - min_z

    return points


def _get_robot_base_xy_from_cfg(env_cfg) -> tuple[float, float]:
    robot_cfg = getattr(getattr(env_cfg, "scene", None), "robot", None)
    if robot_cfg is None:
        return 0.0, 0.0
    init_state = getattr(robot_cfg, "init_state", None)
    if init_state is None:
        return 0.0, 0.0
    pos = getattr(init_state, "pos", (0.0, 0.0, 0.0))
    if pos is None or len(pos) < 2:
        return 0.0, 0.0
    return float(pos[0]), float(pos[1])


def _compute_table_object_center(
    table_center_xy: tuple[float, float],
    table_xy_offset: tuple[float, float],
    table_top_z: float,
    object_size: tuple[float, float, float],
) -> np.ndarray:
    center_xy = np.asarray(table_center_xy, dtype=np.float32) + np.asarray(table_xy_offset, dtype=np.float32)
    center_z = float(table_top_z) - 0.5 * float(object_size[2])
    return np.asarray([center_xy[0], center_xy[1], center_z], dtype=np.float32)


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg, agent_cfg: RslRlBaseRunnerCfg):
    """Play with RSL-RL agent."""
    # grab task name for checkpoint path
    task_name = args_cli.task.split(":")[-1]
    train_task_name = task_name.replace("-Play", "")

    # override configurations with non-hydra CLI arguments
    agent_cfg: RslRlBaseRunnerCfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = 1
    env_cfg.scene.replicate_physics = False
    print("[INFO] Forcing num_envs=1 in play_target.")
    print("[INFO] Forcing scene.replicate_physics=False in play_target.")
    if hasattr(env_cfg.sim, "newton_cfg") and env_cfg.sim.newton_cfg is not None:
        solver_cfg = getattr(env_cfg.sim.newton_cfg, "solver_cfg", None)
        if solver_cfg is not None:
            solver_cfg.njmax = max(int(getattr(solver_cfg, "njmax", 0)), int(args_cli.solver_njmax))
            solver_cfg.nconmax = max(int(getattr(solver_cfg, "nconmax", 0)), int(args_cli.solver_nconmax))
            print(
                "[INFO] Updated solver capacity:"
                f" njmax={solver_cfg.njmax}, nconmax={solver_cfg.nconmax}"
            )

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Loading experiment from directory: {log_root_path}")
    if args_cli.use_pretrained_checkpoint:
        resume_path = get_published_pretrained_checkpoint("rsl_rl", train_task_name)
        if not resume_path:
            print("[INFO] Unfortunately a pre-trained checkpoint is currently unavailable for this task.")
            return
    elif args_cli.checkpoint:
        resume_path = retrieve_file_path(args_cli.checkpoint)
    else:
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    log_dir = os.path.dirname(resume_path)

    # set the log directory for the environment (works for all environment types)
    env_cfg.log_dir = log_dir

    best_params = _load_pickle_dict(args_cli.best_params_pkl) if args_cli.best_params_pkl else {}
    if best_params:
        print(f"[INFO] Loaded best params from: {args_cli.best_params_pkl}")

    effective_object_scale = float(
        _first_present_value(best_params, ("scale", "object_scale"), args_cli.object_scale)
    )
    effective_object_z_offset = float(
        _first_present_value(best_params, ("z_offset", "object_z_offset"), args_cli.object_z_offset)
    )
    effective_object_reverse_z = bool(
        _first_present_value(best_params, ("reverse_z", "object_reverse_z"), args_cli.object_reverse_z)
    )
    effective_object_offset = tuple(
        _first_present_value(best_params, ("object_offset",), tuple(args_cli.object_offset))
    )
    effective_target_object_offset = tuple(
        _first_present_value(best_params, ("target_object_offset",), tuple(args_cli.target_object_offset))
    )
    effective_object_size = tuple(
        _first_present_value(best_params, ("object_size",), tuple(args_cli.object_size))
    )

    # if best params contains only object radius, convert it to a box size fallback
    if "object_size" not in best_params and "object_radius" in best_params:
        r = float(best_params["object_radius"])
        effective_object_size = (2.0 * r, 2.0 * r, 2.0 * r)

    spring_mass_scale = float(args_cli.spring_mass_scale)
    spring_mass_z_offset = float(args_cli.spring_mass_z_offset)
    spring_mass_reverse_z = bool(args_cli.spring_mass_reverse_z)

    if args_cli.spawn_object:
        effective_object_size = tuple(args_cli.object_size)
        print(f"[INFO] Overriding object_size from CLI for spawning: {effective_object_size}")

    object_center = None
    object_points = None
    if args_cli.object_pkl is not None:
        object_center = _load_object_center_from_pkl(
            pkl_path=args_cli.object_pkl,
            frame_idx=args_cli.object_frame,
            scale=effective_object_scale,
            reverse_z=effective_object_reverse_z,
            z_offset=effective_object_z_offset,
            auto_z_shift=args_cli.object_auto_z_shift,
            offset=effective_object_offset,
            filter_visibility=args_cli.object_filter_visibility,
            filter_motion_valid=args_cli.object_filter_motion_valid,
        )
        print(f"[INFO] Loaded object center from PKL: {object_center.tolist()}")
        if args_cli.render_object_points or args_cli.target_from_object:
            object_points = _load_object_points_from_pkl(
                pkl_path=args_cli.object_pkl,
                frame_idx=args_cli.object_frame,
                scale=effective_object_scale,
                reverse_z=effective_object_reverse_z,
                z_offset=effective_object_z_offset,
                auto_z_shift=args_cli.object_auto_z_shift,
                offset=effective_object_offset,
                filter_visibility=args_cli.object_filter_visibility,
                filter_motion_valid=args_cli.object_filter_motion_valid,
            )
            print(f"[INFO] Loaded {object_points.shape[0]} object points from PKL.")

    spring_mass_points = None
    spring_mass_pairs = None
    spring_mass_ke = None
    spring_mass_kd = None
    spring_mass_particle_mass_arr = None
    spring_mass_particle_radius_arr = None

    if args_cli.spring_mass_model_json is not None:
        spring_mass_model = _load_spring_mass_from_model_json(args_cli.spring_mass_model_json)
        spring_mass_points = spring_mass_model["particle_q"].astype(np.float32)
        if spring_mass_reverse_z:
            spring_mass_points[:, 2] *= -1.0
        spring_mass_points *= float(spring_mass_scale)
        z_shift = float(spring_mass_z_offset)
        if args_cli.spring_mass_auto_z_shift and spring_mass_points.size:
            min_z = float(spring_mass_points[:, 2].min())
            if min_z <= 0.0:
                z_shift = -min_z + z_shift
        spring_mass_points[:, 2] += z_shift

        spring_mass_points = _align_points_to_table(
            spring_mass_points,
            args_cli,
            env_cfg,
            snap_xy_to_robot=args_cli.snap_object_xy_to_robot,
            snap_xy_to_table=args_cli.snap_object_xy_to_table,
            snap_to_table=args_cli.spring_mass_snap_to_table,
        )
        spring_mass_points += np.asarray(args_cli.spring_mass_offset, dtype=np.float32)
        spring_mass_pairs = spring_mass_model["spring_indices"]
        spring_mass_ke = spring_mass_model.get("spring_stiffness")
        spring_mass_kd = spring_mass_model.get("spring_damping")
        spring_mass_particle_mass_arr = spring_mass_model.get("particle_mass")
        spring_mass_particle_radius_arr = spring_mass_model.get("particle_radius")
        if spring_mass_ke is None or spring_mass_kd is None:
            raise ValueError("model.json missing spring stiffness/damping arrays.")
        if spring_mass_particle_mass_arr is None or spring_mass_particle_radius_arr is None:
            raise ValueError("model.json missing particle mass/radius arrays.")
        print(
            "[INFO] Loaded spring-mass model.json:"
            f" points={spring_mass_points.shape[0]},"
            f" springs={spring_mass_pairs.shape[0]}"
        )

    if spring_mass_points is not None and spring_mass_pairs is not None:
        def _add_spring_mass_to_builder():
            builder = NewtonManager._builder
            if builder is None:
                print("[WARN] Newton builder is not initialized; skipping spring-mass injection.")
                return
            num_worlds = int(getattr(builder, "num_worlds", 0) or 0)
            if num_worlds <= 0:
                num_worlds = 1

            pos_list = [tuple(p.tolist()) for p in spring_mass_points]
            vel_list = [(0.0, 0.0, 0.0)] * len(pos_list)
            if spring_mass_particle_mass_arr.shape[0] != len(pos_list):
                raise ValueError("model.json particle_mass length does not match particle count.")
            if spring_mass_particle_radius_arr.shape[0] != len(pos_list):
                raise ValueError("model.json particle_radius length does not match particle count.")
            mass_list = spring_mass_particle_mass_arr.astype(float).tolist()
            radius_list = spring_mass_particle_radius_arr.astype(float).tolist()

            prev_world = getattr(builder, "current_world", -1)
            for world_idx in range(num_worlds):
                builder.current_world = world_idx
                base = builder.particle_count
                builder.add_particles(pos_list, vel_list, mass_list, radius_list)
                if isinstance(spring_mass_pairs, np.ndarray):
                    pairs_iter = spring_mass_pairs.tolist()
                else:
                    pairs_iter = spring_mass_pairs
                for idx, (i, j) in enumerate(pairs_iter):
                    if idx >= spring_mass_ke.shape[0] or idx >= spring_mass_kd.shape[0]:
                        raise ValueError("model.json spring arrays do not match spring count.")
                    ke = float(spring_mass_ke[idx])
                    kd = float(spring_mass_kd[idx])
                    builder.add_spring(base + int(i), base + int(j), ke, kd, 0.0)
            builder.current_world = prev_world
            print(
                "[INFO] Added spring-mass to Newton builder:"
                f" worlds={num_worlds}, particles/world={len(pos_list)}"
            )

        NewtonManager.add_on_init_callback(_add_spring_mass_to_builder)

    if object_center is not None:
        if args_cli.snap_object_xy_to_robot:
            robot_xy = np.asarray(_get_robot_base_xy_from_cfg(env_cfg), dtype=np.float32)
            robot_xy_offset = np.asarray(args_cli.robot_xy_offset, dtype=np.float32)
            object_center[0] = float(robot_xy[0] + robot_xy_offset[0])
            object_center[1] = float(robot_xy[1] + robot_xy_offset[1])
            print(
                "[INFO] Snapped object XY to robot base:"
                f" robot_xy={robot_xy.tolist()},"
                f" robot_xy_offset={args_cli.robot_xy_offset},"
                f" object_xy=({object_center[0]:.4f}, {object_center[1]:.4f})"
            )

        snap_object_to_table = bool(args_cli.snap_object_to_table)
        if args_cli.spawn_object and args_cli.spawn_object_on_table and not args_cli.spawn_object_as_table:
            snap_object_to_table = True
        if snap_object_to_table:
            snapped_z = (
                float(args_cli.table_top_z)
                + 0.5 * float(effective_object_size[2])
                + float(args_cli.table_clearance)
            )
            object_center[2] = snapped_z
            print(
                "[INFO] Snapped object to table top:"
                f" table_top_z={args_cli.table_top_z}, object_center_z={object_center[2]:.4f}"
            )
        if args_cli.snap_object_xy_to_table:
            table_xy = np.asarray(args_cli.table_center_xy, dtype=np.float32)
            table_xy_offset = np.asarray(args_cli.table_xy_offset, dtype=np.float32)
            object_center[0] = float(table_xy[0] + table_xy_offset[0])
            object_center[1] = float(table_xy[1] + table_xy_offset[1])
            print(
                "[INFO] Snapped object XY to table center:"
                f" table_center_xy={args_cli.table_center_xy},"
                f" table_xy_offset={args_cli.table_xy_offset},"
                f" object_xy=({object_center[0]:.4f}, {object_center[1]:.4f})"
            )

    if object_points is not None:
        center_xy = object_points.mean(axis=0)[:2]
        if args_cli.snap_object_xy_to_robot:
            robot_xy = np.asarray(_get_robot_base_xy_from_cfg(env_cfg), dtype=np.float32)
            robot_xy_offset = np.asarray(args_cli.robot_xy_offset, dtype=np.float32)
            target_xy = robot_xy + robot_xy_offset
            object_points[:, 0] += float(target_xy[0] - center_xy[0])
            object_points[:, 1] += float(target_xy[1] - center_xy[1])
            center_xy = target_xy
            print(
                "[INFO] Snapped object points XY to robot base:"
                f" robot_xy={robot_xy.tolist()},"
                f" robot_xy_offset={args_cli.robot_xy_offset}"
            )
        if args_cli.snap_object_xy_to_table:
            table_xy = np.asarray(args_cli.table_center_xy, dtype=np.float32)
            table_xy_offset = np.asarray(args_cli.table_xy_offset, dtype=np.float32)
            target_xy = table_xy + table_xy_offset
            object_points[:, 0] += float(target_xy[0] - center_xy[0])
            object_points[:, 1] += float(target_xy[1] - center_xy[1])
            center_xy = target_xy
            print(
                "[INFO] Snapped object points XY to table center:"
                f" table_center_xy={args_cli.table_center_xy},"
                f" table_xy_offset={args_cli.table_xy_offset}"
            )

        snap_points_to_table = bool(args_cli.snap_object_to_table)
        if args_cli.spawn_object and args_cli.spawn_object_on_table and not args_cli.spawn_object_as_table:
            snap_points_to_table = True
        if snap_points_to_table:
            min_z = float(object_points[:, 2].min())
            target_min_z = float(args_cli.table_top_z) + float(args_cli.table_clearance)
            object_points[:, 2] += target_min_z - min_z
            print(
                "[INFO] Snapped object points to table top:"
                f" table_top_z={args_cli.table_top_z},"
                f" min_z={min_z:.4f} -> {target_min_z:.4f}"
            )

    if args_cli.target_from_object:
        target_offset = np.asarray(effective_target_object_offset, dtype=np.float32)
        target_pos = None
        if object_center is not None:
            target_pos = object_center + target_offset
            if object_points is not None and object_points.size:
                if args_cli.target_point_index is not None:
                    idx = int(args_cli.target_point_index)
                    idx = max(0, min(idx, object_points.shape[0] - 1))
                    target_pos = object_points[idx] + target_offset
                    print(f"[INFO] Using fixed object point index for target: {idx}")
                else:
                    robot_xy = np.asarray(_get_robot_base_xy_from_cfg(env_cfg), dtype=np.float32)
                    robot_pos = np.array([robot_xy[0], robot_xy[1], 0.0], dtype=np.float32)
                    d2 = np.sum((object_points - robot_pos) ** 2, axis=1)
                    closest = object_points[int(np.argmin(d2))]
                    target_pos = closest + target_offset
        elif spring_mass_points is not None and spring_mass_points.size:
            if args_cli.target_point_index is not None:
                idx = int(args_cli.target_point_index)
                idx = max(0, min(idx, spring_mass_points.shape[0] - 1))
                target_pos = spring_mass_points[idx] + target_offset
                print(f"[INFO] Using fixed spring-mass point index for target: {idx}")
            else:
                robot_xy = np.asarray(_get_robot_base_xy_from_cfg(env_cfg), dtype=np.float32)
                robot_pos = np.array([robot_xy[0], robot_xy[1], 0.0], dtype=np.float32)
                d2 = np.sum((spring_mass_points - robot_pos) ** 2, axis=1)
                closest = spring_mass_points[int(np.argmin(d2))]
                target_pos = closest + target_offset
        else:
            raise ValueError("`--target_from_object` requires `--object_pkl` or `--spring_mass_model_json`.")

        args_cli.target_pos = [float(target_pos[0]), float(target_pos[1]), float(target_pos[2])]
        print(f"[INFO] Using object-based ee target position: {args_cli.target_pos}")

    spawn_center = None
    if args_cli.spawn_object:
        if args_cli.spawn_object_as_table or object_center is None:
            spawn_center = _compute_table_object_center(
                table_center_xy=tuple(args_cli.table_center_xy),
                table_xy_offset=tuple(args_cli.table_xy_offset),
                table_top_z=float(args_cli.table_top_z),
                object_size=tuple(effective_object_size),
            )
            if object_center is None:
                print(
                    "[INFO] No PKL provided; spawning object as table using table_* settings:"
                    f" center={spawn_center.tolist()}"
                )
            else:
                print(
                    "[INFO] Spawning object as table (ignoring PKL center) using table_* settings:"
                    f" center={spawn_center.tolist()}"
                )
        else:
            spawn_center = object_center

        sx, sy, sz = effective_object_size
        env_cfg.scene.target_object = AssetBaseCfg(
            prim_path="{ENV_REGEX_NS}/TargetObject",
            spawn=sim_utils.CuboidCfg(
                size=(sx, sy, sz),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.2, 0.7, 0.95)),
            ),
            init_state=AssetBaseCfg.InitialStateCfg(
                pos=(float(spawn_center[0]), float(spawn_center[1]), float(spawn_center[2]))
            ),
        )
        print("[INFO] Spawned target object.")

    # optionally override table pose (table is defined in Reach scene cfg)
    if args_cli.table_pos is not None:
        if getattr(env_cfg.scene, "table", None) is None:
            print("[WARN] --table_pos was provided but env_cfg.scene.table is not defined; ignoring.")
        else:
            table_init = env_cfg.scene.table.init_state
            if table_init is None:
                table_init = AssetBaseCfg.InitialStateCfg()
                env_cfg.scene.table.init_state = table_init
            table_init.pos = tuple(float(v) for v in args_cli.table_pos)
            print(f"[INFO] Overriding table position to: {table_init.pos}")

    # table is now defined in the Reach scene cfg to keep train/play consistent

    # optionally pin the reach task command to a user-defined target pose
    if args_cli.target_pos is not None or args_cli.target_rpy is not None:
        if not (
            hasattr(env_cfg, "commands")
            and hasattr(env_cfg.commands, "ee_pose")
            and hasattr(env_cfg.commands.ee_pose, "ranges")
        ):
            raise ValueError(
                "The selected task does not expose `commands.ee_pose.ranges`. "
                "Use this option with reach-style tasks (e.g., Isaac-Reach-Franka-Play-v0)."
            )
        if args_cli.target_pos is not None:
            x, y, z = args_cli.target_pos
            env_cfg.commands.ee_pose.ranges.pos_x = (x, x)
            env_cfg.commands.ee_pose.ranges.pos_y = (y, y)
            env_cfg.commands.ee_pose.ranges.pos_z = (z, z)
        if args_cli.target_rpy is not None:
            roll, pitch, yaw = args_cli.target_rpy
            env_cfg.commands.ee_pose.ranges.roll = (roll, roll)
            env_cfg.commands.ee_pose.ranges.pitch = (pitch, pitch)
            env_cfg.commands.ee_pose.ranges.yaw = (yaw, yaw)

        # keep command generation deterministic at the requested pose
        env_cfg.commands.ee_pose.resampling_time_range = (4.0, 4.0)
        print(
            "[INFO] Using fixed ee_pose target:"
            f" pos={args_cli.target_pos if args_cli.target_pos is not None else 'default'},"
            f" rpy={args_cli.target_rpy if args_cli.target_rpy is not None else 'default'}"
        )

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)

    if args_cli.debug_newton_collisions:
        model = getattr(NewtonManager, "_model", None)
        collision = getattr(NewtonManager, "_collision_pipeline", None)
        cfg = getattr(NewtonManager, "_cfg", None)
        print("[INFO] Newton collision debug:")
        if model is None:
            print("  model: None (Newton model not initialized)")
        else:
            particle_count = int(getattr(model, "particle_count", 0) or 0)
            shape_count = int(getattr(model, "shape_count", 0) or 0)
            spring_count = int(getattr(model, "spring_count", 0) or 0)
            particle_grid = "set" if getattr(model, "particle_grid", None) is not None else "None"
            particle_radius = None
            if getattr(model, "particle_radius", None) is not None:
                try:
                    particle_radius = float(model.particle_radius.numpy()[0])
                except Exception:
                    particle_radius = "unavailable"
            print(f"  particle_count: {particle_count}")
            print(f"  spring_count: {spring_count}")
            print(f"  shape_count: {shape_count}")
            print(f"  particle_grid: {particle_grid}")
            print(f"  particle_radius: {particle_radius}")
        if cfg is not None and getattr(cfg, "solver_cfg", None) is not None:
            solver_cfg = cfg.solver_cfg
            solver_type = getattr(solver_cfg, "solver_type", "unknown")
            print(f"  solver_type: {solver_type}")
            if hasattr(solver_cfg, "use_mujoco_contacts"):
                print(f"  use_mujoco_contacts: {solver_cfg.use_mujoco_contacts}")
            if hasattr(solver_cfg, "disable_contacts"):
                print(f"  disable_contacts: {solver_cfg.disable_contacts}")
        if collision is None:
            print("  collision_pipeline: None")
        else:
            print("  collision_pipeline: present")
            for attr in (
                "soft_contact_max",
                "rigid_contact_max",
                "soft_contact_margin",
                "edge_sdf_iter",
                "contact_max",
            ):
                if hasattr(collision, attr):
                    print(f"  {attr}: {getattr(collision, attr)}")
    # render object points as visualization markers (Omniverse visualizer only)
    object_point_visualizer = None
    if object_points is not None and args_cli.render_object_points:
        try:
            marker_cfg = VisualizationMarkersCfg(
                prim_path="/World/ObjectPoints",
                markers={
                    "point": sim_utils.SphereCfg(
                        radius=float(args_cli.object_point_radius),
                        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.95, 0.85, 0.2)),
                    )
                },
            )
            object_point_visualizer = VisualizationMarkers(marker_cfg)
            object_point_visualizer.set_visibility(True)
            object_point_visualizer.visualize(object_points)
            print(f"[INFO] Rendered {object_points.shape[0]} object points.")
        except Exception as exc:
            print(f"[WARN] Failed to render object points (visualizer may not support markers): {exc}")

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "play"),
            "step_trigger": lambda step: step == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    print(f"[INFO]: Loading model checkpoint from: {resume_path}")
    # load previously trained model
    if agent_cfg.class_name == "OnPolicyRunner":
        runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    elif agent_cfg.class_name == "DistillationRunner":
        runner = DistillationRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    else:
        raise ValueError(f"Unsupported runner class: {agent_cfg.class_name}")
    runner.load(resume_path)

    # obtain the trained policy for inference
    policy = runner.get_inference_policy(device=env.unwrapped.device)

    # extract the neural network module
    # we do this in a try-except to maintain backwards compatibility.
    try:
        # version 2.3 onwards
        policy_nn = runner.alg.policy
    except AttributeError:
        # version 2.2 and below
        policy_nn = runner.alg.actor_critic

    # extract the normalizer
    if hasattr(policy_nn, "actor_obs_normalizer"):
        normalizer = policy_nn.actor_obs_normalizer
    elif hasattr(policy_nn, "student_obs_normalizer"):
        normalizer = policy_nn.student_obs_normalizer
    else:
        normalizer = None

    # export policy to onnx/jit
    export_model_dir = os.path.join(os.path.dirname(resume_path), "exported")
    export_policy_as_jit(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.pt")
    export_policy_as_onnx(policy_nn, normalizer=normalizer, path=export_model_dir, filename="policy.onnx")

    dt = env.unwrapped.step_dt

    # reset environment
    obs = env.get_observations()
    timestep = 0
    # simulate environment
    while is_simulation_running(simulation_app, env.unwrapped.sim):
        start_time = time.time()
        # run everything in inference mode
        with torch.inference_mode():
            # agent stepping
            actions = policy(obs)
            # env stepping
            obs, _, _, _ = env.step(actions)
        if args_cli.video:
            timestep += 1
            # Exit the play loop after recording one video
            if timestep == args_cli.video_length:
                break

        # time delay for real-time evaluation
        sleep_time = dt - (time.time() - start_time)
        if args_cli.real_time and sleep_time > 0:
            time.sleep(sleep_time)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    close_simulation(simulation_app)
