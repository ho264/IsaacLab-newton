#!/usr/bin/env python3
"""Parse RSL-RL train console logs and append a markdown summary."""

from __future__ import annotations

import argparse
import datetime as dt
import re
from pathlib import Path


ITER_RE = re.compile(r"Learning iteration\s+(\d+)/(\d+)")
FLOAT_RE = re.compile(r"(-?\d+(?:\.\d+)?)")

KEY_MAP = {
    "Mean reward:": "mean_reward",
    "Episode_Reward/end_effector_position_tracking:": "ee_reward_left",
    "Episode_Reward/end_effector_position_tracking_fine_grained:": "ee_reward_right",
    "Metrics/ee_pose/position_error:": "ee_pose_position_error",
    "Episode_Reward/action_rate:": "action_rate_reward",
    "Episode_Reward/joint_vel:": "joint_vel_reward",
}


def _extract_float(line: str) -> float | None:
    m = FLOAT_RE.search(line)
    if not m:
        return None
    return float(m.group(1))


def parse_iterations(log_text: str) -> list[dict]:
    rows: list[dict] = []
    current: dict | None = None

    for raw in log_text.splitlines():
        line = raw.strip()
        m_iter = ITER_RE.search(line)
        if m_iter:
            if current is not None:
                rows.append(current)
            current = {
                "iter": int(m_iter.group(1)),
                "iter_max": int(m_iter.group(2)),
            }
            continue
        if current is None:
            continue
        for prefix, key in KEY_MAP.items():
            if line.startswith(prefix):
                value = _extract_float(line)
                if value is not None:
                    current[key] = value
                break

    if current is not None:
        rows.append(current)
    return rows


def make_markdown(run_name: str, stage_mode: str, rows: list[dict], checkpoints: list[int]) -> str:
    now = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    out: list[str] = []
    out.append(f"\n## Auto Parsed Run: `{run_name}`")
    out.append(f"- Timestamp: {now}")
    out.append(f"- Stage mode: `{stage_mode}`")

    if not rows:
        out.append("- Parsed iterations: none")
        return "\n".join(out) + "\n"

    latest = rows[-1]
    out.append(f"- Latest iteration: `{latest.get('iter', '-')}/{latest.get('iter_max', '-')}`")
    out.append("")
    out.append("| Iteration | Mean reward | EE pos reward (L) | EE pos reward (R) | ee_pose position_error | action_rate reward | joint_vel reward |")
    out.append("|---:|---:|---:|---:|---:|---:|---:|")

    by_iter = {int(r["iter"]): r for r in rows if "iter" in r}
    selected: list[dict] = []
    for c in checkpoints:
        if c in by_iter:
            selected.append(by_iter[c])
    if latest not in selected:
        selected.append(latest)

    for r in selected:
        out.append(
            "| {iter} | {mean_reward:.4f} | {ee_reward_left:.4f} | {ee_reward_right:.4f} | {ee_pose_position_error:.4f} | {action_rate_reward:.4f} | {joint_vel_reward:.4f} |".format(
                iter=int(r.get("iter", -1)),
                mean_reward=float(r.get("mean_reward", float("nan"))),
                ee_reward_left=float(r.get("ee_reward_left", float("nan"))),
                ee_reward_right=float(r.get("ee_reward_right", float("nan"))),
                ee_pose_position_error=float(r.get("ee_pose_position_error", float("nan"))),
                action_rate_reward=float(r.get("action_rate_reward", float("nan"))),
                joint_vel_reward=float(r.get("joint_vel_reward", float("nan"))),
            )
        )

    return "\n".join(out) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Append parsed train metrics to AI_WORKER_TRAINING_LOG.md.")
    parser.add_argument("--input", required=True, help="Path to console log text file (captured with tee).")
    parser.add_argument("--md", default="AI_WORKER_TRAINING_LOG.md", help="Markdown file to append summary to.")
    parser.add_argument("--run-name", default="unknown_run", help="Run name label.")
    parser.add_argument("--stage-mode", default="posture", help="Stage mode label.")
    parser.add_argument(
        "--checkpoints",
        default="50,100,150,200,300",
        help="Comma-separated checkpoint iterations to include if present.",
    )
    args = parser.parse_args()

    inp = Path(args.input)
    md_path = Path(args.md)
    if not inp.is_file():
        raise FileNotFoundError(f"Input log file not found: {inp}")

    text = inp.read_text(encoding="utf-8", errors="ignore")
    rows = parse_iterations(text)
    checkpoints = [int(x) for x in args.checkpoints.split(",") if x.strip()]
    snippet = make_markdown(args.run_name, args.stage_mode, rows, checkpoints)

    with md_path.open("a", encoding="utf-8") as f:
        f.write(snippet)

    print(f"[OK] Appended parsed summary to {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
