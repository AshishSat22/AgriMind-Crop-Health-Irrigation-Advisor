"""Evaluate PPO and DQN vs Fixed Schedule & Threshold Rule over 100 seeded episodes."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from stable_baselines3 import DQN, PPO

from src.config import FIGURES_DIR, RL_CFG, ensure_directories
from src.rl.irrigation_env import IrrigationEnv
from src.rl.train_ppo import train_rl_policies
from src.utils import get_logger, save_csv, save_figure, save_json

logger = get_logger(__name__)

PolicyFn = Callable[[np.ndarray, int], int]


def fixed_schedule_policy(_obs: np.ndarray, day: int) -> int:
    """Baseline 1: Apply light irrigation (12 mm) every 3 days regardless of weather."""
    return 1 if (day % 3 == 0) else 0


def threshold_rule_policy(obs: np.ndarray, _day: int) -> int:
    """Baseline 2: Reactive soil-moisture threshold rule without rainfall forecast awareness."""
    moisture = float(obs[0])
    if moisture < 0.34:
        return 2
    if moisture < 0.48:
        return 1
    return 0


def run_episode(
    env: IrrigationEnv,
    policy_fn: PolicyFn,
    seed: int,
    record_trajectory: bool = False,
) -> dict[str, Any]:
    """Simulate a single seeded 120-day episode and collect metrics."""
    obs, _ = env.reset(seed=seed)
    total_reward = 0.0
    healthy_days = 0
    trajectory: list[dict[str, Any]] = []

    done = False
    day = 0
    while not done:
        action = int(policy_fn(obs, day))
        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        total_reward += float(reward)
        if info["in_healthy_band"]:
            healthy_days += 1
        if record_trajectory:
            trajectory.append(
                {
                    "day": info["day"],
                    "soil_moisture": info["soil_moisture"],
                    "water_mm": info["water_mm"],
                    "rain_mm": info["actual_rain_mm"],
                    "temperature_c": info["temperature_c"],
                    "stage": info["stage"],
                    "band_low": info["healthy_band"][0],
                    "band_high": info["healthy_band"][1],
                }
            )
        day += 1

    return {
        "total_reward": float(total_reward),
        "total_water_mm": float(env.total_water_mm),
        "healthy_day_pct": float(100.0 * healthy_days / max(1, env.episode_days)),
        "trajectory": trajectory,
    }


def _plot_water_comparison(df_summary: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8))

    palette = ["#8c8c8c", "#d95f02", "#2166ac", "#1b7837"]
    sns.barplot(data=df_summary, x="policy", y="mean_reward", hue="policy", palette=palette, legend=False, ax=ax1)
    ax1.set_title("Mean Episode Reward (100 Seeded Episodes)")
    ax1.set_xlabel("")
    ax1.set_ylabel("Mean Cumulative Reward")
    ax1.tick_params(axis="x", labelsize=8.5)
    for container in ax1.containers:
        ax1.bar_label(container, fmt="%.1f", fontsize=9, padding=2)

    sns.barplot(data=df_summary, x="policy", y="mean_water_mm", hue="policy", palette=palette, legend=False, ax=ax2)
    ax2.set_title("Mean Seasonal Water Used (mm)")
    ax2.set_xlabel("")
    ax2.set_ylabel("Total Water Applied (mm)")
    ax2.tick_params(axis="x", labelsize=8.5)
    for idx, row in df_summary.iterrows():
        ax2.text(
            idx,
            row["mean_water_mm"] + 10,
            f"{row['mean_water_mm']:.0f} mm\n({row['water_saved_vs_fixed_pct']:+.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    ax2.set_ylim(0, df_summary["mean_water_mm"].max() * 1.22)

    save_figure(fig, out_path)


def _plot_sample_trajectory(
    ppo_traj: list[dict[str, Any]],
    fixed_traj: list[dict[str, Any]],
    out_path: Path,
) -> None:
    df_ppo = pd.DataFrame(ppo_traj)
    df_fix = pd.DataFrame(fixed_traj)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)

    ax1.fill_between(
        df_ppo["day"],
        df_ppo["band_low"],
        df_ppo["band_high"],
        color="#c7e9c0",
        alpha=0.55,
        label="Healthy Moisture Band",
    )
    ax1.plot(df_ppo["day"], df_ppo["soil_moisture"], color="#1b7837", linewidth=2, label="PPO Policy")
    ax1.plot(df_fix["day"], df_fix["soil_moisture"], color="#7f7f7f", linestyle="--", linewidth=1.6, label="Fixed Schedule")
    ax1.set_ylabel("Normalized Soil Moisture")
    ax1.set_title("120-Day Irrigation Trajectory (Sample Episode, Seed=42)")
    ax1.legend(loc="upper right")
    ax1.grid(alpha=0.25)

    ax2.bar(df_ppo["day"] - 0.18, df_ppo["water_mm"], width=0.35, color="#1b7837", label="PPO Irrigation (mm)")
    ax2.bar(df_fix["day"] + 0.18, df_fix["water_mm"], width=0.35, color="#9e9e9e", alpha=0.7, label="Fixed Irrigation (mm)")
    ax2.plot(df_ppo["day"], df_ppo["rain_mm"], color="#2b8cbe", linewidth=1.4, label="Rainfall (mm)")
    ax2.set_xlabel("Season Day")
    ax2.set_ylabel("Water / Rain (mm)")
    ax2.legend(loc="upper right")
    ax2.grid(alpha=0.25)

    save_figure(fig, out_path)


def evaluate_all_policies(
    num_episodes: int = RL_CFG.eval_episodes,
    base_seed: int = 1000,
) -> dict[str, Any]:
    """Compare Fixed Schedule, Threshold Rule, DQN, and PPO over 100 seeded episodes."""
    ensure_directories()
    if not RL_CFG.ppo_model_path.exists() or not RL_CFG.dqn_model_path.exists():
        train_rl_policies()

    ppo_model = PPO.load(str(RL_CFG.ppo_model_path), device="cpu")
    dqn_model = DQN.load(str(RL_CFG.dqn_model_path), device="cpu")

    policies: dict[str, PolicyFn] = {
        "Fixed Schedule": fixed_schedule_policy,
        "Threshold Rule": threshold_rule_policy,
        "DQN": lambda obs, _day: int(dqn_model.predict(obs, deterministic=True)[0]),
        "PPO": lambda obs, _day: int(ppo_model.predict(obs, deterministic=True)[0]),
    }

    env = IrrigationEnv(episode_days=RL_CFG.episode_days)
    raw_rows: list[dict[str, Any]] = []
    trajectories: dict[str, list[dict[str, Any]]] = {}

    for name, fn in policies.items():
        rewards: list[float] = []
        waters: list[float] = []
        healthy_pcts: list[float] = []
        for ep in range(num_episodes):
            ep_seed = base_seed + ep
            res = run_episode(env, fn, seed=ep_seed, record_trajectory=(ep == 0))
            rewards.append(res["total_reward"])
            waters.append(res["total_water_mm"])
            healthy_pcts.append(res["healthy_day_pct"])
            if ep == 0:
                trajectories[name] = res["trajectory"]

        raw_rows.append(
            {
                "policy": name,
                "mean_reward": round(float(np.mean(rewards)), 2),
                "std_reward": round(float(np.std(rewards)), 2),
                "mean_water_mm": round(float(np.mean(waters)), 2),
                "std_water_mm": round(float(np.std(waters)), 2),
                "mean_healthy_day_pct": round(float(np.mean(healthy_pcts)), 2),
            }
        )

    fixed_water = next(r["mean_water_mm"] for r in raw_rows if r["policy"] == "Fixed Schedule")
    for row in raw_rows:
        saved_pct = 100.0 * (fixed_water - row["mean_water_mm"]) / max(1e-6, fixed_water)
        row["water_saved_vs_fixed_pct"] = round(float(saved_pct), 2)

    df_summary = pd.DataFrame(raw_rows)
    save_csv(df_summary, RL_CFG.metrics_csv_path)
    _plot_water_comparison(df_summary, FIGURES_DIR / "rl_water_comparison.png")
    _plot_sample_trajectory(
        trajectories["PPO"],
        trajectories["Fixed Schedule"],
        FIGURES_DIR / "rl_trajectory_sample.png",
    )

    summary = {
        "eval_episodes": num_episodes,
        "episode_days": RL_CFG.episode_days,
        "policies": raw_rows,
    }
    save_json(summary, RL_CFG.metrics_json_path)
    logger.info("RL Evaluation (%d episodes):\n%s", num_episodes, df_summary.to_string(index=False))
    return summary


_CACHED_PPO: PPO | None = None


def predict_irrigation_action(
    soil_moisture: float,
    growth_stage: int,
    forecast_rainfall_mm: float,
    temperature_c: float,
    day: int,
) -> dict[str, Any]:
    """Recommend single-day irrigation action using the trained PPO policy."""
    global _CACHED_PPO
    if _CACHED_PPO is None:
        if not RL_CFG.ppo_model_path.exists():
            train_rl_policies()
        _CACHED_PPO = PPO.load(str(RL_CFG.ppo_model_path), device="cpu")

    obs = np.array(
        [
            np.clip(soil_moisture, 0.0, 1.0),
            np.clip(growth_stage / 3.0, 0.0, 1.0),
            np.clip(forecast_rainfall_mm / 40.0, 0.0, 1.0),
            np.clip((temperature_c - 10.0) / 30.0, 0.0, 1.0),
            np.clip(day / max(1, RL_CFG.episode_days), 0.0, 1.0),
        ],
        dtype=np.float32,
    )
    action, _ = _CACHED_PPO.predict(obs, deterministic=True)
    action_int = int(action)
    from src.rl.irrigation_env import ACTION_LABELS, ACTION_WATER_MM

    return {
        "action": action_int,
        "recommendation": ACTION_LABELS[action_int],
        "water_mm": ACTION_WATER_MM[action_int],
        "inputs": {
            "soil_moisture": round(float(soil_moisture), 3),
            "growth_stage": int(growth_stage),
            "forecast_rainfall_mm": round(float(forecast_rainfall_mm), 1),
            "temperature_c": round(float(temperature_c), 1),
            "day": int(day),
        },
    }


if __name__ == "__main__":
    evaluate_all_policies()

