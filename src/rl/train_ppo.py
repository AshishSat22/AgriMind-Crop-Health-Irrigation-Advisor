"""Train Stable-Baselines3 PPO and DQN policies on IrrigationEnv."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import DQN, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor

from src.config import FIGURES_DIR, RL_CFG, ensure_directories
from src.rl.irrigation_env import IrrigationEnv
from src.utils import get_logger, save_figure, set_global_seed

logger = get_logger(__name__)


class _RewardHistoryCallback(BaseCallback):
    """Collect per-episode rewards during SB3 training for learning curve plots."""

    def __init__(self) -> None:
        super().__init__()
        self.episode_rewards: list[float] = []
        self.episode_timesteps: list[int] = []

    def _on_step(self) -> bool:
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.episode_rewards.append(float(info["episode"]["r"]))
                self.episode_timesteps.append(int(self.num_timesteps))
        return True


def _plot_rl_training_curves(
    ppo_cb: _RewardHistoryCallback,
    dqn_cb: _RewardHistoryCallback,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))

    for label, cb, color in (
        ("PPO", ppo_cb, "#1b7837"),
        ("DQN", dqn_cb, "#2166ac"),
    ):
        if not cb.episode_rewards:
            continue
        series = pd.Series(cb.episode_rewards)
        smooth = series.rolling(window=max(3, min(15, len(series) // 4)), min_periods=1).mean()
        ax.plot(cb.episode_timesteps, cb.episode_rewards, alpha=0.22, color=color)
        ax.plot(cb.episode_timesteps, smooth, linewidth=2.2, color=color, label=f"{label} (Smoothed)")

    ax.set_title("RL Irrigation Policy Training Curves (120-Day Season)", fontsize=13)
    ax.set_xlabel("Training Timesteps")
    ax.set_ylabel("Episode Cumulative Reward")
    ax.grid(alpha=0.3)
    ax.legend()
    save_figure(fig, out_path)


def train_rl_policies(
    total_timesteps: int = RL_CFG.total_timesteps,
    seed: int = RL_CFG.random_state,
) -> dict[str, Any]:
    """Train PPO and DQN agents on IrrigationEnv and save model checkpoints + curves."""
    ensure_directories()
    set_global_seed(seed)

    # Train PPO
    ppo_env = Monitor(IrrigationEnv(episode_days=RL_CFG.episode_days))
    ppo_env.reset(seed=seed)
    ppo_cb = _RewardHistoryCallback()
    ppo_model = PPO(
        "MlpPolicy",
        ppo_env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        seed=seed,
        verbose=0,
    )
    logger.info("Training PPO on IrrigationEnv for %d timesteps...", total_timesteps)
    ppo_model.learn(total_timesteps=total_timesteps, callback=ppo_cb)
    ppo_model.save(str(RL_CFG.ppo_model_path))
    logger.info("Saved PPO model to %s", RL_CFG.ppo_model_path)

    # Train DQN
    dqn_env = Monitor(IrrigationEnv(episode_days=RL_CFG.episode_days))
    dqn_env.reset(seed=seed + 1)
    dqn_cb = _RewardHistoryCallback()
    dqn_model = DQN(
        "MlpPolicy",
        dqn_env,
        learning_rate=5e-4,
        buffer_size=20_000,
        learning_starts=1000,
        batch_size=64,
        gamma=0.99,
        exploration_fraction=0.35,
        target_update_interval=500,
        seed=seed,
        verbose=0,
    )
    logger.info("Training DQN on IrrigationEnv for %d timesteps...", total_timesteps)
    dqn_model.learn(total_timesteps=total_timesteps, callback=dqn_cb)
    dqn_model.save(str(RL_CFG.dqn_model_path))
    logger.info("Saved DQN model to %s", RL_CFG.dqn_model_path)

    _plot_rl_training_curves(ppo_cb, dqn_cb, FIGURES_DIR / "rl_training_curves.png")

    return {
        "total_timesteps": total_timesteps,
        "ppo_episodes": len(ppo_cb.episode_rewards),
        "ppo_final_mean_reward": round(float(np.mean(ppo_cb.episode_rewards[-10:])), 2)
        if ppo_cb.episode_rewards
        else 0.0,
        "dqn_episodes": len(dqn_cb.episode_rewards),
        "dqn_final_mean_reward": round(float(np.mean(dqn_cb.episode_rewards[-10:])), 2)
        if dqn_cb.episode_rewards
        else 0.0,
    }


if __name__ == "__main__":
    train_rl_policies()

