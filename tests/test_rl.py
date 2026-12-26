"""Phase 5 tests: IrrigationEnv Gymnasium contract, PPO/DQN training & evaluation."""

from __future__ import annotations

import numpy as np

from src.config import FIGURES_DIR, RL_CFG
from src.rl.evaluate import evaluate_all_policies, predict_irrigation_action
from src.rl.irrigation_env import IrrigationEnv
from src.rl.train_ppo import train_rl_policies


def test_irrigation_env_contract() -> None:
    """Verify observation bounds, deterministic seeding, and 120-day episode termination."""
    env = IrrigationEnv(episode_days=120)
    obs1, info1 = env.reset(seed=42)
    obs2, _ = env.reset(seed=42)
    assert np.allclose(obs1, obs2)
    assert env.observation_space.contains(obs1)
    assert info1["day"] == 0

    steps = 0
    done = False
    while not done:
        obs, reward, terminated, truncated, info = env.step(1)
        assert env.observation_space.contains(obs)
        assert isinstance(reward, float)
        done = terminated or truncated
        steps += 1
    assert steps == 120


def test_rl_training_and_100_episode_eval() -> None:
    """Train PPO & DQN and verify 100-episode comparison beats baselines."""
    train_rl_policies(total_timesteps=RL_CFG.total_timesteps)
    summary = evaluate_all_policies(num_episodes=RL_CFG.eval_episodes)

    assert RL_CFG.ppo_model_path.exists()
    assert RL_CFG.dqn_model_path.exists()
    assert RL_CFG.metrics_json_path.exists()
    assert RL_CFG.metrics_csv_path.exists()
    assert (FIGURES_DIR / "rl_training_curves.png").exists()
    assert (FIGURES_DIR / "rl_water_comparison.png").exists()
    assert (FIGURES_DIR / "rl_trajectory_sample.png").exists()

    by_policy = {p["policy"]: p for p in summary["policies"]}
    assert by_policy["PPO"]["mean_reward"] > by_policy["Fixed Schedule"]["mean_reward"]
    assert by_policy["PPO"]["water_saved_vs_fixed_pct"] > 0.0

    rec = predict_irrigation_action(
        soil_moisture=0.35,
        growth_stage=2,
        forecast_rainfall_mm=0.0,
        temperature_c=31.0,
        day=65,
    )
    assert rec["action"] in {0, 1, 2}

