"""Custom Gymnasium environment simulating a 120-day stochastic crop irrigation season."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from src.config import RL_CFG

# Action -> irrigation volume in mm
ACTION_WATER_MM: dict[int, float] = {
    0: 0.0,   # No irrigation
    1: 12.0,  # Light irrigation
    2: 25.0,  # Heavy irrigation
}

ACTION_LABELS: dict[int, str] = {
    0: "No Water (0 mm)",
    1: "Light Irrigation (12 mm)",
    2: "Heavy Irrigation (25 mm)",
}

# Stage parameters: (name, start_day, end_day, moist_low, moist_high, yield_weight, kc)
_GROWTH_STAGES: tuple[tuple[str, int, int, float, float, float, float], ...] = (
    ("Initial", 0, 20, 0.42, 0.72, 0.9, 0.65),
    ("Vegetative", 20, 55, 0.45, 0.75, 1.1, 0.95),
    ("Flowering", 55, 90, 0.50, 0.78, 1.5, 1.15),
    ("Ripening", 90, 120, 0.35, 0.62, 1.0, 0.75),
)


class IrrigationEnv(gym.Env):
    """120-day stochastic soil-water balance Gymnasium environment.

    Observation (Box(5,), float32 in [0, 1]):
        [soil_moisture, growth_stage_norm, forecast_rainfall_norm, temperature_norm, day_norm]
    Actions (Discrete(3)):
        0 = No Water (0 mm), 1 = Light (12 mm), 2 = Heavy (25 mm)
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, episode_days: int = RL_CFG.episode_days) -> None:
        super().__init__()
        self.episode_days = int(episode_days)
        self.observation_space = spaces.Box(
            low=0.0,
            high=1.0,
            shape=(5,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(3)

        self.day: int = 0
        self.soil_moisture: float = 0.55
        self.temperature_c: float = 25.0
        self.forecast_rain_mm: float = 0.0
        self.actual_rain_mm: float = 0.0
        self.total_water_mm: float = 0.0

    def _get_stage_info(self, day: int) -> tuple[int, str, float, float, float, float]:
        for idx, (name, start, end, m_low, m_high, weight, kc) in enumerate(_GROWTH_STAGES):
            if start <= day < end:
                return idx, name, m_low, m_high, weight, kc
        last = _GROWTH_STAGES[-1]
        return 3, last[0], last[3], last[4], last[5], last[6]

    def _sample_weather_for_day(self, day: int) -> tuple[float, float, float]:
        """Sample daily temperature (C), noisy 24h rain forecast (mm), and true rain (mm)."""
        seasonal = 24.0 + 7.5 * np.sin(np.pi * day / max(1, self.episode_days))
        temp_c = float(np.clip(seasonal + self.np_random.normal(0.0, 2.2), 12.0, 40.0))

        # Stochastic rain occurrence (~22% chance) with correlated forecast
        rain_occurs = self.np_random.random() < 0.22
        if rain_occurs:
            actual_rain = float(np.clip(self.np_random.gamma(shape=2.2, scale=6.5), 2.0, 38.0))
            forecast_rain = float(np.clip(actual_rain + self.np_random.normal(0.0, 2.5), 0.0, 40.0))
        else:
            actual_rain = 0.0
            # Occasional small false-positive drizzle in forecast
            forecast_rain = (
                float(np.clip(self.np_random.uniform(0.0, 4.0), 0.0, 40.0))
                if self.np_random.random() < 0.10
                else 0.0
            )
        return temp_c, forecast_rain, actual_rain

    def _get_obs(self) -> np.ndarray:
        stage_idx, _, _, _, _, _ = self._get_stage_info(self.day)
        obs = np.array(
            [
                np.clip(self.soil_moisture, 0.0, 1.0),
                np.clip(stage_idx / 3.0, 0.0, 1.0),
                np.clip(self.forecast_rain_mm / 40.0, 0.0, 1.0),
                np.clip((self.temperature_c - 10.0) / 30.0, 0.0, 1.0),
                np.clip(self.day / max(1, self.episode_days), 0.0, 1.0),
            ],
            dtype=np.float32,
        )
        return obs

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.day = 0
        self.soil_moisture = float(self.np_random.uniform(0.48, 0.62))
        self.total_water_mm = 0.0
        self.temperature_c, self.forecast_rain_mm, self.actual_rain_mm = self._sample_weather_for_day(0)
        stage_idx, stage_name, m_low, m_high, _, _ = self._get_stage_info(0)
        info = {
            "day": self.day,
            "stage": stage_name,
            "stage_idx": stage_idx,
            "healthy_band": (m_low, m_high),
            "temperature_c": round(self.temperature_c, 2),
            "forecast_rain_mm": round(self.forecast_rain_mm, 2),
        }
        return self._get_obs(), info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        action_int = int(action)
        if action_int not in ACTION_WATER_MM:
            raise ValueError(f"Invalid action {action}; expected 0, 1, or 2.")

        water_mm = ACTION_WATER_MM[action_int]
        self.total_water_mm += water_mm

        stage_idx, stage_name, m_low, m_high, yield_weight, kc = self._get_stage_info(self.day)

        # Soil water balance update (1 mm ~ 0.0115 normalized root-zone moisture)
        irrigation_gain = water_mm * 0.0115
        rain_gain = self.actual_rain_mm * 0.0105
        temp_norm = np.clip((self.temperature_c - 10.0) / 30.0, 0.0, 1.0)
        evapotranspiration = 0.028 + 0.032 * temp_norm + 0.022 * kc
        drainage = max(0.0, (self.soil_moisture + irrigation_gain + rain_gain - 0.85) * 0.35)

        next_moisture = float(
            np.clip(
                self.soil_moisture + irrigation_gain + rain_gain - evapotranspiration - drainage,
                0.0,
                1.0,
            )
        )

        # Reward computation: yield proxy + water cost + over/under-watering penalties
        in_healthy_band = m_low <= next_moisture <= m_high
        if in_healthy_band:
            yield_reward = 1.5 * yield_weight
            under_penalty = 0.0
            over_penalty = 0.0
        elif next_moisture < m_low:
            deficit = m_low - next_moisture
            yield_reward = max(0.0, 0.8 * yield_weight * (1.0 - deficit * 3.0))
            under_penalty = (4.5 * deficit + (1.2 if next_moisture < 0.28 else 0.0)) * yield_weight
            over_penalty = 0.0
        else:
            excess = next_moisture - m_high
            yield_reward = max(0.0, 1.0 * yield_weight * (1.0 - excess * 2.5))
            under_penalty = 0.0
            over_penalty = 3.5 * excess

        water_cost = 0.032 * water_mm
        reward = float(yield_reward - water_cost - under_penalty - over_penalty)

        self.soil_moisture = next_moisture
        realized_rain = self.actual_rain_mm
        realized_temp = self.temperature_c

        self.day += 1
        terminated = self.day >= self.episode_days
        truncated = False

        if not terminated:
            self.temperature_c, self.forecast_rain_mm, self.actual_rain_mm = (
                self._sample_weather_for_day(self.day)
            )

        info = {
            "day": self.day,
            "stage": stage_name,
            "stage_idx": stage_idx,
            "action_label": ACTION_LABELS[action_int],
            "water_mm": water_mm,
            "total_water_mm": round(self.total_water_mm, 2),
            "soil_moisture": round(self.soil_moisture, 4),
            "actual_rain_mm": round(realized_rain, 2),
            "temperature_c": round(realized_temp, 2),
            "in_healthy_band": in_healthy_band,
            "healthy_band": (m_low, m_high),
        }
        return self._get_obs(), reward, terminated, truncated, info

