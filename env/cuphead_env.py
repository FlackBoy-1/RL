"""
env/cuphead_env.py — Среда обучения CupheadEnv (gymnasium.Env).
Объединяет:
- TelemetryClient (асинхронная связь с BridgeServer C#-мода)
- FrameProvider (захват 256x144 и стек 4 кадров)
- Actuator (факторизованные рычаги + Selective Sticky / vgamepad)
- RewardCalculator (двухфазные награды + бонус смены фаз)
"""

import asyncio
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import gymnasium as gym
from gymnasium import spaces
import sys
import numpy as np
import yaml

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from env.actuator import Actuator
from env.frame_provider import FrameProvider
from env.telemetry_client import TelemetryClient
from training.rewards import RewardCalculator


class CupheadEnv(gym.Env):
    """Среда обучения с подкреплением для Cuphead (TRAIN и EVAL контуры)."""

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        config_path: str | Path = "config.yaml",
        mode: str = "train",
        target_boss: Optional[str] = None,
        mock_mode: bool = False,
    ):
        super().__init__()
        self.config_path = Path(config_path)
        self.mode = mode.lower().strip()
        if self.mode not in ("train", "eval"):
            raise ValueError(f"Неизвестный режим CupheadEnv: {mode}")

        self.target_boss = target_boss
        self.mock_mode = bool(mock_mode)

        self._load_config()

        # Пространство наблюдений: стек 4 RGB кадров (12, 144, 256) + 3 HUD-признака
        self.observation_space = spaces.Dict({
            "frames": spaces.Box(low=0, high=255, shape=(12, 144, 256), dtype=np.uint8),
            "hud": spaces.Box(low=0.0, high=1.0, shape=(3,), dtype=np.float32),
        })

        # Максимальное пространство действий (GroundBossHead): [horiz(3), vert(3), jump(2), special(4)]
        self.action_space = spaces.MultiDiscrete([3, 3, 2, 4])

        self._loop = asyncio.new_event_loop()
        self._loop_thread = threading.Thread(target=self._run_loop, daemon=True)
        self._loop_thread.start()

        self.client = TelemetryClient(host=self.host, port=self.port)
        self.rewards = RewardCalculator(config_path=self.config_path)
        self.actuator = Actuator(mode=self.mode, sticky_prob=self.sticky_prob)

        if self.mock_mode:
            self.frame_provider: Optional[FrameProvider] = None
        else:
            self.frame_provider = FrameProvider(mode=self.mode, stack_size=4)

        self._connected = False
        self._current_level_mode = "Level"
        self._step_count = 0
        self._last_latest_rgb = np.zeros((144, 256, 3), dtype=np.uint8)
    def _load_config(self) -> None:
        raw: Dict[str, Any] = {}
        if self.config_path.exists():
            with open(self.config_path, "r", encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}

        env_cfg = raw.get("env", {})
        act_cfg = raw.get("actions", {}).get("sticky_actions", {})
        self.host: str = str(env_cfg.get("bridge_host", "127.0.0.1"))
        self.port: int = int(env_cfg.get("bridge_port", 5000))
        sticky_enabled = bool(act_cfg.get("enabled", True))
        self.sticky_prob: float = float(act_cfg.get("horizontal_probability", 0.0)) if sticky_enabled else 0.0
        if hasattr(self, "actuator"):
            self.actuator.sticky_prob = self.sticky_prob
        # Минимум 2800 шагов (~140 сек на 20 Hz), чтобы не обрывать долгие 3-фазные бои по таймауту
        self.max_episode_steps: int = max(2800, int(env_cfg.get("max_episode_steps", 2800)))
        self.step_interval_sec: float = 1.0 / float(env_cfg.get("target_step_hz", 30.0))

    def _run_loop(self) -> None:
        asyncio.set_event_loop(self._loop)
        self._loop.run_forever()

    def _run_coro(self, coro: Any, timeout: float = 5.0) -> Any:
        fut = asyncio.run_coroutine_threadsafe(coro, self._loop)
        return fut.result(timeout=timeout)

    def _ensure_connected(self) -> None:
        if self._connected and self.client.is_connected:
            return
        ok = self._run_coro(self.client.connect())
        if not ok:
            raise ConnectionError(f"Не удалось подключиться к BridgeServer ({self.host}:{self.port})")
        self._connected = True

    def set_time_scale(self, multiplier: float) -> bool:
        """Динамическое изменение скорости движка Unity (только в режиме TRAIN)."""
        if self.mode != "train":
            return False
        self._ensure_connected()
        ok = self._run_coro(self.client.set_time_scale(multiplier))
        if ok:
            self._run_coro(self.client.read_message())
        return bool(ok)

    def teleport_to_boss(self, boss_name: str, attempt: int = -1) -> bool:
        """Телепортация к целевому боссу (строго в режиме TRAIN)."""
        if self.mode != "train":
            return False
        self._ensure_connected()
        ok = self._run_coro(self.client.teleport(boss_name, attempt=attempt))
        if ok:
            self._run_coro(self.client.read_message())
        return bool(ok)

    @staticmethod
    def _extract_hud(telemetry: Dict[str, Any]) -> np.ndarray:
        hp = np.clip(float(telemetry.get("hero_hp", 3)) / 3.0, 0.0, 1.0)
        super_m = np.clip(float(telemetry.get("super_meter", 0.0)) / 50.0, 0.0, 1.0)
        grounded = 1.0 if telemetry.get("is_grounded", True) else 0.0
        return np.array([hp, super_m, grounded], dtype=np.float32)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        super().reset(seed=seed)
        self._ensure_connected()
        self.actuator.reset()
        self.rewards.reset()
        self._step_count = 0

        boss_override = (options or {}).get("boss_name", self.target_boss)
        attempt_idx = int((options or {}).get("attempt", -1))

        def _trigger_reload() -> None:
            if self.mode != "train":
                return
            if boss_override:
                self.teleport_to_boss(str(boss_override), attempt=attempt_idx)
            else:
                self._run_coro(self.client.reset(attempt=attempt_idx))
                self._run_coro(self.client.read_message())

        _trigger_reload()

        # Ждём завершения загрузки уровня Unity (пока episode_active=True и episode_done=False)
        neutral = {"horizontal": 0, "vertical": 0, "jump_parry": 0, "special": 0}
        tel: Dict[str, Any] = {}
        last_retry = time.perf_counter()
        deadline = last_retry + 15.0
        while True:
            self._run_coro(self.client.send_action(neutral))
            self._run_coro(self.client.read_message())
            tel = self._run_coro(self.client.query_telemetry()) or {}
            if self.mock_mode:
                break
            cur_timer = float(tel.get("timer", tel.get("episode_timer", 0.0)))
            in_combat = bool(tel.get("combat_active", False)) or (cur_timer >= 2.0)
            if tel.get("episode_active", False) and not tel.get("episode_done", False) and in_combat:
                break
            now = time.perf_counter()
            if now - last_retry >= 6.0:
                _trigger_reload()
                last_retry = now
            if now >= deadline:
                break
            time.sleep(0.03)
        self._current_level_mode = str(tel.get("level_mode", "Level"))
        self._start_attempt_id = int(tel.get("attempt_id", 0))

        if self.mock_mode or self.frame_provider is None:
            frames = np.zeros((12, 144, 256), dtype=np.uint8)
            self._last_latest_rgb = np.zeros((144, 256, 3), dtype=np.uint8)
        else:
            frames = self.frame_provider.reset()
            self._last_latest_rgb = np.transpose(frames[-3:], (1, 2, 0))

        obs = {"frames": frames, "hud": self._extract_hud(tel)}
        info = {
            "telemetry": tel,
            "level_mode": self._current_level_mode,
            "latest_rgb": self._last_latest_rgb,
        }
        return obs, info
    def step(
        self, action: Sequence[int]
    ) -> tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        t0 = time.perf_counter()
        self._ensure_connected()
        self._step_count += 1

        if self._current_level_mode.lower() == "plane" and len(action) != 3:
            raise ValueError(f"Ожидалось 3 оси действий для режима Plane, получено {len(action)}: {action}")

        cmd = self.actuator.step(action, level_mode=self._current_level_mode)
        cmd["ep_reward"] = round(float(self.rewards.episode_reward), 2)
        neutral = {"horizontal": 0, "vertical": 0, "jump_parry": 0, "special": 0}

        # 1. Применяем действие в C#: сервер дождётся конца рендера кадра и сразу вернёт телеметрию этого тика
        self._run_coro(self.client.send_action(cmd))
        tel = self._run_coro(self.client.read_message()) or {}
        if tel.get("type") != "telemetry":
            tel = self._run_coro(self.client.query_telemetry()) or {}

        while not self.mock_mode and tel.get("is_paused", False):
            self._run_coro(self.client.send_action(neutral))
            tel = self._run_coro(self.client.read_message()) or {}
            time.sleep(0.1)

        # 2. Забираем отрендеренный кадр из SharedMemory (уже готов после WaitNextFrame в C#)
        if self.mock_mode or self.frame_provider is None:
            frames = np.zeros((12, 144, 256), dtype=np.uint8)
            latest_rgb = self._last_latest_rgb
        else:
            frames, latest_rgb = self.frame_provider.step(wait_new=False)
            self._last_latest_rgb = latest_rgb

        self._current_level_mode = str(tel.get("level_mode", self._current_level_mode))
        if "phase" in tel:
            try:
                tel["phase"] = max(1, min(3, int(tel["phase"])))
            except (TypeError, ValueError):
                tel["phase"] = 1
        reward = self.rewards.compute(tel)

        manual_exit = bool(tel.get("manual_exit", False)) or (not bool(tel.get("in_level", True)) and not self.mock_mode)
        attempt_changed = (not self.mock_mode) and (int(tel.get("attempt_id", self._start_attempt_id)) != self._start_attempt_id)
        terminated = bool(tel.get("episode_done", False)) or manual_exit or attempt_changed
        won = bool(tel.get("episode_won", False)) and not manual_exit
        cur_ep_timer = float(tel.get("timer", tel.get("episode_timer", 0.0)))
        cur_ph_lim = max(1, min(3, int(tel.get("phase", 1))))
        if cur_ph_lim >= 3:
            eff_max_steps = self.max_episode_steps
        else:
            eff_max_steps = min(self.max_episode_steps, int(round((self.max_episode_steps / 3.0) * 1.10 * cur_ph_lim)))
        stagnant_trunc = (not self.mock_mode) and self.rewards.is_stagnant(cur_ep_timer, timeout_sec=18.0)
        truncated = (not terminated) and ((self._step_count >= eff_max_steps) or stagnant_trunc)

        if terminated:
            self.rewards.record_episode_result(won)

        # Выравнивание частоты 20 Hz выполняется по полному циклу шага в main.py (включая GPU-инференс)

        if self._current_level_mode.lower() == "plane":
            raw_plane_spec = max(0, min(2, int(action[2]))) if len(action) > 2 else 0
            applied_act = [cmd["horizontal"], cmd["vertical"], raw_plane_spec, 0]
        else:
            applied_act = [cmd["horizontal"], cmd["vertical"], cmd["jump_parry"], cmd["special"]]
        latency_ms = (time.perf_counter() - t0) * 1000.0
        obs = {"frames": frames, "hud": self._extract_hud(tel)}
        info = {
            "telemetry": tel,
            "level_mode": self._current_level_mode,
            "episode_won": won,
            "manual_exit": manual_exit,
            "truncated": bool(truncated),
            "winrate": self.rewards.winrate,
            "episode_reward": self.rewards.episode_reward,
            "boss_hp_percent": float(tel.get("boss_hp_percent", 0.0)),
            "episode_timer": float(tel.get("timer", tel.get("episode_timer", 0.0))),
            "step_latency_ms": latency_ms,
            "latest_rgb": latest_rgb,
            "applied_action": applied_act,
        }
        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        try:
            self.actuator.close()
        except Exception:
            pass
        if self.frame_provider is not None:
            try:
                self.frame_provider.close()
            except Exception:
                pass
        if self._connected:
            try:
                self._run_coro(self.client.close())
            except Exception:
                pass
            self._connected = False
        if self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)


if __name__ == "__main__":
    print("=" * 60)
    print("SMOKE-ТЕСТ: env/cuphead_env.py")
    print("=" * 60)

    from env.telemetry_client import _handle_mock_client

    # Запускаем встроенный mock-сервер Unity для автономной проверки среды
    srv_loop = asyncio.new_event_loop()
    server_holder: list[Any] = []

    def _start_mock_server():
        asyncio.set_event_loop(srv_loop)
        srv = srv_loop.run_until_complete(asyncio.start_server(_handle_mock_client, "127.0.0.1", 0))
        server_holder.append(srv)
        srv_loop.run_forever()

    srv_thread = threading.Thread(target=_start_mock_server, daemon=True)
    srv_thread.start()
    while not server_holder:
        time.sleep(0.01)

    mock_port = server_holder[0].sockets[0].getsockname()[1]

    env = CupheadEnv(config_path="config.yaml", mode="train", mock_mode=True)
    env.port = mock_port
    env.client.port = mock_port

    obs, info = env.reset()
    assert obs["frames"].shape == (12, 144, 256) and obs["frames"].dtype == np.uint8
    assert obs["hud"].shape == (3,) and obs["hud"].dtype == np.float32

    assert env.set_time_scale(3.5) is True

    latencies = []
    for _ in range(50):
        act = env.action_space.sample()
        obs, rew, term, trunc, info = env.step(act)
        assert obs["frames"].shape == (12, 144, 256)
        assert obs["hud"].shape == (3,)
        assert isinstance(rew, float)
        latencies.append(info["step_latency_ms"])

    env.close()
    srv_loop.call_soon_threadsafe(srv_loop.stop)

    print(f"50 шагов среды Gymnasium: OK | Средняя задержка шага: {np.mean(latencies):.3f} мс")
    print("SMOKE-ТЕСТ ПРОЙДЕН УСПЕШНО!")
