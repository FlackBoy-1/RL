"""
main.py — Главная точка входа Cuphead RL Agent (v8.3).
Режимы:
- train: асинхронный цикл Actor-Learner с GPU DrQ, HardwareGuard, HotConfig и сохранением в metrics.db.
- eval:  честный прогон на 1.0x скорости через BetterCam + vgamepad без доступа к памяти игры.
"""

import argparse
import asyncio
from collections import deque
from pathlib import Path
import sqlite3
import mmap
import struct
import sys
import threading
import time
from typing import Any, Optional

import numpy as np

from env.cuphead_env import CupheadEnv
from training.sac_trainer import RecurrentSACTrainer
from training.seq_buffer import SequenceReplayBuffer
from utils.dashboard import DashboardProcess
from utils.hardware_guard import HardwareGuard
from utils.hot_config import HotConfig


class MetricsLogger:
    """Потокобезопасный логгер R&D-метрик в SQLite (metrics.db)."""

    def __init__(self, db_path: str | Path = "metrics.db"):
        self.db_path = Path(db_path)
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self) -> None:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL,
                    mode TEXT,
                    boss TEXT,
                    episode INTEGER,
                    total_steps INTEGER,
                    won INTEGER,
                    winrate REAL,
                    boss_hp_left REAL,
                    phase_reached INTEGER,
                    reward REAL,
                    latency_p50_ms REAL,
                    latency_p95_ms REAL,
                    steps_per_sec REAL,
                    ram_compressed_mb REAL,
                    ram_ratio REAL,
                    time_scale REAL,
                    critic_loss REAL,
                    actor_loss REAL,
                    inv_loss REAL,
                    alpha REAL,
                    gpu_temp REAL,
                    vram_used_mb INTEGER,
                    is_warmup INTEGER
                )
            """)

    def log_episode(self, row: dict[str, Any]) -> None:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO episodes (
                    ts, mode, boss, episode, total_steps, won, winrate,
                    boss_hp_left, phase_reached, reward, latency_p50_ms, latency_p95_ms,
                    steps_per_sec, ram_compressed_mb, ram_ratio, time_scale,
                    critic_loss, actor_loss, inv_loss, alpha, gpu_temp, vram_used_mb, is_warmup
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time(),
                    row["mode"],
                    row["boss"],
                    row["episode"],
                    row["total_steps"],
                    int(row["won"]),
                    row["winrate"],
                    row["boss_hp_left"],
                    row["phase_reached"],
                    row["reward"],
                    row["latency_p50_ms"],
                    row["latency_p95_ms"],
                    row["steps_per_sec"],
                    row["ram_compressed_mb"],
                    row["ram_ratio"],
                    row["time_scale"],
                    row["critic_loss"],
                    row["actor_loss"],
                    row["inv_loss"],
                    row["alpha"],
                    row["gpu_temp"],
                    row["vram_used_mb"],
                    int(row["is_warmup"]),
                ),
            )

    def get_totals(self) -> tuple[int, int]:
        """Возвращает (последний номер попытки, общее число шагов) из metrics.db."""
        if not self.db_path.exists():
            return 0, 0
        try:
            with self._lock, sqlite3.connect(self.db_path) as conn:
                row = conn.execute("SELECT MAX(episode), MAX(total_steps) FROM episodes").fetchone()
                if row and row[0] is not None:
                    return int(row[0]), int(row[1] or 0)
        except Exception:
            pass
        return 0, 0


class SmartCheckpointManager:
    """Умное сохранение лучших моделей: best_damage.pt (до первых побед) и best_winrate.pt."""

    def __init__(
        self,
        save_dir: str | Path = "checkpoints",
        save_best_damage: bool = True,
        save_best_winrate: bool = True,
    ):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.save_best_damage = bool(save_best_damage)
        self.save_best_winrate = bool(save_best_winrate)
        self.best_damage_pct: float = 0.0
        self.best_winrate: float = 0.0

    def sync_from_db(self, db_path: str | Path, ckpt_meta: Optional[dict[str, Any]] = None) -> None:
        """Восстанавливает рекорды урона и WinRate из metrics.db и метаданных чекпоинта при рестарте."""
        if ckpt_meta:
            self.best_damage_pct = max(self.best_damage_pct, float(ckpt_meta.get("damage_dealt_pct", 0.0)))
            self.best_winrate = max(self.best_winrate, float(ckpt_meta.get("winrate", 0.0)))
        p = Path(db_path)
        if not p.exists():
            return
        try:
            with sqlite3.connect(p) as conn:
                r_dmg = conn.execute("SELECT MAX(100.0 - boss_hp_left) FROM episodes WHERE mode = 'train'").fetchone()
                r_wr = conn.execute("SELECT MAX(winrate) FROM episodes WHERE mode = 'train' AND episode >= 10").fetchone()
                if r_dmg and r_dmg[0] is not None:
                    self.best_damage_pct = max(self.best_damage_pct, float(r_dmg[0]))
                if r_wr and r_wr[0] is not None:
                    self.best_winrate = max(self.best_winrate, float(r_wr[0]))
        except Exception as ex:
            print(f"[CheckpointMgr] Предупреждение чтения рекордов из БД: {ex}")

    def update(
        self,
        trainer: RecurrentSACTrainer,
        boss_hp_left_pct: float,
        winrate: float,
        episode: int,
        total_steps: int,
    ) -> list[str]:
        saved: list[str] = []
        damage_dealt_pct = max(0.0, 100.0 - boss_hp_left_pct)
        meta = {
            "episode": int(episode),
            "total_steps": int(total_steps),
            "winrate": float(winrate),
            "damage_dealt_pct": float(damage_dealt_pct),
        }

        if self.save_best_damage and damage_dealt_pct > self.best_damage_pct + 0.5:
            self.best_damage_pct = damage_dealt_pct
            trainer.save_checkpoint(self.save_dir / "best_damage.pt", extra_meta=meta)
            saved.append(f"best_damage.pt ({damage_dealt_pct:.1f}% урона)")

        if self.save_best_winrate and winrate > self.best_winrate and episode >= 10:
            self.best_winrate = winrate
            trainer.save_checkpoint(self.save_dir / "best_winrate.pt", extra_meta=meta)
            saved.append(f"best_winrate.pt (WR {winrate * 100:.1f}%)")

        if episode > 0 and episode % 150 == 0:
            milestone_name = f"ep_{episode:04d}.pt"
            trainer.save_checkpoint(self.save_dir / milestone_name, extra_meta=meta)
            saved.append(milestone_name)

        if episode % 25 == 0:
            trainer.save_checkpoint(self.save_dir / "latest.pt", extra_meta=meta)

        return saved
class AsyncRLRunner:
    """Оркестратор потоков Actor (среда) и Learner (GPU обучение)."""

    def __init__(
        self,
        config_path: str = "config.yaml",
        mode: str = "train",
        boss: Optional[str] = None,
        checkpoint: Optional[str] = None,
        freeze_cnn_steps: int = 0,
        dry_run: bool = False,
    ):
        self.config_path = config_path
        self.mode = mode.lower()
        self.boss = boss
        self.freeze_cnn_steps = int(freeze_cnn_steps)
        self.dry_run = bool(dry_run)

        self.hot_cfg = HotConfig(config_path)
        self.trainer = RecurrentSACTrainer(config_path)
        self._resumed_from_ckpt = bool(checkpoint)
        self._ckpt_meta: dict[str, Any] = {}
        if checkpoint:
            self._ckpt_meta = self.trainer.load_checkpoint(checkpoint)
            print(f"[Init] Загружен чекпоинт {checkpoint} | meta={self._ckpt_meta}")

        buf_cap = int(self.hot_cfg.get_nested("buffer", "max_size") or 180_000)
        seq_len = int(self.hot_cfg.get_nested("buffer", "sequence_length") or self.hot_cfg.get_nested("training", "seq_len") or 20)
        jpeg_q = int(self.hot_cfg.get_nested("buffer", "jpeg_quality") or 85)

        self.buffer = SequenceReplayBuffer(capacity=buf_cap, seq_len=seq_len, jpeg_quality=jpeg_q)
        save_best_dmg = bool(self.hot_cfg.get_nested("checkpoints", "save_best_damage") if self.hot_cfg.get_nested("checkpoints", "save_best_damage") is not None else True)
        save_best_wr = bool(self.hot_cfg.get_nested("checkpoints", "save_best_winrate") if self.hot_cfg.get_nested("checkpoints", "save_best_winrate") is not None else True)
        self.ckpt_mgr = SmartCheckpointManager("checkpoints", save_best_damage=save_best_dmg, save_best_winrate=save_best_wr)
        self.metrics_db = MetricsLogger("metrics.db")
        self.ckpt_mgr.sync_from_db(self.metrics_db.db_path, self._ckpt_meta)

        self.guard = HardwareGuard(
            config_path,
            check_interval=2.0,
            on_emergency_save=lambda: self.trainer.save_checkpoint("checkpoints/emergency_hw.pt"),
        )

        self.env = CupheadEnv(
            config_path=config_path,
            mode=self.mode,
            target_boss=self.boss,
            mock_mode=self.dry_run,
        )

        self._stop_event = threading.Event()
        self._gpu_lock = threading.Lock()
        self._is_resetting = False
        self._current_level_mode = "Level"
        self._batch_scale = 1.0
        self._last_learner_metrics: dict[str, float] = {}
        # Крошечный буфер Shared Memory для тепловой карты внимания (1 байт active + 9*16 float32 = 577 байт)
        self._attn_mm = mmap.mmap(-1, 1 + 9 * 16 * 4, "CupheadRL_AttnMem")
        self._attn_mm[0] = 0


    def _learner_worker(self, warmup_steps: int, batch_size: int) -> None:
        """Фоновый поток обучения нейросети на RTX 3050."""
        import torch
        started_msg = False
        while not self._stop_event.is_set():
            if len(self.buffer) < warmup_steps:
                time.sleep(0.03)
                continue
            if not started_msg:
                print(f"\n[Learner] Буфер прогрет ({len(self.buffer)} шагов)! Запускаю градиентное обучение на {self.trainer.device}...\n")
                started_msg = True

            if self.trainer.update_steps * 2 >= len(self.buffer):
                time.sleep(0.03)
                continue

            if self._is_resetting:
                time.sleep(0.06)
                continue

            eff_batch = max(4, int(batch_size * self._batch_scale))
            try:
                batch = self.buffer.sample(batch_size=eff_batch)
                with self._gpu_lock:
                    self._last_learner_metrics = self.trainer.update(batch, level_mode=self._current_level_mode)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                self._batch_scale = max(0.25, self._batch_scale * 0.5)
                print("[Learner] Внимание: нехватка VRAM -> уменьшаю батч в 2 раза и чищу кэш CUDA.")
                time.sleep(0.2)
            except RuntimeError:
                time.sleep(0.02)
                continue
            except Exception as ex:
                print(f"[Learner] Предупреждение шага обучения: {ex}")
                time.sleep(0.1)

            time.sleep(0.002)

    def run_train(self, max_episodes: int = 5000) -> None:
        warmup_steps = int(self.hot_cfg.get_nested("training", "warmup_steps") or 2000)
        batch_size = int(self.hot_cfg.get_nested("training", "batch_size") or 16)
        if self._resumed_from_ckpt:
            warmup_steps = min(warmup_steps, 1500)
        if self.dry_run:
            warmup_steps = 80
            batch_size = 4

        learner_thread = threading.Thread(
            target=self._learner_worker, args=(warmup_steps, batch_size), daemon=True
        )
        learner_thread.start()

        db_ep, db_steps = self.metrics_db.get_totals()
        start_ep = max(db_ep, int(self._ckpt_meta.get("episode", 0)))
        total_steps = max(db_steps, int(self._ckpt_meta.get("total_steps", 0)))

        recent_latencies: deque[float] = deque(maxlen=300)
        last_applied_ts = 1.0

        print(
            f"[Train] Старт обучения | Boss={self.boss or 'Current'} | Попытка #{start_ep + 1} | "
            f"Шагов в базе: {total_steps:,} | Warmup буфера: {warmup_steps} | Device={self.trainer.device}"
        )

        if not self.dry_run:
            import socket
            def _is_game_listening() -> bool:
                try:
                    with socket.create_connection((self.env.host, self.env.port), timeout=0.3):
                        return True
                except OSError:
                    return False

            if not _is_game_listening():
                print(f"[Train] Игра Cuphead.exe ещё не запущена (порт {self.env.port} закрыт). Запустите игру — жду подключения...")
                while not self._stop_event.is_set() and not _is_game_listening():
                    time.sleep(0.5)
                if self._stop_event.is_set():
                    return
                print("[Train] Игра обнаружена! Подключаюсь к BridgeServer...")

        # Запрещаем Windows гасить экран и уходить в автоблокировку во время обучения
        if sys.platform == "win32" and not self.dry_run:
            try:
                import ctypes
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000002)
            except Exception:
                pass

        last_ep = start_ep
        last_wr = float(self._ckpt_meta.get("winrate", 0.0))

        try:
            waiting_for_battle = False
            for ep in range(start_ep + 1, start_ep + max_episodes + 1):
                if self._stop_event.is_set():
                    break

                if sys.platform == "win32" and not self.dry_run and ep % 10 == 0:
                    try:
                        import ctypes
                        ctypes.windll.user32.mouse_event(0x0001, 0, 0, 0, 0)
                    except Exception:
                        pass

                if waiting_for_battle and not self.dry_run:
                    print("[Train] Пауза: вы вышли из боя в меню/на карту. Зайдите на любого босса для продолжения...")
                    while not self._stop_event.is_set():
                        self.env._run_coro(self.env.client.send_action({"horizontal": 0, "vertical": 0, "jump_parry": 0, "special": 0}))
                        self.env._run_coro(self.env.client.read_message())
                        t_msg = self.env._run_coro(self.env.client.query_telemetry()) or {}
                        if t_msg.get("in_level", False):
                            print("[Train] Бой обнаружен! Возобновляем обучение...")
                            waiting_for_battle = False
                            break
                        time.sleep(0.25)

                self._is_resetting = True
                try:
                    obs, info = self.env.reset(options={"attempt": ep - 1})
                finally:
                    self._is_resetting = False
                self._current_level_mode = info.get("level_mode", "Level")
                hidden = self.trainer.encoder.init_hidden(1, self.trainer.device)
                done = False
                ep_steps = 0
                max_ep_timer = 0.0
                ep_start_t = time.perf_counter()

                while not done and not self._stop_event.is_set():
                    # Проверка заморозки CNN на первых N шагах трансфера
                    if self.freeze_cnn_steps > 0:
                        self.trainer.set_cnn_frozen(total_steps < self.freeze_cnn_steps)

                    # Проверка аппаратных лимитов (температура GPU и RAM)
                    cur_p95 = float(np.percentile(recent_latencies, 95)) if len(recent_latencies) >= 10 else 0.0
                    hw = self.guard.check(step_latency_ms=cur_p95)
                    self._batch_scale = hw.batch_scale
                    # Гарантируем минимум 1 ГБ (~100 000 сжатых шагов) под буфер в любом случае
                    ram_used_mb = self.buffer.ram_stats["compressed_mb"]
                    self.buffer.allow_growth = (hw.ram_level == "normal") or (ram_used_mb < 1024.0)

                    if hw.paused and not self.dry_run:
                        time.sleep(1.0)
                        continue

                    if not self.dry_run and abs(hw.time_scale - last_applied_ts) >= 0.2:
                        self.env.set_time_scale(hw.time_scale)
                        last_applied_ts = hw.time_scale

                    # Быстрый инференс Actor под блокировкой GPU
                    with self._gpu_lock:
                        action, hidden, attn_map = self.trainer.select_action(
                            obs["frames"], obs["hud"], hidden, level_mode=self._current_level_mode
                        )

                    next_obs, reward, term, trunc, step_info = self.env.step(action)
                    cur_t = float(step_info.get("episode_timer", 0.0))
                    if cur_t > max_ep_timer:
                        max_ep_timer = cur_t
                    actual_spd = float(step_info.get("telemetry", {}).get("actual_time_scale", last_applied_ts))
                    if actual_spd <= 1.15:
                        self._attn_mm[0] = 1
                        self._attn_mm[1:] = np.ascontiguousarray(attn_map, dtype=np.float32).tobytes()
                    else:
                        self._attn_mm[0] = 0
                    done = term or trunc
                    self._current_level_mode = step_info.get("level_mode", self._current_level_mode)
                    if step_info.get("manual_exit", False):
                        waiting_for_battle = True
                        break

                    cur_rgb = np.transpose(obs["frames"][-3:], (1, 2, 0))
                    self.buffer.add(
                        latest_rgb=cur_rgb,
                        hud=obs["hud"],
                        action=action,
                        reward=reward,
                        done=done,
                    )

                    obs = next_obs
                    total_steps += 1
                    ep_steps += 1
                    recent_latencies.append(step_info["step_latency_ms"])

                    if self.hot_cfg.reload():
                        self.guard._load_config()
                        self.env.rewards._load_config()
                        new_max_ts = float(self.hot_cfg.get_nested("hardware_guard", "time_scale_control", "max_multiplier") or 4.0)
                        if last_applied_ts > new_max_ts and not self.dry_run:
                            last_applied_ts = new_max_ts
                            self.env.set_time_scale(last_applied_ts)

                # Пропускаем технические 1-шаговые обрывки перезагрузки сцены
                if ep_steps < 2:
                    continue

                # Итоги эпизода
                won = bool(step_info.get("episode_won", False))
                wr = float(step_info.get("winrate", 0.0))
                boss_left = float(step_info.get("boss_hp_percent", 0.0))
                ep_rew = float(step_info.get("episode_reward", 0.0))
                ram_st = self.buffer.ram_stats
                p50 = float(np.percentile(recent_latencies, 50)) if recent_latencies else 0.0
                p95 = float(np.percentile(recent_latencies, 95)) if recent_latencies else 0.0

                tel_end = step_info.get("telemetry", {})
                actual_spd = float(tel_end.get("actual_time_scale", last_applied_ts))
                phase_reached = int(tel_end.get("phase", 1))
                ep_dur = max(0.05, time.perf_counter() - ep_start_t)
                sps = ep_steps / ep_dur
                end_timer = float(tel_end.get("episode_timer", 0.0))
                final_timer = max(max_ep_timer, end_timer)
                ingame_sec = final_timer if final_timer > 0.0 else (ep_steps / 60.0)
                ingame_sps = ep_steps / max(0.05, ingame_sec)
                lm = self._last_learner_metrics

                last_ep = ep
                last_wr = wr
                saved_notes = self.ckpt_mgr.update(self.trainer, boss_left, wr, ep, total_steps)
                self.metrics_db.log_episode({
                    "mode": "train",
                    "boss": self.boss or "current",
                    "episode": ep,
                    "total_steps": total_steps,
                    "won": won,
                    "winrate": wr,
                    "boss_hp_left": boss_left,
                    "phase_reached": phase_reached,
                    "reward": ep_rew,
                    "latency_p50_ms": p50,
                    "latency_p95_ms": p95,
                    "steps_per_sec": sps,
                    "ram_compressed_mb": ram_st["compressed_mb"],
                    "ram_ratio": ram_st["compression_ratio"],
                    "time_scale": actual_spd,
                    "critic_loss": lm.get("critic_loss", 0.0),
                    "actor_loss": lm.get("actor_loss", 0.0),
                    "inv_loss": lm.get("inv_loss", 0.0),
                    "alpha": lm.get("alpha", self.trainer.init_alpha),
                    "gpu_temp": hw.gpu_temp or 0.0,
                    "vram_used_mb": hw.used_vram_mb or 0,
                    "is_warmup": len(self.buffer) < warmup_steps,
                })

                status = "WIN!" if won else f"BossHP: {boss_left:5.1f}%"
                save_str = f" | SAVED: {', '.join(saved_notes)}" if saved_notes else ""
                f8_tag = " [F8]" if actual_spd + 0.15 < last_applied_ts else ""
                print(
                    f"Ep {ep:04d} | Steps: {total_steps:7d} (+{ep_steps:3d}, {ingame_sec:4.1f}s, {sps:4.1f}Hz / {ingame_sps:4.1f}Hz-ig) | {status} | "
                    f"Rew: {ep_rew:6.2f} | Lat(p95): {p95:4.1f}ms | RAM: {ram_st['compressed_mb']:.1f}MB | "
                    f"Speed: {actual_spd:.1f}x{f8_tag}{save_str}"
                )
                if ep % 10 == 0 and lm:
                    print(
                        f"   [Diag] Буфер в ОЗУ: {int(ram_st['size']):,} шагов | Обновлений GPU: {int(lm.get('update_steps', 0)):,} | "
                        f"Возраст батча: ~{int(lm.get('avg_age_steps', 0)):,} шагов назад | "
                        f"Боевых примеров в батче: {lm.get('combat_share_pct', 0.0):.0f}% | MeanRew: {lm.get('batch_mean_rew', 0.0):+.3f}"
                    )
        except KeyboardInterrupt:
            print("\n[Train] Остановка пользователем (Ctrl+C)...")
        finally:
            if sys.platform == "win32" and not self.dry_run:
                try:
                    import ctypes
                    ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
                except Exception:
                    pass
            self._stop_event.set()
            learner_thread.join(timeout=2.0)
            self.trainer.save_checkpoint(
                "checkpoints/latest.pt",
                extra_meta={
                    "episode": int(last_ep),
                    "total_steps": int(total_steps),
                    "winrate": float(last_wr),
                    "damage_dealt_pct": float(self.ckpt_mgr.best_damage_pct),
                },
            )
            try:
                self._attn_mm[0] = 0
                self._attn_mm.close()
            except Exception:
                pass
            self.env.close()
            self.guard.shutdown()
    def run_eval(self, num_episodes: int = 20) -> None:
        """Честный прогон на 1.0x скорости через BetterCam + vgamepad."""
        print(f"[Eval] Честный прогон ({num_episodes} попыток, скорость 1.0x)...")
        wins = 0
        try:
            for ep in range(1, num_episodes + 1):
                obs, info = self.env.reset()
                hidden = self.trainer.encoder.init_hidden(1, self.trainer.device)
                done = False
                while not done:
                    lvl_mode = info.get("level_mode", "Level")
                    action, hidden, _ = self.trainer.select_action(
                        obs["frames"], obs["hud"], hidden, level_mode=lvl_mode, deterministic=True
                    )
                    obs, _, term, trunc, info = self.env.step(action)
                    done = term or trunc

                won = bool(info.get("episode_won", False))
                wins += int(won)
                print(f"[Eval] Попытка {ep}/{num_episodes}: {'ПОБЕДА' if won else 'Поражение'} | BossHP: {info['boss_hp_percent']:.1f}%")
            print(f"[Eval] Итоговый честный WinRate (1.0x): {wins}/{num_episodes} ({wins/max(1, num_episodes)*100:.1f}%)")
        finally:
            self.env.close()


def _run_dry_test() -> None:
    """Автономный интеграционный тест полного пайплайна Actor-Learner без запущенной игры."""
    from env.telemetry_client import _handle_mock_client

    print("=" * 60)
    print("ИНТЕГРАЦИОННЫЙ DRY-RUN ТЕСТ: main.py (Actor + Learner + SQLite)")
    print("=" * 60)

    srv_loop = asyncio.new_event_loop()
    holder: list[Any] = []

    def _srv():
        asyncio.set_event_loop(srv_loop)
        s = srv_loop.run_until_complete(asyncio.start_server(_handle_mock_client, "127.0.0.1", 0))
        holder.append(s)
        srv_loop.run_forever()

    threading.Thread(target=_srv, daemon=True).start()
    while not holder:
        time.sleep(0.01)
    port = holder[0].sockets[0].getsockname()[1]

    runner = AsyncRLRunner(config_path="config.yaml", mode="train", dry_run=True)
    runner.env.port = port
    runner.env.client.port = port
    runner.env.max_episode_steps = 50

    runner.run_train(max_episodes=2)
    srv_loop.call_soon_threadsafe(srv_loop.stop)
    assert Path("checkpoints/latest.pt").exists(), "Не сохранён checkpoints/latest.pt"
    assert Path("metrics.db").exists(), "Не создана база metrics.db"
    print("ИНТЕГРАЦИОННЫЙ ТЕСТ ПРОЙДЕН УСПЕШНО!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Cuphead RL Agent (v8.3)")
    parser.add_argument("mode", nargs="?", default="train", choices=["train", "eval", "dry-run"], help="Режим работы")
    parser.add_argument("--config", default="config.yaml", help="Путь к config.yaml")
    parser.add_argument("--boss", default=None, help="Имя босса для телепортации (напр. Veggies, Slime, Frogs)")
    parser.add_argument("--checkpoint", default=None, help="Путь к чекпоинту .pt для продолжения/EVAL")
    parser.add_argument("--freeze-cnn-steps", type=int, default=0, help="Заморозить CNN на первые N шагов")
    parser.add_argument("--episodes", type=int, default=5000, help="Максимум эпизодов")
    parser.add_argument("--dashboard", action="store_true", help="Открыть нативное окно графиков DearPyGui")
    args = parser.parse_args()

    if args.mode == "dry-run":
        _run_dry_test()
        return

    dash = DashboardProcess("metrics.db", args.config) if args.dashboard else None
    if dash is not None:
        dash.start()

    try:
        runner = AsyncRLRunner(
            config_path=args.config,
            mode=args.mode,
            boss=args.boss,
            checkpoint=args.checkpoint,
            freeze_cnn_steps=args.freeze_cnn_steps,
        )
        if args.mode == "train":
            runner.run_train(max_episodes=args.episodes)
        else:
            runner.run_eval(num_episodes=args.episodes)
    finally:
        if dash is not None:
            dash.stop()


if __name__ == "__main__":
    main()
