"""
main.py — Главная точка входа Cuphead RL Agent (v8.3).
Режимы:
- train: асинхронный цикл Actor-Learner с GPU DrQ, HardwareGuard, HotConfig и сохранением в metrics.db.
- eval:  честный прогон на 1.0x скорости через BetterCam + vgamepad без доступа к памяти игры.
"""

import argparse
import asyncio
from collections import deque
import copy
from pathlib import Path
import sqlite3
import mmap
import random
import struct
import sys
import threading
import time
from typing import Any, Optional

import numpy as np
import torch

from env.cuphead_env import CupheadEnv
from training.sac_trainer import RecurrentSACTrainer
from training.seq_buffer import SequenceReplayBuffer
from utils.dashboard import DashboardProcess
from utils.hardware_guard import HardwareGuard
from utils.hot_config import HotConfig
from utils.run_logger import RunLogger


class MetricsLogger:
    """Потокобезопасный логгер R&D-метрик в SQLite (metrics.db)."""

    def __init__(self, db_path: str | Path = "metrics.db"):
        self.db_path = Path(db_path)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, timeout=10.0, check_same_thread=False)
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("""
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
                    is_warmup INTEGER,
                    survival_sec REAL,
                    entropy REAL DEFAULT 0.0,
                    branch_id INTEGER DEFAULT 1
                )
            """)
            for col_sql in (
                "ALTER TABLE episodes ADD COLUMN survival_sec REAL DEFAULT 0.0;",
                "ALTER TABLE episodes ADD COLUMN entropy REAL DEFAULT 0.0;",
                "ALTER TABLE episodes ADD COLUMN branch_id INTEGER DEFAULT 1;",
            ):
                try:
                    self._conn.execute(col_sql)
                except Exception:
                    pass
            self._conn.commit()

    def resolve_branch(self, ckpt_ep: Optional[int]) -> tuple[int, int, int]:
        """Определяет branch_id и стартовые (episode, total_steps). При откате назад создаёт новую ветку без удаления старых данных."""
        with self._lock:
            max_b_row = self._conn.execute("SELECT MAX(COALESCE(branch_id, 1)) FROM episodes").fetchone()
            cur_branch = int(max_b_row[0]) if (max_b_row and max_b_row[0] is not None) else 1

            row = self._conn.execute(
                "SELECT MAX(episode), MAX(total_steps) FROM episodes WHERE COALESCE(branch_id, 1) = ?",
                (cur_branch,),
            ).fetchone()
            db_ep = int(row[0]) if (row and row[0] is not None) else 0
            db_steps = int(row[1]) if (row and row[1] is not None) else 0

            if ckpt_ep is not None and ckpt_ep > 0 and db_ep > ckpt_ep:
                new_branch = cur_branch + 1
                print(
                    f"[Branch] Обнаружен откат с Ep #{db_ep} на чекпоинт Ep #{ckpt_ep} -> открыта новая ветка branch_id={new_branch} (история в БД сохранена)."
                )
                return new_branch, int(ckpt_ep), 0

            return cur_branch, db_ep, db_steps

    def load_phase_history(self, branch_id: int, maxlen: int = 30) -> dict[int, deque[int]]:
        """Восстанавливает историю прохождения фаз из активной ветки БД при рестарте."""
        hist: dict[int, deque[int]] = {1: deque(maxlen=maxlen), 2: deque(maxlen=maxlen), 3: deque(maxlen=maxlen)}
        try:
            with self._lock:
                rows = self._conn.execute(
                    "SELECT won, phase_reached FROM episodes WHERE mode = 'train' AND COALESCE(branch_id, 1) = ? ORDER BY id ASC",
                    (int(branch_id),),
                ).fetchall()
            for won_v, ph_v in rows:
                won_b = bool(won_v)
                ph_r = max(1, min(3, int(ph_v or 1)))
                hist[1].append(1 if (ph_r >= 2 or won_b) else 0)
                if ph_r >= 2:
                    hist[2].append(1 if (ph_r >= 3 or won_b) else 0)
                if ph_r >= 3:
                    hist[3].append(1 if won_b else 0)
        except Exception:
            pass
        return hist

    def log_episode(self, row: dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO episodes (
                    ts, mode, boss, episode, total_steps, won, winrate,
                    boss_hp_left, phase_reached, reward, latency_p50_ms, latency_p95_ms,
                    steps_per_sec, ram_compressed_mb, ram_ratio, time_scale,
                    critic_loss, actor_loss, inv_loss, alpha, gpu_temp, vram_used_mb,
                    is_warmup, survival_sec, entropy, branch_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                    float(row.get("survival_sec", 0.0)),
                    float(row.get("entropy", 0.0)),
                    int(row.get("branch_id", 1)),
                ),
            )
            self._conn.commit()

    def get_totals(self, branch_id: Optional[int] = None) -> tuple[int, int]:
        """Возвращает (последний номер попытки, общее число шагов) из metrics.db."""
        try:
            with self._lock:
                if branch_id is not None:
                    row = self._conn.execute(
                        "SELECT MAX(episode), MAX(total_steps) FROM episodes WHERE COALESCE(branch_id, 1) = ?",
                        (int(branch_id),),
                    ).fetchone()
                else:
                    row = self._conn.execute("SELECT MAX(episode), MAX(total_steps) FROM episodes").fetchone()
                if row and row[0] is not None:
                    return int(row[0]), int(row[1] or 0)
        except Exception:
            pass
        return 0, 0

    def close(self) -> None:
        try:
            with self._lock:
                self._conn.close()
        except Exception:
            pass


class SmartCheckpointManager:
    """Раздельное сохранение лучших моделей: best_damage.pt, best_dps.pt, best_winrate.pt и best_ph1/2/3.pt."""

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
        self.best_phase_reached: int = 1
        self.best_dps_score: float = -1e9
        self.best_winrate: float = 0.0
        self.best_phase_wr: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0}
        self.resume_suffix: str = ""

    def configure_resume_suffix(self, branch_id: int, resumed_from_latest: bool) -> None:
        """При откате назад (не с latest.pt) защищает старые best_*.pt, добавляя суффикс _resume_N."""
        if int(branch_id) <= 1 or resumed_from_latest:
            self.resume_suffix = ""
        else:
            self.resume_suffix = f"_resume_{int(branch_id) - 1}"
            print(f"[CheckpointMgr] Ветка #{branch_id}: лучшие модели будут сохраняться с пометкой '{self.resume_suffix}' (оригиналы защищены).")

    def _best_name(self, stem: str) -> str:
        return f"{stem}{self.resume_suffix}.pt"

    def sync_from_db(
        self,
        db_path: str | Path,
        ckpt_meta: Optional[dict[str, Any]] = None,
        branch_id: int = 1,
        max_ep_limit: Optional[int] = None,
    ) -> None:
        """Восстанавливает все рекорды из активной (или родительской до max_ep_limit) ветки metrics.db."""
        if ckpt_meta:
            self.best_damage_pct = max(self.best_damage_pct, float(ckpt_meta.get("damage_dealt_pct", 0.0)))
            self.best_phase_reached = max(self.best_phase_reached, int(ckpt_meta.get("phase_reached", 1)))
            self.best_dps_score = max(self.best_dps_score, float(ckpt_meta.get("dps_score", -1e9)))
            self.best_winrate = max(self.best_winrate, float(ckpt_meta.get("winrate", 0.0)))
        p = Path(db_path)
        if not p.exists():
            return
        try:
            with sqlite3.connect(p) as conn:
                if max_ep_limit is not None and int(max_ep_limit) > 0:
                    rows = conn.execute(
                        "SELECT episode, won, winrate, boss_hp_left, phase_reached, survival_sec FROM episodes WHERE mode = 'train' AND episode <= ? ORDER BY id ASC",
                        (int(max_ep_limit),),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT episode, won, winrate, boss_hp_left, phase_reached, survival_sec FROM episodes WHERE mode = 'train' AND COALESCE(branch_id, 1) = ? ORDER BY id ASC",
                        (int(branch_id),),
                    ).fetchall()
            ph_h: dict[int, deque[int]] = {1: deque(maxlen=60), 2: deque(maxlen=60), 3: deque(maxlen=60)}
            for ep_v, won_v, wr_v, hp_l, ph_v, surv_v in rows:
                won_b = bool(won_v)
                ph_r = max(1, min(3, int(ph_v or 1)))
                dmg = max(0.0, 100.0 - float(hp_l or 100.0))
                self.best_damage_pct = max(self.best_damage_pct, dmg)
                self.best_phase_reached = max(self.best_phase_reached, ph_r)
                dps_sc = ph_r * 1000.0 + dmg * 10.0 - float(surv_v or 0.0) * 0.15
                self.best_dps_score = max(self.best_dps_score, dps_sc)
                if int(ep_v or 0) >= 15:
                    self.best_winrate = max(self.best_winrate, float(wr_v or 0.0))
                ph_h[1].append(1 if (ph_r >= 2 or won_b) else 0)
                if ph_r >= 2:
                    ph_h[2].append(1 if (ph_r >= 3 or won_b) else 0)
                if ph_r >= 3:
                    ph_h[3].append(1 if won_b else 0)
                for p_id in (1, 2, 3):
                    if len(ph_h[p_id]) >= 15:
                        self.best_phase_wr[p_id] = max(self.best_phase_wr[p_id], sum(ph_h[p_id]) / len(ph_h[p_id]))
        except Exception as ex:
            print(f"[CheckpointMgr] Предупреждение чтения рекордов из БД: {ex}")

    def update(
        self,
        trainer: RecurrentSACTrainer,
        boss_hp_left_pct: float,
        winrate: float,
        episode: int,
        total_steps: int,
        phase_reached: int = 1,
        hero_hp: int = 0,
        survival_sec: float = 0.0,
        branch_id: int = 1,
        phase_clear_rates: Optional[dict[int, float]] = None,
        phase_visit_counts: Optional[dict[int, int]] = None,
    ) -> list[str]:
        saved: list[str] = []
        damage_dealt_pct = max(0.0, 100.0 - boss_hp_left_pct)
        dps_score = float(phase_reached) * 1000.0 + damage_dealt_pct * 10.0 + float(hero_hp) * 5.0 - float(survival_sec) * 0.15
        meta = {
            "episode": int(episode),
            "total_steps": int(total_steps),
            "winrate": float(winrate),
            "damage_dealt_pct": float(damage_dealt_pct),
            "phase_reached": int(phase_reached),
            "dps_score": float(dps_score),
            "branch_id": int(branch_id),
        }

        # 1. Максимальный прогресс (фаза + снятый урон)
        is_new_progress = (phase_reached > self.best_phase_reached) or (
            phase_reached == self.best_phase_reached and damage_dealt_pct > self.best_damage_pct + 0.5
        )
        if self.save_best_damage and is_new_progress:
            self.best_phase_reached = max(self.best_phase_reached, int(phase_reached))
            self.best_damage_pct = max(self.best_damage_pct, float(damage_dealt_pct))
            fn_dmg = self._best_name("best_damage")
            trainer.save_checkpoint(self.save_dir / fn_dmg, extra_meta=meta)
            saved.append(f"{fn_dmg} (Ph{phase_reached}, {damage_dealt_pct:.1f}%)")

        # 2. Лучший темп и чистота боя (DPS + остаток HP)
        if self.save_best_damage and damage_dealt_pct >= 25.0 and dps_score > self.best_dps_score + 0.5:
            self.best_dps_score = dps_score
            fn_dps = self._best_name("best_dps")
            trainer.save_checkpoint(self.save_dir / fn_dps, extra_meta=meta)
            saved.append(f"{fn_dps} (Ph{phase_reached}, {damage_dealt_pct:.1f}%, {survival_sec:.1f}s, HP:{hero_hp})")

        # 3. Общий лучший WinRate (после 15 попыток)
        if self.save_best_winrate and episode >= 15 and winrate > self.best_winrate:
            self.best_winrate = winrate
            fn_wr = self._best_name("best_winrate")
            trainer.save_checkpoint(self.save_dir / fn_wr, extra_meta=meta)
            saved.append(f"{fn_wr} (WR {winrate * 100:.1f}%)")

        # 4. Лучший пофазный WinRate (после >= 15 заходов на фазу)
        if self.save_best_winrate and phase_clear_rates and phase_visit_counts:
            for p_id in (1, 2, 3):
                p_wr = float(phase_clear_rates.get(p_id, 0.0))
                if int(phase_visit_counts.get(p_id, 0)) >= 15 and p_wr > self.best_phase_wr[p_id]:
                    self.best_phase_wr[p_id] = p_wr
                    fn_ph = self._best_name(f"best_ph{p_id}")
                    trainer.save_checkpoint(self.save_dir / fn_ph, extra_meta=meta)
                    saved.append(f"{fn_ph} ({p_wr * 100:.0f}%)")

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
        seed: Optional[int] = None,
    ):
        self.config_path = config_path
        self.mode = mode.lower()
        self.boss = boss
        self.freeze_cnn_steps = int(freeze_cnn_steps)
        self.dry_run = bool(dry_run)

        self.hot_cfg = HotConfig(config_path)
        cfg_seed = self.hot_cfg.get_nested("training", "seed")
        if seed is not None:
            self.seed = int(seed)
        elif cfg_seed is not None:
            self.seed = int(cfg_seed)
        else:
            self.seed = int(random.SystemRandom().randint(1, 2_147_483_647))

        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)
        print(f"[Init] Активный Seed: {self.seed}")

        self.trainer = RecurrentSACTrainer(config_path)
        self._resumed_from_ckpt = bool(checkpoint)
        self._ckpt_meta: dict[str, Any] = {}
        if checkpoint:
            self._ckpt_meta = self.trainer.load_checkpoint(checkpoint)
            print(f"[Init] Загружен чекпоинт {checkpoint} | meta={self._ckpt_meta}")

        # Отдельные копии весов для потока Actor на CPU (threads=4 -> ~17.1 мс/шаг, 20 Hz + 2 свободных ядра под JPEG-декод)
        self._actor_device = torch.device("cpu")
        torch.set_num_threads(4)
        self.env_encoder = copy.deepcopy(self.trainer.encoder).to(self._actor_device).float().eval()
        self.env_actor = copy.deepcopy(self.trainer.actor).to(self._actor_device).float().eval()
        for p in self.env_encoder.parameters():
            p.requires_grad = False
        for p in self.env_actor.parameters():
            p.requires_grad = False

        buf_cap = int(self.hot_cfg.get_nested("buffer", "max_size") or 80_000)
        seq_len = int(self.hot_cfg.get_nested("training", "seq_len") or self.hot_cfg.get_nested("buffer", "sequence_length") or 42)
        n_step = int(self.hot_cfg.get_nested("training", "n_step") or 12)
        jpeg_q = int(self.hot_cfg.get_nested("buffer", "jpeg_quality") or 85)

        self.run_logger = RunLogger(base_dir="runs", config_path=config_path, resume=self._resumed_from_ckpt, seed=self.seed)
        if checkpoint:
            ckpt_p = Path(checkpoint).resolve()
            # Если чекпоинт загружен из конкретной папки runs/run_XXX/checkpoints/, продолжаем писать в неё
            if ckpt_p.parent.name == "checkpoints" and ckpt_p.parent.parent.parent.name == "runs":
                target_run_dir = ckpt_p.parent.parent
                if target_run_dir.exists() and self.run_logger.run_dir.resolve() != target_run_dir:
                    old_run_dir = self.run_logger.run_dir
                    self.run_logger.run_dir = target_run_dir
                    self.run_logger.checkpoints_dir = target_run_dir / "checkpoints"
                    self.run_logger.db_path = target_run_dir / "metrics.db"
                    self.run_logger.audit_path = target_run_dir / "events_audit.jsonl"
                    try:
                        if old_run_dir.exists() and not any(old_run_dir.iterdir()):
                            old_run_dir.rmdir()
                    except Exception:
                        pass
        print(f"[RunLogger] Директория текущего прогона: {self.run_logger.run_dir}")

        self.buffer = SequenceReplayBuffer(
            capacity=buf_cap,
            seq_len=seq_len,
            n_step=n_step,
            jpeg_quality=jpeg_q,
            seed=self.seed,
        )
        self.buffer.set_mastered_phases(self.trainer._anchored_phases)
        save_best_dmg = bool(self.hot_cfg.get_nested("checkpoints", "save_best_damage") if self.hot_cfg.get_nested("checkpoints", "save_best_damage") is not None else True)
        save_best_wr = bool(self.hot_cfg.get_nested("checkpoints", "save_best_winrate") if self.hot_cfg.get_nested("checkpoints", "save_best_winrate") is not None else True)
        self.ckpt_mgr = SmartCheckpointManager(self.run_logger.checkpoints_dir, save_best_damage=save_best_dmg, save_best_winrate=save_best_wr)
        self.metrics_db = MetricsLogger(self.run_logger.db_path)
        ckpt_ep_opt = int(self._ckpt_meta["episode"]) if (self._resumed_from_ckpt and "episode" in self._ckpt_meta) else None
        self._branch_id, self._branch_start_ep, self._branch_start_steps = self.metrics_db.resolve_branch(ckpt_ep_opt)
        self._phase_clear_hist = self.metrics_db.load_phase_history(self._branch_id, maxlen=60)
        self._last_actor_step_t: float = time.monotonic()
        resumed_from_latest = bool(checkpoint and Path(checkpoint).name == "latest.pt")
        self.ckpt_mgr.configure_resume_suffix(self._branch_id, resumed_from_latest)
        ep_lim = ckpt_ep_opt if (self._branch_id > 1 and not resumed_from_latest) else None
        self.ckpt_mgr.sync_from_db(self.metrics_db.db_path, self._ckpt_meta, branch_id=self._branch_id, max_ep_limit=ep_lim)
        if self._resumed_from_ckpt:
            self.run_logger.log_event(
                "run_resumed",
                {"episode": int(self._branch_start_ep), "branch_id": int(self._branch_id), "checkpoint": str(checkpoint)},
            )

        self.guard = HardwareGuard(
            config_path,
            check_interval=2.0,
            on_emergency_save=lambda: self.trainer.save_checkpoint(self.run_logger.checkpoints_dir / "emergency_hw.pt"),
        )

        self.env = CupheadEnv(
            config_path=config_path,
            mode=self.mode,
            target_boss=self.boss,
            mock_mode=self.dry_run,
        )

        self._stop_event = threading.Event()
        self._gpu_lock = threading.Lock()
        self._is_training_window = False
        self._pause_epoch = 0
        self._pause_updates_done = 0
        self._max_pause_updates = 3
        self._last_gpu_update_end_t = 0.0
        self._weights_dirty = False
        self._want_sync = False
        self._ready_actor_sd: Optional[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]] = None
        self._train_window_until = 0.0
        self._current_level_mode = "Level"
        self._batch_scale = 1.0
        self._last_learner_metrics: dict[str, float] = {}
        # Буфер Shared Memory для тепловой карты внимания (1 байт active + 1 байт tab_open + 18*32 float32 = 2306 байт)
        self._attn_mm = mmap.mmap(-1, 2 + 18 * 32 * 4, "CupheadRL_AttnMem")
        self._attn_mm[0] = 0
        self._attn_mm[1] = 0

    def _get_phase_clear_rates(self) -> dict[int, float]:
        return {
            ph: (sum(self._phase_clear_hist[ph]) / len(self._phase_clear_hist[ph]))
            if self._phase_clear_hist[ph]
            else 0.0
            for ph in (1, 2, 3)
        }

    def _get_phase_visit_counts(self) -> dict[int, int]:
        return {ph: len(self._phase_clear_hist[ph]) for ph in (1, 2, 3)}


    def _open_training_window(self, duration_sec: float = 3.1, max_updates: int = 3) -> None:
        """Открывает ограниченное по времени и числу апдейтов окно обучения на время env.reset()."""
        self._pause_epoch += 1
        self._pause_updates_done = 0
        self._max_pause_updates = int(max_updates)
        self._train_window_until = time.monotonic() + float(duration_sec)
        self._is_training_window = True

    def _close_training_window(self) -> None:
        """Безусловно закрывает окно паузы перед стартом боя или при обрыве эпизода."""
        self._is_training_window = False
        self._train_window_until = 0.0

    def _sync_actor_weights_to_cpu(self, blocking: bool = False) -> None:
        """Применяет подготовленные веса или копирует с GPU на CPU без ожидания в цикле боя."""
        ready = self._ready_actor_sd
        if ready is not None:
            self._ready_actor_sd = None
            self.env_encoder.load_state_dict(ready[0])
            self.env_actor.load_state_dict(ready[1])
            return
        if not self._gpu_lock.acquire(blocking=blocking):
            return
        try:
            enc_sd = {k: v.detach().cpu() for k, v in self.trainer.encoder.state_dict().items()}
            act_sd = {k: v.detach().cpu() for k, v in self.trainer.actor.state_dict().items()}
            self._weights_dirty = False
            self._want_sync = False
        finally:
            self._gpu_lock.release()
        self.env_encoder.load_state_dict(enc_sd)
        self.env_actor.load_state_dict(act_sd)


    def _learner_worker(self, warmup_steps: int, batch_size: int) -> None:
        """Поток обучения на RTX 3050: до 3 апдейтов в паузе + непрерывный поток в бою (~10-12 upd за попытку)."""
        import torch
        started_msg = False
        initial_updates = self.trainer.update_steps
        initial_total_added = int(getattr(self.buffer, "total_added", len(self.buffer)))
        combat_updates = 0
        # Actor перенесён на CPU (19.8 Hz), поэтому GPU в бою полностью свободен — убираем искусственный тормоз
        min_combat_cooldown_sec = 0.03

        while not self._stop_event.is_set():
            if len(self.buffer) < warmup_steps:
                time.sleep(0.05)
                continue
            # Не сжигаем TTL элитных карманов при долгой паузе/сворачивании игры (> 7.0 с без новых кадров)
            if time.monotonic() - self._last_actor_step_t > 7.0:
                time.sleep(0.10)
                continue
            if not started_msg:
                cur_buf_n = len(self.buffer)
                if cur_buf_n < warmup_steps:
                    continue
                print(f"\n[Learner] Буфер прогрет ({cur_buf_n} шагов)! Обучение запущено...\n")
                started_msg = True

            now_m = time.monotonic()
            if self._is_training_window and now_m >= self._train_window_until:
                self._is_training_window = False

            in_pause = bool(self._is_training_window)
            cur_pause_epoch = self._pause_epoch

            max_spd = float(self.hot_cfg.get_nested("hardware_guard", "time_scale_control", "max_multiplier") or 1.0)
            if max_spd > 1.15 and not in_pause:
                time.sleep(0.02)
                continue

            if in_pause:
                if self._pause_updates_done >= self._max_pause_updates:
                    time.sleep(0.02)
                    continue
                if self._pause_updates_done > 0 and (self._train_window_until - now_m) < 0.95:
                    time.sleep(0.02)
                    continue
            else:
                # Используем монотонный счётчик total_added, чтобы боевые апдейты не отключались при заполнении буфера!
                total_added = int(getattr(self.buffer, "total_added", len(self.buffer)))
                new_steps_since_start = max(0, total_added - initial_total_added - warmup_steps)
                if combat_updates * 14 >= new_steps_since_start + 28:
                    time.sleep(0.02)
                    continue
                if (now_m - self._last_gpu_update_end_t) < min_combat_cooldown_sec:
                    time.sleep(0.01)
                    continue

            total_added_all = int(getattr(self.buffer, "total_added", len(self.buffer)))
            session_steps = max(0, total_added_all - initial_total_added)
            session_updates = self.trainer.update_steps - initial_updates
            if session_updates * 5 >= session_steps:
                time.sleep(0.02)
                continue

            eff_batch = max(4, int(batch_size * self._batch_scale))
            try:
                batch = self.buffer.sample(eff_batch)
                if not batch:
                    time.sleep(0.02)
                    continue

                if in_pause and (not self._is_training_window or self._pause_epoch != cur_pause_epoch):
                    continue

                with self._gpu_lock:
                    metrics = self.trainer.update(batch, level_mode=self._current_level_mode)
                    if metrics and self._want_sync:
                        enc_sd = {k: v.detach().cpu() for k, v in self.trainer.encoder.state_dict().items()}
                        act_sd = {k: v.detach().cpu() for k, v in self.trainer.actor.state_dict().items()}
                        self._ready_actor_sd = (enc_sd, act_sd)
                        self._want_sync = False
                        self._weights_dirty = False
                self._last_gpu_update_end_t = time.monotonic()

                if metrics:
                    self._last_learner_metrics = metrics
                    if self._ready_actor_sd is None:
                        self._weights_dirty = True
                    if in_pause and self._pause_epoch == cur_pause_epoch:
                        self._pause_updates_done += 1
                    else:
                        combat_updates += 1

                time.sleep(0.01)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                self._batch_scale = max(0.25, self._batch_scale * 0.5)
                print("[Learner] Внимание: нехватка VRAM -> уменьшаю батч в 2 раза и чищу кэш CUDA.")
                time.sleep(0.2)
            except Exception as ex:
                now_err = time.monotonic()
                if now_err - getattr(self, "_last_learner_err_t", 0.0) >= 30.0:
                    self._last_learner_err_t = now_err
                    print(f"[Learner] Предупреждение шага обучения ({type(ex).__name__}): {ex}")
                time.sleep(0.05)

    def run_train(self, max_episodes: int = 5000) -> None:
        warmup_steps = int(self.hot_cfg.get_nested("training", "warmup_steps") or 2000)
        batch_size = int(self.hot_cfg.get_nested("training", "batch_size") or 11)
        if self._resumed_from_ckpt:
            warmup_steps = int(self.hot_cfg.get_nested("training", "resume_warmup_steps") or 1500)
        if self.dry_run:
            warmup_steps = 80
            batch_size = 4

        learner_thread = threading.Thread(
            target=self._learner_worker, args=(warmup_steps, batch_size), daemon=True
        )
        learner_thread.start()

        start_ep = max(self._branch_start_ep, int(self._ckpt_meta.get("episode", 0)))
        total_steps = max(self._branch_start_steps, int(self._ckpt_meta.get("total_steps", 0)))

        recent_latencies: deque[float] = deque(maxlen=300)
        recent_gpu_ms: deque[float] = deque(maxlen=300)
        recent_unity_ms: deque[float] = deque(maxlen=300)
        recent_cpu_ms: deque[float] = deque(maxlen=300)
        recent_ig_steps: deque[tuple[float, float]] = deque(maxlen=25)
        self.guard._time_scale = self.guard.min_multiplier
        last_applied_ts = 1.0
        last_ts_change_t = 0.0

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

        # Запрещаем Windows гасить экран, уходить в сон и замораживать консоль кликом (QuickEdit Mode)
        if sys.platform == "win32" and not self.dry_run:
            try:
                import ctypes
                kernel32 = ctypes.windll.kernel32
                kernel32.SetThreadExecutionState(0x80000000 | 0x00000001 | 0x00000002)
                h_stdin = kernel32.GetStdHandle(-10)
                mode = ctypes.c_uint32()
                if kernel32.GetConsoleMode(h_stdin, ctypes.byref(mode)):
                    new_mode = (mode.value & ~0x0040) | 0x0080
                    kernel32.SetConsoleMode(h_stdin, new_mode)
            except Exception:
                pass

        last_ep = start_ep
        last_wr = float(self._ckpt_meta.get("winrate", 0.0))
        recent_damages: list[float] = []
        recent_survivals: list[float] = []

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

                updates_before_ep = self.trainer.update_steps
                # Открываем окно обучения строго на время перезагрузки и заставки "Wallop!" внутри env.reset()
                if len(self.buffer) >= warmup_steps and not self.dry_run:
                    self._open_training_window(duration_sec=3.1, max_updates=3)
                    if last_applied_ts > 1.05:
                        self.env.set_time_scale(1.0)
                        last_applied_ts = 1.0

                try:
                    obs, info = self.env.reset(options={"attempt": ep - 1})
                finally:
                    self._close_training_window()

                if self.dry_run:
                    self._open_training_window(duration_sec=0.15, max_updates=1)
                    time.sleep(0.1)
                    self._close_training_window()

                if self._weights_dirty:
                    self._sync_actor_weights_to_cpu(blocking=True)

                self._current_level_mode = info.get("level_mode", "Level")
                cur_active_phase = 1
                phase_hp_start: dict[int, int] = {1: 3}
                phase_hp_end: dict[int, int] = {}
                phase_pct_in: dict[int, float] = {1: 100.0}
                phase_pct_out: dict[int, float] = {1: 100.0}
                phase_time_acc: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0}
                phase_boss_dmg_acc: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0}
                hidden = self.env_encoder.init_hidden(1, self._actor_device)
                prev_action_arr = np.zeros(4, dtype=np.int64)
                ep_phase_visits = self._get_phase_visit_counts()
                hold_hv: list[int] = [0, 0]
                hold_hv_left: int = 0
                hold_hv_phase: int = 1
                hold_hv_n: int = self.trainer.get_phase_axis_hold(1, visit_num=ep_phase_visits.get(1, 0) + 1)
                done = False
                ep_steps = 0
                combat_steps = 0
                first_combat_timer: Optional[float] = None
                max_ep_timer = 0.0
                ep_start_t = time.perf_counter()
                recent_ig_steps.clear()

                while not done and not self._stop_event.is_set():
                    step_cycle_t0 = time.perf_counter()
                    # Проверка заморозки CNN на первых N шагах трансфера
                    if self.freeze_cnn_steps > 0:
                        self.trainer.set_cnn_frozen(total_steps < self.freeze_cnn_steps)

                    # Проверка аппаратных лимитов (температура GPU и RAM)
                    cur_p95 = 0.0
                    if len(recent_latencies) >= 10 and (time.monotonic() - self.guard._last_check_time) >= self.guard.check_interval:
                        cur_p95 = float(np.percentile(recent_latencies, 95))
                    hw = self.guard.check(step_latency_ms=cur_p95)
                    self._batch_scale = hw.batch_scale
                    # Гарантируем минимум 1 ГБ (~100 000 сжатых шагов) под буфер в любом случае
                    ram_used_mb = self.buffer.ram_stats["compressed_mb"]
                    self.buffer.allow_growth = (hw.ram_level == "normal") or (ram_used_mb < 1024.0)

                    if hw.paused and not self.dry_run:
                        time.sleep(1.0)
                        continue

                    # Двусторонний регулятор скорости по боевой герцовке (строгий минимум >= 15.0 Hz-ig)
                    target_ts = hw.time_scale
                    now_mono = time.monotonic()
                    if not self._is_training_window and len(recent_ig_steps) >= 10 and (now_mono - last_ts_change_t) >= 2.5:
                        ig_dt = recent_ig_steps[-1][0] - recent_ig_steps[0][0]
                        if ig_dt > 0.15:
                            live_ig_hz = (len(recent_ig_steps) - 1) / ig_dt
                            if live_ig_hz < 15.0 and last_applied_ts > self.guard.min_multiplier:
                                reduced = max(self.guard.min_multiplier, round(last_applied_ts - 0.25, 2))
                                target_ts = reduced
                                self.guard._time_scale = reduced
                            elif (
                                live_ig_hz >= 21.0
                                and hw.reason == "OK"
                                and (now_mono - last_ts_change_t) >= 4.0
                            ):
                                boosted = min(self.guard.max_multiplier, round(last_applied_ts + 0.25, 2))
                                if boosted > target_ts:
                                    target_ts = boosted
                                    self.guard._time_scale = boosted

                    if not self.dry_run and abs(target_ts - last_applied_ts) >= 0.2:
                        self.env.set_time_scale(target_ts)
                        last_applied_ts = target_ts
                        last_ts_change_t = now_mono

                    # 1. Замер чистого времени инференса Actor на CPU (без ожидания GPU Learner -> 0 фризов в бою)
                    t0_gpu = time.perf_counter()
                    with torch.inference_mode():
                        f_t = torch.from_numpy(obs["frames"]).unsqueeze(0)
                        h_t = torch.from_numpy(obs["hud"]).unsqueeze(0)
                        pa_t = torch.from_numpy(prev_action_arr).unsqueeze(0)
                        prev_oh_t = self.trainer.critic.encode_actions(pa_t, level_mode=self._current_level_mode)
                        ph_t = torch.tensor([[cur_active_phase]], dtype=torch.long)
                        feat, hidden, _, attn_t = self.env_encoder(f_t, h_t, hidden, prev_action_oh=prev_oh_t)
                        actions_t, _, _ = self.env_actor.sample(
                            feat, level_mode=self._current_level_mode, deterministic=False, phase_ids=ph_t
                        )
                        action = actions_t.squeeze(0).tolist()
                        if (not self._resumed_from_ckpt) and ep <= 2:
                            action = [0, 0, 0, 0]
                            hold_hv_left = 0
                        else:
                            if cur_active_phase != hold_hv_phase:
                                hold_hv_phase = cur_active_phase
                                hold_hv_left = 0
                                next_visit_num = ep_phase_visits.get(cur_active_phase, 0) + 1
                                hold_hv_n = self.trainer.get_phase_axis_hold(cur_active_phase, visit_num=next_visit_num)
                            if hold_hv_n > 1:
                                if hold_hv_left > 0:
                                    action[0] = hold_hv[0]
                                    action[1] = hold_hv[1]
                                    hold_hv_left -= 1
                                else:
                                    hold_hv = [int(action[0]), int(action[1])]
                                    hold_hv_left = hold_hv_n - 1
                            else:
                                hold_hv_left = 0
                            if int(action[3]) == 1:
                                hold_hv_left = 0
                        eye_tab_active = (self._attn_mm[1] == 1)
                        attn_map = attn_t.squeeze(0).squeeze(0).numpy() if eye_tab_active else None
                    recent_gpu_ms.append((time.perf_counter() - t0_gpu) * 1000.0)

                    # 2. Замер чистого времени шага Unity + C#-моста + iGPU
                    t0_unity = time.perf_counter()
                    next_obs, reward, term, trunc, step_info = self.env.step(action)
                    recent_unity_ms.append((time.perf_counter() - t0_unity) * 1000.0)

                    tel_step = step_info.get("telemetry", {})
                    cur_t = float(step_info.get("episode_timer", 0.0))
                    combat_active = bool(tel_step.get("combat_active", False)) or (cur_t >= 2.2)

                    # Запрашиваем подготовку свежих весов в Learner и применяем готовый снимок без ожидания замка
                    if self._ready_actor_sd is not None:
                        self._sync_actor_weights_to_cpu(blocking=False)
                    elif self._weights_dirty and (ep_steps % 25 == 0):
                        self._want_sync = True

                    # Закрываем окно обучения при старте боя или по истечении таймаута
                    if self._is_training_window and (combat_active or time.monotonic() >= self._train_window_until) and not self.dry_run:
                        self._is_training_window = False
                        recent_ig_steps.clear()
                        restore_ts = min(self.guard.max_multiplier, max(self.guard.min_multiplier, self.guard._time_scale))
                        self.env.set_time_scale(restore_ts)
                        last_applied_ts = restore_ts
                        last_ts_change_t = time.monotonic()

                    if combat_active and cur_t > 0.0:
                        # Игнорируем старый таймер прошлого раунда на первом тике после ресета
                        if first_combat_timer is None:
                            if cur_t < 1.5:
                                first_combat_timer = cur_t
                        elif cur_t >= first_combat_timer:
                            if cur_t > max_ep_timer:
                                max_ep_timer = cur_t
                            recent_ig_steps.append((cur_t, time.perf_counter()))
                    actual_spd = float(tel_step.get("actual_time_scale", last_applied_ts))
                    if actual_spd <= 1.15:
                        self._attn_mm[0] = 1
                        if attn_map is not None:
                            self._attn_mm[2:] = np.ascontiguousarray(attn_map, dtype=np.float32).tobytes()
                    else:
                        self._attn_mm[0] = 0
                    if trunc and not term:
                        base_timeout_pen = float(self.hot_cfg.get_nested("rewards", "timeout_penalty") or -2.0)
                        hp_burn_cost = float(self.hot_cfg.get_nested("rewards", "hp_penalties", "death") or -1.0)
                        rem_hp = max(1, int(tel_step.get("hero_hp", 1)))
                        timeout_pen = base_timeout_pen - abs(hp_burn_cost) * rem_hp
                        reward += timeout_pen
                        self.env.rewards._episode_reward += timeout_pen
                        step_info["episode_reward"] = self.env.rewards.episode_reward
                    done = term or trunc
                    if done and last_applied_ts > 1.05 and not self.dry_run:
                        self.env.set_time_scale(1.0)
                        last_applied_ts = 1.0
                    self._current_level_mode = step_info.get("level_mode", self._current_level_mode)
                    if step_info.get("manual_exit", False):
                        waiting_for_battle = True
                        break

                    # 3. Замер чистого времени CPU (JPEG-сжатие + запись в буфер ОЗУ)
                    t0_cpu = time.perf_counter()
                    cur_rgb = step_info.get("latest_rgb")
                    if cur_rgb is None:
                        cur_rgb = np.transpose(obs["frames"][-3:], (1, 2, 0))
                    recorded_action = step_info.get("applied_action", action)
                    raw_phase_id = max(1, min(3, int(tel_step.get("phase", 1))))
                    step_hero_hp = max(0, int(tel_step.get("hero_hp", 3)))
                    step_ph_pct = float(tel_step.get("phase_hp_percent", 100.0))
                    step_bdmg = max(0.0, float(tel_step.get("boss_damage", 0.0)))
                    if step_bdmg <= 120.0:
                        phase_boss_dmg_acc[cur_active_phase] = phase_boss_dmg_acc.get(cur_active_phase, 0.0) + step_bdmg
                    if combat_active:
                        phase_time_acc[cur_active_phase] = phase_time_acc.get(cur_active_phase, 0.0) + self.env.step_interval_sec
                    if raw_phase_id == cur_active_phase:
                        phase_pct_out[cur_active_phase] = step_ph_pct
                    elif raw_phase_id > cur_active_phase:
                        phase_hp_end[cur_active_phase] = step_hero_hp
                        phase_pct_out[cur_active_phase] = 0.0
                        cur_active_phase = raw_phase_id
                        phase_hp_start[cur_active_phase] = step_hero_hp
                        phase_pct_in[cur_active_phase] = step_ph_pct if not done else 100.0
                        phase_pct_out[cur_active_phase] = step_ph_pct if not done else 100.0
                    self.buffer.add(
                        latest_rgb=cur_rgb,
                        hud=obs["hud"],
                        action=recorded_action,
                        reward=reward,
                        done=done,
                        phase_id=cur_active_phase,
                        truncated=bool(trunc and not term),
                    )
                    prev_action_arr = np.zeros(4, dtype=np.int64)
                    for idx_a in range(min(4, len(recorded_action))):
                        prev_action_arr[idx_a] = int(recorded_action[idx_a])
                    self._last_actor_step_t = time.monotonic()
                    recent_cpu_ms.append((time.perf_counter() - t0_cpu) * 1000.0)

                    obs = next_obs
                    total_steps += 1
                    ep_steps += 1
                    if combat_active:
                        combat_steps += 1
                    recent_latencies.append(step_info["step_latency_ms"])

                    # Строгое выравнивание полного шага (GPU + Unity + CPU) под target_step_hz (20.0 Hz)
                    if not self.dry_run and not done:
                        cur_ts = max(0.5, actual_spd)
                        target_cycle_dt = self.env.step_interval_sec / cur_ts
                        cycle_elapsed = time.perf_counter() - step_cycle_t0
                        if cycle_elapsed < target_cycle_dt:
                            time.sleep(target_cycle_dt - cycle_elapsed)

                    if self.hot_cfg.reload():
                        self.guard._load_config()
                        self.env.rewards._load_config()
                        self.env._load_config()
                        new_max_ts = float(self.hot_cfg.get_nested("hardware_guard", "time_scale_control", "max_multiplier") or 4.0)
                        if last_applied_ts > new_max_ts and not self.dry_run:
                            last_applied_ts = new_max_ts
                            self.env.set_time_scale(last_applied_ts)

                # Пропускаем технические 1-шаговые обрывки перезагрузки сцены
                if ep_steps < 2:
                    self._close_training_window()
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
                final_timer = max(max_ep_timer, end_timer) if (first_combat_timer is not None and end_timer >= first_combat_timer) else max_ep_timer
                if first_combat_timer is not None and final_timer > first_combat_timer + 0.2 and combat_steps > 2:
                    active_ig_sec = final_timer - first_combat_timer
                    combat_hz = (combat_steps - 1) / active_ig_sec
                    ingame_sec = active_ig_sec
                else:
                    ingame_sec = ep_dur * max(1.0, actual_spd)
                    combat_hz = sps / max(1.0, actual_spd)
                lm = self._last_learner_metrics

                last_ep = ep
                last_wr = wr
                hero_hp_end = int(tel_end.get("hero_hp", 0))
                phase_reached = max(1, min(3, phase_reached))
                phase_hp_end[phase_reached] = hero_hp_end

                # Обновляем скользящий винрейт (окно 60) и точный нормированный урон по каждой посещённой фазе [0..1]
                ph_ok_map = {
                    1: phase_reached >= 2 or won,
                    2: phase_reached >= 3 or won,
                    3: bool(won),
                }
                no_hit_tags: list[str] = []
                phase_ep_dmg_ratios: dict[int, float] = {}
                phase_ep_hp_lost: dict[int, int] = {}
                phase_ep_cleared: dict[int, bool] = {}
                for p_id in range(1, phase_reached + 1):
                    p_ok = ph_ok_map[p_id]
                    honest_clear = bool(p_ok and phase_boss_dmg_acc.get(p_id, 0.0) >= 20.0)
                    phase_ep_cleared[p_id] = honest_clear
                    self._phase_clear_hist[p_id].append(1 if honest_clear else 0)
                    if honest_clear:
                        phase_ep_dmg_ratios[p_id] = 1.0
                    elif p_ok:
                        # Секретный скип фазы без нанесения урона (< 20 HP): не засчитываем как боевой успех
                        phase_ep_dmg_ratios[p_id] = 0.0
                    else:
                        pct_in = float(phase_pct_in.get(p_id, 100.0))
                        pct_out = float(phase_pct_out.get(p_id, pct_in))
                        phase_ep_dmg_ratios[p_id] = max(0.0, min(1.0, (pct_in - pct_out) / 100.0))
                    hp_in = phase_hp_start.get(p_id, 3)
                    hp_out = phase_hp_end.get(p_id, hero_hp_end)
                    phase_ep_hp_lost[p_id] = max(0, hp_in - hp_out)
                    is_no_hit_ph = p_ok and (hp_out >= hp_in) and (hp_out > 0)
                    if p_ok and (p_id in self.trainer._anchored_phases):
                        no_hit_tags.append(f"[NO-HIT:Ph{p_id}]" if is_no_hit_ph else f"[HIT:Ph{p_id}]")

                phase_clear_rates = self._get_phase_clear_rates()
                phase_visit_counts = self._get_phase_visit_counts()
                visited_phases = set(range(1, phase_reached + 1))
                self.trainer.update_phase_clear_rates(
                    phase_clear_rates,
                    visit_counts=phase_visit_counts,
                    phase_ep_dmg_ratios=phase_ep_dmg_ratios,
                    phase_ep_hp_lost=phase_ep_hp_lost,
                    phase_ep_durations=phase_time_acc,
                    phase_ep_cleared=phase_ep_cleared,
                    visited_phases=visited_phases,
                    phase_buffer_steps=self.buffer.get_phase_step_counts(),
                )
                self.buffer.set_mastered_phases(self.trainer._anchored_phases)
                is_ep_timeout = bool(step_info.get("truncated", False))
                self.run_logger.record_episode_timeout(is_ep_timeout)
                damage_pct = max(0.0, 100.0 - boss_left)
                recent_damages.append(damage_pct)
                recent_survivals.append(float(ingame_sec))
                saved_notes = self.ckpt_mgr.update(
                    self.trainer,
                    boss_left,
                    wr,
                    ep,
                    total_steps,
                    phase_reached=phase_reached,
                    hero_hp=hero_hp_end,
                    survival_sec=float(ingame_sec),
                    branch_id=self._branch_id,
                    phase_clear_rates=phase_clear_rates,
                    phase_visit_counts=phase_visit_counts,
                )
                if self.run_logger.should_log_snapshot(self.trainer):
                    audit_batch = self.buffer.sample(8) if len(self.buffer) >= 128 else None
                    with self._gpu_lock:
                        self.run_logger.check_and_log_snapshot(
                            trainer=self.trainer,
                            episode=ep,
                            total_steps=total_steps,
                            winrate=wr,
                            recent_damages=recent_damages,
                            last_metrics=lm,
                            sample_batch=audit_batch,
                            recent_survivals=recent_survivals,
                            phase_clear_rates=phase_clear_rates,
                        )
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
                    "survival_sec": float(ingame_sec),
                    "entropy": lm.get("entropy", 0.0),
                    "branch_id": self._branch_id,
                })

                updates_total = self.trainer.update_steps
                updates_in_pause = updates_total - updates_before_ep
                gpu_p50 = float(np.percentile(recent_gpu_ms, 50)) if recent_gpu_ms else 0.0
                uni_p50 = float(np.percentile(recent_unity_ms, 50)) if recent_unity_ms else 0.0
                cpu_p50 = float(np.percentile(recent_cpu_ms, 50)) if recent_cpu_ms else 0.0

                phase_hp_left = float(tel_end.get("phase_hp_percent", boss_left))
                # Убираем микро-погрешность 98.5–99.9% при мгновенной смерти на анимации смены фазы
                if phase_reached > 1 and phase_hp_left >= 98.5:
                    phase_hp_left = 100.0
                status = "WIN!" if won else f"Ph{phase_reached}: {phase_hp_left:5.1f}% (All:{boss_left:4.1f}%)"
                save_str = f" | SAVED: {', '.join(saved_notes)}" if saved_notes else ""
                f8_tag = " [F8]" if actual_spd + 0.15 < last_applied_ts else ""
                if step_info.get("truncated", False):
                    f8_tag += " [TIMEOUT]"
                if no_hit_tags:
                    f8_tag += " " + " ".join(no_hit_tags)
                print(
                    f"Ep {ep:04d} | Steps: {total_steps:7d} (+{ep_steps:3d}, {ingame_sec:4.1f}s, {sps:4.1f}Hz / {combat_hz:4.1f}Hz-ig) | {status} | "
                    f"Rew: {ep_rew:6.2f} | [GPU:{gpu_p50:3.1f}ms | Unity:{uni_p50:4.1f}ms | CPU:{cpu_p50:3.1f}ms] | "
                    f"Speed: {actual_spd:.1f}x | Upd: {updates_total} (+{updates_in_pause}){f8_tag}{save_str}"
                )
                if ep % 10 == 0 and lm:
                    a1 = lm.get("alpha_ph1", lm.get("alpha", 0.0))
                    a2 = lm.get("alpha_ph2", lm.get("alpha", 0.0))
                    a3 = lm.get("alpha_ph3", lm.get("alpha", 0.0))
                    pcr = phase_clear_rates
                    suc = self.trainer._phase_dmg_fast
                    anc_s = "/".join("Feat" if p in self.trainer._anchored_phases else "None" for p in (1, 2, 3))
                    print(
                        f"   [Diag] Буфер: {int(ram_st['size']):,} | Upd: {int(lm.get('update_steps', 0)):,} | "
                        f"Alpha(Ph1/2/3): {a1:.4f}/{a2:.4f}/{a3:.4f} | Clear(Ph1/2/3): {pcr[1]*100:.0f}%/{pcr[2]*100:.0f}%/{pcr[3]*100:.0f}% | "
                        f"Success(Ph1/2/3): {suc[1]*100:.0f}%/{suc[2]*100:.0f}%/{suc[3]*100:.0f}% | Anchor: {anc_s}"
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
            self._is_training_window = False
            self._stop_event.set()
            learner_thread.join(timeout=2.0)
            self.trainer.save_checkpoint(
                self.run_logger.checkpoints_dir / "latest.pt",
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
            self.metrics_db.close()
    def run_eval(self, num_episodes: int = 20) -> None:
        """Честный прогон на 1.0x скорости через BetterCam + vgamepad."""
        print(f"[Eval] Честный прогон ({num_episodes} попыток, скорость 1.0x)...")
        wins = 0
        try:
            for ep in range(1, num_episodes + 1):
                obs, info = self.env.reset()
                hidden = self.trainer.encoder.init_hidden(1, self.trainer.device)
                prev_act_eval = np.zeros(4, dtype=np.int64)
                cur_ph_eval = 1
                done = False
                while not done:
                    lvl_mode = info.get("level_mode", "Level")
                    action, hidden, _ = self.trainer.select_action(
                        obs["frames"],
                        obs["hud"],
                        hidden,
                        level_mode=lvl_mode,
                        deterministic=True,
                        phase_id=cur_ph_eval,
                        prev_action=prev_act_eval,
                    )
                    obs, _, term, trunc, info = self.env.step(action)
                    tel_ev = info.get("telemetry", {})
                    cur_ph_eval = max(1, min(3, int(tel_ev.get("phase", cur_ph_eval))))
                    rec_ev = info.get("applied_action", action)
                    for idx_a in range(min(4, len(rec_ev))):
                        prev_act_eval[idx_a] = int(rec_ev[idx_a])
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
    assert (runner.run_logger.checkpoints_dir / "latest.pt").exists(), "Не сохранён latest.pt"
    assert runner.run_logger.db_path.exists(), "Не создана база metrics.db"
    print("ИНТЕГРАЦИОННЫЙ ТЕСТ ПРОЙДЕН УСПЕШНО!")


def _interactive_launcher(args: argparse.Namespace) -> argparse.Namespace:
    """Интерактивное меню выбора параметров при запуске python main.py без аргументов."""
    print("=" * 64)
    print("CUPHEAD RL AGENT — МЕНЮ ЗАПУСКА")
    print("=" * 64)

    # 1. Выбор режима
    print("1. Выберите режим работы:")
    print("   [1] train   — обучение нейросети (по умолчанию)")
    print("   [2] eval    — честная проверка на 1.0x (BetterCam + vgamepad)")
    print("   [3] dry-run — автономный тест без игры")
    mode_choice = input("Ваш выбор [1/2/3] (Enter = 1): ").strip()
    if mode_choice == "2":
        args.mode = "eval"
    elif mode_choice == "3":
        args.mode = "dry-run"
    else:
        args.mode = "train"

    if args.mode == "dry-run":
        return args

    # 2. Выбор босса
    boss_in = input("\n2. Имя босса для телепортации (напр. Veggies, Slime, Frogs; Enter = текущий): ").strip()
    args.boss = boss_in if boss_in else None

    # 3. Dashboard
    dash_in = input("\n3. Открывать окно графиков Dashboard? [y/n] (Enter = y): ").strip().lower()
    args.dashboard = dash_in not in ("n", "no", "н", "нет", "0")

    def _pick_checkpoint_two_step(title: str) -> Optional[str]:
        run_folders: list[tuple[str, list[Path], float]] = []
        if Path("runs").exists():
            for r_dir in Path("runs").iterdir():
                c_dir = r_dir / "checkpoints"
                if r_dir.is_dir() and c_dir.is_dir():
                    pts = sorted(c_dir.glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
                    if pts:
                        run_folders.append((r_dir.name, pts, pts[0].stat().st_mtime))
        if Path("checkpoints").exists():
            legacy_pts = sorted(Path("checkpoints").glob("*.pt"), key=lambda p: p.stat().st_mtime, reverse=True)
            if legacy_pts:
                run_folders.append(("checkpoints (legacy)", legacy_pts, legacy_pts[0].stat().st_mtime))

        if not run_folders:
            return None

        run_folders.sort(key=lambda x: x[2], reverse=True)
        print(f"\n{title} — Шаг 1: выберите прогон (от новых к старым):")
        for idx, (r_name, pts, last_mt) in enumerate(run_folders, start=1):
            mt_s = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(last_mt))
            print(f"   [{idx}] {r_name:<22} ({len(pts):2d} сохр. | {mt_s})")
        r_sel = input(f"   Выберите номер прогона [1..{len(run_folders)}] (Enter = 1): ").strip()
        try:
            r_idx = max(0, min(len(run_folders) - 1, (int(r_sel) - 1) if r_sel else 0))
        except ValueError:
            r_idx = 0

        chosen_run_name, chosen_pts, _ = run_folders[r_idx]
        print(f"\n   Шаг 2: чекпоинты внутри {chosen_run_name}:")
        for idx, f in enumerate(chosen_pts, start=1):
            mt_s = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(f.stat().st_mtime))
            sz_mb = f.stat().st_size / (1024 * 1024)
            print(f"   [{idx}] {f.name:<28} ({sz_mb:5.1f} МБ | {mt_s})")
        f_sel = input(f"   Выберите номер чекпоинта [1..{len(chosen_pts)}] (Enter = 1): ").strip()
        try:
            f_idx = max(0, min(len(chosen_pts) - 1, (int(f_sel) - 1) if f_sel else 0))
        except ValueError:
            f_idx = 0
        return str(chosen_pts[f_idx])

    if args.mode == "train":
        print("\n4. Откуда начать обучение?")
        print("   [1] Начать обучение С НУЛЯ (по умолчанию)")
        print("   [2] Продолжить с сохранённого ЧЕКПОИНТА")
        start_choice = input("Ваш выбор [1/2] (Enter = 1): ").strip() or "1"

        if start_choice == "1":
            args.checkpoint = None
            seed_in = input("   Введите Seed (целое число, Enter = случайный): ").strip()
            if seed_in:
                try:
                    args.seed = int(seed_in)
                except ValueError:
                    print("   [Warn] Некорректный формат числа, будет сгенерирован случайный Seed.")
            print("   [OK] Старт с нуля: будет создана новая изолированная папка в runs/.")
        else:
            picked = _pick_checkpoint_two_step("   Выбор сохранения")
            if picked is None:
                print("   [Info] Сохранённых моделей не найдено. Запуск с нуля.")
                args.checkpoint = None
            else:
                args.checkpoint = picked
                print(f"   [OK] Выбран чекпоинт: {args.checkpoint}")
    else:
        picked = _pick_checkpoint_two_step("\n4. Выбор сохранения для EVAL")
        if picked is not None:
            args.checkpoint = picked
            print(f"   [OK] Выбран чекпоинт: {args.checkpoint}")
        else:
            print("   [Warn] Чекпоинты не найдены, запускаю eval со случайными весами.")

    print("=" * 64 + "\n")
    return args


def main() -> None:
    parser = argparse.ArgumentParser(description="Cuphead RL Agent (v8.3)")
    parser.add_argument("mode", nargs="?", default="train", choices=["train", "eval", "dry-run"], help="Режим работы")
    parser.add_argument("--config", default="config.yaml", help="Путь к config.yaml")
    parser.add_argument("--boss", default=None, help="Имя босса для телепортации (напр. Veggies, Slime, Frogs)")
    parser.add_argument("--checkpoint", default=None, help="Путь к чекпоинту .pt для продолжения/EVAL")
    parser.add_argument("--freeze-cnn-steps", type=int, default=0, help="Заморозить CNN на первые N шагов")
    parser.add_argument("--episodes", type=int, default=5000, help="Максимум эпизодов")
    parser.add_argument("--seed", type=int, default=None, help="Фиксированный Seed для воспроизводимости")
    parser.add_argument("--dashboard", action="store_true", help="Открыть нативное окно графиков DearPyGui")
    args = parser.parse_args()

    if len(sys.argv) == 1:
        args = _interactive_launcher(args)

    if args.mode == "dry-run":
        _run_dry_test()
        return

    dash: Optional[DashboardProcess] = None
    try:
        runner = AsyncRLRunner(
            config_path=args.config,
            mode=args.mode,
            boss=args.boss,
            checkpoint=args.checkpoint,
            freeze_cnn_steps=args.freeze_cnn_steps,
            seed=args.seed,
        )
        if args.dashboard:
            dash = DashboardProcess(str(runner.run_logger.db_path), args.config)
            dash.start()
        if args.mode == "train":
            runner.run_train(max_episodes=args.episodes)
        else:
            runner.run_eval(num_episodes=args.episodes)
    finally:
        if dash is not None:
            dash.stop()


if __name__ == "__main__":
    main()
