"""
utils/run_logger.py — Версионирование прогонов (runs/run_001, run_002, ...)
и структурированный аудит скрытых метрик в events_audit.jsonl.
"""

import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch


class RunLogger:
    """Управляет изолированной директорией прогона и записывает срезы состояния модели."""

    ALPHA_THRESHOLDS = (0.0075, 0.006, 0.0045, 0.0035, 0.0025)

    def __init__(
        self,
        base_dir: str | Path = "runs",
        config_path: str | Path = "config.yaml",
        resume: bool = False,
        seed: Optional[int] = None,
    ):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.config_path = Path(config_path)

        existing = sorted(
            [p for p in self.base_dir.iterdir() if p.is_dir() and p.name.startswith("run_") and p.name[4:].isdigit()],
            key=lambda p: int(p.name[4:]),
        )

        if resume and existing:
            self.run_dir = existing[-1]
        else:
            next_idx = (int(existing[-1].name[4:]) + 1) if existing else 1
            self.run_dir = self.base_dir / f"run_{next_idx:03d}"
            self.run_dir.mkdir(parents=True, exist_ok=True)

        self.checkpoints_dir = self.run_dir / "checkpoints"
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.run_dir / "metrics.db"
        self.audit_path = self.run_dir / "events_audit.jsonl"

        snap_cfg = self.run_dir / "config_snapshot.yaml"
        if self.config_path.exists() and not snap_cfg.exists():
            shutil.copy2(self.config_path, snap_cfg)

        self._crossed_alphas: set[float] = set()
        self._last_audit_upd: int = 0
        self._timeouts_since_audit: int = 0
        self._total_timeouts: int = 0
        self._recent_timeouts: list[int] = []
        self.log_event("run_started", {"run_dir": str(self.run_dir), "resume": resume, "seed": seed})

    def record_episode_timeout(self, is_timeout: bool) -> None:
        """Фиксирует завершение эпизода по таймауту для статистики аудита."""
        val = 1 if is_timeout else 0
        self._recent_timeouts.append(val)
        if len(self._recent_timeouts) > 60:
            self._recent_timeouts.pop(0)
        if is_timeout:
            self._timeouts_since_audit += 1
            self._total_timeouts += 1

    def log_event(self, event_type: str, payload: Dict[str, Any]) -> None:
        record = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "event": event_type,
            **payload,
        }
        with open(self.audit_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    @staticmethod
    def _param_norm(module: torch.nn.Module) -> float:
        total = 0.0
        for p in module.parameters():
            if p.requires_grad:
                total += float(p.detach().float().pow(2).sum().item())
        return float(total ** 0.5)

    def should_log_snapshot(self, trainer: Any) -> bool:
        upd = int(getattr(trainer, "update_steps", 0))
        alpha = float(trainer.alpha[1:].mean().item()) if trainer.alpha.numel() > 1 else float(trainer.alpha.item())
        for thr in self.ALPHA_THRESHOLDS:
            if alpha <= thr and thr not in self._crossed_alphas:
                return True
        return upd > 0 and (upd - self._last_audit_upd) >= 250

    def check_and_log_snapshot(
        self,
        trainer: Any,
        episode: int,
        total_steps: int,
        winrate: float,
        recent_damages: list[float],
        last_metrics: Dict[str, float],
        sample_batch: Optional[Dict[str, Any]] = None,
        recent_survivals: Optional[list[float]] = None,
        phase_clear_rates: Optional[Dict[int, float]] = None,
    ) -> None:
        if not self.should_log_snapshot(trainer):
            return
        upd = int(getattr(trainer, "update_steps", 0))
        alpha = float(trainer.alpha[1:].mean().item()) if trainer.alpha.numel() > 1 else float(trainer.alpha.item())

        triggered_reason: Optional[str] = None
        for thr in self.ALPHA_THRESHOLDS:
            if alpha <= thr and thr not in self._crossed_alphas:
                self._crossed_alphas.add(thr)
                triggered_reason = f"alpha_crossed_{thr:.3f}"
                break

        if triggered_reason is None:
            self._last_audit_upd = upd
            triggered_reason = f"periodic_upd_{upd}"

        to_interval = int(self._timeouts_since_audit)
        self._timeouts_since_audit = 0
        to_rate_60 = (sum(self._recent_timeouts) / len(self._recent_timeouts) * 100.0) if self._recent_timeouts else 0.0

        br1 = trainer.critic.ground_branches["1"]
        q1_mu = float(br1.q1_head.mu.item())
        q1_sig = float(br1.q1_head.sigma.item())
        avg_dmg = float(np.mean(recent_damages[-20:])) if recent_damages else 0.0
        max_dmg = float(np.max(recent_damages)) if recent_damages else 0.0
        avg_surv = float(np.mean(recent_survivals[-20:])) if recent_survivals else 0.0
        max_surv = float(np.max(recent_survivals)) if recent_survivals else 0.0

        policy_stats: Dict[str, Any] = {}
        policy_by_phase: Dict[int, Dict[str, Any]] = {1: {}, 2: {}, 3: {}}
        q_spread = 0.0
        if sample_batch is not None:
            try:
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=trainer._amp_dtype, enabled=trainer._use_amp):
                    raw_seq = torch.from_numpy(sample_batch["raw_seq_frames"][:8]).to(trainer.device)
                    hud = torch.from_numpy(sample_batch["hud"][:8]).to(trainer.device)
                    ph_t = torch.from_numpy(sample_batch["phase_ids"][:8]).to(trainer.device) if "phase_ids" in sample_batch else None
                    ph_np = sample_batch["phase_ids"][:8, :, 0] if "phase_ids" in sample_batch else None
                    prev_oh = None
                    if "prev_actions" in sample_batch:
                        pa_t = torch.from_numpy(sample_batch["prev_actions"][:8]).to(trainer.device)
                        prev_oh = trainer.critic.encode_actions(pa_t, level_mode="Level")
                    aug_dtype = trainer._amp_dtype if trainer._use_amp else torch.float32
                    aug_seq, _ = trainer.augmenter(raw_seq, None, out_dtype=aug_dtype)
                    b, t_plus = aug_seq.shape[:2]
                    t_len = t_plus - 4
                    frames = aug_seq.unfold(1, 4, 1).permute(0, 1, 5, 2, 3, 4).reshape(b, t_len + 1, 12, 144, 256)[:, :-1]
                    feat, _, _, _ = trainer.encoder(frames, hud, None, prev_action_oh=prev_oh)
                    probs_list, _ = trainer.actor.evaluate_probs(feat, level_mode="Level", phase_ids=ph_t)
                    axis_names = ["horiz", "vert", "jump", "spec"]
                    for name, p in zip(axis_names, probs_list):
                        arr = p.float().cpu().numpy()
                        policy_stats[name] = {
                            "mean": [round(float(x), 3) for x in arr.mean(axis=(0, 1))],
                            "std": [round(float(x), 3) for x in arr.std(axis=(0, 1))],
                        }
                        if ph_np is not None:
                            for ph_i in (1, 2, 3):
                                mask = (ph_np == ph_i)
                                if int(mask.sum()) >= 4:
                                    sub = arr[mask]
                                    policy_by_phase[ph_i][name] = {
                                        "mean": [round(float(x), 3) for x in sub.mean(axis=0)],
                                        "std": [round(float(x), 3) for x in sub.std(axis=0)],
                                    }
                    ph_last = ph_t[:, -1] if ph_t is not None else None
                    acts_s, _, _ = trainer.actor.sample(feat[:, -1], level_mode="Level", deterministic=False, phase_ids=ph_last)
                    q1_d, q2_d = trainer.critic.forward_denorm(feat[:, -1], acts_s, level_mode="Level", phase_ids=ph_last)
                    q_min = torch.min(q1_d, q2_d)
                    q_spread = float((q_min.max() - q_min.min()).item())
            except Exception:
                pass

        alpha_phases = (
            [round(float(x), 5) for x in (trainer.alpha[1:].mean(dim=-1) if trainer.alpha.ndim > 1 else trainer.alpha[1:]).detach().cpu().tolist()]
            if trainer.alpha.numel() >= 4
            else [round(alpha, 5)]
        )
        alpha_heads_ph1 = (
            [round(float(x), 5) for x in trainer.alpha[1].detach().cpu().tolist()]
            if trainer.alpha.ndim > 1
            else []
        )
        self.log_event(
            triggered_reason,
            {
                "episode": episode,
                "total_steps": total_steps,
                "update_steps": upd,
                "alpha": round(alpha, 5),
                "alpha_phases": alpha_phases,
                "alpha_heads_ph1": alpha_heads_ph1,
                "popart_mu": round(q1_mu, 4),
                "popart_sigma": round(q1_sig, 4),
                "q_batch_spread": round(q_spread, 4),
                "winrate_pct": round(winrate * 100.0, 2),
                "phase_clear_rates_pct": {
                    f"ph{ph}": round(float(phase_clear_rates.get(ph, 0.0)) * 100.0, 1)
                    for ph in (1, 2, 3)
                } if phase_clear_rates else {"ph1": 0.0, "ph2": 0.0, "ph3": 0.0},
                "avg_damage_20_pct": round(avg_dmg, 2),
                "max_damage_pct": round(max_dmg, 2),
                "avg_survival_20_sec": round(avg_surv, 2),
                "max_survival_sec": round(max_surv, 2),
                "timeouts_since_last_audit": to_interval,
                "total_timeouts": int(self._total_timeouts),
                "timeout_rate_60_pct": round(to_rate_60, 1),
                "losses": {
                    k: round(float(v), 5)
                    for k, v in last_metrics.items()
                    if k not in ("alpha", "alpha_ph1", "alpha_ph2", "alpha_ph3", "popart_sigma", "update_steps")
                },
                "weight_norms": {
                    "encoder": round(self._param_norm(trainer.encoder), 3),
                    "actor": round(self._param_norm(trainer.actor), 3),
                    "critic": round(self._param_norm(trainer.critic), 3),
                },
                "policy_distribution": policy_stats,
                "policy_distribution_ph1": policy_by_phase[1],
                "policy_distribution_ph2": policy_by_phase[2],
                "policy_distribution_ph3": policy_by_phase[3],
            },
        )


if __name__ == "__main__":
    import sys
    import tempfile

    _ROOT = str(Path(__file__).resolve().parent.parent)
    if _ROOT not in sys.path:
        sys.path.insert(0, _ROOT)

    from training.sac_trainer import RecurrentSACTrainer
    from training.seq_buffer import SequenceReplayBuffer

    print("=" * 60)
    print("МОДУЛЬНЫЙ ТЕСТ: utils/run_logger.py")
    print("=" * 60)

    with tempfile.TemporaryDirectory() as tmp_dir:
        logger = RunLogger(base_dir=tmp_dir, config_path="config.yaml", resume=False)
        trainer = RecurrentSACTrainer(config_path="config.yaml")
        buf = SequenceReplayBuffer(capacity=400, seq_len=42, stack_size=4, jpeg_quality=80, seed=7)

        rng = np.random.default_rng(7)
        base_img = rng.integers(0, 200, size=(144, 256, 3), dtype=np.uint8)
        for ep in range(2):
            for st in range(70):
                ph = 1 if st < 24 else (2 if st < 48 else 3)
                buf.add(
                    np.roll(base_img, st, axis=1),
                    np.array([1.0, 0.3, float(ph) / 3.0], dtype=np.float32),
                    action=[2, 0, 1, 0],
                    reward=0.1,
                    done=(st == 69),
                    phase_id=ph,
                )
        logger.record_episode_timeout(True)
        logger.record_episode_timeout(False)
        batch = buf.sample(batch_size=8)
        trainer.update_steps = 260
        logger.check_and_log_snapshot(
            trainer=trainer,
            episode=10,
            total_steps=110,
            winrate=0.0,
            recent_damages=[25.0, 40.0],
            last_metrics={"critic_loss": 0.02, "actor_loss": -0.1, "inv_loss": 0.3},
            sample_batch=batch,
            recent_survivals=[15.0, 22.0],
            phase_clear_rates={1: 0.8, 2: 0.4, 3: 0.0},
        )
        lines = [json.loads(line) for line in logger.audit_path.read_text(encoding="utf-8").splitlines()]
        audit_rec = lines[-1]
        assert set(audit_rec["policy_distribution"].keys()) == {"horiz", "vert", "jump", "spec"}, "Не записаны все 4 оси кнопок!"
        for ph_k in ("policy_distribution_ph1", "policy_distribution_ph2", "policy_distribution_ph3"):
            assert set(audit_rec[ph_k].keys()) == {"horiz", "vert", "jump", "spec"}, f"Пустая статистика кнопок в {ph_k}!"
        assert audit_rec["q_batch_spread"] > 0.0, f"q_batch_spread не рассчитан: {audit_rec['q_batch_spread']}"
        assert audit_rec["timeouts_since_last_audit"] == 1 and audit_rec["total_timeouts"] == 1
        print(f"Проверены оси кнопок (Ph1/2/3), q_batch_spread={audit_rec['q_batch_spread']:.4f}, таймауты={audit_rec['total_timeouts']}")
        print("РАСШИРЕННЫЙ МОДУЛЬНЫЙ ТЕСТ RUN_LOGGER ПРОЙДЕН УСПЕШНО!")