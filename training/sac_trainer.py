"""
training/sac_trainer.py — Алгоритм обучения Recurrent Multi-Discrete SAC v2.0 (Phase-Specialized Heads).
Включает:
- Фазово-специализированные ветви MultiDiscreteActor и TwinQCritic (Ph1, Ph2, Ph3, Plane) с PopArt.
- Честный 12-шаговый n-step возврат без обрезания правого края последовательности (T_span = seq_len + n_step).
- Action Delay Conditioning (передача a_{t-1} в VisionCore GRU) и канонический R2D2 burn-in (h_bi.detach()).
- Периодический Shrink & Perturb неосвоенных ветвей и лёгкий AnchorEncoder для защиты общего энкодера.
"""

import copy
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from models.policy_heads import MultiDiscreteActor, TwinQCritic
from models.vision_core import VisionCore


class GPUAugmenter(nn.Module):
    """Быстрая конвертация и опциональные аугментации на GPU с fast-path при отключённых сдвигах."""

    def __init__(self, max_shift_px: int = 0, jitter_strength: float = 0.0):
        super().__init__()
        self.max_shift_px = int(max_shift_px)
        self.jitter_strength = float(jitter_strength)

    @torch.no_grad()
    def forward(
        self,
        frames: torch.Tensor,
        next_frames: Optional[torch.Tensor] = None,
        out_dtype: torch.dtype = torch.float32,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        b, t, c, h, w = frames.shape
        device = frames.device

        if next_frames is not None:
            combined_u8 = torch.cat([frames, next_frames[:, -1:]], dim=1)
            total_t = t + 1
        else:
            combined_u8 = frames
            total_t = t

        if self.max_shift_px <= 0 and self.jitter_strength <= 0.0:
            if combined_u8.dtype == torch.uint8:
                x = combined_u8.to(dtype=out_dtype).mul_(1.0 / 255.0)
            else:
                x = combined_u8.to(dtype=out_dtype)
            if next_frames is not None:
                return x[:, :-1], x[:, 1:]
            return x, None

        x = combined_u8.to(dtype=out_dtype).div_(255.0) if combined_u8.dtype == torch.uint8 else combined_u8.to(dtype=out_dtype)

        if self.max_shift_px > 0:
            dx = torch.randint(-self.max_shift_px, self.max_shift_px + 1, (b, 1), device=device, dtype=out_dtype)
            dy = torch.randint(-self.max_shift_px, self.max_shift_px + 1, (b, 1), device=device, dtype=out_dtype)
            shift_x = (dx * 2.0) / max(1, w - 1)
            shift_y = (dy * 2.0) / max(1, h - 1)

            base_y = torch.linspace(-1.0, 1.0, steps=h, device=device, dtype=out_dtype)
            base_x = torch.linspace(-1.0, 1.0, steps=w, device=device, dtype=out_dtype)
            yy, xx = torch.meshgrid(base_y, base_x, indexing="ij")

            grid_x = xx.unsqueeze(0) + shift_x.view(b, 1, 1)
            grid_y = yy.unsqueeze(0) + shift_y.view(b, 1, 1)
            grid = torch.stack([grid_x, grid_y], dim=-1)
            grid_seq = grid.unsqueeze(1).expand(b, total_t, h, w, 2).reshape(b * total_t, h, w, 2)

            x = F.grid_sample(
                x.reshape(b * total_t, c, h, w), grid_seq, mode="bilinear", padding_mode="border", align_corners=True
            ).reshape(b, total_t, c, h, w)

        if self.jitter_strength > 0.0:
            contrast = 1.0 + (torch.rand((b, 1, 1, 1, 1), device=device, dtype=out_dtype) * 2.0 - 1.0) * self.jitter_strength
            brightness = (torch.rand((b, 1, 1, 1, 1), device=device, dtype=out_dtype) * 2.0 - 1.0) * self.jitter_strength
            x = torch.clamp(x * contrast + brightness, 0.0, 1.0)

        if next_frames is not None:
            return x[:, :-1], x[:, 1:]
        return x, None

class RecurrentSACTrainer:
    """Тренер Recurrent Multi-Discrete SAC v2.0 (Phase-Specialized Heads + Shrink & Perturb)."""

    def __init__(self, config_path: str | Path = "config.yaml", device: Optional[torch.device] = None):
        self.config_path = Path(config_path)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._load_config()

        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("high")

        self.encoder = VisionCore(use_coord=self.use_coord_conv).to(self.device)
        if self.device.type == "cuda":
            for mod in (self.encoder.seq1, self.encoder.seq2, self.encoder.seq3, self.encoder.spatial_attn):
                mod.to(memory_format=torch.channels_last)

        self.actor = MultiDiscreteActor(feature_dim=256).to(self.device)
        self.critic = TwinQCritic(feature_dim=256, popart_beta=self.popart_beta).to(self.device)

        self.target_encoder = copy.deepcopy(self.encoder).eval()
        self.target_critic = copy.deepcopy(self.critic).eval()
        for p in self.target_encoder.parameters():
            p.requires_grad = False
        for p in self.target_critic.parameters():
            p.requires_grad = False

        # Жёсткий инвариант: DrQ сдвиг отключён (0) для сохранения точности Spatial Softmax на 256x144
        self.augmenter = GPUAugmenter(max_shift_px=0, jitter_strength=0.0).to(self.device)

        # Единая пофазно-поголовая матрица температур (одинаковый старт для всех фаз, учёт физики оси Vertical=0.10)
        self.head_entropy_ratios = (0.22, 0.10, 0.22, 0.26)
        init_la = torch.full((4, 4), math.log(self.init_alpha), device=self.device)
        self.log_alpha = init_la.detach().clone().requires_grad_(True)

        use_fused = self.device.type == "cuda"
        self.encoder_opt = torch.optim.AdamW(self.encoder.parameters(), lr=self.lr_encoder, weight_decay=1e-4, fused=use_fused)
        self.actor_opt = torch.optim.AdamW(self.actor.parameters(), lr=self.lr_actor, weight_decay=1e-4, fused=use_fused)

        critic_head_params = []
        for br in (*self.critic.ground_branches.values(), self.critic.plane_branch):
            critic_head_params.extend(list(br.q1_head.parameters()))
            critic_head_params.extend(list(br.q2_head.parameters()))
        critic_head_ids = {id(p) for p in critic_head_params}
        critic_trunk_params = [p for p in self.critic.parameters() if id(p) not in critic_head_ids]
        self.critic_opt = torch.optim.AdamW(
            [
                {"params": critic_trunk_params, "weight_decay": 1e-4},
                {"params": critic_head_params, "weight_decay": 0.0},
            ],
            lr=self.lr_critic,
            fused=use_fused,
        )
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=self.lr_alpha)

        # Защита визуальных признаков CNN (z_t) с автообновлением каждые 35 визитов + индекс успеха S_k (урон+HP+DPS)
        self._anchor_encoders: dict[int, Optional[VisionCore]] = {1: None, 2: None, 3: None}
        self._anchored_phases: set[int] = set()
        self._anchor_refresh_cooldown: dict[int, int] = {1: 0, 2: 0, 3: 0}
        self._phase_clear_rates: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0}
        self._phase_dmg_fast: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0}
        self._phase_dmg_slow: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0}
        self._phase_dmg_inited: dict[int, bool] = {1: False, 2: False, 3: False}
        self._phase_pace_ema: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0}
        self._phase_pace_peak: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0}
        self._phase_entropy_ema: dict[int, float] = {1: 4.0, 2: 4.0, 3: 4.0}
        self._blind_noise_valve: dict[int, bool] = {1: False, 2: False, 3: False}
        self._valve_open_updates: dict[int, int] = {1: 0, 2: 0, 3: 0}
        self._valve_ever_opened: dict[int, bool] = {1: False, 2: False, 3: False}
        self._valve_exit_blend: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0}
        self._phase_visit_counts: dict[int, int] = {1: 0, 2: 0, 3: 0}
        self._phase_buffer_steps: dict[int, int] = {1: 0, 2: 0, 3: 0}
        self._anchor_degrade_visits: dict[int, int] = {1: 0, 2: 0, 3: 0}

        self.update_steps = 0
        self._cnn_frozen = False
        self._last_metrics_cache: dict[str, float] = {}
        self._use_amp = self.device.type == "cuda"
        self._amp_dtype = torch.bfloat16 if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        self.scaler = torch.amp.GradScaler("cuda", enabled=(self._use_amp and self._amp_dtype == torch.float16))
        if self.device.type == "cuda":
            self._warmup_cuda_kernels()

    def _load_config(self) -> None:
        raw: Dict[str, Any] = {}
        if self.config_path.exists():
            with open(self.config_path, "r", encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}

        env_cfg = raw.get("env", {})
        self.use_coord_conv: bool = bool(env_cfg.get("coord_conv", True))

        tr = raw.get("training", {})
        self.gamma: float = float(tr.get("gamma", 0.99))
        self.n_step: int = max(1, int(tr.get("n_step", 12)))
        self.tau: float = float(tr.get("tau", 0.005))
        self.lr_encoder: float = float(tr.get("lr_encoder", 3e-4))
        self.lr_actor: float = float(tr.get("lr_actor", 3e-4))
        self.lr_critic: float = float(tr.get("lr_critic", 3e-4))
        self.lr_alpha: float = float(tr.get("lr_alpha", 2e-4))
        self.critic_updates_per_step: int = max(1, int(tr.get("critic_updates_per_step", 2)))
        self.init_alpha: float = float(tr.get("init_alpha", 0.0045))
        self.min_alpha: float = float(tr.get("min_alpha", 0.0020))
        self.max_alpha: float = float(tr.get("max_alpha", 0.0120))
        self.batch_size: int = int(tr.get("batch_size", 11))
        self.seq_len: int = int(tr.get("seq_len", 42))
        self.burn_in: int = int(tr.get("burn_in_steps", 10))
        self.inv_dyn_weight: float = float(tr.get("inverse_dynamics_weight", 0.35))
        self.popart_beta: float = float(tr.get("popart_beta", 3e-4))
        self.grad_clip: float = float(tr.get("grad_clip", 1.0))
        self.q_actor_weight: float = float(tr.get("q_actor_weight", 1.0))
        self.feat_anchor_weight: float = float(tr.get("feat_anchor_weight", 0.06))
        self.feat_anchor_threshold: float = float(tr.get("feat_anchor_threshold", 0.65))

    def _warmup_cuda_kernels(self) -> None:
        enc_st = copy.deepcopy(self.encoder.state_dict())
        act_st = copy.deepcopy(self.actor.state_dict())
        crt_st = copy.deepcopy(self.critic.state_dict())
        t_enc_st = copy.deepcopy(self.target_encoder.state_dict())
        t_crt_st = copy.deepcopy(self.target_critic.state_dict())

        wb = self.batch_size
        wt = self.seq_len + self.n_step
        dummy_batch = {
            "raw_seq_frames": np.zeros((wb, wt + 4, 3, 144, 256), dtype=np.uint8),
            "hud": np.zeros((wb, wt, 3), dtype=np.float32),
            "next_hud": np.zeros((wb, wt, 3), dtype=np.float32),
            "actions": np.zeros((wb, wt, 4), dtype=np.int64),
            "prev_actions": np.zeros((wb, wt, 4), dtype=np.int64),
            "rewards": np.zeros((wb, wt, 1), dtype=np.float32),
            "dones": np.zeros((wb, wt, 1), dtype=np.float32),
            "phase_ids": np.ones((wb, wt, 1), dtype=np.int64),
        }
        self.update(dummy_batch, level_mode="Level")
        torch.cuda.synchronize()
        del dummy_batch

        self.encoder.load_state_dict(enc_st)
        self.actor.load_state_dict(act_st)
        self.critic.load_state_dict(crt_st)
        self.target_encoder.load_state_dict(t_enc_st)
        self.target_critic.load_state_dict(t_crt_st)
        with torch.no_grad():
            self.log_alpha.fill_(math.log(self.init_alpha))
            for br in (*self.critic.ground_branches.values(), *self.target_critic.ground_branches.values(), self.critic.plane_branch, self.target_critic.plane_branch):
                for head in (br.q1_head, br.q2_head):
                    head.mu.zero_()
                    head.nu.fill_(1.0)
                    head.sigma.fill_(1.0)
        self.encoder_opt.zero_grad(set_to_none=True)
        self.actor_opt.zero_grad(set_to_none=True)
        self.critic_opt.zero_grad(set_to_none=True)
        self.alpha_opt.zero_grad(set_to_none=True)
        self.update_steps = 0
        self._last_metrics_cache.clear()
        torch.cuda.empty_cache()

    def set_cnn_frozen(self, frozen: bool) -> None:
        if self._cnn_frozen == frozen:
            return
        self._cnn_frozen = frozen
        for name, param in self.encoder.named_parameters():
            if name.startswith(("seq1.", "seq2.", "seq3.", "spatial_attn.")):
                param.requires_grad = not frozen

    def _snapshot_encoder_for_phase(self, ph: int) -> None:
        snap_enc = copy.deepcopy(self.encoder).eval()
        for p in snap_enc.parameters():
            p.requires_grad = False
        self._anchor_encoders[ph] = snap_enc
        self._anchor_degrade_visits[ph] = 0

    def update_phase_clear_rates(
        self,
        rates: dict[int, float],
        visit_counts: Optional[dict[int, int]] = None,
        phase_ep_dmg_ratios: Optional[dict[int, float]] = None,
        phase_ep_hp_lost: Optional[dict[int, int]] = None,
        phase_ep_durations: Optional[dict[int, float]] = None,
        phase_ep_cleared: Optional[dict[int, bool]] = None,
        visited_phases: Optional[set[int]] = None,
        phase_buffer_steps: Optional[dict[int, int]] = None,
    ) -> None:
        """Обновляет комплексный индекс успеха S_k (урон + чистота по HP + относительный темп) и автообновляемый CNN-якорь."""
        if phase_buffer_steps is not None:
            for k_ph, v_st in phase_buffer_steps.items():
                self._phase_buffer_steps[int(k_ph)] = int(v_st)

        thr = float(self.feat_anchor_threshold)
        for ph in (1, 2, 3):
            r = float(rates.get(ph, 0.0))
            self._phase_clear_rates[ph] = r
            prev_v = self._phase_visit_counts.get(ph, 0)
            if visit_counts is not None:
                self._phase_visit_counts[ph] = int(visit_counts.get(ph, 0))
            visits = self._phase_visit_counts.get(ph, 0)
            new_visit = (ph in visited_phases) if visited_phases is not None else (visits > prev_v)

            if new_visit and phase_ep_dmg_ratios is not None and ph in phase_ep_dmg_ratios:
                d_k = max(0.0, min(1.0, float(phase_ep_dmg_ratios[ph])))
                hp_lost = max(0, int(phase_ep_hp_lost.get(ph, 0))) if phase_ep_hp_lost else 0
                h_k = max(0.0, 1.0 - float(hp_lost) / 3.0)

                dur_s = max(1.0, float(phase_ep_durations.get(ph, 12.0))) if phase_ep_durations else 12.0
                v_k = (100.0 * d_k) / dur_s
                if d_k > 0.05:
                    if self._phase_pace_ema[ph] <= 0.0:
                        self._phase_pace_ema[ph] = v_k
                        self._phase_pace_peak[ph] = v_k
                    else:
                        self._phase_pace_ema[ph] = 0.93 * self._phase_pace_ema[ph] + 0.07 * v_k
                        self._phase_pace_peak[ph] = max(0.995 * self._phase_pace_peak[ph], v_k)
                v_ref = max(self._phase_pace_ema[ph], 0.90 * self._phase_pace_peak[ph], 1e-4)
                p_k = max(0.0, min(1.0, v_k / (1.15 * v_ref))) if d_k > 0.05 else 0.0

                s_k = d_k * (0.45 + 0.35 * h_k + 0.20 * p_k)
                if not self._phase_dmg_inited[ph]:
                    self._phase_dmg_fast[ph] = s_k
                    self._phase_dmg_slow[ph] = s_k
                    self._phase_dmg_inited[ph] = True
                else:
                    self._phase_dmg_fast[ph] = 0.94 * self._phase_dmg_fast[ph] + 0.06 * s_k
                    self._phase_dmg_slow[ph] = 0.98 * self._phase_dmg_slow[ph] + 0.02 * s_k

            if ph in self._anchored_phases and new_visit:
                if r < (thr - 0.15):
                    self._anchor_degrade_visits[ph] += 1
                    if self._anchor_degrade_visits[ph] >= 30:
                        self._anchored_phases.discard(ph)
                        self._anchor_encoders[ph] = None
                        self._anchor_degrade_visits[ph] = 0
                        self._anchor_refresh_cooldown[ph] = 0
                        print(f"[Trainer] Фаза {ph}: просадка {r * 100:.1f}% -> CNN-якорь снят для адаптации.")
                else:
                    self._anchor_degrade_visits[ph] = 0
                    if self._anchor_refresh_cooldown[ph] > 0:
                        self._anchor_refresh_cooldown[ph] -= 1
                    ep_ok = bool(phase_ep_cleared.get(ph, False)) if phase_ep_cleared else (r >= thr)
                    if self._anchor_refresh_cooldown[ph] <= 0 and r >= thr and ep_ok:
                        self._snapshot_encoder_for_phase(ph)
                        self._anchor_refresh_cooldown[ph] = 35
                        print(f"[Trainer] Фаза {ph}: плановое обновление слепка CNN-якоря z_t ({r * 100:.1f}%).")

            if visits >= 20 and r >= thr and ph not in self._anchored_phases:
                self._anchored_phases.add(ph)
                self._snapshot_encoder_for_phase(ph)
                self._anchor_refresh_cooldown[ph] = 35
                print(f"[Trainer] Фаза {ph}: {r * 100:.1f}% ({visits} поп.) -> включён CNN-якорь z_t (w={self.feat_anchor_weight}).")

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp().detach()

    def get_phase_axis_hold(self, phase_id: int, visit_num: Optional[int] = None) -> int:
        """Возвращает длину удержания Horizontal/Vertical с плавным снятием инерции по _valve_exit_blend."""
        ph = max(1, min(3, int(phase_id)))
        v = int(visit_num) if visit_num is not None else 1
        if self._blind_noise_valve.get(ph, False):
            if v % 4 == 0:
                return 1
            upd_open = max(0, int(self._valve_open_updates.get(ph, 0)))
            return min(3, 2 + (upd_open // 350))
        blend = float(self._valve_exit_blend.get(ph, 0.0))
        if blend <= 0.0:
            return 1
        if blend >= 0.66:
            if v % 4 == 0:
                return 1
            upd_open = max(0, int(self._valve_open_updates.get(ph, 0)))
            return min(3, 2 + (upd_open // 350))
        if blend >= 0.33:
            return 1 if (v % 2 == 0) else 2
        return 2 if (v % 4 == 1) else 1

    def _get_step_alpha_heads(self, phase_ids: Optional[torch.Tensor], b: int, t: int, num_heads: int) -> torch.Tensor:
        alpha_mat = self.alpha[:, :num_heads]
        if phase_ids is None:
            return alpha_mat[1].view(1, 1, num_heads).expand(b, t, num_heads)
        idx = torch.clamp(phase_ids.long().reshape(b, t), 0, 3)
        return alpha_mat[idx]

    @torch.no_grad()
    def select_action(
        self,
        frames: np.ndarray,
        hud: np.ndarray,
        hidden: Optional[torch.Tensor],
        level_mode: str = "Level",
        deterministic: bool = False,
        phase_id: int = 1,
        prev_action: Optional[np.ndarray] = None,
    ) -> tuple[list[int], torch.Tensor, np.ndarray]:
        self.encoder.eval()
        self.actor.eval()

        f_t = torch.from_numpy(frames).unsqueeze(0).to(self.device, non_blocking=True)
        h_t = torch.from_numpy(hud).unsqueeze(0).to(self.device, non_blocking=True)
        ph_t = torch.tensor([[max(1, min(3, int(phase_id)))]], dtype=torch.long, device=self.device)
        prev_oh = None
        if prev_action is not None:
            pa_t = torch.from_numpy(np.asarray(prev_action, dtype=np.int64)).unsqueeze(0).to(self.device)
            prev_oh = TwinQCritic.encode_actions(pa_t, level_mode=level_mode)

        feat, next_hidden, _, attn_map = self.encoder(f_t, h_t, hidden, prev_action_oh=prev_oh)
        actions_t, _, _ = self.actor.sample(feat, level_mode=level_mode, deterministic=deterministic, phase_ids=ph_t)

        act_list = actions_t.squeeze(0).cpu().tolist()
        attn_np = attn_map.squeeze(0).squeeze(0).float().cpu().numpy()
        return act_list, next_hidden, attn_np

    def _compute_expected_q_and_entropy(
        self,
        features: torch.Tensor,
        critic_net: TwinQCritic,
        level_mode: str,
        use_denorm: bool,
        phase_ids: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        probs_list, log_probs_list = self.actor.evaluate_probs(features, level_mode=level_mode, phase_ids=phase_ids)
        head_entropies = torch.cat([-(p * lp).sum(dim=-1, keepdim=True) for p, lp in zip(probs_list, log_probs_list)], dim=-1)
        entropy = head_entropies.sum(dim=-1, keepdim=True)
        q1, q2 = critic_net.forward_probs(features, probs_list, level_mode=level_mode, denorm=use_denorm, phase_ids=phase_ids)
        min_q = torch.min(q1, q2)
        return min_q, entropy, head_entropies

    def update(self, batch: dict[str, np.ndarray], level_mode: str = "Level") -> dict[str, float]:
        """Один полный шаг обучения v2.0 на батче с честным n-step горизонтом."""
        self.encoder.train()
        self.actor.train()
        self.critic.train()

        hud = torch.from_numpy(batch["hud"]).to(self.device, non_blocking=True)
        next_hud = torch.from_numpy(batch["next_hud"]).to(self.device, non_blocking=True)
        actions = torch.clamp(torch.from_numpy(batch["actions"]).to(self.device, non_blocking=True), 0, 3)
        rewards = torch.from_numpy(batch["rewards"]).to(self.device, non_blocking=True)
        dones = torch.from_numpy(batch["dones"]).to(self.device, non_blocking=True)
        phase_all = (
            torch.clamp(torch.from_numpy(batch["phase_ids"]).to(self.device, non_blocking=True), 1, 3)
            if "phase_ids" in batch
            else None
        )

        if "prev_actions" in batch:
            prev_actions = torch.clamp(torch.from_numpy(batch["prev_actions"]).to(self.device, non_blocking=True), 0, 3)
        else:
            prev_actions = torch.cat([torch.zeros_like(actions[:, :1]), actions[:, :-1]], dim=1)
        prev_action_oh = TwinQCritic.encode_actions(prev_actions, level_mode=level_mode)
        next_prev_action_oh = TwinQCritic.encode_actions(actions, level_mode=level_mode)

        aug_dtype = self._amp_dtype if self._use_amp else torch.float32
        if "raw_seq_frames" in batch:
            raw_seq = torch.from_numpy(batch["raw_seq_frames"]).to(self.device, non_blocking=True)
            aug_seq, _ = self.augmenter(raw_seq, None, out_dtype=aug_dtype)
            del raw_seq
            unfolded = aug_seq.unfold(1, 4, 1).permute(0, 1, 5, 2, 3, 4).reshape(
                aug_seq.shape[0], aug_seq.shape[1] - 3, 12, aug_seq.shape[3], aug_seq.shape[4]
            )
            del aug_seq
            frames = unfolded[:, :-1]
            next_frames = unfolded[:, 1:]
            del unfolded
        else:
            frames_raw = torch.from_numpy(batch["frames"]).to(self.device, non_blocking=True)
            next_frames_raw = torch.from_numpy(batch["next_frames"]).to(self.device, non_blocking=True)
            frames, next_frames = self.augmenter(frames_raw, next_frames_raw, out_dtype=aug_dtype)
            del frames_raw, next_frames_raw

        b, t_total = frames.shape[0], frames.shape[1]
        bi = min(self.burn_in, max(1, t_total // 4))
        # Если батч имеет длину seq_len + n_step (54), обучаем центральный отрезок [bi : bi + seq_len - bi],
        # а последние n_step кадров используем только для честного 12-шагового бутстрэпа
        has_bootstrap_tail = (t_total >= self.seq_len + self.n_step)
        train_end = (t_total - self.n_step) if has_bootstrap_tail else t_total
        t_train = train_end - bi

        # 2. Проход target_encoder по всем next_frames[bi:] (включая хвостовые n_step шагов для бутстрэпа)
        bi_target = min(2, bi)
        t_offset = bi - bi_target
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_amp):
            all_next_feat, _, _, _ = self.target_encoder(
                next_frames[:, t_offset:],
                next_hud[:, t_offset:],
                None,
                prev_action_oh=next_prev_action_oh[:, t_offset:],
            )
            next_feat = all_next_feat[:, bi_target:]  # (B, t_total - bi, 256)
        del next_frames

        # Срезы для обучаемого отрезка [bi : train_end] и расширенного бутстрэп-отрезка [bi : t_total]
        act_train = actions[:, bi:train_end]
        rew_boot = rewards[:, bi:t_total]
        done_boot = dones[:, bi:t_total]
        phase_train = phase_all[:, bi:train_end] if phase_all is not None else None
        phase_boot = phase_all[:, bi:t_total] if phase_all is not None else None

        num_heads = len(MultiDiscreteActor.PLANE_DIMS if level_mode.lower() == "plane" else MultiDiscreteActor.GROUND_DIMS)
        step_alpha_boot = self._get_step_alpha_heads(phase_boot, b, rew_boot.shape[1], num_heads)
        step_alpha_heads = step_alpha_boot[:, :t_train]

        # 3. Честный n-step возврат Беллмана (100% валидный 12-шаговый горизонт при has_bootstrap_tail=True)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_amp):
            next_q_denorm, _, next_head_ents = self._compute_expected_q_and_entropy(
                next_feat, self.target_critic, level_mode=level_mode, use_denorm=True, phase_ids=phase_boot
            )
            next_q_clamped = torch.clamp(next_q_denorm, -15.0, 25.0)
            ent_bonus_next = (step_alpha_boot * next_head_ents).sum(dim=-1, keepdim=True)
            v_next = next_q_clamped + ent_bonus_next  # (B, t_total - bi, 1)

            n_st = min(self.n_step, rew_boot.shape[1])
            if n_st <= 1:
                y_target = rew_boot[:, :t_train] + self.gamma * (1.0 - done_boot[:, :t_train]) * v_next[:, :t_train]
            elif has_bootstrap_tail:
                rew_win = rew_boot.squeeze(-1).unfold(1, n_st, 1)[:, :t_train]
                done_win = done_boot.squeeze(-1).unfold(1, n_st, 1)[:, :t_train]
                v_win = v_next.squeeze(-1).unfold(1, n_st, 1)[:, :t_train]

                alive_steps = 1.0 - done_win
                alive_before = torch.cumprod(
                    torch.cat([torch.ones_like(alive_steps[..., :1]), alive_steps[..., :-1]], dim=-1),
                    dim=-1,
                )
                discounts = (self.gamma ** torch.arange(n_st, device=self.device, dtype=rew_boot.dtype)).view(1, 1, n_st)
                acc_r = (rew_win * alive_before * discounts).sum(dim=-1, keepdim=True)

                alive_after_last = (alive_before[..., -1] * alive_steps[..., -1]).unsqueeze(-1)
                v_last = v_win[..., -1].unsqueeze(-1)
                disc_last = float(self.gamma ** n_st)
                y_target = acc_r + disc_last * alive_after_last * v_last

            else:
                pad_len = n_st - 1
                rew_pad = F.pad(rew_boot.squeeze(-1), (0, pad_len), value=0.0)
                done_pad = F.pad(done_boot.squeeze(-1), (0, pad_len), value=1.0)
                v_pad = F.pad(v_next.squeeze(-1), (0, pad_len), value=0.0)

                rew_win = rew_pad.unfold(1, n_st, 1)
                done_win = done_pad.unfold(1, n_st, 1)
                v_win = v_pad.unfold(1, n_st, 1)

                alive_steps = 1.0 - done_win
                alive_before = torch.cumprod(
                    torch.cat([torch.ones_like(alive_steps[..., :1]), alive_steps[..., :-1]], dim=-1),
                    dim=-1,
                )
                discounts = (self.gamma ** torch.arange(n_st, device=self.device, dtype=rew_boot.dtype)).view(1, 1, n_st)
                acc_r = (rew_win * alive_before * discounts).sum(dim=-1, keepdim=True)

                step_indices = torch.arange(t_train, device=self.device).unsqueeze(1) + torch.arange(n_st, device=self.device).unsqueeze(0)
                valid_lens = (step_indices < t_train).sum(dim=-1)
                last_col = (valid_lens - 1).view(1, t_train, 1).expand(b, t_train, 1)

                alive_after_last = torch.gather(alive_before * alive_steps, -1, last_col)
                v_last = torch.gather(v_win, -1, last_col)
                disc_last = (self.gamma ** valid_lens.to(dtype=rew_boot.dtype)).view(1, t_train, 1)
                y_target = acc_r + disc_last * alive_after_last * v_last

        y_norm_q1, y_norm_q2 = self.critic.normalize_targets(y_target, phase_train, level_mode=level_mode)

        # 4. Единый проход Critic + Encoder + Inverse Dynamics (strict R2D2 burn-in: h_bi.detach())
        with torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_amp):
            all_feat, _, all_z_emb, _ = self.encoder(
                frames[:, :train_end],
                hud[:, :train_end],
                None,
                burn_in=bi,
                prev_action_oh=prev_action_oh[:, :train_end],
            )
            feat = all_feat[:, bi:]
            z_emb = all_z_emb[:, bi:]
            q1_pred, q2_pred = self.critic(feat, act_train, level_mode=level_mode, phase_ids=phase_train)
            critic_loss = F.smooth_l1_loss(q1_pred.float(), y_norm_q1, beta=1.0) + F.smooth_l1_loss(q2_pred.float(), y_norm_q2, beta=1.0)

            feat_anchor_loss = torch.tensor(0.0, device=self.device)
            if (
                self._anchored_phases
                and phase_train is not None
                and not self._cnn_frozen
                and self.feat_anchor_weight > 0.0
                and (self.update_steps % 2 == 0)
            ):
                ph_flat_enc = torch.clamp(phase_train.long().reshape(b, -1), 1, 3)
                train_frames = frames[:, bi:train_end]
                total_train_elems = float(ph_flat_enc.numel())
                eff_anchor_w = 2.0 * self.feat_anchor_weight
                for aph in self._anchored_phases:
                    anc_enc = self._anchor_encoders.get(aph)
                    if anc_enc is None:
                        continue
                    mask_ph = (ph_flat_enc == aph)
                    if not mask_ph.any():
                        continue
                    sel_frames = train_frames[mask_ph]
                    with torch.no_grad():
                        anc_z_sel, _ = anc_enc.encode_frames(sel_frames)
                    z_sel = z_emb[mask_ph].float()
                    z_diff_sum = (z_sel - anc_z_sel.float()).pow(2).mean(dim=-1).sum()
                    feat_anchor_loss = feat_anchor_loss + eff_anchor_w * (z_diff_sum / total_train_elems)

            inv_loss = torch.tensor(0.0, device=self.device)
            if z_emb.shape[1] >= 2 and not self._cnn_frozen:
                inv_logits = self.encoder.inverse_dynamics(z_emb[:, :-1], z_emb[:, 1:])
                logits_h = inv_logits[0].reshape(-1, inv_logits[0].shape[-1]).float()
                target_h = act_train[:, :-1, 0].reshape(-1).long()
                logits_v = inv_logits[1].reshape(-1, inv_logits[1].shape[-1]).float()
                target_v = act_train[:, :-1, 1].reshape(-1).long()
                logits_j = inv_logits[2].reshape(-1, inv_logits[2].shape[-1]).float()
                target_j = act_train[:, :-1, 2].reshape(-1).long()
                inv_loss = (
                    F.cross_entropy(logits_h, target_h)
                    + F.cross_entropy(logits_v, target_v)
                    + F.cross_entropy(logits_j, target_j)
                ) / 3.0

            total_enc_critic_loss = critic_loss + self.inv_dyn_weight * inv_loss + feat_anchor_loss
        del frames

        self.encoder_opt.zero_grad(set_to_none=True)
        self.critic_opt.zero_grad(set_to_none=True)
        if self.scaler.is_enabled():
            self.scaler.scale(total_enc_critic_loss).backward()
            self.scaler.unscale_(self.encoder_opt)
            self.scaler.unscale_(self.critic_opt)
            nn.utils.clip_grad_norm_(self.encoder.parameters(), self.grad_clip)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.grad_clip)
            self.scaler.step(self.encoder_opt)
            self.scaler.step(self.critic_opt)
        else:
            total_enc_critic_loss.backward()
            nn.utils.clip_grad_norm_(self.encoder.parameters(), self.grad_clip)
            nn.utils.clip_grad_norm_(self.critic.parameters(), self.grad_clip)
            self.encoder_opt.step()
            self.critic_opt.step()

        # Дополнительные шаги чистого критика (0.5x масштаб на редких фазах N_ph < 60 против локального переобучения)
        if self.critic_updates_per_step > 1:
            feat_crt_det = feat.detach()
            for _ in range(self.critic_updates_per_step - 1):
                with torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_amp):
                    q1_extra, q2_extra = self.critic(feat_crt_det, act_train, level_mode=level_mode, phase_ids=phase_train)
                    l_ex = (
                        F.smooth_l1_loss(q1_extra.float(), y_norm_q1, beta=1.0, reduction="none")
                        + F.smooth_l1_loss(q2_extra.float(), y_norm_q2, beta=1.0, reduction="none")
                    )
                    if phase_train is not None:
                        ph_ex = torch.clamp(phase_train.long(), 1, 3)
                        w_ex = torch.ones_like(l_ex)
                        for ph_i in (1, 2, 3):
                            m_ex = (ph_ex == ph_i)
                            if 0 < int(m_ex.sum().item()) < 60:
                                w_ex = torch.where(m_ex, 0.5, w_ex)
                        critic_loss_extra = (l_ex * w_ex).mean()
                    else:
                        critic_loss_extra = l_ex.mean()
                self.critic_opt.zero_grad(set_to_none=True)
                if self.scaler.is_enabled():
                    self.scaler.scale(critic_loss_extra).backward()
                    self.scaler.unscale_(self.critic_opt)
                    nn.utils.clip_grad_norm_(self.critic.parameters(), self.grad_clip)
                    self.scaler.step(self.critic_opt)
                else:
                    critic_loss_extra.backward()
                    nn.utils.clip_grad_norm_(self.critic.parameters(), self.grad_clip)
                    self.critic_opt.step()

        # 5. Масштабно-инвариантное обновление Actor (пофазная PopArt sigma)
        feat_det = feat.detach()
        phase_sigma = self.critic.get_phase_sigma(phase_train, level_mode=level_mode)
        with torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_amp):
            q_pi_norm, ent_pi, head_ents = self._compute_expected_q_and_entropy(
                feat_det, self.critic, level_mode=level_mode, use_denorm=False, phase_ids=phase_train
            )
            ent_bonus_pi = (step_alpha_heads * head_ents).sum(dim=-1, keepdim=True) / phase_sigma
            actor_loss = -(self.q_actor_weight * q_pi_norm + ent_bonus_pi).mean()

        self.actor_opt.zero_grad(set_to_none=True)
        if self.scaler.is_enabled():
            self.scaler.scale(actor_loss).backward()
            self.scaler.unscale_(self.actor_opt)
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip)
            self.scaler.step(self.actor_opt)
            self.scaler.update()
        else:
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip)
            self.actor_opt.step()

        # Единое управление log_alpha: индекс успеха S_k (урон+HP+темп) + асимметричное остывание по доле в батче
        dims = MultiDiscreteActor.PLANE_DIMS if level_mode.lower() == "plane" else MultiDiscreteActor.GROUND_DIMS
        ratios = self.head_entropy_ratios[:len(dims)]
        raw_h_vec = torch.tensor(
            [math.log(d) * r for d, r in zip(dims, ratios)],
            device=self.device,
            dtype=torch.float32,
        )

        phase_fracs: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0}
        if phase_train is None:
            phase_fracs[1] = 1.0
            ent_diff = head_ents.detach().float() - raw_h_vec.view(1, 1, len(dims))
            alpha_loss = (self.log_alpha[1, :len(dims)].view(1, 1, len(dims)) * ent_diff).mean()
        else:
            idx_ph = torch.clamp(phase_train.long().reshape(b, -1), 1, 3)
            tot_frames = max(1.0, float(idx_ph.numel()))
            alpha_loss = torch.tensor(0.0, device=self.device, dtype=torch.float32)
            for ph_i in (1, 2, 3):
                mask_p = (idx_ph == ph_i)
                cnt_p = int(mask_p.sum().item())
                if cnt_p >= 10:
                    cur_ent_ph = float(head_ents.detach()[mask_p].sum(dim=-1).mean().item())
                    self._phase_entropy_ema[ph_i] = 0.95 * self._phase_entropy_ema[ph_i] + 0.05 * cur_ent_ph
                    raw_frac = max(0.03, min(1.0, float(cnt_p) / tot_frames))
                    clear_ph = self._phase_clear_rates.get(ph_i, 0.0)
                    s_fast = self._phase_dmg_fast.get(ph_i, 0.0)
                    s_slow = self._phase_dmg_slow.get(ph_i, 0.0)
                    s_trend = s_fast - s_slow
                    mastery = max(0.0, min(1.0, s_fast / 0.85))
                    buf_steps = self._phase_buffer_steps.get(ph_i, 0)

                    # Триггер Шмитта: вход > 3.50 нат при >= 5500 шагах и M < 0.10; выход строго по M >= 0.15
                    ent_ema = self._phase_entropy_ema[ph_i]
                    was_open = self._blind_noise_valve.get(ph_i, False)
                    if was_open:
                        is_blind_noise = mastery < 0.15
                    else:
                        is_blind_noise = (buf_steps >= 5500) and (mastery < 0.10) and (ent_ema > 3.50)
                    self._blind_noise_valve[ph_i] = is_blind_noise
                    if is_blind_noise:
                        self._valve_ever_opened[ph_i] = True
                        self._valve_exit_blend[ph_i] = 1.0
                        self._valve_open_updates[ph_i] = self._valve_open_updates.get(ph_i, 0) + 1
                    elif self._valve_ever_opened.get(ph_i, False):
                        target_blend = max(0.0, min(1.0, (0.25 - s_fast) / (0.25 - 0.1275)))
                        cur_blend = float(self._valve_exit_blend.get(ph_i, 1.0))
                        self._valve_exit_blend[ph_i] = max(0.0, min(1.0, 0.996 * cur_blend + 0.004 * target_blend))
                        if self._valve_exit_blend[ph_i] < 1e-3 and target_blend <= 0.0:
                            self._valve_exit_blend[ph_i] = 0.0
                            self._valve_open_updates[ph_i] = 0
                    else:
                        self._valve_open_updates[ph_i] = 0
                    phase_fracs[ph_i] = 0.5 if is_blind_noise else (raw_frac if clear_ph >= 0.30 else min(raw_frac, 0.12))

                    if is_blind_noise:
                        kappa = 2.25
                    else:
                        kappa = max(0.25, min(1.40, 1.15 - 0.90 * mastery - 0.60 * s_trend))
                    target_h_ph = (raw_h_vec * kappa).view(1, len(dims))
                    ent_diff_ph = head_ents.detach()[mask_p].float() - target_h_ph
                    log_a_ph = self.log_alpha[ph_i, :len(dims)].view(1, len(dims))
                    alpha_loss = alpha_loss + (log_a_ph * ent_diff_ph).mean()

        prev_la = self.log_alpha.detach().clone()
        self.alpha_opt.zero_grad(set_to_none=True)
        if alpha_loss.requires_grad:
            alpha_loss.backward()
            self.alpha_opt.step()

        with torch.no_grad():
            for ph in (1, 2, 3):
                if phase_fracs[ph] <= 0.0:
                    self.log_alpha[ph].copy_(prev_la[ph])
                else:
                    delta_la = self.log_alpha[ph] - prev_la[ph]
                    scaled_delta = torch.where(delta_la < 0.0, delta_la * phase_fracs[ph], delta_la)
                    self.log_alpha[ph].copy_(prev_la[ph] + scaled_delta)

                s_fast = self._phase_dmg_fast.get(ph, 0.0)
                mastery = max(0.0, min(1.0, s_fast / 0.85))
                hi_a = min(self.max_alpha, 0.0095 - mastery * (0.0095 - 0.0022))
                if self._blind_noise_valve.get(ph, False):
                    lo_a = 0.0028
                else:
                    prog = max(0.0, min(1.0, (s_fast - 0.25) / 0.60))
                    lo_law = self.init_alpha - prog * (self.init_alpha - 0.0008)
                    blend = float(self._valve_exit_blend.get(ph, 0.0)) if self._valve_ever_opened.get(ph, False) else 0.0
                    lo_a = lo_law + blend * (0.0028 - lo_law)
                self.log_alpha[ph].clamp_(math.log(lo_a), math.log(hi_a))
            self.log_alpha[0].clamp_(math.log(self.min_alpha), math.log(self.max_alpha))

        # 6. Обновляем статистики PopArt строго по кадрам своей фазы и синхронизируем моменты AdamW
        rew_train = rewards[:, bi:train_end]
        if level_mode.lower() == "plane" or phase_train is None:
            br = self.critic.plane_branch if level_mode.lower() == "plane" else self.critic.ground_branches["1"]
            for head_mod in (br.q1_head, br.q2_head):
                sc = head_mod.update_stats(y_target)
                self._rescale_head_adam(head_mod, sc)
        else:
            ph_clamped = torch.clamp(phase_train.long(), 1, 3)
            for ph_i in (1, 2, 3):
                mask = (ph_clamped == ph_i)
                if mask.any():
                    br = self.critic.ground_branches[str(ph_i)]
                    y_sub = y_target[mask]
                    for head_mod in (br.q1_head, br.q2_head):
                        sc = head_mod.update_stats(y_sub)
                        self._rescale_head_adam(head_mod, sc)

        # 7. Мягкое обновление целевых сетей (Polyak averaging)
        self._soft_update(self.encoder, self.target_encoder)
        self._soft_update(self.critic, self.target_critic)
        self.update_steps += 1

        if self.update_steps % 4 == 0 or not self._last_metrics_cache:
            alpha_snap = self.alpha.detach().float()
            sig_ph1 = self.critic.ground_branches["1"].q1_head.sigma.detach().float().reshape(())
            sig_ph2 = self.critic.ground_branches["2"].q1_head.sigma.detach().float().reshape(())
            sig_ph3 = self.critic.ground_branches["3"].q1_head.sigma.detach().float().reshape(())

            with torch.no_grad():
                elem_crt = (
                    F.smooth_l1_loss(q1_pred.detach().float(), y_norm_q1, beta=1.0, reduction="none")
                    + F.smooth_l1_loss(q2_pred.detach().float(), y_norm_q2, beta=1.0, reduction="none")
                ).squeeze(-1)
                elem_ent = ent_pi.detach().float().squeeze(-1)
                nan_t = torch.tensor(float("nan"), device=self.device)
                crt_phs = []
                ent_phs = []
                if phase_train is not None:
                    ph_m = torch.clamp(phase_train.long().squeeze(-1), 1, 3)
                    for ph_i in (1, 2, 3):
                        msk = (ph_m == ph_i)
                        if msk.any():
                            crt_phs.append(elem_crt[msk].mean())
                            ent_phs.append(elem_ent[msk].mean())
                        else:
                            crt_phs.append(nan_t)
                            ent_phs.append(nan_t)
                else:
                    crt_phs = [elem_crt.mean(), nan_t, nan_t]
                    ent_phs = [elem_ent.mean(), nan_t, nan_t]

            scalars = torch.stack([
                critic_loss.detach().float().reshape(()),
                actor_loss.detach().float().reshape(()),
                inv_loss.detach().float().reshape(()),
                alpha_snap[1:].mean().reshape(()),
                ent_pi.detach().mean().float().reshape(()),
                sig_ph1,
                sig_ph2,
                sig_ph3,
                alpha_snap[1].mean().reshape(()),
                alpha_snap[2].mean().reshape(()),
                alpha_snap[3].mean().reshape(()),
                crt_phs[0],
                crt_phs[1],
                crt_phs[2],
                ent_phs[0],
                ent_phs[1],
                ent_phs[2],
            ]).cpu().tolist()
            self._last_metrics_cache = {
                "critic_loss": float(scalars[0]),
                "critic_loss_ph1": float(scalars[11]),
                "critic_loss_ph2": float(scalars[12]),
                "critic_loss_ph3": float(scalars[13]),
                "actor_loss": float(scalars[1]),
                "inv_loss": float(scalars[2]),
                "alpha": float(scalars[3]),
                "alpha_ph1": float(scalars[8]),
                "alpha_ph2": float(scalars[9]),
                "alpha_ph3": float(scalars[10]),
                "entropy": float(scalars[4]),
                "entropy_ph1": float(scalars[14]),
                "entropy_ph2": float(scalars[15]),
                "entropy_ph3": float(scalars[16]),
                "popart_sigma": float(scalars[5]),
                "popart_sigma_ph1": float(scalars[5]),
                "popart_sigma_ph2": float(scalars[6]),
                "popart_sigma_ph3": float(scalars[7]),
                "success_ph1": float(self._phase_dmg_fast.get(1, 0.0)),
                "success_ph2": float(self._phase_dmg_fast.get(2, 0.0)),
                "success_ph3": float(self._phase_dmg_fast.get(3, 0.0)),
                "update_steps": float(self.update_steps),
            }
        else:
            self._last_metrics_cache["update_steps"] = float(self.update_steps)
        return dict(self._last_metrics_cache)

    @torch.no_grad()
    def _rescale_head_adam(self, head_mod: nn.Module, sc: float) -> None:
        if sc > 0.0 and abs(sc - 1.0) > 1e-8:
            for param in head_mod.linear.parameters():
                st = self.critic_opt.state.get(param)
                if st:
                    if "exp_avg" in st:
                        st["exp_avg"].mul_(sc)
                    if "exp_avg_sq" in st:
                        st["exp_avg_sq"].mul_(sc * sc)

    @torch.no_grad()
    def _soft_update(self, src: nn.Module, dst: nn.Module) -> None:
        if hasattr(src, "ground_branches") and hasattr(dst, "ground_branches"):
            pairs = [
                (src.ground_branches["1"], dst.ground_branches["1"]),
                (src.ground_branches["2"], dst.ground_branches["2"]),
                (src.ground_branches["3"], dst.ground_branches["3"]),
                (src.plane_branch, dst.plane_branch),
            ]
            for src_b, dst_b in pairs:
                for src_h, dst_h in ((src_b.q1_head, dst_b.q1_head), (src_b.q2_head, dst_b.q2_head)):
                    old_mu = dst_h.mu.clone()
                    old_sigma = dst_h.sigma.clone()
                    dst_h.mu.copy_(src_h.mu)
                    dst_h.nu.copy_(src_h.nu)
                    dst_h.sigma.copy_(src_h.sigma)
                    scale = old_sigma / dst_h.sigma
                    dst_h.linear.weight.mul_(scale)
                    dst_h.linear.bias.mul_(scale).add_((old_mu - dst_h.mu) / dst_h.sigma)

        src_params = [p.data for p in src.parameters()]
        dst_params = [p.data for p in dst.parameters()]
        if src_params:
            torch._foreach_mul_(dst_params, 1.0 - self.tau)
            torch._foreach_add_(dst_params, src_params, alpha=self.tau)

    def has_nan_weights(self) -> bool:
        for net in (self.encoder, self.actor, self.critic):
            for p in net.parameters():
                if not torch.isfinite(p).all():
                    return True
        return not torch.isfinite(self.log_alpha).all()

    def save_checkpoint(self, path: str | Path, extra_meta: Optional[Dict[str, Any]] = None) -> None:
        if self.has_nan_weights():
            print(f"[Trainer] ОТМЕНА сохранения {path}: обнаружены NaN в весах модели!")
            return
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "arch_version": "v2.3",
            "encoder": self.encoder.state_dict(),
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target_encoder": self.target_encoder.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "log_alpha": self.log_alpha.detach().cpu(),
            "update_steps": self.update_steps,
            "optimizers": {
                "encoder": self.encoder_opt.state_dict(),
                "actor": self.actor_opt.state_dict(),
                "critic": self.critic_opt.state_dict(),
                "alpha": self.alpha_opt.state_dict(),
            },
            "anchored_phases": sorted(self._anchored_phases),
            "anchor_refresh_cooldown": dict(self._anchor_refresh_cooldown),
            "anchor_encoders": {
                int(ph): net.state_dict() for ph, net in self._anchor_encoders.items() if net is not None
            },
            "phase_clear_rates": dict(self._phase_clear_rates),
            "phase_visit_counts": dict(self._phase_visit_counts),
            "phase_dmg_fast": dict(self._phase_dmg_fast),
            "phase_dmg_slow": dict(self._phase_dmg_slow),
            "phase_dmg_inited": dict(self._phase_dmg_inited),
            "phase_pace_ema": dict(self._phase_pace_ema),
            "phase_pace_peak": dict(self._phase_pace_peak),
            "phase_entropy_ema": dict(self._phase_entropy_ema),
            "blind_noise_valve": dict(self._blind_noise_valve),
            "valve_open_updates": dict(self._valve_open_updates),
            "valve_ever_opened": dict(self._valve_ever_opened),
            "valve_exit_blend": dict(self._valve_exit_blend),
            "meta": extra_meta or {},
        }
        tmp_p = p.with_name(f"{p.name}.tmp")
        with open(tmp_p, "wb") as f:
            torch.save(payload, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_p, p)

    def load_checkpoint(self, path: str | Path, load_optimizers: bool = True) -> Dict[str, Any]:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.encoder.load_state_dict(ckpt["encoder"])
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        self.target_encoder.load_state_dict(ckpt.get("target_encoder", ckpt["encoder"]))
        self.target_critic.load_state_dict(ckpt.get("target_critic", ckpt["critic"]))
        if "log_alpha" in ckpt:
            with torch.no_grad():
                loaded_la = ckpt["log_alpha"].to(self.device)
                if loaded_la.shape == self.log_alpha.shape:
                    self.log_alpha.copy_(loaded_la)

        self.update_steps = int(ckpt.get("update_steps", 0))
        if load_optimizers and isinstance(ckpt.get("optimizers"), dict):
            opts = ckpt["optimizers"]
            for key, opt, cfg_lr in (
                ("encoder", self.encoder_opt, self.lr_encoder),
                ("actor", self.actor_opt, self.lr_actor),
                ("critic", self.critic_opt, self.lr_critic),
                ("alpha", self.alpha_opt, self.lr_alpha),
            ):
                if key in opts:
                    try:
                        opt.load_state_dict(opts[key])
                    except Exception:
                        pass
                for pg in opt.param_groups:
                    pg["lr"] = cfg_lr

        if "phase_clear_rates" in ckpt:
            self._phase_clear_rates.update({int(k): float(v) for k, v in ckpt["phase_clear_rates"].items()})
        if "phase_visit_counts" in ckpt:
            self._phase_visit_counts.update({int(k): int(v) for k, v in ckpt["phase_visit_counts"].items()})
        if "phase_dmg_fast" in ckpt:
            self._phase_dmg_fast.update({int(k): float(v) for k, v in ckpt["phase_dmg_fast"].items()})
            self._last_metrics_cache["success_ph1"] = float(self._phase_dmg_fast.get(1, 0.0))
            self._last_metrics_cache["success_ph2"] = float(self._phase_dmg_fast.get(2, 0.0))
            self._last_metrics_cache["success_ph3"] = float(self._phase_dmg_fast.get(3, 0.0))
        if "phase_dmg_slow" in ckpt:
            self._phase_dmg_slow.update({int(k): float(v) for k, v in ckpt["phase_dmg_slow"].items()})
        if "phase_dmg_inited" in ckpt:
            self._phase_dmg_inited.update({int(k): bool(v) for k, v in ckpt["phase_dmg_inited"].items()})
        if "phase_pace_ema" in ckpt:
            self._phase_pace_ema.update({int(k): float(v) for k, v in ckpt["phase_pace_ema"].items()})
        if "phase_pace_peak" in ckpt:
            self._phase_pace_peak.update({int(k): float(v) for k, v in ckpt["phase_pace_peak"].items()})
        if "phase_entropy_ema" in ckpt:
            self._phase_entropy_ema.update({int(k): float(v) for k, v in ckpt["phase_entropy_ema"].items()})
        if "blind_noise_valve" in ckpt:
            self._blind_noise_valve.update({int(k): bool(v) for k, v in ckpt["blind_noise_valve"].items()})
        if "valve_open_updates" in ckpt:
            self._valve_open_updates.update({int(k): int(v) for k, v in ckpt["valve_open_updates"].items()})
        if "valve_ever_opened" in ckpt:
            self._valve_ever_opened.update({int(k): bool(v) for k, v in ckpt["valve_ever_opened"].items()})
        else:
            for ph_k in (1, 2, 3):
                if self._blind_noise_valve.get(ph_k, False) or self._valve_open_updates.get(ph_k, 0) > 0:
                    self._valve_ever_opened[ph_k] = True
        if "valve_exit_blend" in ckpt:
            self._valve_exit_blend.update({int(k): float(v) for k, v in ckpt["valve_exit_blend"].items()})
        else:
            for ph_k in (1, 2, 3):
                if self._blind_noise_valve.get(ph_k, False):
                    self._valve_exit_blend[ph_k] = 1.0
                elif self._valve_ever_opened.get(ph_k, False):
                    sf = float(self._phase_dmg_fast.get(ph_k, 0.0))
                    self._valve_exit_blend[ph_k] = max(0.0, min(1.0, (0.25 - sf) / (0.25 - 0.1275)))
        if "anchor_refresh_cooldown" in ckpt:
            self._anchor_refresh_cooldown.update({int(k): int(v) for k, v in ckpt["anchor_refresh_cooldown"].items()})
        if ckpt.get("anchored_phases"):
            self._anchored_phases = {int(p) for p in ckpt["anchored_phases"]}
        if isinstance(ckpt.get("anchor_encoders"), dict):
            for p_str, sd in ckpt["anchor_encoders"].items():
                p_id = int(p_str)
                snap_e = copy.deepcopy(self.encoder).eval()
                snap_e.load_state_dict(sd)
                for p in snap_e.parameters():
                    p.requires_grad = False
                self._anchor_encoders[p_id] = snap_e

        return ckpt.get("meta", {})


if __name__ == "__main__":
    print("=" * 60)
    print("SMOKE-ТЕСТ v2.2: training/sac_trainer.py")
    print("=" * 60)

    trainer = RecurrentSACTrainer("config.yaml")
    obs_f = np.random.randint(0, 256, size=(12, 144, 256), dtype=np.uint8)
    obs_h = np.array([1.0, 0.4, 1.0], dtype=np.float32)
    act, h_next, attn = trainer.select_action(obs_f, obs_h, None, level_mode="Level", phase_id=2, prev_action=[0, 0, 0, 0])
    assert len(act) == 4 and h_next.shape == (1, 1, 256) and attn.shape == (18, 32)

    t_span = trainer.seq_len + trainer.n_step
    fake_batch = {
        "raw_seq_frames": np.random.randint(0, 256, size=(4, t_span + 4, 3, 144, 256), dtype=np.uint8),
        "hud": np.random.rand(4, t_span, 3).astype(np.float32),
        "next_hud": np.random.rand(4, t_span, 3).astype(np.float32),
        "actions": np.random.randint(0, 2, size=(4, t_span, 4), dtype=np.int64),
        "prev_actions": np.random.randint(0, 2, size=(4, t_span, 4), dtype=np.int64),
        "rewards": np.random.randn(4, t_span, 1).astype(np.float32) * 0.5,
        "dones": np.zeros((4, t_span, 1), dtype=np.float32),
        "phase_ids": np.random.randint(1, 4, size=(4, t_span, 1), dtype=np.int64),
    }

    # Проверка индекса успеха S_k (урон + HP + темп) и обновления градиентов
    trainer.update_phase_clear_rates(
        {1: 0.0, 2: 0.0, 3: 0.0},
        visit_counts={1: 1, 2: 0, 3: 0},
        phase_ep_dmg_ratios={1: 0.40},
        phase_ep_hp_lost={1: 2},
        phase_ep_durations={1: 20.0},
        visited_phases={1},
    )
    trainer.update_phase_clear_rates(
        {1: 0.0, 2: 0.0, 3: 0.0},
        visit_counts={1: 2, 2: 0, 3: 0},
        phase_ep_dmg_ratios={1: 1.00},
        phase_ep_hp_lost={1: 0},
        phase_ep_durations={1: 10.0},
        visited_phases={1},
    )
    assert trainer._phase_dmg_fast[1] > trainer._phase_dmg_slow[1], "S_fast должен обгонять S_slow при росте успеха!"

    metrics = trainer.update(fake_batch, level_mode="Level")
    for k, v in metrics.items():
        if k.endswith(("_ph1", "_ph2", "_ph3")) and math.isnan(v):
            continue
        assert not math.isnan(v) and not math.isinf(v), f"NaN/Inf в метрике {k}: {v}"

    print("SMOKE-ТЕСТ v2.3 SAC_TRAINER ПРОЙДЕН УСПЕШНО!")

