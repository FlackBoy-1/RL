"""
training/sac_trainer.py — Алгоритм обучения Recurrent Multi-Discrete SAC + PopArt + GPU DrQ.
Включает:
- GPU DrQ (случайный сдвиг стека кадров на +-4 px через F.grid_sample) + Color Jitter.
- Burn-in (8 шагов прогрева GRU) + Train (16 шагов градиентного обновления).
- Факторизованный Multi-Discrete SAC с авто-энтропией (alpha) и PopArt нормализацией Q-функции.
- Inverse Dynamics Auxiliary Loss (0.15) для фильтрации анимированного фона.
- Режим заморозки CNN (freeze_cnn) для трансфера на 2-3 острова.
"""

import copy
import math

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
    """Быстрые аугментации на GPU: DrQ (сдвиг +-4 px) + Color Jitter (+-8%)."""

    def __init__(self, max_shift_px: int = 4, jitter_strength: float = 0.08):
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
        """
        Применяет единый случайный сдвиг и яркость/контраст за ОДИН проход по T+1 уникальным кадрам
        в целевом типе (BF16/FP32), сокращая нагрузку на шину VRAM в 2.5 раза.
        """
        b, t, c, h, w = frames.shape
        device = frames.device

        if next_frames is not None:
            combined_u8 = torch.cat([frames, next_frames[:, -1:]], dim=1)  # (B, T+1, C, H, W)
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
            grid = torch.stack([grid_x, grid_y], dim=-1)  # (B, H, W, 2)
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
    """Тренер Recurrent Multi-Discrete SAC + PopArt + Inverse Dynamics."""

    def __init__(self, config_path: str | Path = "config.yaml", device: Optional[torch.device] = None):
        self.config_path = Path(config_path)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._load_config()

        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
            torch.set_float32_matmul_precision("high")

        # Онлайн-сети (свёрточные блоки в channels_last для Tensor Cores RTX 3050)
        self.encoder = VisionCore().to(self.device)
        if self.device.type == "cuda":
            for mod in (self.encoder.seq1, self.encoder.seq2, self.encoder.seq3, self.encoder.spatial_attn):
                mod.to(memory_format=torch.channels_last)

        self.actor = MultiDiscreteActor(feature_dim=256).to(self.device)
        self.critic = TwinQCritic(feature_dim=256, popart_beta=self.popart_beta).to(self.device)

        # Целевые сети (Target Networks) с полиак-усреднением (Polyak averaging)
        self.target_encoder = copy.deepcopy(self.encoder).eval()
        self.target_critic = copy.deepcopy(self.critic).eval()
        for p in self.target_encoder.parameters():
            p.requires_grad = False
        for p in self.target_critic.parameters():
            p.requires_grad = False

        # Отключено по итогам run_007: при 256x144 сдвиг +-4 px создаёт краевые артефакты для Spatial Softmax
        # и размывает точный пиксельный тайминг перепрыгивания мелких снарядов.
        self.augmenter = GPUAugmenter(max_shift_px=0, jitter_strength=0.0).to(self.device)

        # Автоматическая пофазная и покомпонентная энтропия: матрица (4 фазы x 4 головы)
        # Универсальные доли по 10 боссам: [horiz=0.26, vert=0.12, jump=0.15, spec=0.34]
        self.head_entropy_ratios = (0.26, 0.22, 0.22, 0.34)
        self.target_entropy_ground = self._calc_target_entropy(MultiDiscreteActor.GROUND_DIMS, self.entropy_ratio)
        self.target_entropy_plane = self._calc_target_entropy(MultiDiscreteActor.PLANE_DIMS, self.entropy_ratio)

        init_la = torch.full((4, 4), math.log(self.init_alpha), device=self.device)
        init_la[2:].fill_(math.log(self.init_alpha_new_phases))
        self.log_alpha = init_la.detach().clone().requires_grad_(True)

        # Оптимизаторы: weight_decay=0.0 для энкодера против потери пластичности на дистанции >15k upd
        use_fused = self.device.type == "cuda"
        self.encoder_opt = torch.optim.AdamW(self.encoder.parameters(), lr=self.lr_encoder, weight_decay=0.0, fused=use_fused)
        self.actor_opt = torch.optim.AdamW(self.actor.parameters(), lr=self.lr_actor, weight_decay=1e-5, fused=use_fused)
        critic_head_params = list(self.critic.q1_head.parameters()) + list(self.critic.q2_head.parameters())
        critic_head_ids = {id(p) for p in critic_head_params}
        critic_trunk_params = [p for p in self.critic.parameters() if id(p) not in critic_head_ids]
        self.critic_opt = torch.optim.AdamW(
            [
                {"params": critic_trunk_params, "weight_decay": 1e-5},
                {"params": critic_head_params, "weight_decay": 0.0},
            ],
            lr=self.lr_critic,
            fused=use_fused,
        )
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=self.lr_alpha)

        # Независимый 5-ступенчатый KL + Feature якорь по фазам: None -> Base -> Mid -> Refined -> Pro -> Master
        self._anchor_actors: dict[int, Optional[MultiDiscreteActor]] = {1: None, 2: None, 3: None}
        self._anchor_encoders: dict[int, Optional[VisionCore]] = {1: None, 2: None, 3: None}
        self._phase_anchor_tiers: dict[int, str] = {1: "None", 2: "None", 3: "None"}
        self._anchored_phases: set[int] = set()
        self._pro_anchored_phases: set[int] = set()
        self._phase_anchor_weights: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0}
        self._phase_clear_rates: dict[int, float] = {1: 0.0, 2: 0.0, 3: 0.0}
        self._phase_visit_counts: dict[int, int] = {1: 0, 2: 0, 3: 0}
        self._anchor_degrade_visits: dict[int, int] = {1: 0, 2: 0, 3: 0}
        self._anchor_cooldown_visits: dict[int, int] = {1: 0, 2: 0, 3: 0}
        self._no_hit_fail_streak: dict[int, int] = {1: 0, 2: 0, 3: 0}
        self._phase_stagnation_steps: dict[int, int] = {2: 0, 3: 0}
        self._lr_decayed: bool = False

        self.update_steps = 0
        self._cnn_frozen = False
        self._last_metrics_cache: dict[str, float] = {}
        # BF16 на Ampere (RTX 3050) имеет диапазон чисел как у FP32 (нет NaN) и не требует GradScaler
        self._use_amp = self.device.type == "cuda"
        self._amp_dtype = torch.bfloat16 if (self.device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
        self.scaler = torch.amp.GradScaler("cuda", enabled=(self._use_amp and self._amp_dtype == torch.float16))
        if self.device.type == "cuda":
            self._warmup_cuda_kernels()

    def _warmup_cuda_kernels(self) -> None:
        """Одноразовый прогрев ядер cuDNN на реальном (batch_size, seq_len), чтобы убрать 4с спайк на 1-м шаге."""
        enc_st = copy.deepcopy(self.encoder.state_dict())
        act_st = copy.deepcopy(self.actor.state_dict())
        crt_st = copy.deepcopy(self.critic.state_dict())
        t_enc_st = copy.deepcopy(self.target_encoder.state_dict())
        t_crt_st = copy.deepcopy(self.target_critic.state_dict())

        wb = self.batch_size
        wt = self.seq_len
        dummy_batch = {
            "frames": np.zeros((wb, wt, 12, 144, 256), dtype=np.uint8),
            "next_frames": np.zeros((wb, wt, 12, 144, 256), dtype=np.uint8),
            "hud": np.zeros((wb, wt, 3), dtype=np.float32),
            "next_hud": np.zeros((wb, wt, 3), dtype=np.float32),
            "actions": np.zeros((wb, wt, 4), dtype=np.int64),
            "rewards": np.zeros((wb, wt, 1), dtype=np.float32),
            "dones": np.zeros((wb, wt, 1), dtype=np.float32),
        }
        self.update(dummy_batch, level_mode="Level")
        torch.cuda.synchronize()
        del dummy_batch

        # Возвращаем чистые исходные веса и PopArt-статистики
        self.encoder.load_state_dict(enc_st)
        self.actor.load_state_dict(act_st)
        self.critic.load_state_dict(crt_st)
        self.target_encoder.load_state_dict(t_enc_st)
        self.target_critic.load_state_dict(t_crt_st)
        with torch.no_grad():
            self.log_alpha[:2].fill_(math.log(self.init_alpha))
            self.log_alpha[2:].fill_(math.log(self.init_alpha_new_phases))
            for head in (self.critic.q1_head, self.critic.q2_head, self.target_critic.q1_head, self.target_critic.q2_head):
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

    def _load_config(self) -> None:
        raw: Dict[str, Any] = {}
        if self.config_path.exists():
            with open(self.config_path, "r", encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}

        tr = raw.get("training", {})
        self.gamma: float = float(tr.get("gamma", 0.99))
        self.n_step: int = max(1, int(tr.get("n_step", 5)))
        self.tau: float = float(tr.get("tau", 0.005))
        self.lr_encoder: float = float(tr.get("lr_encoder", 1.5e-4))
        self.lr_actor: float = float(tr.get("lr_actor", 3e-4))
        self.lr_critic: float = float(tr.get("lr_critic", 3e-4))
        self.lr_alpha: float = float(tr.get("lr_alpha", 3e-4))
        self.init_alpha: float = float(tr.get("init_alpha", 0.0045))
        self.init_alpha_new_phases: float = float(tr.get("init_alpha_new_phases", 0.0085))
        self.entropy_ratio: float = float(tr.get("target_entropy_ratio", 0.24))
        self.batch_size: int = int(tr.get("batch_size", 16))
        self.seq_len: int = int(tr.get("seq_len", 20))
        self.burn_in: int = int(tr.get("burn_in_steps", 8))
        self.inv_dyn_weight: float = float(tr.get("inverse_dynamics_weight", 0.15))
        self.popart_beta: float = float(tr.get("popart_beta", 3e-4))
        self.grad_clip: float = float(tr.get("grad_clip", 1.0))
        self.q_actor_weight: float = float(tr.get("q_actor_weight", 1.0))
        self.kl_anchor_weight: float = float(tr.get("kl_anchor_weight", 0.04))
        self.kl_anchor_threshold: float = float(tr.get("kl_anchor_threshold", 0.60))
        self.lr_decay_start_upd: int = int(tr.get("lr_decay_start_upd", 12000))
        self.lr_decay_factor: float = float(tr.get("lr_decay_factor", 1.0))
        min_aph = tr.get("min_alpha_phases", [0.022, 0.032, 0.042])
        self.min_alpha_phases: tuple[float, float, float] = (
            float(min_aph[0]),
            float(min_aph[1]),
            float(min_aph[2]),
        )

    @staticmethod
    def _calc_target_entropy(dims: tuple[int, ...], ratio: float) -> float:
        max_ent = sum(math.log(d) for d in dims)
        return float(max_ent * ratio)

    def set_cnn_frozen(self, frozen: bool) -> None:
        """Заморозка/разморозка свёрточной части IMPALA-ResNet для трансфера на 2-3 острова."""
        if self._cnn_frozen == frozen:
            return
        self._cnn_frozen = frozen
        for name, param in self.encoder.named_parameters():
            if name.startswith(("seq1.", "seq2.", "seq3.", "spatial_attn.")):
                param.requires_grad = not frozen

    def _snapshot_actor_for_phase(self, ph: int) -> None:
        snap_act = copy.deepcopy(self.actor).eval()
        for p in snap_act.parameters():
            p.requires_grad = False
        self._anchor_actors[ph] = snap_act

        snap_enc = copy.deepcopy(self.encoder).eval()
        for p in snap_enc.parameters():
            p.requires_grad = False
        self._anchor_encoders[ph] = snap_enc
        self._anchor_degrade_visits[ph] = 0
        self._no_hit_fail_streak[ph] = 0

    def update_phase_clear_rates(
        self,
        rates: dict[int, float],
        visit_counts: Optional[dict[int, int]] = None,
        no_hit_streaks: Optional[dict[int, int]] = None,
        last_phase_no_hit: Optional[dict[int, bool]] = None,
    ) -> None:
        """Независимый 5-ступенчатый KL + Feature якорь с предохранителем отката (target - 10% на 30 поп. -> снятие + кулдаун 25 поп.)."""
        base_thr = min(0.60, float(self.kl_anchor_threshold))
        degrade_thresholds = {
            "Base": base_thr - 0.10,
            "Mid": 0.65,
            "Refined": 0.75,
            "Pro": 0.75,
            "Master": 0.85,
        }
        for ph in (1, 2, 3):
            r = float(rates.get(ph, 0.0))
            self._phase_clear_rates[ph] = r
            prev_visits = self._phase_visit_counts.get(ph, 0)
            if visit_counts is not None:
                self._phase_visit_counts[ph] = int(visit_counts.get(ph, 0))
            visits = self._phase_visit_counts.get(ph, 0)
            new_visit = visits > prev_visits
            streak = int(no_hit_streaks.get(ph, 0)) if no_hit_streaks is not None else 0
            cur_tier = self._phase_anchor_tiers.get(ph, "None")

            if new_visit and self._anchor_cooldown_visits[ph] > 0:
                self._anchor_cooldown_visits[ph] = max(0, self._anchor_cooldown_visits[ph] - 1)

            # Тонкий откат верхних якорей при серии неидеальных проходов подряд (8 на Master -> Pro, 6 на Pro -> Refined)
            if new_visit and last_phase_no_hit is not None and ph in last_phase_no_hit:
                if bool(last_phase_no_hit[ph]):
                    self._no_hit_fail_streak[ph] = 0
                elif cur_tier in ("Master", "Pro"):
                    self._no_hit_fail_streak[ph] += 1
                    if cur_tier == "Master" and self._no_hit_fail_streak[ph] >= 8:
                        self._phase_anchor_tiers[ph] = "Pro"
                        self._phase_anchor_weights[ph] = 0.20
                        self._no_hit_fail_streak[ph] = 0
                        cur_tier = "Pro"
                        print(f"[Trainer] Фаза {ph}: 8 неидеальных проходов подряд -> откат якоря Master -> Pro (w=0.20)!")
                    elif cur_tier == "Pro" and self._no_hit_fail_streak[ph] >= 6:
                        self._pro_anchored_phases.discard(ph)
                        self._phase_anchor_tiers[ph] = "Refined"
                        self._phase_anchor_weights[ph] = 0.13
                        self._no_hit_fail_streak[ph] = 0
                        cur_tier = "Refined"
                        print(f"[Trainer] Фаза {ph}: 6 неидеальных проходов подряд -> откат якоря Pro -> Refined (w=0.13)!")

            # Предохранитель: если винрейт ниже целевого на 10% в течение 30 заходов подряд -> снимаем якорь и даём 25 поп. на переобучение
            if cur_tier != "None" and new_visit:
                drop_thr = float(degrade_thresholds.get(cur_tier, 0.50))
                if r < drop_thr:
                    self._anchor_degrade_visits[ph] += 1
                    if self._anchor_degrade_visits[ph] >= 30:
                        self._anchored_phases.discard(ph)
                        self._pro_anchored_phases.discard(ph)
                        self._phase_anchor_tiers[ph] = "None"
                        self._phase_anchor_weights[ph] = 0.0
                        self._anchor_actors[ph] = None
                        self._anchor_encoders[ph] = None
                        self._anchor_degrade_visits[ph] = 0
                        self._anchor_cooldown_visits[ph] = 25
                        print(
                            f"[Trainer] Фаза {ph}: просадка {r * 100:.1f}% (< {drop_thr * 100:.0f}% за 30 поп.) "
                            f"-> якорь {cur_tier} СНЯТ (кулдаун 25 заходов для переобучения)!"
                        )
                        cur_tier = "None"
                else:
                    self._anchor_degrade_visits[ph] = 0

            if visits >= 25 and self._anchor_cooldown_visits[ph] == 0 and r >= base_thr and cur_tier == "None":
                self._anchored_phases.add(ph)
                self._phase_anchor_tiers[ph] = "Base"
                self._phase_anchor_weights[ph] = 0.06
                self._snapshot_actor_for_phase(ph)
                print(f"[Trainer] Фаза {ph}: {r * 100:.1f}% ({visits} поп.) -> включён Base KL-якорь (w=0.06)!")
                cur_tier = "Base"

            if visits >= 25 and r >= 0.75 and cur_tier == "Base":
                self._anchored_phases.add(ph)
                self._phase_anchor_tiers[ph] = "Mid"
                self._phase_anchor_weights[ph] = 0.09
                self._snapshot_actor_for_phase(ph)
                print(f"[Trainer] Фаза {ph}: {r * 100:.1f}% -> снимок якоря обновлён до Mid (w=0.09)!")
                cur_tier = "Mid"

            if visits >= 25 and r >= 0.85 and cur_tier in ("Base", "Mid"):
                self._anchored_phases.add(ph)
                self._phase_anchor_tiers[ph] = "Refined"
                self._phase_anchor_weights[ph] = 0.13
                self._snapshot_actor_for_phase(ph)
                print(f"[Trainer] Фаза {ph}: {r * 100:.1f}% -> снимок якоря обновлён до Refined (w=0.13)!")
                cur_tier = "Refined"

            if visits >= 25 and r >= 0.85 and streak >= 2 and cur_tier in ("Base", "Mid", "Refined"):
                self._anchored_phases.add(ph)
                self._pro_anchored_phases.add(ph)
                self._phase_anchor_tiers[ph] = "Pro"
                self._phase_anchor_weights[ph] = 0.20
                self._snapshot_actor_for_phase(ph)
                print(f"[Trainer] Фаза {ph}: {r * 100:.1f}% ({streak} чистых подряд) -> включён PRO KL-якорь (w=0.20)!")
                cur_tier = "Pro"

            if visits >= 25 and r >= 0.95 and streak >= 3 and cur_tier == "Pro":
                self._anchored_phases.add(ph)
                self._pro_anchored_phases.add(ph)
                self._phase_anchor_tiers[ph] = "Master"
                self._phase_anchor_weights[ph] = 0.28
                self._snapshot_actor_for_phase(ph)
                print(f"[Trainer] Фаза {ph}: {r * 100:.1f}% ({streak} чистых подряд) -> обновлён MASTER KL-якорь (w=0.28)!")

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp().detach()

    def _get_step_alpha_heads(self, phase_ids: Optional[torch.Tensor], b: int, t: int, num_heads: int) -> torch.Tensor:
        """Возвращает тензор alpha формы (B, T, num_heads) для каждой фазы и каждой головы действия."""
        alpha_mat = self.alpha[:, :num_heads]  # (4, H)
        if phase_ids is None:
            return alpha_mat[1].view(1, 1, num_heads).expand(b, t, num_heads)
        idx = torch.clamp(phase_ids.long().reshape(b, t), 0, 3)  # (B, T)
        return alpha_mat[idx]  # (B, T, H)

    @torch.no_grad()
    def select_action(
        self,
        frames: np.ndarray,
        hud: np.ndarray,
        hidden: Optional[torch.Tensor],
        level_mode: str = "Level",
        deterministic: bool = False,
    ) -> tuple[list[int], torch.Tensor, np.ndarray]:
        """Быстрый одиночный шаг инференса для потока Actor (возвращает action, next_hidden, attn_map)."""
        self.encoder.eval()
        self.actor.eval()

        f_t = torch.from_numpy(frames).unsqueeze(0).to(self.device, non_blocking=True)
        h_t = torch.from_numpy(hud).unsqueeze(0).to(self.device, non_blocking=True)

        feat, next_hidden, _, attn_map = self.encoder(f_t, h_t, hidden)
        actions_t, _, _ = self.actor.sample(feat, level_mode=level_mode, deterministic=deterministic)

        act_list = actions_t.squeeze(0).cpu().tolist()
        attn_np = attn_map.squeeze(0).squeeze(0).float().cpu().numpy()
        return act_list, next_hidden, attn_np
    def _compute_expected_q_and_entropy(
        self, features: torch.Tensor, critic_net: TwinQCritic, level_mode: str, use_denorm: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        probs_list, log_probs_list = self.actor.evaluate_probs(features, level_mode=level_mode)
        head_entropies = torch.cat([-(p * lp).sum(dim=-1, keepdim=True) for p, lp in zip(probs_list, log_probs_list)], dim=-1)
        entropy = head_entropies.sum(dim=-1, keepdim=True)
        q1, q2 = critic_net.forward_probs(features, probs_list, level_mode=level_mode, denorm=use_denorm)
        min_q = torch.min(q1, q2)
        return min_q, entropy, head_entropies

    def update(self, batch: dict[str, np.ndarray], level_mode: str = "Level") -> dict[str, float]:
        """Один полный шаг обучения на батче последовательностей (B, T, ...)."""
        self.encoder.train()
        self.actor.train()
        self.critic.train()

        hud = torch.from_numpy(batch["hud"]).to(self.device, non_blocking=True)
        next_hud = torch.from_numpy(batch["next_hud"]).to(self.device, non_blocking=True)
        actions = torch.clamp(torch.from_numpy(batch["actions"]).to(self.device, non_blocking=True), 0, 3)
        rewards = torch.from_numpy(batch["rewards"]).to(self.device, non_blocking=True)
        dones = torch.from_numpy(batch["dones"]).to(self.device, non_blocking=True)

        aug_dtype = self._amp_dtype if self._use_amp else torch.float32
        if "raw_seq_frames" in batch:
            # Передаём только 42.5 МБ уникальных 3-канальных кадров (в 6.6 раза быстрее по PCIe и grid_sample!)
            raw_seq = torch.from_numpy(batch["raw_seq_frames"]).to(self.device, non_blocking=True)
            aug_seq, _ = self.augmenter(raw_seq, None, out_dtype=aug_dtype)  # (B, T+4, 3, H, W)
            del raw_seq
            # Собираем скользящее окно из 4 кадров без копирования памяти: (B, T+1, 3, H, W, 4) -> (B, T+1, 12, H, W)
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

        b, t = frames.shape[0], frames.shape[1]
        bi = min(self.burn_in, t - 2)

        # 2. Проход target_encoder с коротким прогревом GRU (bi_target=2 вместо 6 -> экономия ~20% CNN без потери памяти)
        bi_target = min(2, bi)
        t_offset = bi - bi_target
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_amp):
            all_next_feat, _, _, _ = self.target_encoder(next_frames[:, t_offset:], next_hud[:, t_offset:], None)
            next_feat = all_next_feat[:, bi_target:]
        del next_frames

        # Рабочий отрезок после Burn-in
        act_train = actions[:, bi:]
        rew_train = rewards[:, bi:]
        done_train = dones[:, bi:]
        phase_train = (
            torch.clamp(torch.from_numpy(batch["phase_ids"]).to(self.device, non_blocking=True)[:, bi:], 0, 3)
            if "phase_ids" in batch
            else None
        )
        num_heads = len(MultiDiscreteActor.PLANE_DIMS if level_mode.lower() == "plane" else MultiDiscreteActor.GROUND_DIMS)
        step_alpha_heads = self._get_step_alpha_heads(phase_train, b, rew_train.shape[1], num_heads)

        # 3. Расчёт n-step целевых значений Беллмана с PopArt денормализацией и пофазно-поголовой температурой
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_amp):
            next_q_denorm, _, next_head_ents = self._compute_expected_q_and_entropy(
                next_feat, self.target_critic, level_mode=level_mode, use_denorm=True
            )
            next_q_clamped = torch.clamp(next_q_denorm, -15.0, 25.0)
            ent_bonus_next = (step_alpha_heads * next_head_ents).sum(dim=-1, keepdim=True)
            v_next = next_q_clamped + ent_bonus_next

            n_st = min(self.n_step, rew_train.shape[1])
            if n_st <= 1:
                y_target = rew_train + self.gamma * (1.0 - done_train) * v_next
            else:
                t_train = rew_train.shape[1]
                pad_len = n_st - 1
                # Векторизованный расчёт n-step возвратов через unfold (4 операции вместо 384 запусков ядер)
                rew_pad = F.pad(rew_train.squeeze(-1), (0, pad_len), value=0.0)          # (B, T + n_st - 1)
                done_pad = F.pad(done_train.squeeze(-1), (0, pad_len), value=1.0)        # (B, T + n_st - 1)
                v_pad = F.pad(v_next.squeeze(-1), (0, pad_len), value=0.0)               # (B, T + n_st - 1)

                rew_win = rew_pad.unfold(1, n_st, 1)                                     # (B, T, n_st)
                done_win = done_pad.unfold(1, n_st, 1)                                   # (B, T, n_st)
                v_win = v_pad.unfold(1, n_st, 1)                                         # (B, T, n_st)

                alive_steps = 1.0 - done_win                                             # (B, T, n_st)
                # alive_before[k] = произведение (1 - done) для шагов 0 .. k-1
                alive_before = torch.cumprod(
                    torch.cat([torch.ones_like(alive_steps[..., :1]), alive_steps[..., :-1]], dim=-1),
                    dim=-1,
                )
                discounts = (self.gamma ** torch.arange(n_st, device=self.device, dtype=rew_train.dtype)).view(1, 1, n_st)
                acc_r = (rew_win * alive_before * discounts).sum(dim=-1, keepdim=True)

                # Индекс последнего валидного шага в окне (учитывает обрезание у правого края последовательности)
                step_indices = torch.arange(t_train, device=self.device).unsqueeze(1) + torch.arange(n_st, device=self.device).unsqueeze(0)
                valid_lens = (step_indices < t_train).sum(dim=-1)                        # (T,)
                last_col = (valid_lens - 1).view(1, t_train, 1).expand(b, t_train, 1)

                alive_after_last = torch.gather(alive_before * alive_steps, -1, last_col)
                v_last = torch.gather(v_win, -1, last_col)
                disc_last = (self.gamma ** valid_lens.to(dtype=rew_train.dtype)).view(1, t_train, 1)

                y_target = acc_r + disc_last * alive_after_last * v_last

        # Нормализуем целевые значения Беллмана в текущей шкале PopArt (обновление статистик — в конце шага)
        y_norm_q1 = self.critic.q1_head.normalize(y_target.float())
        y_norm_q2 = self.critic.q2_head.normalize(y_target.float())

        # 4. Единый проход Critic + Encoder + Inverse Dynamics (burn_in кадров без grad в CNN -> экономия ~1.6 ГБ VRAM)
        anchor_feats_by_ph: dict[int, torch.Tensor] = {}
        with torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_amp):
            all_feat, _, all_z_emb, _ = self.encoder(frames, hud, None, burn_in=bi)
            feat = all_feat[:, bi:]
            z_emb = all_z_emb[:, bi:]
            q1_pred, q2_pred = self.critic(feat, act_train, level_mode=level_mode)
            critic_loss = F.smooth_l1_loss(q1_pred.float(), y_norm_q1, beta=1.0) + F.smooth_l1_loss(q2_pred.float(), y_norm_q2, beta=1.0)

            # Защита признаков VisionCore + GRU от размывания на уже освоенных фазах (Feature Anchoring)
            feat_anchor_loss = torch.tensor(0.0, device=self.device)
            if self._anchored_phases and phase_train is not None and not self._cnn_frozen:
                ph_flat_enc = torch.clamp(phase_train.long().reshape(b, -1), 0, 3)
                for aph in self._anchored_phases:
                    anc_enc = self._anchor_encoders.get(aph)
                    if anc_enc is None:
                        continue
                    mask_ph = (ph_flat_enc == aph)
                    if not mask_ph.any():
                        continue
                    with torch.no_grad():
                        anc_all_feat, _, _, _ = anc_enc(frames, hud, None, burn_in=bi)
                        anc_feat = anc_all_feat[:, bi:]
                    anchor_feats_by_ph[aph] = anc_feat
                    w_feat = 0.06 if self._phase_anchor_tiers.get(aph) in ("Pro", "Master") else 0.03
                    feat_diff = (feat.float() - anc_feat.float()).pow(2).mean(dim=-1)
                    feat_anchor_loss = feat_anchor_loss + w_feat * torch.where(mask_ph, feat_diff, 0.0).mean()

            inv_loss = torch.tensor(0.0, device=self.device)
            if z_emb.shape[1] >= 2 and not self._cnn_frozen:
                inv_logits = self.encoder.inverse_dynamics(z_emb[:, :-1], z_emb[:, 1:])
                # Предсказываем только наблюдаемые оси: Horizontal (0) и Jump (2, только на земле)
                if level_mode.lower() == "plane":
                    logits_h = inv_logits[0].reshape(-1, inv_logits[0].shape[-1]).float()
                    target_h = act_train[:, :-1, 0].reshape(-1).long()
                    inv_loss = F.cross_entropy(logits_h, target_h)
                else:
                    logits_h = inv_logits[0].reshape(-1, inv_logits[0].shape[-1]).float()
                    target_h = act_train[:, :-1, 0].reshape(-1).long()
                    logits_j = inv_logits[1].reshape(-1, inv_logits[1].shape[-1]).float()
                    target_j = act_train[:, :-1, 2].reshape(-1).long()
                    inv_loss = 0.5 * (F.cross_entropy(logits_h, target_h) + F.cross_entropy(logits_j, target_j))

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

        # 5. Масштабно-инвариантное обновление Actor: все члены приведены к единой нормализованной шкале PopArt (1 / sigma)
        feat_det = feat.detach()
        popart_sigma = (
            0.5 * (self.critic.q1_head.sigma + self.critic.q2_head.sigma).detach().float().squeeze().clamp(min=1e-4)
        )
        with torch.amp.autocast("cuda", dtype=self._amp_dtype, enabled=self._use_amp):
            q_pi_norm, ent_pi, head_ents = self._compute_expected_q_and_entropy(
                feat_det, self.critic, level_mode=level_mode, use_denorm=False
            )
            ent_bonus_pi = (step_alpha_heads * head_ents).sum(dim=-1, keepdim=True) / popart_sigma
            actor_loss = -(self.q_actor_weight * q_pi_norm + ent_bonus_pi).mean()

            # Независимый пофазный 4-ступенчатый KL-якорь (также масштабирован на 1 / popart_sigma)
            if self._anchored_phases and phase_train is not None and self.kl_anchor_weight > 0.0:
                ph_flat = torch.clamp(phase_train.long().reshape(b, -1), 0, 3)
                active_aphs = [aph for aph in self._anchored_phases if self._anchor_actors.get(aph) is not None]
                if active_aphs:
                    cur_probs, cur_log_probs = self.actor.evaluate_probs(feat_det, level_mode=level_mode)
                    kl_total = torch.zeros_like(ph_flat, dtype=torch.float32)
                    for aph in active_aphs:
                        mask_ph = (ph_flat == aph)
                        if not mask_ph.any():
                            continue
                        w_val = float(self._phase_anchor_weights.get(aph, self.kl_anchor_weight))
                        anc_in_feat = anchor_feats_by_ph.get(aph, feat_det)
                        with torch.no_grad():
                            _, anc_log_probs = self._anchor_actors[aph].evaluate_probs(anc_in_feat, level_mode=level_mode)
                        kl_ph = torch.zeros_like(ph_flat, dtype=torch.float32)
                        for cp, clp, alp in zip(cur_probs, cur_log_probs, anc_log_probs):
                            kl_ph = kl_ph + (cp.float() * (clp.float() - alp.float())).sum(dim=-1)
                        kl_total = kl_total + torch.where(mask_ph, w_val * kl_ph, 0.0)
                    actor_loss = actor_loss + (kl_total.mean() / popart_sigma)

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

        # Индивидуальный целевой порог энтропии (снижаем на 20-30% на зафиксированных фазах, чтобы Alpha не боролась с якорем)
        dims = MultiDiscreteActor.PLANE_DIMS if level_mode.lower() == "plane" else MultiDiscreteActor.GROUND_DIMS
        ratios = self.head_entropy_ratios[:len(dims)]
        anneal_progress = min(1.0, float(self.update_steps) / 1500.0)
        base_target_ents = torch.tensor(
            [math.log(d) * (0.40 + (r - 0.40) * anneal_progress) for d, r in zip(dims, ratios)],
            device=self.device,
            dtype=head_ents.dtype,
        ).view(1, 1, len(dims))

        tier_ent_mult = {"Base": 0.85, "Mid": 0.75, "Refined": 0.65, "Pro": 0.45, "Master": 0.25}
        if phase_train is None:
            step_log_alpha_heads = self.log_alpha[1, :len(dims)].view(1, 1, len(dims)).expand_as(head_ents)
            target_head_ents = base_target_ents
        else:
            idx_ph = torch.clamp(phase_train.long().reshape(b, -1), 0, 3)
            step_log_alpha_heads = self.log_alpha[:, :len(dims)][idx_ph]
            ent_scale = torch.ones_like(idx_ph, dtype=head_ents.dtype)
            for aph in self._anchored_phases:
                tier = self._phase_anchor_tiers.get(aph, "Base")
                sc = float(tier_ent_mult.get(tier, 0.80))
                ent_scale = torch.where(idx_ph == aph, sc, ent_scale)
            target_head_ents = base_target_ents * ent_scale.unsqueeze(-1)

        ent_diff = head_ents.detach() - target_head_ents
        if phase_train is None:
            step_alpha_heads = self.log_alpha[1, :len(dims)].exp().view(1, 1, len(dims)).expand_as(head_ents)
            alpha_loss = (step_alpha_heads * ent_diff).mean()
        else:
            # Усредняем ошибку строго внутри каждой фазы (только при >= 30 кадрах = 1.5 сек),
            # исключая ослабление градиента редких фаз и скачки по коротким обрывкам
            alpha_loss = torch.tensor(0.0, device=self.device, dtype=torch.float32)
            for ph_i in (0, 1, 2, 3):
                mask_p = (idx_ph == ph_i)
                if int(mask_p.sum().item()) >= 10:
                    ph_scale = 0.20 if ph_i >= 2 else 1.0
                    alpha_ph = self.log_alpha[ph_i, :len(dims)].exp().view(1, len(dims))
                    alpha_loss = alpha_loss + ph_scale * (alpha_ph * ent_diff[mask_p]).mean()

        self.alpha_opt.zero_grad(set_to_none=True)
        if alpha_loss.requires_grad:
            alpha_loss.backward()
            self.alpha_opt.step()
        with torch.no_grad():
            base_max_a = 0.025
            ph3_ready = (self._phase_visit_counts.get(3, 0) >= 15) and (self._phase_clear_rates.get(3, 0.0) >= 0.20)
            ph3_min = 0.0030 if ph3_ready else self.min_alpha_phases[2]
            ph_base_mins = {
                0: self.min_alpha_phases[0],
                1: self.min_alpha_phases[0],
                2: self.min_alpha_phases[1],
                3: ph3_min,
            }
            # Ступенчатое сжатие коридора Alpha при росте уровня якоря: Base -> Mid -> Refined -> Pro -> Master
            tier_max_a = {"Base": 0.0040, "Mid": 0.0033, "Refined": 0.0028, "Pro": 0.0024, "Master": 0.0005}
            for ph_i in (0, 1, 2, 3):
                tier = self._phase_anchor_tiers.get(ph_i, "None")
                if tier in tier_max_a:
                    hi_a = float(tier_max_a[tier])
                    lo_a = 0.0004 if tier == "Master" else min(ph_base_mins[ph_i], hi_a * 0.90)
                else:
                    hi_a = base_max_a
                    lo_a = ph_base_mins[ph_i]
                self.log_alpha[ph_i].clamp_(math.log(lo_a), math.log(hi_a))

            # Анти-стагнация Alpha на редких фазах 2 и 3 при отсутствии прогресса за 1000 обновлений
            for ph in (2, 3):
                if self._phase_visit_counts.get(ph, 0) >= 20 and self._phase_clear_rates.get(ph, 0.0) <= 0.0:
                    self._phase_stagnation_steps[ph] += 1
                    if self._phase_stagnation_steps[ph] >= 1000:
                        self._phase_stagnation_steps[ph] = 0
                        cur_a = self.log_alpha[ph].exp()
                        boosted_a = torch.clamp(cur_a + 0.0005, max=0.025)
                        self.log_alpha[ph].copy_(boosted_a.log())
                else:
                    self._phase_stagnation_steps[ph] = 0

        # 6. Обновляем статистики PopArt и синхронно перемасштабируем моменты AdamW выходных голов
        scale_q1 = self.critic.q1_head.update_stats(y_target)
        scale_q2 = self.critic.q2_head.update_stats(y_target)
        with torch.no_grad():
            for head_mod, sc in ((self.critic.q1_head, scale_q1), (self.critic.q2_head, scale_q2)):
                if sc > 0.0 and abs(sc - 1.0) > 1e-8:
                    for param in head_mod.linear.parameters():
                        st = self.critic_opt.state.get(param)
                        if st:
                            if "exp_avg" in st:
                                st["exp_avg"].mul_(sc)
                            if "exp_avg_sq" in st:
                                st["exp_avg_sq"].mul_(sc * sc)

        # 7. Мягкое обновление целевых сетей (Polyak averaging)
        self._soft_update(self.encoder, self.target_encoder)
        self._soft_update(self.critic, self.target_critic)
        self.update_steps += 1

        # Снимаем метрики на CPU единым тензорным переносом раз в 4 шага
        if self.update_steps % 4 == 0 or not self._last_metrics_cache:
            alpha_snap = self.alpha.detach().float()
            scalars = torch.stack([
                critic_loss.detach().float().reshape(()),
                actor_loss.detach().float().reshape(()),
                inv_loss.detach().float().reshape(()),
                alpha_snap[1:].mean().reshape(()),
                ent_pi.detach().mean().float().reshape(()),
                self.critic.q1_head.sigma.detach().float().reshape(()),
                rew_train.detach().mean().float().reshape(()),
                alpha_snap[1].mean().reshape(()),
                alpha_snap[2].mean().reshape(()),
                alpha_snap[3].mean().reshape(()),
            ]).cpu().tolist()
            self._last_metrics_cache = {
                "critic_loss": float(scalars[0]),
                "actor_loss": float(scalars[1]),
                "inv_loss": float(scalars[2]),
                "alpha": float(scalars[3]),
                "alpha_ph1": float(scalars[7]),
                "alpha_ph2": float(scalars[8]),
                "alpha_ph3": float(scalars[9]),
                "entropy": float(scalars[4]),
                "popart_sigma": float(scalars[5]),
                "update_steps": float(self.update_steps),
                "avg_age_steps": float(batch["avg_age_steps"]) if "avg_age_steps" in batch else 0.0,
                "combat_share_pct": float(batch["combat_share_pct"]) if "combat_share_pct" in batch else 0.0,
                "batch_mean_rew": float(scalars[6]),
            }
        else:
            self._last_metrics_cache["update_steps"] = float(self.update_steps)
        return dict(self._last_metrics_cache)

    @torch.no_grad()
    def _soft_update(self, src: nn.Module, dst: nn.Module) -> None:
        has_popart = hasattr(src, "q1_head") and hasattr(dst, "q1_head")
        if has_popart:
            # 1. Сначала переводим веса линейных голов dst в новую шкалу (mu, sigma) БЕЗ изменения физического выхода
            for src_h, dst_h in ((src.q1_head, dst.q1_head), (src.q2_head, dst.q2_head)):
                old_mu = dst_h.mu.clone()
                old_sigma = dst_h.sigma.clone()
                dst_h.mu.copy_(src_h.mu)
                dst_h.nu.copy_(src_h.nu)
                dst_h.sigma.copy_(src_h.sigma)
                scale = old_sigma / dst_h.sigma
                dst_h.linear.weight.mul_(scale)
                dst_h.linear.bias.mul_(scale).add_((old_mu - dst_h.mu) / dst_h.sigma)

        # 2. Теперь все параметры src и dst находятся в единой шкале — выполняем чистое Polyak-усреднение
        src_params = [p.data for p in src.parameters()]
        dst_params = [p.data for p in dst.parameters()]
        if src_params:
            torch._foreach_mul_(dst_params, 1.0 - self.tau)
            torch._foreach_add_(dst_params, src_params, alpha=self.tau)

    def has_nan_weights(self) -> bool:
        """Проверяет, не попали ли NaN/Inf в параметры моделей."""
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
            "pro_anchored_phases": sorted(self._pro_anchored_phases),
            "phase_anchor_tiers": dict(self._phase_anchor_tiers),
            "phase_anchor_weights": dict(self._phase_anchor_weights),
            "anchor_actors": {
                int(ph): net.state_dict() for ph, net in self._anchor_actors.items() if net is not None
            },
            "anchor_encoders": {
                int(ph): net.state_dict() for ph, net in self._anchor_encoders.items() if net is not None
            },
            "phase_clear_rates": dict(self._phase_clear_rates),
            "phase_visit_counts": dict(self._phase_visit_counts),
            "meta": extra_meta or {},
        }
        torch.save(payload, p)

    def load_checkpoint(self, path: str | Path, load_optimizers: bool = True) -> Dict[str, Any]:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        self.encoder.load_state_dict(ckpt["encoder"])
        self.actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        if "target_encoder" in ckpt:
            self.target_encoder.load_state_dict(ckpt["target_encoder"])
        else:
            self.target_encoder.load_state_dict(ckpt["encoder"])
        if "target_critic" in ckpt:
            self.target_critic.load_state_dict(ckpt["target_critic"])
        else:
            self.target_critic.load_state_dict(ckpt["critic"])
        if "log_alpha" in ckpt:
            with torch.no_grad():
                loaded_la = ckpt["log_alpha"].to(self.device)
                if loaded_la.numel() == 1:
                    self.log_alpha.fill_(float(loaded_la.item()))
                elif loaded_la.ndim == 1 and loaded_la.shape[0] == 4:
                    self.log_alpha.copy_(loaded_la.unsqueeze(1).expand_as(self.log_alpha))
                elif loaded_la.shape == self.log_alpha.shape:
                    self.log_alpha.copy_(loaded_la)
                # При загрузке чекпоинта принудительно размораживаем Alpha для Фаз 2 и 3 до >= 0.0038
                min_unfreeze_log = math.log(0.0038)
                self.log_alpha[2].clamp_(min=min_unfreeze_log)
                self.log_alpha[3].clamp_(min=min_unfreeze_log)

        self.update_steps = int(ckpt.get("update_steps", 0))
        if load_optimizers and isinstance(ckpt.get("optimizers"), dict):
            opts = ckpt["optimizers"]
            lr_mult = self.lr_decay_factor if self.update_steps >= self.lr_decay_start_upd else 1.0
            if lr_mult < 1.0:
                self._lr_decayed = True
            for key, opt, cfg_lr in (
                ("encoder", self.encoder_opt, self.lr_encoder * lr_mult),
                ("actor", self.actor_opt, self.lr_actor * lr_mult),
                ("critic", self.critic_opt, self.lr_critic * lr_mult),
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
        if ckpt.get("anchored_phases"):
            self._anchored_phases = {int(p) for p in ckpt["anchored_phases"]}
            self._pro_anchored_phases = {int(p) for p in ckpt.get("pro_anchored_phases", [])}
            if isinstance(ckpt.get("phase_anchor_tiers"), dict):
                self._phase_anchor_tiers.update({int(k): str(v) for k, v in ckpt["phase_anchor_tiers"].items()})
            else:
                for p_id in self._anchored_phases:
                    self._phase_anchor_tiers[p_id] = "Pro" if p_id in self._pro_anchored_phases else "Base"
            if isinstance(ckpt.get("phase_anchor_weights"), dict):
                self._phase_anchor_weights.update({int(k): float(v) for k, v in ckpt["phase_anchor_weights"].items()})
            else:
                for p_id in self._anchored_phases:
                    self._phase_anchor_weights[p_id] = 0.12 if p_id in self._pro_anchored_phases else 0.065

            if isinstance(ckpt.get("anchor_actors"), dict):
                for p_str, sd in ckpt["anchor_actors"].items():
                    p_id = int(p_str)
                    snap = copy.deepcopy(self.actor).eval()
                    snap.load_state_dict(sd)
                    for p in snap.parameters():
                        p.requires_grad = False
                    self._anchor_actors[p_id] = snap
            if isinstance(ckpt.get("anchor_encoders"), dict):
                for p_str, sd in ckpt["anchor_encoders"].items():
                    p_id = int(p_str)
                    snap_e = copy.deepcopy(self.encoder).eval()
                    snap_e.load_state_dict(sd)
                    for p in snap_e.parameters():
                        p.requires_grad = False
                    self._anchor_encoders[p_id] = snap_e
            elif ckpt.get("anchor_actor") is not None:
                for p_id in self._anchored_phases:
                    snap = copy.deepcopy(self.actor).eval()
                    snap.load_state_dict(ckpt["anchor_actor"])
                    for p in snap.parameters():
                        p.requires_grad = False
                    self._anchor_actors[p_id] = snap

        return ckpt.get("meta", {})


if __name__ == "__main__":
    print("=" * 60)
    print("SMOKE-ТЕСТ: training/sac_trainer.py")
    print("=" * 60)

    trainer = RecurrentSACTrainer("config.yaml")
    print(f"Устройство обучения: {trainer.device}")

    # 1. Тест одиночного инференса Actor
    obs_f = np.random.randint(0, 256, size=(12, 144, 256), dtype=np.uint8)
    obs_h = np.array([1.0, 0.4, 1.0], dtype=np.float32)
    act, h_next, attn = trainer.select_action(obs_f, obs_h, None, level_mode="Level")
    assert len(act) == 4 and h_next.shape == (1, 1, 256) and attn.shape == (18, 32)

    # 2. Тест полного шага градиентного обучения Learner (батч 4 x 24 шага)
    fake_batch = {
        "frames": np.random.randint(0, 256, size=(4, 24, 12, 144, 256), dtype=np.uint8),
        "next_frames": np.random.randint(0, 256, size=(4, 24, 12, 144, 256), dtype=np.uint8),
        "hud": np.random.rand(4, 24, 3).astype(np.float32),
        "next_hud": np.random.rand(4, 24, 3).astype(np.float32),
        "actions": np.random.randint(0, 2, size=(4, 24, 4), dtype=np.int64),
        "rewards": np.random.randn(4, 24, 1).astype(np.float32) * 5.0,
        "dones": np.zeros((4, 24, 1), dtype=np.float32),
    }

    t0 = time.perf_counter()
    metrics = trainer.update(fake_batch, level_mode="Level")
    if trainer.device.type == "cuda":
        torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0

    for k, v in metrics.items():
        assert not math.isnan(v) and not math.isinf(v), f"Обнаружен NaN/Inf в метрике {k}: {v}"

    # 3. Тест заморозки CNN (трансфер на 2-3 острова)
    trainer.set_cnn_frozen(True)
    frozen_params = [p for n, p in trainer.encoder.named_parameters() if n.startswith("seq1.")]
    assert all(not p.requires_grad for p in frozen_params), "Слои CNN должны быть заморожены!"

    print(f"Градиентный шаг Learner (4x24, GPU DrQ + FP16): {dt_ms:.2f} мс | CriticLoss: {metrics['critic_loss']:.3f} | Alpha: {metrics['alpha']:.3f}")
    print("SMOKE-ТЕСТ ПРОЙДЕН УСПЕШНО!")
