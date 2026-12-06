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
    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Принимает frames формы (B, T, C, H, W) uint8 или float32.
        Применяет единый случайный сдвиг и яркость/контраст ко всей последовательности (B, T)
        для сохранения временной согласованности GRU.
        """
        if frames.dtype == torch.uint8:
            x = frames.to(dtype=torch.float16 if frames.is_cuda else torch.float32).div_(255.0)
        else:
            x = frames

        b, t, c, h, w = x.shape
        device = x.device
        dtype = x.dtype

        # 1. Случайный сдвиг на +-max_shift_px (одинаковый для всех T шагов в одном примере батча)
        if self.max_shift_px > 0:
            dx = torch.randint(-self.max_shift_px, self.max_shift_px + 1, (b, 1), device=device, dtype=dtype)
            dy = torch.randint(-self.max_shift_px, self.max_shift_px + 1, (b, 1), device=device, dtype=dtype)
            shift_x = (dx * 2.0) / max(1, w - 1)
            shift_y = (dy * 2.0) / max(1, h - 1)

            base_y = torch.linspace(-1.0, 1.0, steps=h, device=device, dtype=dtype)
            base_x = torch.linspace(-1.0, 1.0, steps=w, device=device, dtype=dtype)
            yy, xx = torch.meshgrid(base_y, base_x, indexing="ij")

            grid_x = xx.unsqueeze(0) + shift_x.view(b, 1, 1)
            grid_y = yy.unsqueeze(0) + shift_y.view(b, 1, 1)
            grid = torch.stack([grid_x, grid_y], dim=-1)  # (B, H, W, 2)
            grid_seq = grid.unsqueeze(1).expand(b, t, h, w, 2).reshape(b * t, h, w, 2)

            x_flat = x.reshape(b * t, c, h, w)
            x_flat = F.grid_sample(x_flat, grid_seq, mode="bilinear", padding_mode="border", align_corners=True)
            x = x_flat.reshape(b, t, c, h, w)

        # 2. Лёгкий Color Jitter (яркость и контраст +-8% для компенсации разницы TRAIN/EVAL)
        if self.jitter_strength > 0.0:
            contrast = 1.0 + (torch.rand((b, 1, 1, 1, 1), device=device, dtype=dtype) * 2.0 - 1.0) * self.jitter_strength
            brightness = (torch.rand((b, 1, 1, 1, 1), device=device, dtype=dtype) * 2.0 - 1.0) * self.jitter_strength
            x = torch.clamp(x * contrast + brightness, 0.0, 1.0)

        return x
class RecurrentSACTrainer:
    """Тренер Recurrent Multi-Discrete SAC + PopArt + Inverse Dynamics."""

    def __init__(self, config_path: str | Path = "config.yaml", device: Optional[torch.device] = None):
        self.config_path = Path(config_path)
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._load_config()

        # Онлайн-сети
        self.encoder = VisionCore().to(self.device)
        self.actor = MultiDiscreteActor(feature_dim=256).to(self.device)
        self.critic = TwinQCritic(feature_dim=256, popart_beta=self.popart_beta).to(self.device)

        # Целевые сети (Target Networks) с полиак-усреднением (Polyak averaging)
        self.target_encoder = copy.deepcopy(self.encoder).eval()
        self.target_critic = copy.deepcopy(self.critic).eval()
        for p in self.target_encoder.parameters():
            p.requires_grad = False
        for p in self.target_critic.parameters():
            p.requires_grad = False

        self.augmenter = GPUAugmenter(max_shift_px=4, jitter_strength=0.08).to(self.device)

        # Автоматическая энтропия (отдельно для наземных и воздушных уровней)
        self.target_entropy_ground = self._calc_target_entropy(MultiDiscreteActor.GROUND_DIMS, self.entropy_ratio)
        self.target_entropy_plane = self._calc_target_entropy(MultiDiscreteActor.PLANE_DIMS, self.entropy_ratio)

        self.log_alpha = torch.tensor([math.log(self.init_alpha)], device=self.device, requires_grad=True)

        # Оптимизаторы
        self.encoder_opt = torch.optim.AdamW(self.encoder.parameters(), lr=self.lr_encoder, weight_decay=1e-4)
        self.actor_opt = torch.optim.AdamW(self.actor.parameters(), lr=self.lr_actor, weight_decay=1e-4)
        self.critic_opt = torch.optim.AdamW(self.critic.parameters(), lr=self.lr_critic, weight_decay=1e-4)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=self.lr_alpha)

        self.scaler = torch.amp.GradScaler("cuda", enabled=(self.device.type == "cuda"))
        self.update_steps = 0
        self._cnn_frozen = False
        if self.device.type == "cuda":
            self._warmup_cuda_kernels()

    def _warmup_cuda_kernels(self) -> None:
        """Одноразовый прогрев ядер cuDNN при запуске, чтобы не было фриза посреди игры."""
        enc_st = copy.deepcopy(self.encoder.state_dict())
        act_st = copy.deepcopy(self.actor.state_dict())
        crt_st = copy.deepcopy(self.critic.state_dict())
        t_enc_st = copy.deepcopy(self.target_encoder.state_dict())
        t_crt_st = copy.deepcopy(self.target_critic.state_dict())

        dummy_batch = {
            "frames": np.zeros((2, 12, 12, 144, 256), dtype=np.uint8),
            "next_frames": np.zeros((2, 12, 12, 144, 256), dtype=np.uint8),
            "hud": np.zeros((2, 12, 3), dtype=np.float32),
            "next_hud": np.zeros((2, 12, 3), dtype=np.float32),
            "actions": np.zeros((2, 12, 4), dtype=np.int64),
            "rewards": np.zeros((2, 12, 1), dtype=np.float32),
            "dones": np.zeros((2, 12, 1), dtype=np.float32),
        }
        self.update(dummy_batch, level_mode="Level")
        torch.cuda.synchronize()

        # Возвращаем чистые исходные веса и PopArt-статистики
        self.encoder.load_state_dict(enc_st)
        self.actor.load_state_dict(act_st)
        self.critic.load_state_dict(crt_st)
        self.target_encoder.load_state_dict(t_enc_st)
        self.target_critic.load_state_dict(t_crt_st)
        with torch.no_grad():
            self.log_alpha.fill_(math.log(self.init_alpha))
            for head in (self.critic.q1_head, self.critic.q2_head, self.target_critic.q1_head, self.target_critic.q2_head):
                head.mu.zero_()
                head.nu.fill_(1.0)
                head.sigma.fill_(1.0)
        self.encoder_opt.zero_grad(set_to_none=True)
        self.actor_opt.zero_grad(set_to_none=True)
        self.critic_opt.zero_grad(set_to_none=True)
        self.alpha_opt.zero_grad(set_to_none=True)
        self.scaler = torch.amp.GradScaler("cuda", enabled=(self.device.type == "cuda"))
        self.update_steps = 0

    def _load_config(self) -> None:
        raw: Dict[str, Any] = {}
        if self.config_path.exists():
            with open(self.config_path, "r", encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}

        tr = raw.get("training", {})
        self.gamma: float = float(tr.get("gamma", 0.99))
        self.tau: float = float(tr.get("tau", 0.005))
        self.lr_encoder: float = float(tr.get("lr_encoder", 1.5e-4))
        self.lr_actor: float = float(tr.get("lr_actor", 3e-4))
        self.lr_critic: float = float(tr.get("lr_critic", 3e-4))
        self.lr_alpha: float = float(tr.get("lr_alpha", 3e-4))
        self.init_alpha: float = float(tr.get("init_alpha", 0.15))
        self.entropy_ratio: float = float(tr.get("target_entropy_ratio", 0.45))
        self.burn_in: int = int(tr.get("burn_in_steps", 8))
        self.inv_dyn_weight: float = float(tr.get("inverse_dynamics_weight", 0.15))
        self.popart_beta: float = float(tr.get("popart_beta", 3e-4))
        self.grad_clip: float = float(tr.get("grad_clip", 1.0))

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
            if name.startswith(("seq1.", "seq2.", "seq3.", "seq4.", "spatial_attn.")):
                param.requires_grad = not frozen

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp().detach()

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

        use_amp = self.device.type == "cuda"
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            feat, next_hidden, _, attn_map = self.encoder(f_t, h_t, hidden)
            actions_t, _, _ = self.actor.sample(feat, level_mode=level_mode, deterministic=deterministic)

        act_list = actions_t.squeeze(0).cpu().tolist()
        attn_np = attn_map.squeeze(0).squeeze(0).float().cpu().numpy()
        return act_list, next_hidden, attn_np
    def _compute_expected_q_and_entropy(
        self, features: torch.Tensor, critic_net: TwinQCritic, level_mode: str, use_denorm: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        probs_list, log_probs_list = self.actor.evaluate_probs(features, level_mode=level_mode)
        entropy = sum(-(p * lp).sum(dim=-1, keepdim=True) for p, lp in zip(probs_list, log_probs_list))
        q1, q2 = critic_net.forward_probs(features, probs_list)
        min_q = torch.min(q1, q2)
        return min_q, entropy

    def update(self, batch: dict[str, np.ndarray], level_mode: str = "Level") -> dict[str, float]:
        """Один полный шаг обучения на батче последовательностей (B, T, ...)."""
        self.encoder.train()
        self.actor.train()
        self.critic.train()

        frames_raw = torch.from_numpy(batch["frames"]).to(self.device, non_blocking=True)
        next_frames_raw = torch.from_numpy(batch["next_frames"]).to(self.device, non_blocking=True)
        hud = torch.from_numpy(batch["hud"]).to(self.device, non_blocking=True)
        next_hud = torch.from_numpy(batch["next_hud"]).to(self.device, non_blocking=True)
        actions = torch.from_numpy(batch["actions"]).to(self.device, non_blocking=True)
        rewards = torch.from_numpy(batch["rewards"]).to(self.device, non_blocking=True)
        dones = torch.from_numpy(batch["dones"]).to(self.device, non_blocking=True)

        # 1. GPU DrQ + Color Jitter
        frames = self.augmenter(frames_raw)
        next_frames = self.augmenter(next_frames_raw)

        b, t = frames.shape[0], frames.shape[1]
        bi = min(self.burn_in, t - 2)
        use_amp = self.device.type == "cuda"

        # 2. Burn-in (первые bi шагов без градиентов для прогрева скрытого состояния GRU)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            _, h_online, _, _ = self.encoder(frames[:, :bi], hud[:, :bi], None)
            _, h_target, _, _ = self.target_encoder(next_frames[:, :bi], next_hud[:, :bi], None)

        # Рабочий отрезок после Burn-in
        f_train = frames[:, bi:]
        nf_train = next_frames[:, bi:]
        hud_train = hud[:, bi:]
        nhud_train = next_hud[:, bi:]
        act_train = actions[:, bi:]
        rew_train = rewards[:, bi:]
        done_train = dones[:, bi:]

        # 3. Расчёт целевых значений Беллмана с PopArt денормализацией
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                next_feat, _, _, _ = self.target_encoder(nf_train, nhud_train, h_target)
            next_q_denorm, next_ent = self._compute_expected_q_and_entropy(
                next_feat, self.target_critic, level_mode=level_mode, use_denorm=True
            )
            v_next = next_q_denorm + self.alpha * next_ent
            y_target = rew_train + self.gamma * (1.0 - done_train) * v_next

        # Нормализуем целевые значения Беллмана в текущей шкале PopArt (обновление статистик — в конце шага)
        y_norm_q1 = self.critic.q1_head.normalize(y_target)
        y_norm_q2 = self.critic.q2_head.normalize(y_target)

        # 4. Обновление Critic + Encoder + Inverse Dynamics
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            feat, _, z_emb, _ = self.encoder(f_train, hud_train, h_online)

        q1_pred, q2_pred = self.critic(feat, act_train, level_mode=level_mode)
        critic_loss = F.mse_loss(q1_pred, y_norm_q1) + F.mse_loss(q2_pred, y_norm_q2)

        inv_loss = torch.tensor(0.0, device=self.device)
        if z_emb.shape[1] >= 2 and not self._cnn_frozen:
            inv_logits = self.encoder.inverse_dynamics(z_emb[:, :-1], z_emb[:, 1:])
            active_axes = 3 if level_mode.lower() == "plane" else len(inv_logits)
            for ax in range(active_axes):
                logits_ax = inv_logits[ax].reshape(-1, inv_logits[ax].shape[-1]).float()
                target_ax = act_train[:, :-1, ax].reshape(-1).long()
                inv_loss = inv_loss + F.cross_entropy(logits_ax, target_ax)
            inv_loss = inv_loss / active_axes

        total_enc_critic_loss = critic_loss + self.inv_dyn_weight * inv_loss
        if not torch.isfinite(total_enc_critic_loss):
            self.encoder_opt.zero_grad(set_to_none=True)
            self.critic_opt.zero_grad(set_to_none=True)
            return {}

        self.encoder_opt.zero_grad(set_to_none=True)
        self.critic_opt.zero_grad(set_to_none=True)
        self.scaler.scale(total_enc_critic_loss).backward()

        self.scaler.unscale_(self.encoder_opt)
        self.scaler.unscale_(self.critic_opt)
        nn.utils.clip_grad_norm_(self.encoder.parameters(), self.grad_clip)
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.grad_clip)
        self.scaler.step(self.encoder_opt)
        self.scaler.step(self.critic_opt)

        # 5. Обновление Actor и температуры энтропии Alpha (на замороженных признаках feat.detach())
        feat_det = feat.detach()
        q_pi_denorm, ent_pi = self._compute_expected_q_and_entropy(
            feat_det, self.critic, level_mode=level_mode, use_denorm=True
        )
        actor_loss = -(q_pi_denorm + self.alpha * ent_pi).mean()
        if not torch.isfinite(actor_loss):
            self.actor_opt.zero_grad(set_to_none=True)
            self.scaler.update()
            return {}

        self.actor_opt.zero_grad(set_to_none=True)
        self.scaler.scale(actor_loss).backward()
        self.scaler.unscale_(self.actor_opt)
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.grad_clip)
        self.scaler.step(self.actor_opt)
        self.scaler.update()

        target_ent = self.target_entropy_plane if level_mode.lower() == "plane" else self.target_entropy_ground
        alpha_loss = (self.log_alpha * (ent_pi.detach() - target_ent)).mean()
        if torch.isfinite(alpha_loss):
            self.alpha_opt.zero_grad(set_to_none=True)
            alpha_loss.backward()
            self.alpha_opt.step()
            with torch.no_grad():
                self.log_alpha.clamp_(-5.0, 1.5)

        # 6. Обновляем статистики PopArt после согласованного шага Critic и Actor (инвариантность выхода сохраняется)
        self.critic.q1_head.update_stats(y_target)
        self.critic.q2_head.update_stats(y_target)

        # 7. Мягкое обновление целевых сетей (Polyak averaging)
        self._soft_update(self.encoder, self.target_encoder)
        self._soft_update(self.critic, self.target_critic)
        self.update_steps += 1

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "inv_loss": float(inv_loss.item()),
            "alpha": float(self.alpha.item()),
            "entropy": float(ent_pi.mean().item()),
            "popart_sigma": float(self.critic.q1_head.sigma.item()),
            "update_steps": float(self.update_steps),
            "avg_age_steps": float(batch["avg_age_steps"]) if "avg_age_steps" in batch else 0.0,
            "combat_share_pct": float(batch["combat_share_pct"]) if "combat_share_pct" in batch else 0.0,
            "batch_mean_rew": float(rew_train.mean().item()),
        }

    @torch.no_grad()
    def _soft_update(self, src: nn.Module, dst: nn.Module) -> None:
        for p_src, p_dst in zip(src.parameters(), dst.parameters()):
            p_dst.data.mul_(1.0 - self.tau).add_(p_src.data, alpha=self.tau)
        for (name, b_src), (_, b_dst) in zip(src.named_buffers(), dst.named_buffers()):
            if name.endswith(("mu", "nu", "sigma")):
                b_dst.copy_(b_src)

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
            "meta": extra_meta or {},
        }
        torch.save(payload, p)

    def load_checkpoint(self, path: str | Path, load_optimizers: bool = False) -> Dict[str, Any]:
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
                self.log_alpha.copy_(ckpt["log_alpha"].to(self.device))
        self.update_steps = int(ckpt.get("update_steps", 0))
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
    assert len(act) == 4 and h_next.shape == (1, 1, 256) and attn.shape == (9, 16)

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
