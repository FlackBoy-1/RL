"""
models/policy_heads.py — Единая политика (Unified Multi-Discrete Actor-Critic + PopArt).
Включает:
- PopArtLayer: адаптивная нормализация шкалы наград без разрушения аппроксимации Q-функции.
- MultiDiscreteActor: сменные головы GroundBossHead (3,3,2,4) и PlaneHead (3,3,3).
- TwinQCritic: двойной Q-критик (Q1, Q2) с PopArt на выходе.
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


class PopArtLayer(nn.Module):
    """
    PopArt (Preserving Outputs Precisely, while Adaptively Rescaling Targets).
    Нормализует целевые возвраты Q-функции под текущий масштаб наград уровня
    и пересчитывает веса последнего линейного слоя так, чтобы физический выход не скакал.
    """

    def __init__(self, in_features: int, beta: float = 3e-4, eps: float = 1e-4):
        super().__init__()
        self.beta = float(beta)
        self.eps = float(eps)

        self.linear = nn.Linear(in_features, 1)
        self.register_buffer("mu", torch.zeros(1))
        self.register_buffer("nu", torch.ones(1))
        self.register_buffer("sigma", torch.ones(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Возвращает нормализованный прогноз Q_norm."""
        return self.linear(x)

    def denormalize(self, norm_q: torch.Tensor) -> torch.Tensor:
        """Переводит нормализованный прогноз Q_norm в реальную шкалу наград."""
        return norm_q * self.sigma + self.mu

    def normalize(self, target_q: torch.Tensor) -> torch.Tensor:
        """Переводит реальный таргет Bellmann в нормализованную шкалу для MSE Loss."""
        return (target_q - self.mu) / self.sigma

    @torch.no_grad()
    def update_stats(self, targets: torch.Tensor) -> float:
        """Обновляет скользящие среднее/дисперсию и сохраняет неизменным ненормализованный выход."""
        flat = targets.detach().float().reshape(-1)
        if flat.numel() == 0:
            return 1.0

        batch_mean = flat.mean()
        batch_sq_mean = (flat ** 2).mean()

        old_mu = self.mu.clone()
        old_sigma = self.sigma.clone()

        self.mu.mul_(1.0 - self.beta).add_(batch_mean * self.beta)
        self.nu.mul_(1.0 - self.beta).add_(batch_sq_mean * self.beta)

        var = torch.clamp(self.nu - self.mu ** 2, min=self.eps ** 2)
        new_sigma = torch.sqrt(var)
        self.sigma.copy_(new_sigma)

        # Пересчёт весов последнего слоя: W_new = W_old * (old_sigma / new_sigma)
        scale = old_sigma / self.sigma
        self.linear.weight.mul_(scale)
        self.linear.bias.mul_(scale).add_((old_mu - self.mu) / self.sigma)
        return float(scale.item())
class MultiDiscreteActor(nn.Module):
    """Актор с факторизованным пространством действий и сменными головами Ground / Plane."""

    GROUND_DIMS = (3, 3, 2, 4)  # [horiz, vert, jump_parry, special] -> сумма = 12
    PLANE_DIMS = (3, 3, 3)      # [horiz, vert, special(Shrink/EX)] -> сумма = 9

    def __init__(self, feature_dim: int = 256):
        super().__init__()
        self.shared_mlp = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
        )
        self.ground_heads = nn.ModuleList([nn.Linear(256, d) for d in self.GROUND_DIMS])
        self.plane_heads = nn.ModuleList([nn.Linear(256, d) for d in self.PLANE_DIMS])

    def _get_heads(self, level_mode: str) -> nn.ModuleList:
        return self.plane_heads if level_mode.lower() == "plane" else self.ground_heads

    def forward(self, features: torch.Tensor, level_mode: str = "Level") -> list[torch.Tensor]:
        """Возвращает список логитов по каждой оси управления."""
        h = self.shared_mlp(features)
        heads = self._get_heads(level_mode)
        return [head(h) for head in heads]

    def sample(
        self,
        features: torch.Tensor,
        level_mode: str = "Level",
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Сэмплирование действия (для Actor) и расчёт (actions, log_prob_sum, entropy_sum).
        - actions: LongTensor формы (..., num_axes)
        - log_prob_sum: FloatTensor формы (..., 1)
        - entropy_sum: FloatTensor формы (..., 1)
        """
        logits_list = self.forward(features, level_mode=level_mode)
        actions = []
        log_probs = []
        entropies = []

        for logits in logits_list:
            # Считаем распределения в FP32 для точного log_softmax
            safe_logits = torch.nan_to_num(logits.float(), nan=0.0, posinf=10.0, neginf=-10.0)
            dist = Categorical(logits=safe_logits)
            if deterministic:
                act = torch.argmax(logits, dim=-1)
            else:
                act = dist.sample()
            actions.append(act)
            log_probs.append(dist.log_prob(act))
            entropies.append(dist.entropy())

        actions_tensor = torch.stack(actions, dim=-1)
        log_prob_sum = torch.stack(log_probs, dim=-1).sum(dim=-1, keepdim=True)
        entropy_sum = torch.stack(entropies, dim=-1).sum(dim=-1, keepdim=True)
        return actions_tensor, log_prob_sum, entropy_sum

    def evaluate_probs(
        self, features: torch.Tensor, level_mode: str = "Level"
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Возвращает списки (probs, log_probs) по всем осям для точного расчёта SAC Critic/Actor loss."""
        logits_list = self.forward(features, level_mode=level_mode)
        probs_list = []
        log_probs_list = []
        for logits in logits_list:
            log_p = F.log_softmax(logits.float(), dim=-1)
            p = torch.exp(log_p)
            probs_list.append(p)
            log_probs_list.append(log_p)
        return probs_list, log_probs_list
class TwinQCritic(nn.Module):
    """Двойной Q-критик (Q1, Q2) с нормализацией PopArt."""

    def __init__(self, feature_dim: int = 256, max_action_one_hot_dim: int = 12, popart_beta: float = 3e-4):
        super().__init__()
        in_dim = feature_dim + max_action_one_hot_dim

        self.q1_trunk = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
        )
        self.q1_head = PopArtLayer(256, beta=popart_beta)

        self.q2_trunk = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
            nn.Linear(256, 256),
            nn.ReLU(inplace=True),
        )
        self.q2_head = PopArtLayer(256, beta=popart_beta)

        # Предвычисленные таблицы всех комбинаций действий (72 для Level и 27 для Plane)
        # для точного аналитического матожидания E_{a ~ pi}[Q(s, a)] без Straight-Through argmax
        for mode_key, dims in (("level", MultiDiscreteActor.GROUND_DIMS), ("plane", MultiDiscreteActor.PLANE_DIMS)):
            grids = torch.meshgrid([torch.arange(d, dtype=torch.long) for d in dims], indexing="ij")
            combos = torch.stack([g.reshape(-1) for g in grids], dim=-1)  # (K_tot, num_axes)
            oh = self.encode_actions(combos, level_mode=mode_key)         # (K_tot, 12)
            self.register_buffer(f"_all_combos_{mode_key}", combos, persistent=False)
            self.register_buffer(f"_all_oh_{mode_key}", oh, persistent=False)

    @staticmethod
    def encode_actions(actions: torch.Tensor, level_mode: str = "Level") -> torch.Tensor:
        """Переводит индексы действий в фиксированный one-hot вектор длиной 12."""
        dims = MultiDiscreteActor.PLANE_DIMS if level_mode.lower() == "plane" else MultiDiscreteActor.GROUND_DIMS
        parts = [F.one_hot(actions[..., i].long(), num_classes=d).float() for i, d in enumerate(dims)]
        vec = torch.cat(parts, dim=-1)
        if vec.shape[-1] < 12:
            pad = torch.zeros(*vec.shape[:-1], 12 - vec.shape[-1], device=vec.device, dtype=vec.dtype)
            vec = torch.cat([vec, pad], dim=-1)
        return vec

    def forward_probs(
        self,
        features: torch.Tensor,
        probs_list: list[torch.Tensor],
        level_mode: str = "Level",
        denorm: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Точное аналитическое матожидание E_{a ~ pi}[Q(s, a)] по всем 72 (Level) или 27 (Plane) комбинациям."""
        is_plane = level_mode.lower() == "plane"
        combos = self._all_combos_plane if is_plane else self._all_combos_level  # (K_tot, M)
        all_oh = self._all_oh_plane if is_plane else self._all_oh_level          # (K_tot, 12)
        k_tot = combos.shape[0]

        lead_shape = features.shape[:-1]
        feat_flat = features.float().reshape(-1, features.shape[-1])             # (N, 256)
        n = feat_flat.shape[0]

        # Совместная вероятность каждой из K_tot комбинаций: P(a_1, ..., a_M) = prod_i pi_i(a_i)
        joint_probs = torch.ones((n, k_tot), device=feat_flat.device, dtype=torch.float32)
        for axis_i, p in enumerate(probs_list):
            p_flat = p.float().reshape(n, -1)                                    # (N, D_i)
            joint_probs = joint_probs * p_flat[:, combos[:, axis_i]]             # (N, K_tot)

        # Единый матричный проход критика по всем (N * K_tot) парам (s, a)
        feat_exp = feat_flat.unsqueeze(1).expand(n, k_tot, -1)                   # (N, K_tot, 256)
        oh_exp = all_oh.unsqueeze(0).expand(n, k_tot, -1)                        # (N, K_tot, 12)
        inp = torch.cat([feat_exp, oh_exp], dim=-1).reshape(n * k_tot, -1)       # (N * K_tot, 268)

        q1_all = self.q1_head(self.q1_trunk(inp)).view(n, k_tot)
        q2_all = self.q2_head(self.q2_trunk(inp)).view(n, k_tot)

        q1_exp = (joint_probs * q1_all).sum(dim=-1, keepdim=True).view(*lead_shape, 1)
        q2_exp = (joint_probs * q2_all).sum(dim=-1, keepdim=True).view(*lead_shape, 1)

        if denorm:
            return self.q1_head.denormalize(q1_exp), self.q2_head.denormalize(q2_exp)
        return q1_exp, q2_exp

    def forward(
        self, features: torch.Tensor, actions: torch.Tensor, level_mode: str = "Level"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Возвращает (q1_norm, q2_norm) формы (..., 1)."""
        act_oh = self.encode_actions(actions, level_mode=level_mode)
        inp = torch.cat([features.float(), act_oh], dim=-1)
        q1 = self.q1_head(self.q1_trunk(inp))
        q2 = self.q2_head(self.q2_trunk(inp))
        return q1, q2

    def forward_denorm(
        self, features: torch.Tensor, actions: torch.Tensor, level_mode: str = "Level"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Возвращает реальные (денормализованные) значения (Q1, Q2)."""
        q1_n, q2_n = self.forward(features, actions, level_mode=level_mode)
        return self.q1_head.denormalize(q1_n), self.q2_head.denormalize(q2_n)


if __name__ == "__main__":
    print("=" * 60)
    print("SMOKE-ТЕСТ: models/policy_heads.py")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actor = MultiDiscreteActor(feature_dim=256).to(device)
    critic = TwinQCritic(feature_dim=256).to(device)

    feat_step = torch.randn(4, 256, device=device)
    feat_seq = torch.randn(4, 16, 256, device=device)

    # 1. Проверка GroundBossHead (4 оси) и PlaneHead (3 оси)
    act_g, lp_g, ent_g = actor.sample(feat_step, level_mode="Level")
    assert act_g.shape == (4, 4) and lp_g.shape == (4, 1) and ent_g.shape == (4, 1)

    act_p, lp_p, ent_p = actor.sample(feat_step, level_mode="Plane")
    assert act_p.shape == (4, 3) and lp_p.shape == (4, 1) and ent_p.shape == (4, 1)

    # 2. Проверка TwinQCritic + PopArt инвариантности при изменении шкалы наград (350 -> 2000 HP)
    act_seq, _, _ = actor.sample(feat_seq, level_mode="Level")
    q1_before, q2_before = critic.forward_denorm(feat_seq, act_seq, level_mode="Level")

    # Имитируем резкий скачок наград (например, переход на босса с большим ХП)
    big_targets = torch.randn(4, 16, 1, device=device) * 50.0 + 100.0
    critic.q1_head.update_stats(big_targets)
    critic.q2_head.update_stats(big_targets)

    q1_after, q2_after = critic.forward_denorm(feat_seq, act_seq, level_mode="Level")
    max_drift = (q1_before - q1_after).abs().max().item()
    assert max_drift < 1e-4, f"PopArt нарушил инвариантность выхода: drift={max_drift}"

    print(f"Ground actions: {tuple(act_g.shape)} | Plane actions: {tuple(act_p.shape)}")
    print(f"PopArt инвариантность после сдвига шкалы на 100.0: max_drift = {max_drift:.2e} (OK)")
    print("SMOKE-ТЕСТ ПРОЙДЕН УСПЕШНО!")
