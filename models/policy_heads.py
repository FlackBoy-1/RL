"""
models/policy_heads.py — Фазово-специализированная политика v2.0 (Phase-Conditioned Multi-Discrete Actor-Critic + PopArt).
Включает:
- PopArtLayer: адаптивная нормализация шкалы наград без разрушения аппроксимации Q-функции.
- PhaseActorBranch & MultiDiscreteActor: изолированные ветви Ph1 / Ph2 / Ph3 + Plane.
- PhaseCriticBranch & TwinQCritic: двойной Q-критик с LayerNorm перед PopArtLayer, Exact Enumeration (72/27) и Shrink & Perturb.
"""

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

        scale = old_sigma / self.sigma
        self.linear.weight.mul_(scale)
        self.linear.bias.mul_(scale).add_((old_mu - self.mu) / self.sigma)
        return float(scale.item())
class PhaseActorBranch(nn.Module):
    """Изолированная ветвь Актора для конкретной фазы боя (устраняет межфазный конфликт градиентов)."""

    def __init__(self, feature_dim: int, action_dims: tuple[int, ...]):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
        )
        self.heads = nn.ModuleList([nn.Linear(256, d) for d in action_dims])
        self.reset_uniform()

    def reset_uniform(self) -> None:
        for m in self.mlp.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=nn.init.calculate_gain("relu"))
                nn.init.zeros_(m.bias)
        for head in self.heads:
            nn.init.orthogonal_(head.weight, gain=0.01)
            nn.init.zeros_(head.bias)

    def forward(self, features: torch.Tensor) -> list[torch.Tensor]:
        h = self.mlp(features)
        return [head(h) for head in self.heads]


class MultiDiscreteActor(nn.Module):
    """Актор v2.0 с фазово-специализированными ветвями (Ph1, Ph2, Ph3) и ветвью Plane."""

    GROUND_DIMS = (3, 3, 2, 4)  # [horiz, vert, jump_parry, special] -> сумма = 12
    PLANE_DIMS = (3, 3, 3)      # [horiz, vert, special(Shrink/EX)] -> сумма = 9

    def __init__(self, feature_dim: int = 256):
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.ground_branches = nn.ModuleDict({
            "1": PhaseActorBranch(self.feature_dim, self.GROUND_DIMS),
            "2": PhaseActorBranch(self.feature_dim, self.GROUND_DIMS),
            "3": PhaseActorBranch(self.feature_dim, self.GROUND_DIMS),
        })
        self.plane_branch = PhaseActorBranch(self.feature_dim, self.PLANE_DIMS)

    def forward(
        self,
        features: torch.Tensor,
        level_mode: str = "Level",
        phase_ids: Optional[torch.Tensor] = None,
    ) -> list[torch.Tensor]:
        """Возвращает список логитов по каждой оси управления с выбором ветви по phase_ids (1..3)."""
        if level_mode.lower() == "plane":
            return self.plane_branch(features)

        if phase_ids is None:
            return self.ground_branches["1"](features)

        lead_shape = features.shape[:-1]
        feat_flat = features.reshape(-1, self.feature_dim)
        ph_flat = torch.clamp(phase_ids.long().reshape(-1), 1, 3)

        first_ph = int(ph_flat[0].item())
        if bool((ph_flat == first_ph).all()):
            out_single = self.ground_branches[str(first_ph)](feat_flat)
            return [lg.view(*lead_shape, -1) for lg in out_single]

        outputs = [
            torch.zeros((feat_flat.shape[0], d), device=features.device, dtype=features.dtype)
            for d in self.GROUND_DIMS
        ]
        for ph_i in (1, 2, 3):
            mask = (ph_flat == ph_i)
            if mask.any():
                branch_out = self.ground_branches[str(ph_i)](feat_flat[mask])
                for ax_i, lg in enumerate(branch_out):
                    outputs[ax_i][mask] = lg.to(dtype=outputs[ax_i].dtype)

        return [lg.view(*lead_shape, -1) for lg in outputs]
    def sample(
        self,
        features: torch.Tensor,
        level_mode: str = "Level",
        deterministic: bool = False,
        phase_ids: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Сэмплирование действия (для Actor) и расчёт (actions, log_prob_sum, entropy_sum)."""
        logits_list = self.forward(features, level_mode=level_mode, phase_ids=phase_ids)
        actions = []
        log_probs = []
        entropies = []

        for logits in logits_list:
            safe_logits = torch.nan_to_num(logits.float(), nan=0.0, posinf=10.0, neginf=-10.0)
            dist = Categorical(logits=safe_logits)
            act = torch.argmax(logits, dim=-1) if deterministic else dist.sample()
            actions.append(act)
            log_probs.append(dist.log_prob(act))
            entropies.append(dist.entropy())

        actions_tensor = torch.stack(actions, dim=-1)
        log_prob_sum = torch.stack(log_probs, dim=-1).sum(dim=-1, keepdim=True)
        entropy_sum = torch.stack(entropies, dim=-1).sum(dim=-1, keepdim=True)
        return actions_tensor, log_prob_sum, entropy_sum

    def evaluate_probs(
        self,
        features: torch.Tensor,
        level_mode: str = "Level",
        phase_ids: Optional[torch.Tensor] = None,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Возвращает списки (probs, log_probs) по всем осям для точного расчёта SAC Critic/Actor loss."""
        logits_list = self.forward(features, level_mode=level_mode, phase_ids=phase_ids)
        probs_list = []
        log_probs_list = []
        for logits in logits_list:
            log_p = F.log_softmax(logits.float(), dim=-1)
            p = torch.exp(log_p)
            probs_list.append(p)
            log_probs_list.append(log_p)
        return probs_list, log_probs_list

    @torch.no_grad()
    def shrink_and_perturb_phase(self, phase_id: int, alpha: float = 0.85) -> list[nn.Parameter]:
        """Shrink & Perturb (Ash & Adams, NeurIPS 2020) для восстановления пластичности неосвоенной ветви."""
        branch = self.ground_branches[str(max(1, min(3, int(phase_id))))]
        fresh = PhaseActorBranch(self.feature_dim, self.GROUND_DIMS).to(
            device=next(branch.parameters()).device, dtype=next(branch.parameters()).dtype
        )
        perturbed_params: list[nn.Parameter] = []
        for p, p0 in zip(branch.parameters(), fresh.parameters()):
            p.mul_(alpha).add_(p0, alpha=1.0 - alpha)
            perturbed_params.append(p)
        return perturbed_params
class PhaseCriticBranch(nn.Module):
    """Изолированная ветвь TwinQCritic с повторной подачей действия во второй слой (Action Skip-Connection)."""

    def __init__(self, in_dim: int, action_dim: int = 12, popart_beta: float = 3e-4):
        super().__init__()
        self.in_dim = int(in_dim)
        self.action_dim = int(action_dim)
        self.feat_dim = self.in_dim - self.action_dim
        self.popart_beta = float(popart_beta)

        self.q1_l1 = nn.Sequential(
            nn.Linear(self.in_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
        )
        self.q1_l2 = nn.Sequential(
            nn.Linear(256 + self.action_dim, 256),
            nn.ReLU(inplace=True),
        )
        self.q1_head = PopArtLayer(256, beta=popart_beta)

        self.q2_l1 = nn.Sequential(
            nn.Linear(self.in_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
        )
        self.q2_l2 = nn.Sequential(
            nn.Linear(256 + self.action_dim, 256),
            nn.ReLU(inplace=True),
        )
        self.q2_head = PopArtLayer(256, beta=popart_beta)

    def forward(self, inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        act_oh = inp[..., self.feat_dim:]
        h1 = self.q1_l2(torch.cat([self.q1_l1(inp), act_oh], dim=-1))
        h2 = self.q2_l2(torch.cat([self.q2_l1(inp), act_oh], dim=-1))
        return self.q1_head(h1), self.q2_head(h2)

    def forward_denorm(self, inp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q1_n, q2_n = self.forward(inp)
        return self.q1_head.denormalize(q1_n), self.q2_head.denormalize(q2_n)


class TwinQCritic(nn.Module):
    """Двойной Q-критик v2.0 с фазово-специализированными ветвями (Ph1, Ph2, Ph3, Plane) и PopArt."""

    def __init__(self, feature_dim: int = 256, max_action_one_hot_dim: int = 12, popart_beta: float = 3e-4):
        super().__init__()
        in_dim = feature_dim + max_action_one_hot_dim
        self.in_dim = in_dim
        self.popart_beta = float(popart_beta)

        self.ground_branches = nn.ModuleDict({
            "1": PhaseCriticBranch(in_dim, popart_beta=popart_beta),
            "2": PhaseCriticBranch(in_dim, popart_beta=popart_beta),
            "3": PhaseCriticBranch(in_dim, popart_beta=popart_beta),
        })
        self.plane_branch = PhaseCriticBranch(in_dim, popart_beta=popart_beta)

        for mode_key, dims in (("level", MultiDiscreteActor.GROUND_DIMS), ("plane", MultiDiscreteActor.PLANE_DIMS)):
            grids = torch.meshgrid([torch.arange(d, dtype=torch.long) for d in dims], indexing="ij")
            combos = torch.stack([g.reshape(-1) for g in grids], dim=-1)
            oh = self.encode_actions(combos, level_mode=mode_key)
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
    def get_phase_sigma(self, phase_ids: Optional[torch.Tensor], level_mode: str = "Level") -> torch.Tensor:
        """Возвращает тензор PopArt sigma формы (..., 1) для поэлементного масштабирования actor_loss."""
        if level_mode.lower() == "plane":
            br = self.plane_branch
            sig = 0.5 * (br.q1_head.sigma + br.q2_head.sigma).detach().float().clamp(min=1e-4)
            return sig.view(1, 1) if phase_ids is None else sig.expand(*phase_ids.shape[:-1], 1)

        sigs = torch.stack([
            0.5 * (self.ground_branches[str(ph)].q1_head.sigma + self.ground_branches[str(ph)].q2_head.sigma).detach().float().squeeze().clamp(min=1e-4)
            for ph in (1, 2, 3)
        ])  # (3,)
        if phase_ids is None:
            return sigs[0].view(1, 1)
        idx = torch.clamp(phase_ids.long(), 1, 3) - 1
        return sigs[idx]

    def _route_forward(
        self,
        inp: torch.Tensor,
        level_mode: str,
        phase_ids: Optional[torch.Tensor],
        denorm: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lead_shape = inp.shape[:-1]
        inp_flat = inp.float().reshape(-1, self.in_dim)

        if level_mode.lower() == "plane":
            q1, q2 = self.plane_branch.forward_denorm(inp_flat) if denorm else self.plane_branch(inp_flat)
            return q1.view(*lead_shape, 1), q2.view(*lead_shape, 1)

        if phase_ids is None:
            br = self.ground_branches["1"]
            q1, q2 = br.forward_denorm(inp_flat) if denorm else br(inp_flat)
            return q1.view(*lead_shape, 1), q2.view(*lead_shape, 1)

        ph_flat = torch.clamp(phase_ids.long().reshape(-1), 1, 3)
        first_ph = int(ph_flat[0].item())
        if bool((ph_flat == first_ph).all()):
            br = self.ground_branches[str(first_ph)]
            q1, q2 = br.forward_denorm(inp_flat) if denorm else br(inp_flat)
            return q1.view(*lead_shape, 1), q2.view(*lead_shape, 1)

        q1_out = torch.zeros((inp_flat.shape[0], 1), device=inp.device, dtype=torch.float32)
        q2_out = torch.zeros((inp_flat.shape[0], 1), device=inp.device, dtype=torch.float32)
        for ph_i in (1, 2, 3):
            mask = (ph_flat == ph_i)
            if mask.any():
                br = self.ground_branches[str(ph_i)]
                q1_b, q2_b = br.forward_denorm(inp_flat[mask]) if denorm else br(inp_flat[mask])
                q1_out[mask] = q1_b.float()
                q2_out[mask] = q2_b.float()
        return q1_out.view(*lead_shape, 1), q2_out.view(*lead_shape, 1)

    def normalize_targets(
        self,
        y_target: torch.Tensor,
        phase_ids: Optional[torch.Tensor],
        level_mode: str = "Level",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Нормализует целевые возвраты Беллмана в шкалу PopArt соответствующей фазы."""
        if level_mode.lower() == "plane" or phase_ids is None:
            br = self.plane_branch if level_mode.lower() == "plane" else self.ground_branches["1"]
            return br.q1_head.normalize(y_target.float()), br.q2_head.normalize(y_target.float())

        ph_clamped = torch.clamp(phase_ids.long(), 1, 3)
        y1 = torch.empty_like(y_target, dtype=torch.float32)
        y2 = torch.empty_like(y_target, dtype=torch.float32)
        for ph_i in (1, 2, 3):
            mask = (ph_clamped == ph_i)
            if mask.any():
                br = self.ground_branches[str(ph_i)]
                y1[mask] = br.q1_head.normalize(y_target[mask].float())
                y2[mask] = br.q2_head.normalize(y_target[mask].float())
        return y1, y2
    def forward_probs(
        self,
        features: torch.Tensor,
        probs_list: list[torch.Tensor],
        level_mode: str = "Level",
        denorm: bool = True,
        phase_ids: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Точное аналитическое матожидание E_{a ~ pi}[Q(s, a)] по всем 72 (Level) или 27 (Plane) комбинациям."""
        is_plane = level_mode.lower() == "plane"
        combos = self._all_combos_plane if is_plane else self._all_combos_level
        all_oh = self._all_oh_plane if is_plane else self._all_oh_level
        k_tot = combos.shape[0]

        lead_shape = features.shape[:-1]
        feat_flat = features.float().reshape(-1, features.shape[-1])
        n = feat_flat.shape[0]

        joint_probs = torch.ones((n, k_tot), device=feat_flat.device, dtype=torch.float32)
        for axis_i, p in enumerate(probs_list):
            p_flat = p.float().reshape(n, -1)
            joint_probs = joint_probs * p_flat[:, combos[:, axis_i]]

        feat_exp = feat_flat.unsqueeze(1).expand(n, k_tot, -1)
        oh_exp = all_oh.unsqueeze(0).expand(n, k_tot, -1)
        inp = torch.cat([feat_exp, oh_exp], dim=-1)  # (N, K_tot, 268)

        ph_exp = None
        if phase_ids is not None and not is_plane:
            ph_exp = torch.clamp(phase_ids.long().reshape(n, 1).expand(n, k_tot), 1, 3)

        q1_all, q2_all = self._route_forward(inp, level_mode=level_mode, phase_ids=ph_exp, denorm=denorm)
        q1_exp = (joint_probs * q1_all.squeeze(-1)).sum(dim=-1, keepdim=True).view(*lead_shape, 1)
        q2_exp = (joint_probs * q2_all.squeeze(-1)).sum(dim=-1, keepdim=True).view(*lead_shape, 1)
        return q1_exp, q2_exp

    def forward(
        self,
        features: torch.Tensor,
        actions: torch.Tensor,
        level_mode: str = "Level",
        phase_ids: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Возвращает (q1_norm, q2_norm) формы (..., 1)."""
        act_oh = self.encode_actions(actions, level_mode=level_mode)
        inp = torch.cat([features.float(), act_oh], dim=-1)
        return self._route_forward(inp, level_mode=level_mode, phase_ids=phase_ids, denorm=False)

    def forward_denorm(
        self,
        features: torch.Tensor,
        actions: torch.Tensor,
        level_mode: str = "Level",
        phase_ids: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Возвращает реальные (денормализованные) значения (Q1, Q2)."""
        act_oh = self.encode_actions(actions, level_mode=level_mode)
        inp = torch.cat([features.float(), act_oh], dim=-1)
        return self._route_forward(inp, level_mode=level_mode, phase_ids=phase_ids, denorm=True)

    @torch.no_grad()
    def shrink_and_perturb_phase(self, phase_id: int, alpha: float = 0.85) -> list[nn.Parameter]:
        """Shrink & Perturb для неосвоенной ветви критика (с сохранением весов выходных PopArt-голов)."""
        branch = self.ground_branches[str(max(1, min(3, int(phase_id))))]
        fresh = PhaseCriticBranch(self.in_dim, popart_beta=self.popart_beta).to(
            device=next(branch.parameters()).device, dtype=next(branch.parameters()).dtype
        )
        perturbed_params: list[nn.Parameter] = []
        pairs = (
            (branch.q1_l1, fresh.q1_l1),
            (branch.q1_l2, fresh.q1_l2),
            (branch.q2_l1, fresh.q2_l1),
            (branch.q2_l2, fresh.q2_l2),
        )
        for mod, fresh_mod in pairs:
            for p, p0 in zip(mod.parameters(), fresh_mod.parameters()):
                p.mul_(alpha).add_(p0, alpha=1.0 - alpha)
                perturbed_params.append(p)
        return perturbed_params


if __name__ == "__main__":
    print("=" * 60)
    print("SMOKE-ТЕСТ v2.0: models/policy_heads.py")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actor = MultiDiscreteActor(feature_dim=256).to(device)
    critic = TwinQCritic(feature_dim=256).to(device)

    feat_step = torch.randn(4, 256, device=device)
    ph_step = torch.tensor([[1], [2], [3], [1]], dtype=torch.long, device=device)
    feat_seq = torch.randn(4, 16, 256, device=device)
    ph_seq = torch.randint(1, 4, (4, 16, 1), device=device)

    # 1. Проверка GroundBossHead (пофазно) и PlaneHead
    act_g, lp_g, ent_g = actor.sample(feat_step, level_mode="Level", phase_ids=ph_step)
    assert act_g.shape == (4, 4) and lp_g.shape == (4, 1) and ent_g.shape == (4, 1)

    act_p, lp_p, ent_p = actor.sample(feat_step, level_mode="Plane")
    assert act_p.shape == (4, 3) and lp_p.shape == (4, 1) and ent_p.shape == (4, 1)

    probs_g, _ = actor.evaluate_probs(feat_step, level_mode="Level", phase_ids=ph_step)
    assert (probs_g[0] - (1.0 / 3.0)).abs().max().item() < 0.03

    # 2. Проверка пофазной изоляции: градиенты по Ph3 не меняют веса Ph1 и Ph2
    w_ph1_before = actor.ground_branches["1"].heads[0].weight.detach().clone()
    ph3_only = torch.full((4, 16, 1), 3, dtype=torch.long, device=device)
    _, _, ent_3 = actor.sample(feat_seq, level_mode="Level", phase_ids=ph3_only)
    ent_3.mean().backward()
    assert actor.ground_branches["1"].heads[0].weight.grad is None, "Градиенты Ph3 не должны течь в Ph1!"
    assert (actor.ground_branches["1"].heads[0].weight - w_ph1_before).abs().max().item() == 0.0

    # 3. Проверка PopArt инвариантности на ветви Ph2
    act_seq, _, _ = actor.sample(feat_seq, level_mode="Level", phase_ids=ph_seq)
    q1_before, _ = critic.forward_denorm(feat_seq, act_seq, level_mode="Level", phase_ids=ph_seq)
    big_targets = torch.randn(4, 16, 1, device=device) * 50.0 + 100.0
    critic.ground_branches["2"].q1_head.update_stats(big_targets)
    critic.ground_branches["2"].q2_head.update_stats(big_targets)
    q1_after, _ = critic.forward_denorm(feat_seq, act_seq, level_mode="Level", phase_ids=ph_seq)
    max_drift = (q1_before - q1_after).abs().max().item()
    assert max_drift < 1e-4, f"PopArt нарушил инвариантность выхода: drift={max_drift}"

    print("SMOKE-ТЕСТ v2.0 ПРОЙДЕН УСПЕШНО!")
