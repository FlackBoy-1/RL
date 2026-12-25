"""
training/rewards.py — Двухфазный расчёт наград (Adaptive Reward Shaping).
Учитывает:
- Урон по боссу и убывающую отдачу за урон по миньонам.
- Веховый бонус за смену фазы босса (+5.0) и парирование (+1.5).
- Прогрессивный штраф за потерю HP (-3.0 / -5.0 / -15.0).
- Двухфазный штраф за время (0.0 при winrate < 50%, -0.01/шаг при winrate >= 50%).
"""

from collections import deque
from pathlib import Path
from typing import Any, Dict

import yaml


class RewardCalculator:
    """Калькулятор наград за шаг среды Cuphead."""

    def __init__(self, config_path: str | Path = "config.yaml", winrate_window: int = 50):
        self.config_path = Path(config_path)
        self.winrate_window = int(winrate_window)
        self._recent_wins: deque[int] = deque(maxlen=self.winrate_window)

        self._load_config()
        self.reset()

    def _load_config(self) -> None:
        raw: Dict[str, Any] = {}
        if self.config_path.exists():
            with open(self.config_path, "r", encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}

        rw = raw.get("rewards", {})
        self.boss_dmg_scale: float = float(rw.get("boss_damage_scale", 0.01))
        self.minion_dmg_base: float = float(rw.get("minion_damage_scale", 0.001))
        self.minion_decay: float = float(rw.get("minion_decay", 0.85))
        self.phase_bonus: float = float(rw.get("phase_transition_bonus", 0.8))
        pt_bonuses = rw.get("phase_transition_bonuses", {})
        self.phase_bonus_hp3: float = float(pt_bonuses.get("hp3", 0.8))
        self.phase_bonus_hp2: float = float(pt_bonuses.get("hp2", 0.8))
        self.phase_bonus_hp1: float = float(pt_bonuses.get("hp1", 0.8))
        self.parry_bonus: float = float(rw.get("parry_bonus", 0.2))
        self.win_bonus: float = float(rw.get("win_bonus", 5.0))

        hp_pen = rw.get("hp_penalties", {})
        self.pen_hp3: float = float(hp_pen.get("lost_3rd", -1.0))
        self.pen_hp2: float = float(hp_pen.get("lost_2nd", -1.0))
        self.pen_death: float = float(hp_pen.get("death", -1.0))

        self.survival_bonus: float = float(rw.get("survival_bonus", 0.0))
        self.anti_afk_max_penalty: float = float(rw.get("anti_afk_max_penalty", -0.8))
        tp = rw.get("time_penalty", {})
        self.time_pen_threshold: float = float(tp.get("winrate_threshold", 0.50))
        self.time_pen_value: float = float(tp.get("penalty_per_step", 0.0))

    def reset(self) -> None:
        """Сброс счётчиков в начале нового эпизода."""
        self._minion_streak: int = 0
        self._prev_hp: int = 3
        self._episode_reward: float = 0.0
        self._death_penalized: bool = False
        self._last_damage_timer: float = 0.0
        self._anti_afk_penalty_acc: float = 0.0
        self._phase_boss_dmg_acc: float = 0.0

    def record_episode_result(self, won: bool) -> float:
        """Фиксирует исход боя в скользящем окне и возвращает текущий winrate (0..1)."""
        self._recent_wins.append(1 if won else 0)
        return self.winrate

    @property
    def winrate(self) -> float:
        if not self._recent_wins:
            return 0.0
        return sum(self._recent_wins) / len(self._recent_wins)

    @property
    def episode_reward(self) -> float:
        return self._episode_reward

    def is_stagnant(self, cur_timer: float, timeout_sec: float = 18.0) -> bool:
        """Возвращает True, если в активном бою прошло >= timeout_sec без попаданий и смены фаз."""
        return bool(cur_timer >= 4.5 and (cur_timer - self._last_damage_timer) >= float(timeout_sec))

    def compute(self, telemetry: Dict[str, Any]) -> float:
        """Вычисляет скалярную награду по телеметрии одного тика от BridgeServer."""
        reward = 0.0
        cur_timer = float(telemetry.get("timer", telemetry.get("episode_timer", 0.0)))
        is_phase_change = bool(telemetry.get("phase_change", False))

        # 1. Урон по боссу (безусловно обнуляем системное списание пула HP > 120 при скипе фазы, т.к. phase_change задержан на 0.5с в C#)
        boss_dmg = float(telemetry.get("boss_damage", 0.0))
        if boss_dmg > 120.0 or (is_phase_change and boss_dmg > 10.0):
            boss_dmg = 0.0
        if boss_dmg > 0.0:
            reward += boss_dmg * self.boss_dmg_scale
            self._phase_boss_dmg_acc += boss_dmg
            # Сбрасываем серию фарма миньонов, если агент снова бьёт босса
            self._minion_streak = 0
            self._last_damage_timer = cur_timer

        # 2. Урон по миньонам с убывающей отдачей
        minion_dmg = float(telemetry.get("minion_damage", 0.0))
        if minion_dmg > 0.0:
            decay_factor = self.minion_decay ** min(self._minion_streak, 20)
            reward += minion_dmg * self.minion_dmg_base * decay_factor
            self._minion_streak += 1
            self._last_damage_timer = cur_timer

        # 3. Прогрессивный штраф за потерю HP
        cur_hp = int(telemetry.get("hero_hp", self._prev_hp))
        dmg_taken = int(telemetry.get("damage_taken", 0))
        if dmg_taken > 0 or cur_hp < self._prev_hp:
            lost = max(dmg_taken, self._prev_hp - cur_hp)
            for step_hp in range(self._prev_hp, max(0, self._prev_hp - lost), -1):
                if step_hp >= 3:
                    reward += self.pen_hp3
                elif step_hp == 2:
                    reward += self.pen_hp2
                else:
                    if not self._death_penalized:
                        reward += self.pen_death
                        self._death_penalized = True
        self._prev_hp = max(0, cur_hp)

        # 4. Бонус за переход фазы (не начисляется, если фаза пропущена без боя < 20 HP, напр. секретный скип Лука)
        # и заморозка таймера анти-АФК на +3.5с (на время неуязвимой анимации выхода следующей фазы)
        if is_phase_change:
            self._last_damage_timer = max(self._last_damage_timer, cur_timer + 3.5)
            if self._phase_boss_dmg_acc >= 20.0:
                if self._prev_hp >= 3:
                    reward += self.phase_bonus_hp3
                elif self._prev_hp == 2:
                    reward += self.phase_bonus_hp2
                else:
                    reward += self.phase_bonus_hp1
            self._phase_boss_dmg_acc = 0.0

        # 5. Бонус за успешное парирование (+0.20)
        parries = int(telemetry.get("parries", 0))
        if parries > 0:
            reward += parries * self.parry_bonus

        # 6. Завершение эпизода (победа или смерть)
        done = bool(telemetry.get("episode_done", False))
        won = bool(telemetry.get("episode_won", False))
        if done:
            if won:
                reward += self.win_bonus
            elif not self._death_penalized:
                # На случай мгновенной смерти (падение в пропасть и т.д.)
                reward += self.pen_death
                self._death_penalized = True
        else:
            # 7. Анти-АФК штраф (включается через 8 без урона — блокирует 12-секундный скип Лука в углу)
            if cur_timer >= 4.5 and (cur_timer - self._last_damage_timer) >= 8.0:
                if self._anti_afk_penalty_acc > self.anti_afk_max_penalty:
                    step_pen = max(-0.004, self.anti_afk_max_penalty - self._anti_afk_penalty_acc)
                    reward += step_pen
                    self._anti_afk_penalty_acc += step_pen
            if 4.5 <= cur_timer <= 75.0:
                reward += self.survival_bonus
            reward += self.time_pen_value

        self._episode_reward += reward
        return float(reward)


if __name__ == "__main__":
    print("=" * 60)
    print("SMOKE-ТЕСТ: training/rewards.py")
    print("=" * 60)

    rc = RewardCalculator("config.yaml", winrate_window=10)

    # 1. Фаза изучения (winrate = 0%): штраф за время должен быть 0.0
    r_idle = rc.compute({"hero_hp": 3, "boss_damage": 0.0})
    assert r_idle == 0.0, f"При winrate < 50% штраф за время должен быть 0, получено {r_idle}"

    # 2. Урон по боссу (25 HP) + парирование (1) + переход фазы (на следующем тике)
    r_dmg_step = rc.compute({"hero_hp": 3, "boss_damage": 25.0, "parries": 1, "phase_change": False})
    r_pt_step = rc.compute({"hero_hp": 3, "boss_damage": 0.0, "parries": 0, "phase_change": True})
    r_combat = r_dmg_step + r_pt_step
    expected = 25.0 * rc.boss_dmg_scale + rc.parry_bonus + rc.phase_bonus_hp3
    assert abs(r_combat - expected) < 1e-6, f"Ожидалось {expected}, получено {r_combat}"

    # 3. Прогрессивный штраф за потерю HP: 3 -> 2 (-3.0), 2 -> 1 (-5.0)
    r_hit1 = rc.compute({"hero_hp": 2, "damage_taken": 1})
    assert abs(r_hit1 - rc.pen_hp3) < 1e-6
    r_hit2 = rc.compute({"hero_hp": 1, "damage_taken": 1})
    assert abs(r_hit2 - rc.pen_hp2) < 1e-6

    # 4. Двухфазный штраф за время при winrate >= 50%
    for _ in range(6):
        rc.record_episode_result(True)
    for _ in range(4):
        rc.record_episode_result(False)
    assert rc.winrate == 0.6
    rc.reset()
    r_fast = rc.compute({"hero_hp": 3})
    assert abs(r_fast - rc.time_pen_value) < 1e-6, f"При winrate >= 50% ожидался штраф времени, получено {r_fast}"

    # 5. Расширенная проверка: унификация штрафов за HP, единый бонус смены фазы +0.80, фильтр скипа и анти-АФК (8.0с)
    rc.reset()
    r_u1 = rc.compute({"boss_damage": 0.0, "hero_hp": 2, "phase": 1, "timer": 3.0})
    r_u2 = rc.compute({"boss_damage": 0.0, "hero_hp": 1, "phase": 1, "timer": 5.0})
    assert abs(r_u1 - rc.pen_hp3) < 1e-6 and abs(r_u2 - rc.pen_hp3) < 1e-6, f"Штрафы за HP не унифицированы: {r_u1}, {r_u2}"
    r_skip_tick = rc.compute({"boss_damage": 500.0, "hero_hp": 1, "phase": 1, "phase_change": False, "timer": 6.0})
    r_skip_pt = rc.compute({"boss_damage": 0.0, "hero_hp": 1, "phase": 2, "phase_change": True, "timer": 6.5})
    assert abs(r_skip_tick + r_skip_pt) < 1e-6, f"Скип фазы на 500 HP с задержкой 0.5с должен давать 0.0, получено: {r_skip_tick + r_skip_pt}"
    rc.compute({"boss_damage": 25.0, "hero_hp": 1, "phase": 2, "timer": 7.0})
    r_pt = rc.compute({"boss_damage": 0.0, "hero_hp": 1, "phase": 3, "phase_change": True, "timer": 8.0})
    assert abs(r_pt - 0.80) < 1e-6, f"После >= 20 HP урона бонус смены фазы должен быть 0.80, получено: {r_pt}"
    assert rc.is_stagnant(8.0 + 3.5 + 17.9, timeout_sec=18.0) is False, "Пауза +3.5с после смены фазы нарушена"
    assert rc.is_stagnant(8.0 + 3.5 + 18.1, timeout_sec=18.0) is True, "is_stagnant не сработал после 18с без урона"
    r_die = rc.compute({"boss_damage": 0.0, "hero_hp": 0, "phase": 2, "episode_done": True, "timer": 28.0})
    assert abs(r_die - rc.pen_death) < 1e-6, f"Ожидался штраф за смерть {rc.pen_death}, получено {r_die}"

    print(f"Боевой тик: +{r_combat:.2f} | Потеря HP (3->2->1): {r_hit1:.1f}, {r_hit2:.1f} | Time penalty (60% WR): {r_fast:.3f}")
    print("РАСШИРЕННЫЙ МОДУЛЬНЫЙ ТЕСТ REWARDS ПРОЙДЕН УСПЕШНО!")
