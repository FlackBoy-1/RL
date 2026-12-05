"""
env/actuator.py — Контроллер факторизованных действий (Multi-Discrete Actuator).
Поддерживает:
- GroundBossHead: [horizontal(3), vertical(3), jump_parry(2), special(4)]
- PlaneHead:      [horizontal(3), vertical(3), special(3)]
- Selective Sticky Actions (6% только по горизонтали в режиме TRAIN).
- Двойной вывод: словарь для C#-мода (TRAIN) и виртуальный геймпад Xbox 360 vgamepad (EVAL).
"""

import random
from typing import Optional, Sequence

try:
    import vgamepad as vg
except ImportError:
    vg = None


class Actuator:
    """Транслятор выходов нейросети в игровые команды (TRAIN / EVAL)."""

    def __init__(self, mode: str = "train", sticky_prob: float = 0.06, seed: Optional[int] = None):
        self.mode = mode.lower().strip()
        if self.mode not in ("train", "eval"):
            raise ValueError(f"Неизвестный режим Actuator: {mode}")

        # Sticky Actions применяются строго в TRAIN и только на горизонтальную ось
        self.sticky_prob = float(sticky_prob) if self.mode == "train" else 0.0
        self._rng = random.Random(seed)
        self._last_horizontal: int = 0
        self._gamepad = None

        if self.mode == "eval":
            self._init_vgamepad()

    def _init_vgamepad(self) -> None:
        if vg is None:
            raise RuntimeError("Пакет vgamepad не установлен (нужен для режима EVAL).")
        self._gamepad = vg.VX360Gamepad()

    def reset(self) -> None:
        """Сброс состояния залипания и отпускание всех кнопок."""
        self._last_horizontal = 0
        if self._gamepad is not None:
            self._gamepad.reset()
            self._gamepad.update()

    def step(self, action: Sequence[int], level_mode: str = "Level") -> dict[str, int]:
        """
        Преобразует вектор индексов нейросети в словарь команд для C#-мода (и vgamepad в EVAL).
        - Для наземного босса ('Level'): action = [horiz, vert, jump, special]
        - Для самолетика ('Plane'):      action = [horiz, vert, special]
        """
        is_plane = level_mode.lower() == "plane"

        raw_h = int(action[0]) if len(action) > 0 else 0
        raw_v = int(action[1]) if len(action) > 1 else 0

        # Selective Sticky Actions (6% только на горизонтальную ось)
        if self.sticky_prob > 0.0 and self._rng.random() < self.sticky_prob:
            horiz = self._last_horizontal
        else:
            horiz = max(0, min(2, raw_h))
            self._last_horizontal = horiz

        vert = max(0, min(2, raw_v))

        if is_plane:
            # PlaneHead: [horiz(3), vert(3), special(3: 0=None, 1=Shrink, 2=EX/Super)]
            raw_spec = int(action[2]) if len(action) > 2 else 0
            jump = 0
            # В C#-моде: special=1 это Dash/Shrink, special=3 это EX/Super
            special = 1 if raw_spec == 1 else (3 if raw_spec == 2 else 0)
        else:
            # GroundBossHead: [horiz(3), vert(3), jump(2), special(4: 0=None, 1=Dash, 2=Lock, 3=EX)]
            jump = 1 if (len(action) > 2 and int(action[2]) > 0) else 0
            special = max(0, min(3, int(action[3]))) if len(action) > 3 else 0

        cmd = {
            "horizontal": horiz,
            "vertical": vert,
            "jump_parry": jump,
            "special": special,
        }

        if self.mode == "eval" and self._gamepad is not None:
            self._apply_vgamepad(cmd)

        return cmd
    def _apply_vgamepad(self, cmd: dict[str, int]) -> None:
        """Эмуляция реального геймпада Xbox 360 для честного прогона EVAL."""
        gp = self._gamepad
        gp.reset()

        # Always-on Fire (X на раскладке Cuphead Xbox)
        gp.press_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_X)

        # Крестовина / стик движения
        if cmd["horizontal"] == 1:
            gp.press_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_LEFT)
        elif cmd["horizontal"] == 2:
            gp.press_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_RIGHT)

        if cmd["vertical"] == 1:
            gp.press_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_UP)
        elif cmd["vertical"] == 2:
            gp.press_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_DPAD_DOWN)

        # Прыжок (A)
        if cmd["jump_parry"] == 1:
            gp.press_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_A)

        # Спецдействия: 1=Dash (Y), 2=Lock (RB), 3=EX/Super (B)
        if cmd["special"] == 1:
            gp.press_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_Y)
        elif cmd["special"] == 2:
            gp.press_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_RIGHT_SHOULDER)
        elif cmd["special"] == 3:
            gp.press_button(button=vg.XUSB_BUTTON.XUSB_GAMEPAD_B)

        gp.update()

    def close(self) -> None:
        if self._gamepad is not None:
            try:
                self._gamepad.reset()
                self._gamepad.update()
                del self._gamepad
            except Exception:
                pass
            self._gamepad = None


if __name__ == "__main__":
    print("=" * 60)
    print("SMOKE-ТЕСТ: env/actuator.py")
    print("=" * 60)

    # 1. Проверка GroundBossHead (детерминированный режим без sticky для проверки маппинга)
    act_det = Actuator(mode="train", sticky_prob=0.0)
    cmd = act_det.step([2, 1, 1, 3], level_mode="Level")
    assert cmd == {"horizontal": 2, "vertical": 1, "jump_parry": 1, "special": 3}

    # 2. Проверка PlaneHead (Shrink -> special=1, EX/Super -> special=3)
    cmd_shrink = act_det.step([1, 2, 1], level_mode="Plane")
    assert cmd_shrink == {"horizontal": 1, "vertical": 2, "jump_parry": 0, "special": 1}
    cmd_ex = act_det.step([0, 0, 2], level_mode="Plane")
    assert cmd_ex == {"horizontal": 0, "vertical": 0, "jump_parry": 0, "special": 3}

    # 3. Проверка Selective Sticky Actions (sticky только на horizontal, jump всегда точный)
    act_sticky = Actuator(mode="train", sticky_prob=0.5, seed=42)
    prev_h = 2
    act_sticky.step([prev_h, 0, 0, 0], level_mode="Level")
    sticky_hits = 0
    for i in range(200):
        target_h = 1 if (i % 2 == 0) else 2
        res = act_sticky.step([target_h, 0, 1, 0], level_mode="Level")
        assert res["jump_parry"] == 1, "Прыжок не должен залипать!"
        if res["horizontal"] != target_h and res["horizontal"] == prev_h:
            sticky_hits += 1
        prev_h = res["horizontal"]
    assert 60 <= sticky_hits <= 140, f"Неожиданная частота sticky: {sticky_hits}/200"

    act_sticky.close()
    print(f"Маппинг GroundBoss/Plane: OK | Частота Sticky по горизонтали (50% тест): {sticky_hits}/200")
    print("SMOKE-ТЕСТ ПРОЙДЕН УСПЕШНО!")
