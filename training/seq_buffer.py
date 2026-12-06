"""
training/seq_buffer.py — Сжатый кольцевой буфер последовательностей (SequenceReplayBuffer).
Особенности:
- Хранит каждый уникальный кадр (144, 256, 3) в сжатом JPEG-виде через simplejpeg (~10 КБ вместо 110 КБ).
- Собирает стек из 4 последовательных кадров по индексам без дублирования в памяти.
- Нарезает непрерывные последовательности длиной 24 шага (8 Burn-in + 16 Train) без пересечения границ эпизодов.
- Поддерживает запрет расширения (allow_growth=False) по команде RAM Guard и считает точный compression_ratio.
"""

import threading
import time
from typing import Any, Optional, Sequence

import numpy as np
import simplejpeg


class SequenceReplayBuffer:
    """Кольцевой буфер эпизодов со сжатием кадров JPEG на лету."""

    RAW_FRAME_BYTES = 256 * 144 * 3  # 110 592 байт на 1 кадр

    def __init__(
        self,
        capacity: int = 180_000,
        seq_len: int = 24,
        stack_size: int = 4,
        jpeg_quality: int = 85,
        seed: Optional[int] = None,
    ):
        self.capacity = int(capacity)
        self.seq_len = int(seq_len)
        self.stack_size = int(stack_size)
        self.jpeg_quality = int(jpeg_quality)

        self._rng = np.random.default_rng(seed)
        self._lock = threading.Lock()

        # Хранилище сжатых JPEG-байтов (список байтовых строк переменного размера)
        self._jpeg_frames: list[Optional[bytes]] = [None] * self.capacity
        self._jpeg_sizes: np.ndarray = np.zeros(self.capacity, dtype=np.int32)

        # Компактные числовые массивы для остальных полей перехода
        self._hud = np.zeros((self.capacity, 3), dtype=np.float32)
        self._actions = np.zeros((self.capacity, 4), dtype=np.int64)
        self._rewards = np.zeros(self.capacity, dtype=np.float32)
        self._dones = np.zeros(self.capacity, dtype=np.bool_)
        self._episode_ids = np.full(self.capacity, -1, dtype=np.int64)

        self._ptr: int = 0
        self._size: int = 0
        self._current_episode_id: int = 0
        self._total_compressed_bytes: int = 0
        self.allow_growth: bool = True

    def _encode_jpeg(self, rgb_frame: np.ndarray) -> bytes:
        arr = np.ascontiguousarray(rgb_frame, dtype=np.uint8)
        return simplejpeg.encode_jpeg(arr, quality=self.jpeg_quality, colorspace="RGB")

    @staticmethod
    def _decode_jpeg(jpeg_bytes: bytes) -> np.ndarray:
        # Возвращает (144, 256, 3) uint8 RGB
        return simplejpeg.decode_jpeg(jpeg_bytes, colorspace="RGB")

    def add(
        self,
        latest_rgb: np.ndarray,
        hud: np.ndarray,
        action: Sequence[int],
        reward: float,
        done: bool,
    ) -> None:
        """Добавляет один шаг среды в кольцевой буфер."""
        jpeg_data = self._encode_jpeg(latest_rgb)
        new_len = len(jpeg_data)

        act_arr = np.zeros(4, dtype=np.int64)
        for i in range(min(4, len(action))):
            act_arr[i] = int(action[i])

        with self._lock:
            # Если RAM Guard запретил рост, перезаписываем только внутри уже занятого размера
            if not self.allow_growth and self._size > self.seq_len + self.stack_size:
                idx = self._ptr % self._size
            else:
                idx = self._ptr

            old_len = int(self._jpeg_sizes[idx])
            self._total_compressed_bytes += new_len - old_len

            self._jpeg_frames[idx] = jpeg_data
            self._jpeg_sizes[idx] = new_len
            self._hud[idx] = hud
            self._actions[idx] = act_arr
            self._rewards[idx] = float(reward)
            self._dones[idx] = bool(done)
            self._episode_ids[idx] = self._current_episode_id

            if done:
                self._current_episode_id += 1

            if self.allow_growth or self._size <= self.seq_len + self.stack_size:
                self._ptr = (self._ptr + 1) % self.capacity
                self._size = min(self._size + 1, self.capacity)
            else:
                self._ptr = (self._ptr + 1) % self._size
    def __len__(self) -> int:
        return self._size

    @property
    def ram_stats(self) -> dict[str, float]:
        """Возвращает реальный расход RAM в МБ и коэффициент сжатия против сырых 4-кадровых стеков."""
        with self._lock:
            compressed_mb = self._total_compressed_bytes / (1024.0 * 1024.0)
            # Эквивалент в сырых 4-кадровых стеках (как в стандартных RL буферах без индексации)
            raw_stacked_mb = (self._size * self.RAW_FRAME_BYTES * self.stack_size) / (1024.0 * 1024.0)
            ratio = raw_stacked_mb / max(compressed_mb, 1e-6) if self._size > 0 else 0.0
            return {
                "size": float(self._size),
                "compressed_mb": round(compressed_mb, 2),
                "raw_equivalent_mb": round(raw_stacked_mb, 2),
                "compression_ratio": round(ratio, 1),
            }

    def _is_valid_start(self, start_idx: int) -> bool:
        """Проверяет, что отрезок [start_idx .. start_idx + seq_len] лежит внутри одного эпизода."""
        # Нужен запас stack_size - 1 кадров назад для первого шага и +1 шаг вперёд для next_obs
        total_span = self.seq_len + 1
        if self._size < total_span + self.stack_size:
            return False

        # Защита от пересечения головы кольцевого буфера (места перезаписи)
        if self._size == self.capacity:
            for offset in range(-self.stack_size, total_span):
                pos = (start_idx + offset) % self.capacity
                if pos == self._ptr:
                    return False

        ep_first = self._episode_ids[start_idx]
        if ep_first < 0:
            return False

        # Все шаги последовательности (включая последний next_obs при offset == seq_len) должны быть из одного эпизода
        for offset in range(1, self.seq_len + 1):
            pos = (start_idx + offset) % self._size
            if self._episode_ids[pos] != ep_first:
                return False
            # Внутри последовательности (до последнего перехода) не должно быть преждевременного done
            prev_pos = (start_idx + offset - 1) % self._size
            if self._dones[prev_pos]:
                return False

        return True

    def sample(self, batch_size: int = 16) -> dict[str, np.ndarray]:
        """
        Сэмплирует батч непрерывных последовательностей формы (B, T, ...), где T = seq_len:
        - frames:      (B, T, 12, 144, 256) uint8
        - next_frames: (B, T, 12, 144, 256) uint8
        - hud:         (B, T, 3) float32
        - next_hud:    (B, T, 3) float32
        - actions:     (B, T, 4) int64
        - rewards:     (B, T, 1) float32
        - dones:       (B, T, 1) float32
        """
        batch_size = int(batch_size)
        valid_starts: list[int] = []

        with self._lock:
            if self._size < self.seq_len + self.stack_size + 2:
                raise RuntimeError(f"Недостаточно шагов в буфере для сэмплирования: {self._size}")

            combat_starts: list[int] = []
            any_starts: list[int] = []
            max_tries = batch_size * 80

            for _ in range(max_tries):
                cand = int(self._rng.integers(self.stack_size, self._size - self.seq_len - 1))
                if not self._is_valid_start(cand):
                    continue
                any_starts.append(cand)
                # Проверяем, был ли в этом отрезке позитивный боевой опыт (награда > 0.02)
                seg_rew = 0.0
                for off in range(self.seq_len):
                    seg_rew += float(self._rewards[(cand + off) % self._size])
                if seg_rew > 0.02:
                    combat_starts.append(cand)
                if len(combat_starts) >= batch_size // 2 and len(any_starts) >= batch_size:
                    break

            if not any_starts:
                raise RuntimeError("Не удалось найти непрерывную последовательность без разрыва эпизода.")

            # 50% батча — из удачных боевых отрезков, 50% — из всего буфера
            target_combat = batch_size // 2
            chosen_combat = combat_starts[:target_combat]
            valid_starts.extend(chosen_combat)
            for c in any_starts:
                if len(valid_starts) >= batch_size:
                    break
                valid_starts.append(c)
            while len(valid_starts) < batch_size:
                valid_starts.append(any_starts[len(valid_starts) % len(any_starts)])

            # Считаем средний возраст (насколько шагов назад от текущего _ptr лежат выбранные кадры)
            ages = [((self._ptr - s) % self._size) for s in valid_starts]
            avg_age_steps = float(sum(ages) / len(ages))
            combat_share_pct = (len(chosen_combat) / max(1, len(valid_starts))) * 100.0

            # Копируем ссылки на JPEG-байты и метаданные под блокировкой, декодируем уже без блокировки
            needed_indices: set[int] = set()
            for s in valid_starts:
                for step in range(-self.stack_size + 1, self.seq_len + 1):
                    needed_indices.add((s + step) % self._size)

            jpeg_snapshot = {idx: self._jpeg_frames[idx] for idx in needed_indices}
            hud_snap = self._hud.copy()
            act_snap = self._actions.copy()
            rew_snap = self._rewards.copy()
            done_snap = self._dones.copy()
            ep_snap = self._episode_ids.copy()
            buf_size = self._size
        # Декодируем только уникальные кадры (один кадр может входить сразу в 4 стека)
        decoded_chw: dict[int, np.ndarray] = {}
        for idx, jb in jpeg_snapshot.items():
            rgb = self._decode_jpeg(jb)  # (144, 256, 3)
            decoded_chw[idx] = np.transpose(rgb, (2, 0, 1))  # (3, 144, 256)

        t_len = self.seq_len
        frames_out = np.empty((batch_size, t_len, self.stack_size * 3, 144, 256), dtype=np.uint8)
        next_frames_out = np.empty((batch_size, t_len, self.stack_size * 3, 144, 256), dtype=np.uint8)
        hud_out = np.empty((batch_size, t_len, 3), dtype=np.float32)
        next_hud_out = np.empty((batch_size, t_len, 3), dtype=np.float32)
        act_out = np.empty((batch_size, t_len, 4), dtype=np.int64)
        rew_out = np.empty((batch_size, t_len, 1), dtype=np.float32)
        done_out = np.empty((batch_size, t_len, 1), dtype=np.float32)

        for b_idx, start_idx in enumerate(valid_starts):
            ep_id = ep_snap[start_idx]
            for t in range(t_len):
                cur_pos = (start_idx + t) % buf_size
                nxt_pos = (start_idx + t + 1) % buf_size

                # Собираем стек из 4 кадров (если начало эпизода — дублируем первый кадр эпизода)
                stack_cur = []
                first_valid_chw = decoded_chw[cur_pos]
                for back in range(self.stack_size - 1, -1, -1):
                    p = (cur_pos - back) % buf_size
                    if ep_snap[p] == ep_id and p in decoded_chw:
                        first_valid_chw = decoded_chw[p]
                        stack_cur.append(first_valid_chw)
                    else:
                        stack_cur.append(first_valid_chw)
                frames_out[b_idx, t] = np.concatenate(stack_cur, axis=0)

                # Следующий стек сдвигается на 1 кадр вперёд
                next_chw = decoded_chw[nxt_pos] if (not done_snap[cur_pos] and nxt_pos in decoded_chw) else stack_cur[-1]
                next_stack = stack_cur[1:] + [next_chw]
                next_frames_out[b_idx, t] = np.concatenate(next_stack, axis=0)

                hud_out[b_idx, t] = hud_snap[cur_pos]
                next_hud_out[b_idx, t] = hud_snap[nxt_pos] if not done_snap[cur_pos] else hud_snap[cur_pos]
                act_out[b_idx, t] = act_snap[cur_pos]
                rew_out[b_idx, t, 0] = rew_snap[cur_pos]
                done_out[b_idx, t, 0] = 1.0 if done_snap[cur_pos] else 0.0

        return {
            "frames": frames_out,
            "next_frames": next_frames_out,
            "hud": hud_out,
            "next_hud": next_hud_out,
            "actions": act_out,
            "rewards": rew_out,
            "dones": done_out,
            "avg_age_steps": np.array(avg_age_steps, dtype=np.float32),
            "combat_share_pct": np.array(combat_share_pct, dtype=np.float32),

        }


if __name__ == "__main__":
    print("=" * 60)
    print("SMOKE-ТЕСТ: training/seq_buffer.py")
    print("=" * 60)

    buf = SequenceReplayBuffer(capacity=1000, seq_len=24, stack_size=4, jpeg_quality=85, seed=42)

    # Генерируем 3 эпизода по 60 шагов с реалистичным градиентом/текстурой
    rng = np.random.default_rng(123)
    base_img = rng.integers(0, 255, size=(144, 256, 3), dtype=np.uint8)
    # Сглаживаем, чтобы имитировать реальную картинку игры (а не белый шум)
    base_img = base_img // 2

    for ep in range(3):
        for step in range(60):
            frame = np.roll(base_img, shift=step * 2, axis=1)
            hud = np.array([1.0, 0.2, 1.0], dtype=np.float32)
            done = step == 59
            buf.add(frame, hud, action=[2, 0, 1, 0], reward=0.5, done=done)

    stats = buf.ram_stats
    print(f"Шагов в буфере: {int(stats['size'])} | Сжато: {stats['compressed_mb']} МБ vs Сырые стеки: {stats['raw_equivalent_mb']} МБ (Сжатие: {stats['compression_ratio']}x)")

    t0 = time.perf_counter()
    batch = buf.sample(batch_size=8)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    assert batch["frames"].shape == (8, 24, 12, 144, 256) and batch["frames"].dtype == np.uint8
    assert batch["next_frames"].shape == (8, 24, 12, 144, 256)
    assert batch["hud"].shape == (8, 24, 3)
    assert batch["actions"].shape == (8, 24, 4)
    assert batch["rewards"].shape == (8, 24, 1)
    assert batch["dones"].shape == (8, 24, 1)
    # Внутри последовательности dones[0..22] должны быть 0 (нет разрыва эпизода)
    assert batch["dones"][:, :-1, 0].sum() == 0.0, "Обнаружен разрыв эпизода внутри последовательности!"

    print(f"Сэмплирование батча (8 x 24 шагов = 192 шага): {dt_ms:.2f} мс | Форма frames: {batch['frames'].shape}")
    print("SMOKE-ТЕСТ ПРОЙДЕН УСПЕШНО!")
