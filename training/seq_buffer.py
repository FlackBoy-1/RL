"""
training/seq_buffer.py — Сжатый кольцевой буфер последовательностей (SequenceReplayBuffer).
Особенности:
- Хранит каждый уникальный кадр (144, 256, 3) в сжатом JPEG-виде через simplejpeg (~10 КБ вместо 110 КБ).
- Собирает стек из 4 последовательных кадров по индексам без дублирования в памяти.
- Нарезает непрерывные последовательности длиной 24 шага (8 Burn-in + 16 Train) без пересечения границ эпизодов.
- Поддерживает запрет расширения (allow_growth=False) по команде RAM Guard и считает точный compression_ratio.
"""

from concurrent.futures import ThreadPoolExecutor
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
        self._phase_ids = np.ones(self.capacity, dtype=np.uint8)

        self._ptr: int = 0
        self._size: int = 0
        self.total_added: int = 0
        self._current_episode_id: int = 0
        self._total_compressed_bytes: int = 0
        self.allow_growth: bool = True
        self._decode_pool = ThreadPoolExecutor(max_workers=6, thread_name_prefix="JpegDecode")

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
        phase_id: int = 1,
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
            self._phase_ids[idx] = max(1, min(3, int(phase_id)))

            if done:
                self._current_episode_id += 1

            self.total_added += 1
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

        # Защита от пересечения головы кольцевого буфера (места перезаписи) при любом кольцевом режиме
        if self._size == self.capacity or not self.allow_growth:
            for offset in range(-self.stack_size, total_span):
                pos = (start_idx + offset) % self._size
                if pos == self._ptr:
                    return False

        ep_first = self._episode_ids[start_idx]
        if ep_first < 0:
            return False

        # Проверяем принадлежность к одному эпизоду строго внутри самой последовательности [0 .. seq_len - 1].
        # Шаг с offset == seq_len (next_obs для последнего перехода) может относиться уже к следующему эпизоду,
        # если последний переход (offset == seq_len - 1) завершился смертью/победой (done == True) — в sample() он корректно дублируется.
        for offset in range(1, self.seq_len):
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

            combat_by_phase: dict[int, list[int]] = {1: [], 2: [], 3: []}
            any_starts: list[int] = []
            max_tries = batch_size * 250

            is_ring = (self._size == self.capacity) or (not self.allow_growth)
            max_cand = self._size if is_ring else (self._size - self.seq_len - 1)
            min_cand = 0 if is_ring else self.stack_size
            for _ in range(max_tries):
                cand = int(self._rng.integers(min_cand, max_cand))
                if not self._is_valid_start(cand):
                    continue
                any_starts.append(cand)

                age_steps = (self._ptr - cand) % self._size
                freshness_prob = max(0.15, 1.0 - (age_steps / max(1.0, float(self._size))) * 0.85)
                if float(self._rng.random()) > freshness_prob:
                    continue

                seg_abs_rew = 0.0
                has_terminal = False
                max_ph = 1
                for off in range(self.seq_len):
                    p_off = (cand + off) % self._size
                    seg_abs_rew += abs(float(self._rewards[p_off]))
                    if self._dones[p_off]:
                        has_terminal = True
                    ph_v = int(self._phase_ids[p_off])
                    if ph_v > max_ph:
                        max_ph = ph_v
                if seg_abs_rew > 0.5 or has_terminal:
                    combat_by_phase[min(3, max_ph)].append(cand)
                if (
                    sum(len(v) for v in combat_by_phase.values()) >= batch_size
                    and len(any_starts) >= batch_size
                ):
                    break

            if not any_starts:
                raise RuntimeError("Не удалось найти непрерывную последовательность без разрыва эпизода.")

            # Стратифицированная боевая половина батча по достигнутым фазам (защита от катастрофического забывания Фазы 1)
            target_combat = batch_size // 2
            chosen_combat: list[int] = []
            active_phases = [ph for ph in (3, 2, 1) if combat_by_phase[ph]]
            if active_phases:
                idx_rr = 0
                while len(chosen_combat) < target_combat:
                    ph_k = active_phases[idx_rr % len(active_phases)]
                    if combat_by_phase[ph_k]:
                        chosen_combat.append(combat_by_phase[ph_k].pop(0))
                    else:
                        active_phases = [ph for ph in active_phases if combat_by_phase[ph]]
                        if not active_phases:
                            break
                    idx_rr += 1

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
            hud_snap = {idx: self._hud[idx].copy() for idx in needed_indices}
            act_snap = {idx: self._actions[idx].copy() for idx in needed_indices}
            rew_snap = {idx: float(self._rewards[idx]) for idx in needed_indices}
            done_snap = {idx: bool(self._dones[idx]) for idx in needed_indices}
            ep_snap = {idx: int(self._episode_ids[idx]) for idx in needed_indices}
            phase_snap = {idx: int(self._phase_ids[idx]) for idx in needed_indices}
            buf_size = self._size
        # Параллельное декодирование уникальных JPEG на 6 потоках (libjpeg-turbo отпускает GIL)
        snap_items = list(jpeg_snapshot.items())
        decoded_list = list(self._decode_pool.map(lambda kv: np.transpose(self._decode_jpeg(kv[1]), (2, 0, 1)), snap_items))
        decoded_chw: dict[int, np.ndarray] = {kv[0]: chw for kv, chw in zip(snap_items, decoded_list)}

        t_len = self.seq_len
        total_seq_frames = t_len + self.stack_size  # T + 4 уникальных кадра на последовательность (42.5 МБ вместо 283 МБ)
        raw_seq_out = np.empty((batch_size, total_seq_frames, 3, 144, 256), dtype=np.uint8)
        hud_out = np.empty((batch_size, t_len, 3), dtype=np.float32)
        next_hud_out = np.empty((batch_size, t_len, 3), dtype=np.float32)
        act_out = np.empty((batch_size, t_len, 4), dtype=np.int64)
        rew_out = np.empty((batch_size, t_len, 1), dtype=np.float32)
        done_out = np.empty((batch_size, t_len, 1), dtype=np.float32)
        phase_out = np.ones((batch_size, t_len, 1), dtype=np.int64)

        for b_idx, start_idx in enumerate(valid_starts):
            ep_id = ep_snap[start_idx]
            # Находим самый ранний кадр текущего эпизода среди [start_idx - 3 .. start_idx], чтобы не брать кадры из будущего
            earliest_ep_chw = decoded_chw[start_idx]
            for back_off in range(-self.stack_size + 1, 1):
                bp = (start_idx + back_off) % buf_size
                if ep_snap.get(bp, -1) == ep_id and bp in decoded_chw:
                    earliest_ep_chw = decoded_chw[bp]
                    break

            last_valid_chw = earliest_ep_chw
            for seq_i, offset in enumerate(range(-self.stack_size + 1, t_len + 1)):
                p = (start_idx + offset) % buf_size
                if ep_snap.get(p, -1) == ep_id and p in decoded_chw:
                    prev_p = (p - 1) % buf_size
                    if offset == t_len and done_snap.get(prev_p, False):
                        pass
                    else:
                        last_valid_chw = decoded_chw[p]
                raw_seq_out[b_idx, seq_i] = last_valid_chw

            for t in range(t_len):
                cur_pos = (start_idx + t) % buf_size
                nxt_pos = (start_idx + t + 1) % buf_size
                hud_out[b_idx, t] = hud_snap[cur_pos]
                next_hud_out[b_idx, t] = hud_snap[nxt_pos] if not done_snap[cur_pos] else hud_snap[cur_pos]
                act_out[b_idx, t] = act_snap[cur_pos]
                rew_out[b_idx, t, 0] = rew_snap[cur_pos]
                done_out[b_idx, t, 0] = 1.0 if done_snap[cur_pos] else 0.0
                phase_out[b_idx, t, 0] = phase_snap[cur_pos]

        return {
            "raw_seq_frames": raw_seq_out,
            "hud": hud_out,
            "next_hud": next_hud_out,
            "actions": act_out,
            "rewards": rew_out,
            "dones": done_out,
            "phase_ids": phase_out,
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

    assert batch["raw_seq_frames"].shape == (8, 28, 3, 144, 256) and batch["raw_seq_frames"].dtype == np.uint8
    assert batch["hud"].shape == (8, 24, 3)
    assert batch["actions"].shape == (8, 24, 4)
    assert batch["rewards"].shape == (8, 24, 1)
    assert batch["dones"].shape == (8, 24, 1)
    # Внутри последовательности dones[0..22] должны быть 0 (нет разрыва эпизода)
    assert batch["dones"][:, :-1, 0].sum() == 0.0, "Обнаружен разрыв эпизода внутри последовательности!"

    print(f"Сэмплирование батча (8 x 24 шагов = 192 шага): {dt_ms:.2f} мс | Форма raw_seq_frames: {batch['raw_seq_frames'].shape}")
    print("SMOKE-ТЕСТ ПРОЙДЕН УСПЕШНО!")
