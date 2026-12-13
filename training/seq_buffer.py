"""
training/seq_buffer.py — Сжатый кольцевой буфер последовательностей (SequenceReplayBuffer).
Особенности:
- Хранит каждый уникальный кадр (144, 256, 3) в сжатом JPEG-виде через simplejpeg (~10 КБ вместо 110 КБ).
- Собирает стек из 4 последовательных кадров по индексам без дублирования в памяти.
- Нарезает непрерывные последовательности длиной 24 шага (8 Burn-in + 16 Train) без пересечения границ эпизодов.
- Поддерживает запрет расширения (allow_growth=False) по команде RAM Guard и считает точный compression_ratio.
"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import threading
import time
from typing import Any, Optional, Sequence

import numpy as np
import simplejpeg


class SequenceReplayBuffer:
    """Кольцевой буфер эпизодов со сжатием кадров JPEG на лету и раздельными карманами эталонов по фазам."""

    RAW_FRAME_BYTES = 256 * 144 * 3  # 110 592 байт на 1 кадр

    def __init__(
        self,
        capacity: int = 65_000,
        seq_len: int = 36,
        stack_size: int = 4,
        jpeg_quality: int = 85,
        elite_pocket_size: int = 4000,
        elite_min_steps: int = 100,
        seed: Optional[int] = None,
    ):
        self.capacity = int(capacity)
        self.seq_len = int(seq_len)
        self.stack_size = int(stack_size)
        self.jpeg_quality = int(jpeg_quality)
        self.elite_pocket_size = int(elite_pocket_size)
        self.elite_min_steps = int(elite_min_steps)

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
        self._is_timeout_ep = np.zeros(self.capacity, dtype=np.bool_)
        self._episode_ids = np.full(self.capacity, -1, dtype=np.int64)
        self._phase_ids = np.ones(self.capacity, dtype=np.uint8)

        self._ptr: int = 0
        self._size: int = 0
        self.total_added: int = 0
        self._current_episode_id: int = 0
        self._total_compressed_bytes: int = 0
        self.allow_growth: bool = True
        self._decode_pool = ThreadPoolExecutor(max_workers=6, thread_name_prefix="JpegDecode")

        # Независимые защищённые карманы эталонов для Фазы 2 и Фазы 3: элементы [ep_id, start_idx, uses_left]
        self._elite_max_uses: int = 25
        self._elite_bridge_steps: int = 130  # 6.5 сек при 20 Hz: мост от добивания прошлой фазы до старта новой
        self._elite_pockets: dict[int, deque[list[int]]] = {
            2: deque(maxlen=self.elite_pocket_size),
            3: deque(maxlen=self.elite_pocket_size),
        }
        self._phase_dmg_ema: dict[int, float] = {2: 0.0, 3: 0.0}
        self._cur_ep_indices: list[int] = []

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
        truncated: bool = False,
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
            self._total_compressed_bytes = max(0, self._total_compressed_bytes + new_len - old_len)

            self._jpeg_frames[idx] = jpeg_data
            self._jpeg_sizes[idx] = new_len
            self._hud[idx] = hud
            self._actions[idx] = act_arr
            self._rewards[idx] = float(reward)
            self._dones[idx] = bool(done)
            self._is_timeout_ep[idx] = False
            self._episode_ids[idx] = self._current_episode_id
            safe_phase = max(1, min(3, int(phase_id) if phase_id is not None else 1))
            self._phase_ids[idx] = safe_phase

            self._cur_ep_indices.append(idx)

            self.total_added += 1
            if self.allow_growth or self._size <= self.seq_len + self.stack_size:
                self._ptr = (self._ptr + 1) % self.capacity
                self._size = min(self._size + 1, self.capacity)
            else:
                self._ptr = (self._ptr + 1) % max(1, self._size)

            if done:
                if truncated:
                    # Помечаем только "пустую середину" таймаута: оставляем открытыми 50 шагов (2.5 с)
                    # после последнего попадания по боссу и последние 50 шагов с финальным штрафом
                    ep_indices = self._cur_ep_indices
                    last_hit_pos = 0
                    for pos, b_idx in enumerate(ep_indices):
                        if float(self._rewards[b_idx]) > 0.005:
                            last_hit_pos = pos
                    mute_start = min(len(ep_indices), last_hit_pos + 50)
                    mute_end = max(mute_start, len(ep_indices) - 50)
                    for pos in range(mute_start, mute_end):
                        self._is_timeout_ep[ep_indices[pos]] = True
                else:
                    self._register_episode_elites(self._current_episode_id, self._cur_ep_indices)
                self._cur_ep_indices = []
                self._current_episode_id += 1

    def _register_episode_elites(self, ep_id: int, indices: list[int]) -> None:
        """Отбирает качественные отрезки Фазы 2 и Фазы 3 вместе со 130-шаговым мостом перехода (6.5 с)."""
        if len(indices) < self.seq_len + 2:
            return
        for target_ph in (2, 3):
            ph_positions = [pos for pos, buf_idx in enumerate(indices) if int(self._phase_ids[buf_idx]) == target_ph]
            if len(ph_positions) < self.seq_len:
                continue

            # Определяем момент старта активного боя фазы (после анимации спавна нового босса)
            combat_rel = next(
                (i for i, p in enumerate(ph_positions) if float(self._rewards[indices[p]]) > 0.05),
                min(len(ph_positions) - 1, 45),
            )
            # Если в первые 3.5 секунды (70 шагов) активного боя потеряно HP (reward <= -0.6) — эпизод бракуем
            early_window = ph_positions[combat_rel : combat_rel + 70]
            if any(float(self._rewards[indices[p]]) <= -0.6 for p in early_window):
                continue

            # Оцениваем длительность в фазе, потерю HP (по штрафам <= -0.6) и нанесённый урон (по положительным наградам)
            ph_steps = len(ph_positions)
            took_hit = any(float(self._rewards[indices[p]]) <= -0.6 for p in ph_positions)
            ph_dmg_score = sum(max(0.0, float(self._rewards[indices[p]])) for p in ph_positions)

            prev_ema = self._phase_dmg_ema[target_ph]
            if prev_ema <= 0.0:
                self._phase_dmg_ema[target_ph] = ph_dmg_score
            else:
                self._phase_dmg_ema[target_ph] = 0.90 * prev_ema + 0.10 * ph_dmg_score

            is_clean_survival = (ph_steps >= self.elite_min_steps) and (not took_hit)
            is_above_avg_dmg = (ph_dmg_score > 0.05) and (ph_dmg_score >= prev_ema)
            if not (is_clean_survival or is_above_avg_dmg):
                continue

            # Захватываем 130 шагов (6.5 с) до входа в фазу, чтобы связать добивание прошлой фазы со стартом новой
            first_p = max(0, ph_positions[0] - self._elite_bridge_steps)
            last_p = ph_positions[-1]
            step_stride = max(1, self.seq_len // 2)
            for p in range(first_p, max(first_p + 1, last_p - self.seq_len + 2), step_stride):
                if p + self.seq_len <= len(indices):
                    cand_idx = indices[p]
                    if self._is_valid_start(cand_idx):
                        self._elite_pockets[target_ph].append([ep_id, cand_idx, self._elite_max_uses])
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

            # 1. Элитные карманы отключены (v1.6.9): чистое сэмплирование из 80k-буфера без перекоса распределения
            elite_chosen: list[int] = []
            for target_ph in (2, 3):
                pocket = self._elite_pockets[target_ph]
                target_picks = 0

                picked = 0
                attempts = 0
                while pocket and picked < target_picks and attempts < 12:
                    attempts += 1
                    try:
                        plen = len(pocket)
                        if plen == 0:
                            break
                        r_idx = int(self._rng.integers(0, plen))
                        item = pocket[r_idx]
                        ep_id, cand_idx, uses_left = item[0], item[1], item[2]
                        if (
                            uses_left > 0
                            and 0 <= cand_idx < self._size
                            and int(self._episode_ids[cand_idx]) == ep_id
                            and self._is_valid_start(cand_idx)
                        ):
                            if cand_idx not in elite_chosen:
                                elite_chosen.append(cand_idx)
                                picked += 1
                                item[2] -= 1
                                if item[2] <= 0:
                                    if r_idx < plen - 1:
                                        pocket[r_idx] = pocket[-1]
                                    pocket.pop()
                        else:
                            if r_idx < plen - 1:
                                pocket[r_idx] = pocket[-1]
                            pocket.pop()
                    except IndexError:
                        break

            # 2. Собираем свежие боевые и общие старты без искусственного перекоса в пользу сливов Фазы 3
            combat_starts: list[int] = []
            any_starts: list[int] = []
            max_tries = batch_size * 220

            is_ring = (self._size == self.capacity) or (not self.allow_growth)
            max_cand = self._size if is_ring else (self._size - self.seq_len - 1)
            min_cand = 0 if is_ring else self.stack_size
            for _ in range(max_tries):
                cand = int(self._rng.integers(min_cand, max_cand))
                if not self._is_valid_start(cand):
                    continue
                end_pos = cand + self.seq_len
                if end_pos <= self._size:
                    # Исключаем любой отрезок, заходящий в пустую середину таймаута
                    if bool(self._is_timeout_ep[cand:end_pos].any()):
                        continue
                    seg_abs_rew = float(np.abs(self._rewards[cand:end_pos]).sum())
                    has_terminal = bool(self._dones[cand:end_pos].any())
                else:
                    idxs = (np.arange(self.seq_len) + cand) % self._size
                    if bool(self._is_timeout_ep[idxs].any()):
                        continue
                    seg_abs_rew = float(np.abs(self._rewards[idxs]).sum())
                    has_terminal = bool(self._dones[idxs].any())

                any_starts.append(cand)

                age_steps = (self._ptr - cand) % self._size
                freshness_prob = max(0.15, 1.0 - (age_steps / max(1.0, float(self._size))) * 0.85)
                if float(self._rng.random()) > freshness_prob:
                    continue
                if seg_abs_rew > 0.05 or has_terminal:
                    combat_starts.append(cand)
                if len(combat_starts) >= batch_size and len(any_starts) >= batch_size:
                    break

            if not any_starts and not elite_chosen:
                raise RuntimeError("Не удалось найти непрерывную последовательность без разрыва эпизода.")

            valid_starts.extend(elite_chosen)
            target_combat = max(2, (batch_size - len(elite_chosen)) // 2)
            chosen_combat = combat_starts[:target_combat]
            valid_starts.extend(chosen_combat)

            valid_set = set(valid_starts)
            for c in any_starts:
                if len(valid_starts) >= batch_size:
                    break
                if c not in valid_set:
                    valid_starts.append(c)
                    valid_set.add(c)
            fallback_pool = any_starts if any_starts else elite_chosen
            while len(valid_starts) < batch_size:
                valid_starts.append(fallback_pool[len(valid_starts) % len(fallback_pool)])

            # Считаем средний возраст (насколько шагов назад от текущего _ptr лежат выбранные кадры)
            ages = [((self._ptr - s) % self._size) for s in valid_starts]
            avg_age_steps = float(sum(ages) / len(ages))
            combat_share_pct = ((len(elite_chosen) + len(chosen_combat)) / max(1, len(valid_starts))) * 100.0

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
