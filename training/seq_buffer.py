"""
training/seq_buffer.py — Сжатый кольцевой буфер последовательностей v2.0 (SequenceReplayBuffer).
Особенности:
- Хранит каждый уникальный кадр (144, 256, 3) в сжатом JPEG-виде через simplejpeg (~10 КБ вместо 110 КБ).
- Выдаёт последовательности длиной sample_span = seq_len + n_step (42 + 12 = 54 шага) для честного 12-шагового горизонта.
- Возвращает prev_actions для Action Delay Conditioning в VisionCore GRU.
"""

from concurrent.futures import ThreadPoolExecutor
import threading
import time
from typing import Optional, Sequence

import numpy as np
import simplejpeg


class SequenceReplayBuffer:
    """Кольцевой буфер эпизодов со сжатием кадров JPEG на лету."""

    RAW_FRAME_BYTES = 256 * 144 * 3  # 110 592 байт на 1 кадр

    def __init__(
        self,
        capacity: int = 80_000,
        seq_len: int = 42,
        n_step: int = 12,
        stack_size: int = 4,
        jpeg_quality: int = 85,
        seed: Optional[int] = None,
    ):
        self.capacity = int(capacity)
        self.seq_len = int(seq_len)
        self.n_step = max(1, int(n_step))
        self.sample_span = self.seq_len + self.n_step
        self.stack_size = int(stack_size)
        self.jpeg_quality = int(jpeg_quality)

        self._rng = np.random.default_rng(seed)
        self._lock = threading.Lock()

        self._jpeg_frames: list[Optional[bytes]] = [None] * self.capacity
        self._jpeg_sizes: np.ndarray = np.zeros(self.capacity, dtype=np.int32)

        self._hud = np.zeros((self.capacity, 3), dtype=np.float32)
        self._actions = np.zeros((self.capacity, 4), dtype=np.int64)
        self._rewards = np.zeros((self.capacity, 1), dtype=np.float32).squeeze(-1)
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
        self._cur_ep_indices: list[int] = []
        self._mastered_phases: set[int] = set()

    def set_mastered_phases(self, phases: Sequence[int]) -> None:
        """Обновляет множество уже освоенных фаз, исключаемых из приоритетного подмешивания."""
        with self._lock:
            self._mastered_phases = {int(p) for p in phases}

    def _encode_jpeg(self, rgb_frame: np.ndarray) -> bytes:
        arr = np.ascontiguousarray(rgb_frame, dtype=np.uint8)
        return simplejpeg.encode_jpeg(arr, quality=self.jpeg_quality, colorspace="RGB")

    @staticmethod
    def _decode_jpeg(jpeg_bytes: bytes) -> np.ndarray:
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
            if not self.allow_growth and self._size > self.sample_span + self.stack_size:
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
            self._episode_ids[idx] = self._current_episode_id
            safe_phase = max(1, min(3, int(phase_id) if phase_id is not None else 1))
            self._phase_ids[idx] = safe_phase

            self._cur_ep_indices.append(idx)

            self.total_added += 1
            if self.allow_growth or self._size <= self.sample_span + self.stack_size:
                self._ptr = (self._ptr + 1) % self.capacity
                self._size = min(self._size + 1, self.capacity)
            else:
                self._ptr = (self._ptr + 1) % max(1, self._size)

            if done:
                if truncated:
                    ep_indices = self._cur_ep_indices
                    keep_tail = max(64, self.sample_span + self.stack_size + 4)
                    if len(ep_indices) > keep_tail and self._size < self.capacity:
                        drop_n = len(ep_indices) - keep_tail
                        first_pos = ep_indices[0]
                        tail_slice = ep_indices[-keep_tail:]
                        freed_bytes = sum(int(self._jpeg_sizes[b_i]) for b_i in ep_indices[:-keep_tail])
                        kept_jpegs = [self._jpeg_frames[b_i] for b_i in tail_slice]
                        kept_sizes = [int(self._jpeg_sizes[b_i]) for b_i in tail_slice]
                        kept_hud = [self._hud[b_i].copy() for b_i in tail_slice]
                        kept_act = [self._actions[b_i].copy() for b_i in tail_slice]
                        kept_rew = [float(self._rewards[b_i]) for b_i in tail_slice]
                        kept_done = [bool(self._dones[b_i]) for b_i in tail_slice]
                        kept_ph = [int(self._phase_ids[b_i]) for b_i in tail_slice]
                        for k_i in range(keep_tail):
                            dst = (first_pos + k_i) % self.capacity
                            self._jpeg_frames[dst] = kept_jpegs[k_i]
                            self._jpeg_sizes[dst] = kept_sizes[k_i]
                            self._hud[dst] = kept_hud[k_i]
                            self._actions[dst] = kept_act[k_i]
                            self._rewards[dst] = kept_rew[k_i]
                            self._dones[dst] = kept_done[k_i]
                            self._episode_ids[dst] = self._current_episode_id
                            self._phase_ids[dst] = kept_ph[k_i]

                        for clr_i in range(keep_tail, len(ep_indices)):
                            clr_pos = (first_pos + clr_i) % self.capacity
                            self._jpeg_frames[clr_pos] = None
                            self._jpeg_sizes[clr_pos] = 0
                            self._episode_ids[clr_pos] = -1

                        self._ptr = (first_pos + keep_tail) % self.capacity
                        self._size = max(0, self._size - drop_n)
                        self._total_compressed_bytes = max(0, self._total_compressed_bytes - freed_bytes)
                self._cur_ep_indices = []
                self._current_episode_id += 1

    def __len__(self) -> int:
        return self._size

    def get_phase_step_counts(self) -> dict[int, int]:
        """Возвращает текущее число шагов каждой фазы (1, 2, 3) в активной части буфера."""
        with self._lock:
            if self._size <= 0:
                return {1: 0, 2: 0, 3: 0}
            active_ph = self._phase_ids[: self._size]
            return {
                1: int((active_ph == 1).sum()),
                2: int((active_ph == 2).sum()),
                3: int((active_ph == 3).sum()),
            }

    @property
    def ram_stats(self) -> dict[str, float]:
        """Возвращает реальный расход RAM в МБ и коэффициент сжатия против сырых 4-кадровых стеков."""
        with self._lock:
            compressed_mb = self._total_compressed_bytes / (1024.0 * 1024.0)
            raw_stacked_mb = (self._size * self.RAW_FRAME_BYTES * self.stack_size) / (1024.0 * 1024.0)
            ratio = raw_stacked_mb / max(compressed_mb, 1e-6) if self._size > 0 else 0.0
            return {
                "size": float(self._size),
                "compressed_mb": round(compressed_mb, 2),
                "raw_equivalent_mb": round(raw_stacked_mb, 2),
                "compression_ratio": round(ratio, 1),
            }

    def _is_valid_start(self, start_idx: int) -> bool:
        """Проверяет, что отрезок [start_idx .. start_idx + sample_span - 1] лежит внутри одного эпизода."""
        t_span = self.sample_span
        total_span = t_span + 1
        if self._size < total_span + self.stack_size:
            return False

        if self._size == self.capacity or not self.allow_growth:
            for offset in range(-self.stack_size, total_span):
                pos = (start_idx + offset) % self._size
                if pos == self._ptr:
                    return False

        ep_first = self._episode_ids[start_idx]
        if ep_first < 0:
            return False

        for offset in range(1, t_span):
            pos = (start_idx + offset) % self._size
            if self._episode_ids[pos] != ep_first:
                return False
            prev_pos = (start_idx + offset - 1) % self._size
            if self._dones[prev_pos]:
                return False

        return True
    def sample(self, batch_size: int = 11) -> dict[str, np.ndarray]:
        """Сэмплирует батч непрерывных последовательностей формы (B, T_span, ...), где T_span = seq_len + n_step."""
        batch_size = int(batch_size)
        valid_starts: list[int] = []
        t_len = self.sample_span

        with self._lock:
            if self._size < t_len + self.stack_size + 2:
                raise RuntimeError(f"Недостаточно шагов в буфере для сэмплирования: {self._size}")

            active_ph = self._phase_ids[: self._size]
            rare_phases = {
                p
                for p in (1, 2, 3)
                if p not in self._mastered_phases
                and 0.01 <= (float((active_ph == p).sum()) / max(1.0, float(self._size))) < 0.25
            }
            rare_starts: list[tuple[float, int]] = []
            combat_starts: list[int] = []
            any_starts: list[int] = []
            max_tries = batch_size * 220

            is_ring = (self._size == self.capacity) or (not self.allow_growth)
            max_cand = self._size if is_ring else (self._size - t_len - 1)
            min_cand = 0 if is_ring else self.stack_size
            for _ in range(max_tries):
                cand = int(self._rng.integers(min_cand, max_cand))
                if not self._is_valid_start(cand):
                    continue
                end_pos = cand + t_len
                if end_pos <= self._size:
                    seg_rew = self._rewards[cand:end_pos]
                    seg_abs_rew = float(np.abs(seg_rew).sum())
                    has_terminal = bool(self._dones[cand:end_pos].any())
                    seg_ph = self._phase_ids[cand:end_pos]
                else:
                    idxs = (np.arange(t_len) + cand) % self._size
                    seg_rew = self._rewards[idxs]
                    seg_abs_rew = float(np.abs(seg_rew).sum())
                    has_terminal = bool(self._dones[idxs].any())
                    seg_ph = self._phase_ids[idxs]

                any_starts.append(cand)

                age_steps = (self._ptr - cand) % self._size
                freshness_prob = max(0.15, 1.0 - (age_steps / max(1.0, float(self._size))) * 0.85)
                if float(self._rng.random()) > freshness_prob:
                    continue
                if rare_phases:
                    matched_rps = [rp for rp in rare_phases if int((seg_ph == rp).sum()) >= 10]
                    if matched_rps:
                        rare_mask = np.isin(seg_ph, matched_rps)
                        rare_rew = float(seg_rew[rare_mask].sum())
                        rare_starts.append((rare_rew, cand))
                if seg_abs_rew > 0.05 or has_terminal:
                    combat_starts.append(cand)
                if (
                    len(combat_starts) >= batch_size
                    and len(any_starts) >= batch_size
                    and (not rare_phases or len(rare_starts) >= 10)
                ):
                    break

            if not any_starts:
                raise RuntimeError("Не удалось найти непрерывную последовательность без разрыва эпизода.")

            if batch_size >= 6 and rare_starts:
                rare_starts.sort(key=lambda x: x[0], reverse=True)
                ranked_rare = [c for _, c in rare_starts]
                valid_starts.append(ranked_rare[0])
                if len(ranked_rare) > 1:
                    pick = int(self._rng.integers(1, len(ranked_rare)))
                    valid_starts.append(ranked_rare[pick])

            target_combat = max(2, batch_size // 2)
            chosen_combat = [c for c in combat_starts if c not in valid_starts][:target_combat]
            valid_starts.extend(chosen_combat)

            valid_set = set(valid_starts)
            for c in any_starts:
                if len(valid_starts) >= batch_size:
                    break
                if c not in valid_set:
                    valid_starts.append(c)
                    valid_set.add(c)
            while len(valid_starts) < batch_size:
                valid_starts.append(any_starts[len(valid_starts) % len(any_starts)])

            ages = [((self._ptr - s) % self._size) for s in valid_starts]
            avg_age_steps = float(sum(ages) / len(ages))
            combat_share_pct = (len(chosen_combat) / max(1, len(valid_starts))) * 100.0

            needed_indices: set[int] = set()
            for s in valid_starts:
                for step in range(-self.stack_size + 1, t_len + 1):
                    needed_indices.add((s + step) % self._size)

            jpeg_snapshot = {idx: self._jpeg_frames[idx] for idx in needed_indices}
            hud_snap = {idx: self._hud[idx].copy() for idx in needed_indices}
            act_snap = {idx: self._actions[idx].copy() for idx in needed_indices}
            rew_snap = {idx: float(self._rewards[idx]) for idx in needed_indices}
            done_snap = {idx: bool(self._dones[idx]) for idx in needed_indices}
            ep_snap = {idx: int(self._episode_ids[idx]) for idx in needed_indices}
            phase_snap = {idx: int(self._phase_ids[idx]) for idx in needed_indices}
            buf_size = self._size
        snap_items = list(jpeg_snapshot.items())
        decoded_list = list(self._decode_pool.map(lambda kv: np.transpose(self._decode_jpeg(kv[1]), (2, 0, 1)), snap_items))
        decoded_chw: dict[int, np.ndarray] = {kv[0]: chw for kv, chw in zip(snap_items, decoded_list)}

        total_seq_frames = t_len + self.stack_size
        raw_seq_out = np.empty((batch_size, total_seq_frames, 3, 144, 256), dtype=np.uint8)
        hud_out = np.empty((batch_size, t_len, 3), dtype=np.float32)
        next_hud_out = np.empty((batch_size, t_len, 3), dtype=np.float32)
        act_out = np.empty((batch_size, t_len, 4), dtype=np.int64)
        prev_act_out = np.zeros((batch_size, t_len, 4), dtype=np.int64)
        rew_out = np.empty((batch_size, t_len, 1), dtype=np.float32)
        done_out = np.empty((batch_size, t_len, 1), dtype=np.float32)
        phase_out = np.ones((batch_size, t_len, 1), dtype=np.int64)

        for b_idx, start_idx in enumerate(valid_starts):
            ep_id = ep_snap[start_idx]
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

            before_start = (start_idx - 1) % buf_size
            if ep_snap.get(before_start, -1) == ep_id and not done_snap.get(before_start, True):
                prev_act_out[b_idx, 0] = act_snap[before_start]

            for t in range(t_len):
                cur_pos = (start_idx + t) % buf_size
                nxt_pos = (start_idx + t + 1) % buf_size
                hud_out[b_idx, t] = hud_snap[cur_pos]
                next_hud_out[b_idx, t] = hud_snap[nxt_pos] if not done_snap[cur_pos] else hud_snap[cur_pos]
                act_out[b_idx, t] = act_snap[cur_pos]
                if t > 0:
                    prev_act_out[b_idx, t] = act_snap[(start_idx + t - 1) % buf_size]
                rew_out[b_idx, t, 0] = rew_snap[cur_pos]
                done_out[b_idx, t, 0] = 1.0 if done_snap[cur_pos] else 0.0
                phase_out[b_idx, t, 0] = phase_snap[cur_pos]

        return {
            "raw_seq_frames": raw_seq_out,
            "hud": hud_out,
            "next_hud": next_hud_out,
            "actions": act_out,
            "prev_actions": prev_act_out,
            "rewards": rew_out,
            "dones": done_out,
            "phase_ids": phase_out,
            "avg_age_steps": np.array(avg_age_steps, dtype=np.float32),
            "combat_share_pct": np.array(combat_share_pct, dtype=np.float32),
        }
if __name__ == "__main__":
    print("=" * 60)
    print("SMOKE-ТЕСТ v2.0: training/seq_buffer.py")
    print("=" * 60)

    buf = SequenceReplayBuffer(capacity=1000, seq_len=24, n_step=6, stack_size=4, jpeg_quality=85, seed=42)

    rng = np.random.default_rng(123)
    base_img = rng.integers(0, 255, size=(144, 256, 3), dtype=np.uint8) // 2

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

    # sample_span = 24 + 6 = 30; raw_seq_frames = 30 + 4 = 34
    assert batch["raw_seq_frames"].shape == (8, 34, 3, 144, 256) and batch["raw_seq_frames"].dtype == np.uint8
    assert batch["hud"].shape == (8, 30, 3)
    assert batch["actions"].shape == (8, 30, 4)
    assert batch["prev_actions"].shape == (8, 30, 4)
    assert batch["rewards"].shape == (8, 30, 1)
    assert batch["dones"].shape == (8, 30, 1)
    assert batch["dones"][:, :-1, 0].sum() == 0.0, "Обнаружен разрыв эпизода внутри последовательности!"
    assert batch["phase_ids"].shape == (8, 30, 1), f"Неверная форма phase_ids: {batch['phase_ids'].shape}"

    size_before_to = len(buf)
    for st in range(160):
        rew = 0.04 if st == 10 else (-2.5 if st == 159 else 0.0)
        buf.add(base_img, np.array([1.0, 0.5, 0.3], dtype=np.float32), [0, 0, 0, 0], rew, done=(st == 159), phase_id=2, truncated=True)
    added_by_to = len(buf) - size_before_to
    assert added_by_to == 64, f"Ожидалась физическая обрезка таймаута до 64 шагов, добавлено {added_by_to}"

    print(f"Сэмплирование батча (8 x 30 шагов): {dt_ms:.2f} мс | Форма raw_seq_frames: {batch['raw_seq_frames'].shape}")
    print("РАСШИРЕННЫЙ МОДУЛЬНЫЙ ТЕСТ SEQ_BUFFER v2.0 ПРОЙДЕН УСПЕШНО!")
