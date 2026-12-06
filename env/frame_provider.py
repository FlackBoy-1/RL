"""
env/frame_provider.py — Захват кадров 256x144 RGB и формирование скользящего стека (4 кадра).
Поддерживает два контура:
- TRAIN: сверхбыстрое чтение из Unity Shared Memory ('CupheadRL_FrameMem').
- EVAL: честный внешний захват экрана через BetterCam.
"""

from collections import deque
import mmap
import struct
import time
from typing import Optional

import cv2
import numpy as np

try:
    import bettercam
except ImportError:
    bettercam = None


class FrameProvider:
    """Поставщик стека из 4 кадров 256x144 RGB для визуального энкодера."""

    WIDTH = 256
    HEIGHT = 144
    CHANNELS = 3
    FRAME_BYTES = WIDTH * HEIGHT * CHANNELS
    HEADER_BYTES = 8

    def __init__(
        self,
        mode: str = "train",
        stack_size: int = 4,
        shm_name: str = "CupheadRL_FrameMem",
        target_fps: int = 60,
    ):
        self.mode = mode.lower().strip()
        if self.mode not in ("train", "eval"):
            raise ValueError(f"Неизвестный режим FrameProvider: {mode}")

        self.stack_size = int(stack_size)
        self.shm_name = shm_name
        self.target_fps = int(target_fps)

        self._mm: Optional[mmap.mmap] = None
        self._camera = None
        self._last_frame_id: int = -1
        self._stack: deque[np.ndarray] = deque(maxlen=self.stack_size)

        if self.mode == "train":
            self._init_shared_memory()
        else:
            self._init_bettercam()

    def _init_shared_memory(self) -> None:
        self._mm = mmap.mmap(-1, self.HEADER_BYTES + self.FRAME_BYTES, self.shm_name)

    def _init_bettercam(self) -> None:
        if bettercam is None:
            raise RuntimeError("Пакет bettercam не установлен (нужен для режима EVAL).")
        self._camera = bettercam.create(output_color="RGB")
        if self._camera is None:
            raise RuntimeError("Не удалось инициализировать BetterCam DXGI.")
        self._camera.start(target_fps=self.target_fps, video_mode=True)

    def _read_train_frame(self, wait_new: bool = True, timeout: float = 0.5) -> np.ndarray:
        if self._mm is None:
            raise RuntimeError("Shared Memory не инициализирована.")

        deadline = time.perf_counter() + timeout
        while True:
            frame_id = struct.unpack("<i", self._mm[:4])[0]
            if not wait_new or frame_id != self._last_frame_id or time.perf_counter() >= deadline:
                raw = np.frombuffer(
                    self._mm[self.HEADER_BYTES : self.HEADER_BYTES + self.FRAME_BYTES],
                    dtype=np.uint8,
                ).reshape((self.HEIGHT, self.WIDTH, self.CHANNELS))
                frame = np.ascontiguousarray(np.flipud(raw))
                frame_id_after = struct.unpack("<i", self._mm[:4])[0]
                if frame_id_after == frame_id or time.perf_counter() >= deadline:
                    self._last_frame_id = frame_id_after
                    return frame
            time.sleep(0.0005)

    def _read_eval_frame(self) -> np.ndarray:
        if self._camera is None:
            raise RuntimeError("BetterCam не инициализирован.")
        frame = self._camera.get_latest_frame()
        if frame is None:
            return np.zeros((self.HEIGHT, self.WIDTH, self.CHANNELS), dtype=np.uint8)
        if frame.shape[1] != self.WIDTH or frame.shape[0] != self.HEIGHT:
            frame = cv2.resize(frame, (self.WIDTH, self.HEIGHT), interpolation=cv2.INTER_AREA)
        return np.ascontiguousarray(frame, dtype=np.uint8)
    def capture_single_frame(self, wait_new: bool = True) -> np.ndarray:
        """Захват одного свежего кадра формы (144, 256, 3) uint8 RGB."""
        if self.mode == "train":
            return self._read_train_frame(wait_new=wait_new)
        return self._read_eval_frame()

    def reset(self) -> np.ndarray:
        """Сброс стека кадров при старте эпизода (заполняет стек 4 копиями первого кадра)."""
        self._last_frame_id = -1
        first = self.capture_single_frame(wait_new=False)
        self._stack.clear()
        for _ in range(self.stack_size):
            self._stack.append(first)
        return self.get_stacked_obs()

    def step(self, wait_new: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Добавляет новый кадр в скользящее окно. Возвращает (stack_chw, latest_rgb)."""
        frame = self.capture_single_frame(wait_new=wait_new)
        if len(self._stack) == 0:
            for _ in range(self.stack_size):
                self._stack.append(frame)
        else:
            self._stack.append(frame)
        return self.get_stacked_obs(), frame

    def get_stacked_obs(self) -> np.ndarray:
        """Возвращает стек кадров в формате PyTorch CHW: (stack_size * 3, 144, 256) uint8."""
        # Каждый кадр (H, W, 3) -> (3, H, W), затем конкатенация по каналам -> (12, 144, 256)
        chw_list = [np.transpose(f, (2, 0, 1)) for f in self._stack]
        return np.concatenate(chw_list, axis=0)

    def close(self) -> None:
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception:
                pass
            self._mm = None
        if self._camera is not None:
            try:
                self._camera.stop()
                del self._camera
            except Exception:
                pass
            self._camera = None


if __name__ == "__main__":
    print("=" * 60)
    print("SMOKE-ТЕСТ: env/frame_provider.py")
    print("=" * 60)

    # Автономный тест через виртуальную Shared Memory (работает даже при закрытой игре)
    test_shm = "CupheadRL_FrameMem_Test"
    total_bytes = FrameProvider.HEADER_BYTES + FrameProvider.FRAME_BYTES
    writer_mm = mmap.mmap(-1, total_bytes, test_shm)

    try:
        fp = FrameProvider(mode="train", stack_size=4, shm_name=test_shm)

        # Записываем 5 синтетических кадров с разными ID и градиентом
        for fid in range(1, 6):
            writer_mm[:4] = struct.pack("<i", fid)
            synth = np.full((144, 256, 3), fid * 40, dtype=np.uint8)
            writer_mm[8:] = synth.tobytes()

            if fid == 1:
                obs = fp.reset()
                assert obs.shape == (12, 144, 256), f"Неверная форма reset: {obs.shape}"
                assert obs.dtype == np.uint8
            else:
                t0 = time.perf_counter()
                obs, latest = fp.step(wait_new=False)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                assert obs.shape == (12, 144, 256)
                assert latest.shape == (144, 256, 3)
                assert int(latest[0, 0, 0]) == fid * 40

        fp.close()
        print(f"Форма стека 4 кадров (CHW): {obs.shape} uint8 | Время чтения SHM: {dt_ms:.3f} мс")
        print("SMOKE-ТЕСТ ПРОЙДЕН УСПЕШНО!")
    finally:
        writer_mm.close()
