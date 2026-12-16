"""
utils/hardware_guard.py — Аппаратная защита (HardwareGuard) для RTX 3050 (8 GB) и 16 GB RAM.
Отслеживает температуру GPU/CPU, свободную VRAM и RAM, управляет time_scale и аварийной паузой.
"""

import gc
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import yaml

try:
    import psutil
except ImportError:
    psutil = None

try:
    import torch
except ImportError:
    torch = None

try:
    import pynvml
    NVML_AVAILABLE = True
except ImportError:
    NVML_AVAILABLE = False


@dataclass
class GuardAction:
    """Результат проверки аппаратных лимитов."""
    time_scale: float
    paused: bool
    ram_level: str          # "normal" | "yellow" | "orange" | "red"
    batch_scale: float      # множитель размера батча (1.0 -> 0.5 -> 0.25)
    gc_triggered: bool
    emergency_checkpoint: bool
    gpu_temp: Optional[float]
    cpu_temp: Optional[float]
    free_ram_mb: Optional[int]
    used_vram_mb: Optional[int]
    total_vram_mb: Optional[int]
    reason: str = "OK"


class HardwareGuard:
    """Мониторинг GPU/CPU/RAM и адаптивное управление скоростью обучения."""

    def __init__(
        self,
        config_path: str | Path = "config.yaml",
        check_interval: float = 2.0,
        gpu_index: int = 0,
        on_emergency_save: Optional[Callable[[], None]] = None,
    ):
        self.config_path = Path(config_path)
        self.check_interval = float(check_interval)
        self.gpu_index = int(gpu_index)
        self.on_emergency_save = on_emergency_save

        self._last_check_time: float = 0.0
        self._gpu_handle = None
        self._last_action: Optional[GuardAction] = None

        self._load_config()
        self._init_nvml()

        self._time_scale: float = float(self.ts_cfg.get("max_multiplier", 4.0))
        self._paused: bool = False
        self._ema_latency_ms: float = 0.0
        self._high_lat_streak: int = 0

    def _load_config(self) -> None:
        raw: Dict[str, Any] = {}
        if self.config_path.exists():
            with open(self.config_path, "r", encoding="utf-8") as f:
                raw = yaml.safe_load(f) or {}

        hw = raw.get("hardware_guard", {})
        self.target_gpu_temp: float = float(hw.get("target_gpu_temp", 72.0))
        self.target_cpu_temp: float = float(hw.get("target_cpu_temp", 75.0))
        self.max_gpu_temp: float = float(hw.get("max_gpu_temp", 80.0))
        self.max_cpu_temp: float = float(hw.get("max_cpu_temp", 85.0))
        self.emergency_gpu_temp: float = float(hw.get("emergency_gpu_temp", 85.0))

        self.ts_cfg: Dict[str, Any] = hw.get("time_scale_control", {})
        self.min_multiplier: float = float(self.ts_cfg.get("min_multiplier", 1.0))
        self.max_multiplier: float = float(self.ts_cfg.get("max_multiplier", 8.0))
        self.max_step_latency_ms: float = max(38.0, float(self.ts_cfg.get("max_step_latency_ms", 38.0)))
        self.step_increase: float = float(self.ts_cfg.get("step_increase", 0.25))
        self.step_decrease: float = float(self.ts_cfg.get("step_decrease", 0.5))

        ram_cfg: Dict[str, Any] = hw.get("ram_thresholds", {})
        self.ram_yellow_mb: int = int(ram_cfg.get("yellow", 2500))
        self.ram_orange_mb: int = int(ram_cfg.get("orange", 1500))
        self.ram_red_mb: int = int(ram_cfg.get("red", 800))

    def _init_nvml(self) -> None:
        if not NVML_AVAILABLE:
            self._gpu_handle = None
            return
        try:
            pynvml.nvmlInit()
            self._gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
        except Exception as e:
            print(f"[HardwareGuard] NVML недоступен ({e}), используется fallback.")
            self._gpu_handle = None

    def get_gpu_metrics(self) -> tuple[Optional[float], Optional[int], Optional[int]]:
        """Возвращает (gpu_temp_c, used_vram_mb, total_vram_mb)."""
        if NVML_AVAILABLE and self._gpu_handle is not None:
            try:
                temp = float(pynvml.nvmlDeviceGetTemperature(self._gpu_handle, pynvml.NVML_TEMPERATURE_GPU))
                mem = pynvml.nvmlDeviceGetMemoryInfo(self._gpu_handle)
                return temp, int(mem.used // (1024 * 1024)), int(mem.total // (1024 * 1024))
            except Exception:
                pass

        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    f"--id={self.gpu_index}",
                    "--query-gpu=temperature.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                timeout=1.0,
                text=True,
            ).strip()
            parts = [p.strip() for p in out.split(",")]
            if len(parts) == 3:
                return float(parts[0]), int(parts[1]), int(parts[2])
        except Exception:
            pass

        return None, None, None
    def get_cpu_temp(self) -> Optional[float]:
        """Чтение температуры CPU (Linux sensors_temperatures с безопасным None на Windows)."""
        if psutil is None or not hasattr(psutil, "sensors_temperatures"):
            return None
        try:
            temps = psutil.sensors_temperatures()
            if not temps:
                return None
            for key in ("coretemp", "k10temp", "cpu_thermal"):
                if key in temps and temps[key]:
                    vals = [c.current for c in temps[key] if c.current is not None]
                    if vals:
                        return float(sum(vals) / len(vals))
        except Exception:
            pass
        return None

    def get_free_ram_mb(self) -> Optional[int]:
        """Возвращает свободную оперативную память в МБ."""
        if psutil is None:
            return None
        try:
            return int(psutil.virtual_memory().available // (1024 * 1024))
        except Exception:
            return None

    def _cleanup_memory(self, clear_cuda: bool = False) -> None:
        gc.collect()
        if clear_cuda and torch is not None and torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    def evaluate(
        self,
        gpu_temp: Optional[float],
        cpu_temp: Optional[float],
        free_ram_mb: Optional[int],
        used_vram_mb: Optional[int] = None,
        total_vram_mb: Optional[int] = None,
        step_latency_ms: Optional[float] = None,
    ) -> GuardAction:
        """Расчёт реакции на переданные телеметрические показатели."""
        reasons: list[str] = []
        gc_triggered = False
        emergency_ckpt = False
        batch_scale = 1.0
        ram_level = "normal"

        if free_ram_mb is not None:
            if free_ram_mb < self.ram_red_mb:
                ram_level = "red"
                batch_scale = 0.25
                self._cleanup_memory(clear_cuda=True)
                gc_triggered = True
                emergency_ckpt = True
                self._paused = True
                reasons.append(f"RAM RED ({free_ram_mb} MB < {self.ram_red_mb} MB)")
            elif free_ram_mb < self.ram_orange_mb:
                ram_level = "orange"
                batch_scale = 0.5
                self._cleanup_memory(clear_cuda=False)
                gc_triggered = True
                reasons.append(f"RAM ORANGE ({free_ram_mb} MB < {self.ram_orange_mb} MB)")
            elif free_ram_mb < self.ram_yellow_mb:
                ram_level = "yellow"
                reasons.append(f"RAM YELLOW ({free_ram_mb} MB < {self.ram_yellow_mb} MB)")

        temp_emergency = (
            (gpu_temp is not None and gpu_temp >= self.emergency_gpu_temp)
            or (cpu_temp is not None and cpu_temp >= self.max_cpu_temp)
        )
        temp_high = (
            (gpu_temp is not None and gpu_temp >= self.max_gpu_temp)
            or (cpu_temp is not None and cpu_temp >= self.target_cpu_temp)
        )
        temp_warm = gpu_temp is not None and gpu_temp >= self.target_gpu_temp

        if temp_emergency:
            self._paused = True
            self._time_scale = self.min_multiplier
            emergency_ckpt = True
            reasons.append(f"TEMP EMERGENCY (GPU={gpu_temp}°C, CPU={cpu_temp}°C)")
        elif temp_high:
            self._time_scale = self.min_multiplier
            reasons.append(f"TEMP HIGH -> min time_scale (GPU={gpu_temp}°C)")
        else:
            if step_latency_ms is not None and step_latency_ms > 0.0:
                if self._ema_latency_ms <= 0.0:
                    self._ema_latency_ms = step_latency_ms
                else:
                    self._ema_latency_ms = 0.7 * self._ema_latency_ms + 0.3 * step_latency_ms

            if self._ema_latency_ms > self.max_step_latency_ms:
                self._high_lat_streak += 1
            else:
                self._high_lat_streak = 0

            if temp_warm or self._high_lat_streak >= 2:
                smooth_dec = min(self.step_decrease, 0.25)
                self._time_scale = max(self.min_multiplier, self._time_scale - smooth_dec)
                self._high_lat_streak = 0
                reasons.append(f"THROTTLE -> -{smooth_dec}x (GPU={gpu_temp}°C, EMA_Lat={self._ema_latency_ms:.1f}ms)")
            elif ram_level != "red" and (self._ema_latency_ms <= self.max_step_latency_ms * 0.80):
                if self._paused:
                    self._paused = False
                    reasons.append("RESUME после остывания/очистки памяти")
                self._time_scale = min(self.max_multiplier, self._time_scale + self.step_increase)

        if emergency_ckpt and self.on_emergency_save is not None:
            try:
                self.on_emergency_save()
            except Exception as e:
                print(f"[HardwareGuard] Ошибка аварийного сохранения: {e}")

        action = GuardAction(
            time_scale=round(self._time_scale, 2),
            paused=self._paused,
            ram_level=ram_level,
            batch_scale=batch_scale,
            gc_triggered=gc_triggered,
            emergency_checkpoint=emergency_ckpt,
            gpu_temp=gpu_temp,
            cpu_temp=cpu_temp,
            free_ram_mb=free_ram_mb,
            used_vram_mb=used_vram_mb,
            total_vram_mb=total_vram_mb,
            reason="; ".join(reasons) if reasons else "OK",
        )
        self._last_action = action
        return action

    def check(self, force: bool = False, step_latency_ms: Optional[float] = None) -> GuardAction:
        """Основной вызов из цикла обучения (опрашивает датчики не чаще check_interval)."""
        now = time.monotonic()
        if not force and self._last_action is not None and (now - self._last_check_time) < self.check_interval:
            return self._last_action

        self._last_check_time = now
        gpu_temp, used_vram, total_vram = self.get_gpu_metrics()
        cpu_temp = self.get_cpu_temp()
        free_ram = self.get_free_ram_mb()
        return self.evaluate(gpu_temp, cpu_temp, free_ram, used_vram, total_vram, step_latency_ms)

    def shutdown(self) -> None:
        if NVML_AVAILABLE and self._gpu_handle is not None:
            try:
                pynvml.nvmlShutdown()
            except Exception:
                pass


if __name__ == "__main__":
    print("=" * 60)
    print("SMOKE-ТЕСТ: utils/hardware_guard.py")
    print("=" * 60)

    emergency_calls = [0]
    guard = HardwareGuard(
        "config.yaml",
        check_interval=0.1,
        on_emergency_save=lambda: emergency_calls.__setitem__(0, emergency_calls[0] + 1),
    )

    real = guard.check(force=True)
    print(f"Реальные датчики -> GPU: {real.gpu_temp}°C | VRAM: {real.used_vram_mb}/{real.total_vram_mb} MB | Free RAM: {real.free_ram_mb} MB | time_scale: {real.time_scale}x")

    safe_ram = guard.ram_yellow_mb + 2000
    act = guard.evaluate(gpu_temp=60.0, cpu_temp=55.0, free_ram_mb=safe_ram)
    assert act.time_scale == guard.max_multiplier and not act.paused and act.ram_level == "normal"

    act = guard.evaluate(gpu_temp=guard.target_gpu_temp + 1.0, cpu_temp=55.0, free_ram_mb=safe_ram)
    smooth_dec = min(guard.step_decrease, 0.25)
    expected_ts = max(guard.min_multiplier, round(guard.max_multiplier - smooth_dec, 2))
    assert act.time_scale == expected_ts and not act.paused

    act = guard.evaluate(gpu_temp=guard.max_gpu_temp + 1.0, cpu_temp=55.0, free_ram_mb=safe_ram)
    assert act.time_scale == guard.min_multiplier and not act.paused

    act = guard.evaluate(gpu_temp=guard.emergency_gpu_temp + 1.0, cpu_temp=55.0, free_ram_mb=safe_ram)
    assert act.paused and act.emergency_checkpoint and emergency_calls[0] == 1

    act = guard.evaluate(gpu_temp=60.0, cpu_temp=55.0, free_ram_mb=safe_ram)
    expected_resume_ts = min(guard.max_multiplier, round(guard.min_multiplier + guard.step_increase, 2))
    assert not act.paused and act.time_scale == expected_resume_ts

    ram_y = (guard.ram_yellow_mb + guard.ram_orange_mb) // 2
    act_y = guard.evaluate(gpu_temp=60.0, cpu_temp=55.0, free_ram_mb=ram_y)
    assert act_y.ram_level == "yellow" and not act_y.gc_triggered and not act_y.paused

    ram_o = (guard.ram_orange_mb + guard.ram_red_mb) // 2
    act_o = guard.evaluate(gpu_temp=60.0, cpu_temp=55.0, free_ram_mb=ram_o)
    assert act_o.ram_level == "orange" and act_o.gc_triggered and act_o.batch_scale == 0.5 and not act_o.paused

    ram_r = max(100, guard.ram_red_mb - 100)
    act_r = guard.evaluate(gpu_temp=60.0, cpu_temp=55.0, free_ram_mb=ram_r)
    assert act_r.ram_level == "red" and act_r.gc_triggered and act_r.batch_scale == 0.25 and act_r.paused and emergency_calls[0] == 2

    guard.shutdown()
    print("Все проверки порогов GPU и RAM (yellow/orange/red + emergency): OK")
    print("SMOKE-ТЕСТ ПРОЙДЕН УСПЕШНО!")
