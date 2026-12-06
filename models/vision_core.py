"""
models/vision_core.py — Визуальный энкодер и рекуррентная память (VisionCore v8.3).
Архитектура:
- CoordConv (подмешивание X/Y координат к стеку 4 кадров -> 14 каналов)
- IMPALA-ResNet (3 секции с MaxPool2d + Residual блоки) -> вектор z_t (512)
- SpatialAttention (выделение мелких снарядов + карта внимания для Live X-Ray)
- LayerNorm(515) + GRU(256, ортогональная инициализация) для стабильного FP16
- InverseDynamicsHead (предсказание действия по переходу z_t -> z_{t+1})
"""

import time
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class CoordConv2d(nn.Module):
    """Добавляет 2 нормализованных канала координат (X, Y в [-1, 1]) к входному тензору."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1, padding: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels + 2, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.register_buffer("_grid_cache", torch.empty(0), persistent=False)

    def _get_coords(self, b: int, h: int, w: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if (
            self._grid_cache.numel() == 0
            or self._grid_cache.shape[2] != h
            or self._grid_cache.shape[3] != w
            or self._grid_cache.device != device
            or self._grid_cache.dtype != dtype
        ):
            y_lin = torch.linspace(-1.0, 1.0, steps=h, device=device, dtype=dtype)
            x_lin = torch.linspace(-1.0, 1.0, steps=w, device=device, dtype=dtype)
            yy, xx = torch.meshgrid(y_lin, x_lin, indexing="ij")
            grid = torch.stack([xx, yy], dim=0).unsqueeze(0)  # (1, 2, H, W)
            self._grid_cache = grid
        return self._grid_cache.expand(b, -1, -1, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        coords = self._get_coords(b, h, w, x.device, x.dtype)
        return self.conv(torch.cat([x, coords], dim=1))


class ImpalaResBlock(nn.Module):
    """Классический остаточный блок IMPALA без BatchNorm (стабилен при малых батчах и FP16)."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(x, inplace=False)
        out = self.conv1(out)
        out = F.relu(out, inplace=True)
        out = self.conv2(out)
        return out + x


class ImpalaConvSequence(nn.Module):
    """Секция IMPALA: Conv -> MaxPool(3x3, stride=2) -> 2x ResBlock."""

    def __init__(self, in_channels: int, out_channels: int, use_coord: bool = False):
        super().__init__()
        if use_coord:
            self.conv = CoordConv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        else:
            self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.res1 = ImpalaResBlock(out_channels)
        self.res2 = ImpalaResBlock(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        x = self.pool(x)
        x = self.res1(x)
        x = self.res2(x)
        return x
class SpatialAttention(nn.Module):
    """Пространственное Softmax-внимание: выделяет снаряды/персонажа без вырождения в константу."""

    def __init__(self, channels: int, temperature: float = 0.75):
        super().__init__()
        self.temperature = float(temperature)
        self.attn_conv = nn.Sequential(
            nn.Conv2d(channels, max(16, channels // 4), kernel_size=1),
            nn.GroupNorm(4, max(16, channels // 4)),
            nn.SiLU(inplace=True),
            nn.Conv2d(max(16, channels // 4), 1, kernel_size=3, padding=1),
        )

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, _, h, w = feat.shape
        logits = self.attn_conv(feat).float() / self.temperature
        # Пространственный Softmax по всем 9x16 ячейкам: сумма внимания = 1.0 (не может выродиться в плоскую карту)
        probs = torch.softmax(logits.view(b, 1, h * w), dim=-1).view(b, 1, h, w)
        # Нормируем для визуализации и модуляции так, чтобы равномерное внимание = 1/N -> ~0.35, пики -> 1.0
        attn_map = torch.tanh(probs * (h * w * 0.4)).to(dtype=feat.dtype)
        # Остаточная модуляция сохраняет 70% общего контекста сцены и усиливает ключевые зоны до 1.15x
        weighted = feat * (0.70 + 0.45 * attn_map)
        return weighted, attn_map


class InverseDynamicsHead(nn.Module):
    """Предсказание факторизованного действия по паре визуальных эмбеддингов (z_t, z_{t+1})."""

    def __init__(self, embed_dim: int = 512, action_dims: tuple[int, ...] = (3, 3, 2, 4)):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(embed_dim * 2, 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
        )
        self.heads = nn.ModuleList([nn.Linear(256, dim) for dim in action_dims])

    def forward(self, z_t: torch.Tensor, z_next: torch.Tensor) -> list[torch.Tensor]:
        h = self.trunk(torch.cat([z_t, z_next], dim=-1))
        return [head(h) for head in self.heads]


class VisionCore(nn.Module):
    """Полный энкодер восприятия: (Frames + HUD) -> визуальный z_t (512) + память GRU (256)."""

    def __init__(
        self,
        in_channels: int = 12,
        hud_dim: int = 3,
        embed_dim: int = 512,
        gru_hidden_dim: int = 256,
        action_dims: tuple[int, ...] = (3, 3, 2, 4),
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.gru_hidden_dim = gru_hidden_dim

        # Вход (B, 12, 144, 256) -> 4 даунсэмплинга -> (B, 128, 9, 16)
        self.seq1 = ImpalaConvSequence(in_channels, 32, use_coord=True)   # -> (B, 32, 72, 128)
        self.seq2 = ImpalaConvSequence(32, 64, use_coord=False)           # -> (B, 64, 36, 64)
        self.seq3 = ImpalaConvSequence(64, 128, use_coord=False)          # -> (B, 128, 18, 32)
        self.seq4 = ImpalaConvSequence(128, 128, use_coord=False)         # -> (B, 128, 9, 16)

        self.spatial_attn = SpatialAttention(128)

        flat_dim = 128 * 9 * 16  # 18432
        self.fc_embed = nn.Sequential(
            nn.Flatten(),
            nn.Linear(flat_dim, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.ReLU(inplace=True),
        )

        # Нормализация мультимодального вектора перед GRU (критично для FP16)
        self.pre_gru_norm = nn.LayerNorm(embed_dim + hud_dim)
        self.gru = nn.GRU(
            input_size=embed_dim + hud_dim,
            hidden_size=gru_hidden_dim,
            num_layers=1,
            batch_first=True,
        )
        self.inverse_dynamics = InverseDynamicsHead(embed_dim=embed_dim, action_dims=action_dims)

        self._init_weights()
    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.orthogonal_(m.weight, gain=nn.init.calculate_gain("relu"))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        # Ортогональная инициализация матриц GRU для предотвращения затухания/взрыва градиентов
        for name, param in self.gru.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)

    def init_hidden(self, batch_size: int, device: torch.device, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Создаёт нулевое скрытое состояние GRU формы (1, B, gru_hidden_dim)."""
        return torch.zeros(1, batch_size, self.gru_hidden_dim, device=device, dtype=dtype)

    def encode_frames(self, frames: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Кодирует батч картинок (N, 12, 144, 256) uint8 или float -> (z_t [N, 512], attn_map [N, 1, 9, 16]).
        """
        if frames.dtype == torch.uint8:
            x = frames.float().div_(255.0)
        else:
            x = frames
        x = self.seq1(x)
        x = self.seq2(x)
        x = self.seq3(x)
        x = self.seq4(x)
        x = F.relu(x, inplace=True)
        x, attn_map = self.spatial_attn(x)
        z = self.fc_embed(x)
        return z, attn_map

    def forward(
        self,
        frames: torch.Tensor,
        hud: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Универсальный проход:
        - Одиночный шаг Actor: frames (B, 12, 144, 256), hud (B, 3) -> features (B, 256)
        - Последовательность Learner: frames (B, T, 12, 144, 256), hud (B, T, 3) -> features (B, T, 256)
        Возвращает: (gru_features, next_hidden, z_embed, attn_map)
        """
        is_seq = frames.ndim == 5
        if is_seq:
            b, t, c, h, w = frames.shape
            z_flat, attn_flat = self.encode_frames(frames.reshape(b * t, c, h, w))
            z = z_flat.reshape(b, t, self.embed_dim)
            attn_map = attn_flat.reshape(b, t, 1, attn_flat.shape[-2], attn_flat.shape[-1])
            fused = self.pre_gru_norm(torch.cat([z, hud], dim=-1))
        else:
            b = frames.shape[0]
            z, attn_map = self.encode_frames(frames)
            fused = self.pre_gru_norm(torch.cat([z, hud], dim=-1)).unsqueeze(1)  # (B, 1, 515)

        if hidden is None:
            hidden = self.init_hidden(b, device=fused.device, dtype=fused.dtype)

        # Запускаем GRU в FP32 при активном autocast для абсолютной численной точности
        self.gru.flatten_parameters()
        with torch.amp.autocast("cuda", enabled=False):
            gru_out, next_hidden = self.gru(fused.float(), hidden.float())

        if not is_seq:
            gru_out = gru_out.squeeze(1)  # (B, 256)
            z_out = z
        else:
            z_out = z

        return gru_out, next_hidden, z_out, attn_map


if __name__ == "__main__":
    print("=" * 60)
    print("SMOKE-ТЕСТ: models/vision_core.py")
    print("=" * 60)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = VisionCore().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Устройство: {device} | Всего параметров VisionCore: {total_params:,}")

    # 1. Проверка одиночного шага Actor (B=1) + замер времени в FP16
    frames_step = torch.randint(0, 256, (1, 12, 144, 256), dtype=torch.uint8, device=device)
    hud_step = torch.tensor([[1.0, 0.4, 1.0]], dtype=torch.float32, device=device)
    h0 = model.init_hidden(1, device)

    # Прогрев CUDA
    for _ in range(5):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            _ = model(frames_step, hud_step, h0)

    t0 = time.perf_counter()
    iters = 50
    for _ in range(iters):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
            feat, h1, z, attn = model(frames_step, hud_step, h0)
    if device.type == "cuda":
        torch.cuda.synchronize()
    avg_ms = (time.perf_counter() - t0) * 1000.0 / iters

    assert feat.shape == (1, 256) and not torch.isnan(feat).any()
    assert h1.shape == (1, 1, 256)
    assert z.shape == (1, 512)
    assert attn.shape == (1, 1, 9, 16)

    # 2. Проверка последовательности Learner (B=4, T=8) + Inverse Dynamics
    frames_seq = torch.randint(0, 256, (4, 8, 12, 144, 256), dtype=torch.uint8, device=device)
    hud_seq = torch.rand((4, 8, 3), dtype=torch.float32, device=device)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        feat_seq, h_seq, z_seq, attn_seq = model(frames_seq, hud_seq)
        inv_logits = model.inverse_dynamics(z_seq[:, 0], z_seq[:, 1])

    assert feat_seq.shape == (4, 8, 256) and not torch.isnan(feat_seq).any()
    assert len(inv_logits) == 4 and [l.shape[1] for l in inv_logits] == [3, 3, 2, 4]

    print(f"Инференс 1 шага (FP16 на {device}): {avg_ms:.2f} мс | Выход GRU: {tuple(feat.shape)} | Attn: {tuple(attn.shape)}")
    print("SMOKE-ТЕСТ ПРОЙДЕН УСПЕШНО!")
