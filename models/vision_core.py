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
    """Добавляет 4 координатных канала (X, Y, X^2, Y^2) -> 12+4=16 каналов (кратно 16 для Tensor Cores)."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1, padding: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels + 4, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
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
            grid = torch.stack([xx, yy, xx * xx, yy * yy], dim=0).unsqueeze(0)  # (1, 4, H, W)
            if device.type == "cuda":
                grid = grid.contiguous(memory_format=torch.channels_last)
            self._grid_cache = grid
        return self._grid_cache.expand(b, -1, -1, -1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        coords = self._get_coords(b, h, w, x.device, x.dtype)
        cat_x = torch.cat([x, coords], dim=1)
        if cat_x.is_cuda:
            cat_x = cat_x.contiguous(memory_format=torch.channels_last)
        return self.conv(cat_x)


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
    """Spatial Softmax (Berkeley RAIL) с обучаемой температурой + Global Pooling: координаты (X, Y) и семантика объектов."""

    def __init__(self, channels: int, num_keypoints: int = 64, init_temperature: float = 0.35):
        super().__init__()
        self.num_keypoints = int(num_keypoints)
        self.log_temperature = nn.Parameter(torch.tensor(float(init_temperature)).log())
        self.kp_conv = nn.Conv2d(channels, self.num_keypoints, kernel_size=1)
        self.coord_norm = nn.LayerNorm(self.num_keypoints * 2)
        self.pool_norm = nn.LayerNorm(channels * 2)
        self.register_buffer("_coord_x", torch.empty(0), persistent=False)
        self.register_buffer("_coord_y", torch.empty(0), persistent=False)

    def _get_coord_grids(self, h: int, w: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self._coord_x.numel() == 0 or self._coord_x.shape[-2] != h or self._coord_x.shape[-1] != w or self._coord_x.device != device:
            pos_y = torch.linspace(-1.0, 1.0, steps=h, device=device, dtype=torch.float32)
            pos_x = torch.linspace(-1.0, 1.0, steps=w, device=device, dtype=torch.float32)
            yy, xx = torch.meshgrid(pos_y, pos_x, indexing="ij")
            self._coord_x = xx.reshape(1, 1, h, w)
            self._coord_y = yy.reshape(1, 1, h, w)
        return self._coord_x, self._coord_y

    def forward(self, feat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, _, h, w = feat.shape
        temp = self.log_temperature.exp().clamp(0.05, 2.0)
        kp_logits = self.kp_conv(feat).float() / temp
        probs = torch.softmax(kp_logits.view(b, self.num_keypoints, h * w), dim=-1).view(b, self.num_keypoints, h, w)

        grid_x, grid_y = self._get_coord_grids(h, w, feat.device)
        exp_x = (probs * grid_x).sum(dim=(-2, -1))  # (B, K) в [-1, 1]
        exp_y = (probs * grid_y).sum(dim=(-2, -1))  # (B, K) в [-1, 1]
        coords = torch.cat([exp_x, exp_y], dim=-1)  # (B, 2*K = 128)

        # Раздельная нормализация координат (128) и пулинга (256), чтобы амплитуда MaxPool не глушила координаты (X, Y)
        feat_f = feat.float()
        g_max = F.adaptive_max_pool2d(feat_f, 1).flatten(1)
        g_avg = F.adaptive_avg_pool2d(feat_f, 1).flatten(1)

        coords_n = self.coord_norm(coords)
        pool_n = self.pool_norm(torch.cat([g_max, g_avg], dim=-1))

        z = torch.cat([coords_n, pool_n], dim=-1).to(dtype=feat.dtype)  # (B, 384)
        attn_map = probs.max(dim=1, keepdim=True).values.to(dtype=feat.dtype)
        return z, attn_map


class InverseDynamicsHead(nn.Module):
    """Предсказание наблюдаемых осей действия [Horizontal(3), Vertical(3), Jump/Shrink(2)] по переходу (z_t, z_{t+1})."""

    def __init__(self, embed_dim: int = 384, action_dims: tuple[int, ...] = (3, 3, 2)):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(embed_dim * 2, 256),
            nn.LayerNorm(256),
            nn.ReLU(inplace=True),
        )
        self.heads = nn.ModuleList([nn.Linear(256, dim) for dim in action_dims])

    def forward(self, z_t: torch.Tensor, z_next: torch.Tensor) -> list[torch.Tensor]:
        h = self.trunk(torch.cat([z_t, z_next - z_t], dim=-1))
        return [head(h) for head in self.heads]


class VisionCore(nn.Module):
    """Полный энкодер восприятия v2.0: (CoordConv Frames + HUD + PrevAction) -> z_t (384) + память GRU (256)."""

    def __init__(
        self,
        in_channels: int = 12,
        hud_dim: int = 3,
        prev_action_dim: int = 12,
        embed_dim: int = 384,
        gru_hidden_dim: int = 256,
        action_dims: tuple[int, ...] = (3, 3, 2),
        use_coord: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.gru_hidden_dim = gru_hidden_dim
        self.prev_action_dim = int(prev_action_dim)

        # Вход (B, 12+4, 144, 256) -> 3 даунсэмплинга -> (B, 128, 18, 32) для сохранения мелких снарядов 4x4 px
        self.seq1 = ImpalaConvSequence(in_channels, 32, use_coord=use_coord)  # -> (B, 32, 72, 128)
        self.seq2 = ImpalaConvSequence(32, 64, use_coord=False)               # -> (B, 64, 36, 64)
        self.seq3 = ImpalaConvSequence(64, 128, use_coord=False)              # -> (B, 128, 18, 32)

        self.spatial_attn = SpatialAttention(128, num_keypoints=64)
        self.z_norm = nn.LayerNorm(embed_dim)

        # Нормализация мультимодального вектора [z (384), hud (3), prev_action_oh (12)] = 399 перед GRU
        gru_in_dim = embed_dim + hud_dim + self.prev_action_dim
        self.pre_gru_norm = nn.LayerNorm(gru_in_dim)
        self.gru = nn.GRU(
            input_size=gru_in_dim,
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
        Кодирует батч картинок (N, 12, 144, 256) в представление [I_t, dI_1, dI_2, dI_3] -> (z_t [N, 384], attn_map [N, 1, 18, 32]).
        """
        target_dtype = torch.float32 if frames.dtype == torch.uint8 else frames.dtype
        if frames.dtype == torch.uint8:
            x_raw = frames.float().div_(255.0)
        else:
            # Считаем межкадровые разности строго в FP32, чтобы не терять сдвиги в 1-2 градации цвета в BF16
            x_raw = frames.float()

        # Стек имеет порядок [t-3, t-2, t-1, t]. Выделяем текущий кадр I_t и 3 разности движения (центрированные в 0.5)
        f0, f1, f2, f3 = x_raw[:, 0:3], x_raw[:, 3:6], x_raw[:, 6:9], x_raw[:, 9:12]
        d1 = (f3 - f2).mul_(0.5).add_(0.5)
        d2 = (f2 - f1).mul_(0.5).add_(0.5)
        d3 = (f1 - f0).mul_(0.5).add_(0.5)
        x = torch.cat([f3, d1, d2, d3], dim=1).to(dtype=target_dtype)

        if x.is_cuda:
            x = x.contiguous(memory_format=torch.channels_last)
        x = self.seq1(x)
        x = self.seq2(x)
        x = self.seq3(x)
        x = F.relu(x, inplace=True)
        z_raw, attn_map = self.spatial_attn(x)
        z = self.z_norm(z_raw)
        return z, attn_map

    def forward(
        self,
        frames: torch.Tensor,
        hud: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
        burn_in: int = 0,
        prev_action_oh: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Универсальный проход v2.0 с каноническим R2D2 burn-in (h_bi.detach()) и Action Delay Conditioning (prev_action_oh).
        """
        is_seq = frames.ndim == 5
        if is_seq:
            b, t, c, h, w = frames.shape
            if prev_action_oh is None:
                prev_action_oh = torch.zeros((b, t, self.prev_action_dim), device=hud.device, dtype=hud.dtype)
            bi = max(0, min(int(burn_in), t - 1))
            if hidden is None:
                hidden = self.init_hidden(b, device=hud.device, dtype=hud.dtype)

            if bi > 0 and torch.is_grad_enabled():
                with torch.no_grad():
                    z_bi, attn_bi = self.encode_frames(frames[:, :bi].reshape(b * bi, c, h, w))
                    z_bi = z_bi.reshape(b, bi, self.embed_dim)
                    fused_bi = self.pre_gru_norm(torch.cat([z_bi, hud[:, :bi], prev_action_oh[:, :bi]], dim=-1))
                    gru_bi, h_bi = self.gru(fused_bi, hidden.to(dtype=fused_bi.dtype))

                h_bi_det = h_bi.detach()
                z_tr, attn_tr = self.encode_frames(frames[:, bi:].reshape(b * (t - bi), c, h, w))
                z_tr = z_tr.reshape(b, t - bi, self.embed_dim)
                fused_tr = self.pre_gru_norm(torch.cat([z_tr, hud[:, bi:], prev_action_oh[:, bi:]], dim=-1))
                gru_tr, next_hidden = self.gru(fused_tr, h_bi_det.to(dtype=fused_tr.dtype))

                gru_out = torch.cat([gru_bi, gru_tr], dim=1)
                z_out = torch.cat([z_bi, z_tr], dim=1)
                attn_map = torch.cat(
                    [
                        attn_bi.reshape(b, bi, 1, attn_bi.shape[-2], attn_bi.shape[-1]),
                        attn_tr.reshape(b, t - bi, 1, attn_tr.shape[-2], attn_tr.shape[-1]),
                    ],
                    dim=1,
                )
            else:
                z_flat, attn_flat = self.encode_frames(frames.reshape(b * t, c, h, w))
                z_out = z_flat.reshape(b, t, self.embed_dim)
                attn_map = attn_flat.reshape(b, t, 1, attn_flat.shape[-2], attn_flat.shape[-1])
                fused = self.pre_gru_norm(torch.cat([z_out, hud, prev_action_oh], dim=-1))
                gru_out, next_hidden = self.gru(fused, hidden.to(dtype=fused.dtype))
        else:
            b = frames.shape[0]
            if prev_action_oh is None:
                prev_action_oh = torch.zeros((b, self.prev_action_dim), device=hud.device, dtype=hud.dtype)
            if hidden is None:
                hidden = self.init_hidden(b, device=hud.device, dtype=hud.dtype)
            z_out, attn_map = self.encode_frames(frames)
            fused = self.pre_gru_norm(torch.cat([z_out, hud, prev_action_oh], dim=-1)).unsqueeze(1)
            gru_out, next_hidden = self.gru(fused, hidden.to(dtype=fused.dtype))
            gru_out = gru_out.squeeze(1)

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
    assert z.shape == (1, 384)
    assert attn.shape == (1, 1, 18, 32)

    # 2. Проверка последовательности Learner (B=4, T=8) + Inverse Dynamics
    frames_seq = torch.randint(0, 256, (4, 8, 12, 144, 256), dtype=torch.uint8, device=device)
    hud_seq = torch.rand((4, 8, 3), dtype=torch.float32, device=device)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
        feat_seq, h_seq, z_seq, attn_seq = model(frames_seq, hud_seq)
        inv_logits = model.inverse_dynamics(z_seq[:, 0], z_seq[:, 1])

    assert feat_seq.shape == (4, 8, 256) and not torch.isnan(feat_seq).any()
    assert len(inv_logits) == 3 and [l.shape[1] for l in inv_logits] == [3, 3, 2]

    print(f"Инференс 1 шага (FP16 на {device}): {avg_ms:.2f} мс | Выход GRU: {tuple(feat.shape)} | Attn: {tuple(attn.shape)}")
    print("SMOKE-ТЕСТ ПРОЙДЕН УСПЕШНО!")
