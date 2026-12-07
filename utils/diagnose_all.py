r"""
diagnose_all.py — Единый диагностический комплекс Cuphead RL Agent.
Объединяет:
  [1] Live Pipeline Check (Shared Memory, ориентация кадра, Rewired управление, телеметрия, инференс)
  [2] Inter-Episode Window Benchmark (точное время Смерть -> Reset -> Старт боя на 1.0x)
  [3] Learner & Buffer Benchmark (CPU многопоточный JPEG-декод vs GPU шаг vs Peak VRAM)
  [4] CUDA Event Profiler & WDDM Gap Check (поэтапный замер ядер GPU + проверка деградации VRAM)

Запуск: C:\RL\.venv\Scripts\python.exe diagnose_all.py
"""

import mmap
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.cuphead_env import CupheadEnv
from training.sac_trainer import RecurrentSACTrainer
from training.seq_buffer import SequenceReplayBuffer
from utils.hot_config import HotConfig


def _check_frame_content(frame_chw: np.ndarray) -> dict:
    last_rgb = frame_chw[-3:].transpose(1, 2, 0).astype(np.float32)
    bottom_left_hud = float(last_rgb[124:142, 4:42].mean())
    top_left_corner = float(last_rgb[2:20, 4:42].mean())
    return {
        "mean_brightness": float(last_rgb.mean()),
        "std_brightness": float(last_rgb.std()),
        "bottom_left_hud": bottom_left_hud,
        "top_left_corner": top_left_corner,
        "likely_upside_down": (top_left_corner > bottom_left_hud * 1.8 and top_left_corner > 25.0),
    }


def test_live_pipeline(config_path: str = "config.yaml") -> None:
    """1. Сквозная проверка моста C# <-> Python при открытой игре Cuphead."""
    print("\n" + "=" * 76)
    print("[ТЕСТ 1] СКВОЗНАЯ ПРОВЕРКА LIVE-ПАЙПЛАЙНА (SHM + REWIRED + ТЕЛЕМЕТРИЯ)")
    print("=" * 76)

    try:
        mm = mmap.mmap(-1, 8 + 256 * 144 * 3, "CupheadRL_FrameMem", access=mmap.ACCESS_READ)
        frame_id_0 = struct.unpack("<i", mm[:4])[0]
        print(f"1. Shared Memory 'CupheadRL_FrameMem' открыта | Текущий frame_id = {frame_id_0}")
    except Exception as e:
        print(f"[ОШИБКА] Не удалось открыть Shared Memory (игра не запущена?): {e}")
        return

    env = CupheadEnv(config_path=config_path, mode="train", target_boss="Veggies")
    try:
        obs, info = env.reset(options={"boss_name": "Veggies"})
        tel0 = info.get("telemetry", {})
        print(f"2. Уровень загружен: scene={tel0.get('scene')}, mode={info.get('level_mode')}, HP={tel0.get('hero_hp')}, hud={obs['hud'].tolist()}")

        f_stats = _check_frame_content(obs["frames"])
        print(f"3. Кадр (12x144x256): яркость={f_stats['mean_brightness']:.1f}, контраст(std)={f_stats['std_brightness']:.1f}")
        if f_stats["std_brightness"] < 2.0:
            print("   [ОШИБКА] Чёрный экран! Захват кадра не работает.")
        elif f_stats["likely_upside_down"]:
            print("   [ОШИБКА] Кадр ПЕРЕВЁРНУТ ВВЕРХ НОГАМИ!")
        else:
            print("   [OK] Ориентация кадра корректная (HUD снизу-слева).")

        print("4. Тест инжекции управления в Rewired (55 шагов: движение + прыжок + авто-огонь)...")
        grounded_vals = set()
        total_dmg = 0.0
        diffs = []
        prev_f = obs["frames"][-3:].copy()
        last_tel = tel0

        for step in range(55):
            horiz = 2 if step < 35 else 1
            jump = 1 if (step >= 25 and (step % 10) < 4) else 0
            special = 1 if step == 42 else 0
            obs, _, term, trunc, info = env.step([horiz, 0, jump, special])
            last_tel = info.get("telemetry", {})
            if "is_grounded" in last_tel:
                grounded_vals.add(bool(last_tel["is_grounded"]))
            total_dmg += float(last_tel.get("boss_damage", 0.0))

            cur_f = obs["frames"][-3:]
            diffs.append(float(np.abs(cur_f.astype(np.float32) - prev_f.astype(np.float32)).mean()))
            prev_f = cur_f.copy()
            if term or trunc:
                break

        avg_diff = float(np.mean(diffs)) if diffs else 0.0
        print(f"   Изменение пикселей: {avg_diff:.2f} | is_grounded: {grounded_vals} | Урон боссу: {total_dmg:.2f}")
        if avg_diff < 0.2:
            print("   [ОШИБКА] Кадры статичны!")
        if grounded_vals != {True, False}:
            print("   [ВНИМАНИЕ] Прыжок не зафиксирован в is_grounded.")
        if total_dmg <= 0.0:
            print("   [ВНИМАНИЕ] Урон по боссу = 0.0 (проверь авто-огонь).")

        print("5. Актуальная телеметрия последнего тика:")
        for k in ("combat_active", "phase", "phase_hp_percent", "boss_hp_percent", "actual_time_scale", "episode_timer"):
            if k in last_tel:
                print(f"   - {k}: {last_tel[k]}")
    finally:
        env.close()
        mm.close()


def test_death_to_combat_window(config_path: str = "config.yaml", runs: int = 3) -> float:
    """2. Замер свободного окна от смерти до старта следующего боя на скорости 1.0x."""
    print("\n" + "=" * 76)
    print("[ТЕСТ 2] ЗАМЕР ОКНА МЕЖДУ ПОПЫТКАМИ (СМЕРТЬ -> RESET -> НАЧАЛО БОЯ НА 1.0x)")
    print("=" * 76)

    env = CupheadEnv(config_path=config_path, mode="train")
    total_windows = []
    try:
        env.reset(options={"attempt": 0})
        for r in range(1, runs + 1):
            env.set_time_scale(1.0)
            done = False
            while not done:
                _, _, term, trunc, _ = env.step([0, 0, 0, 0])
                done = term or trunc

            t_death = time.perf_counter()
            env.set_time_scale(1.0)

            t_before_reset = time.perf_counter()
            env.reset(options={"attempt": r})
            t_after_reset = time.perf_counter()

            intro_steps = 0
            while True:
                _, _, term, trunc, step_info = env.step([0, 0, 0, 0])
                intro_steps += 1
                tel = step_info.get("telemetry", {})
                cur_t = float(step_info.get("episode_timer", 0.0))
                if bool(tel.get("combat_active", False)) or cur_t >= 2.2 or term or trunc:
                    break

            t_combat = time.perf_counter()
            dt_reset = t_after_reset - t_before_reset
            dt_intro = t_combat - t_after_reset
            dt_total = t_combat - t_death
            total_windows.append(dt_total)
            print(f"   Прогон #{r}: Всего = {dt_total:.3f} с (reset = {dt_reset:.3f} с + заставка = {dt_intro:.3f} с за {intro_steps} шагов)")
    finally:
        env.close()

    avg_win = float(np.mean(total_windows))
    print(f"-> Среднее бесплатное окно на 1.0x: {avg_win:.2f} с")
    return avg_win
def test_buffer_and_wddm_gap(config_path: str = "config.yaml", target_window_s: float = 4.0) -> None:
    """3. Бенчмарк многопоточного буфера + проверка WDDM VRAM деградации на свежих батчах."""
    print("\n" + "=" * 76)
    print("[ТЕСТ 3] БЕНЧМАРК БУФЕРА (CPU JPEG) И ПРОВЕРКА WDDM VRAM ДЕГРАДАЦИИ")
    print("=" * 76)

    cfg = HotConfig(config_path)
    seq_len = int(cfg.get_nested("buffer", "sequence_length") or cfg.get_nested("training", "seq_len") or 20)
    jpeg_q = int(cfg.get_nested("buffer", "jpeg_quality") or 85)

    trainer = RecurrentSACTrainer(config_path)
    buf = SequenceReplayBuffer(capacity=2000, seq_len=seq_len, jpeg_quality=jpeg_q)

    rng = np.random.default_rng(42)
    for i in range(500):
        buf.add(
            rng.integers(0, 256, (144, 256, 3), dtype=np.uint8),
            np.array([1.0, 0.4, 1.0], dtype=np.float32),
            [int(i % 3), 0, int(i % 2), 0],
            0.5 if i % 15 == 0 else -0.01,
            i % 100 == 99,
        )

    print(f"GPU: {torch.cuda.get_device_name(0)} | AMP dtype: {trainer._amp_dtype}")

    for bs in (8, 16):
        if trainer.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(trainer.device)

        # 1) Один фиксированный батч (5 шагов)
        fixed_b = buf.sample(bs)
        fixed_gpu_ms = []
        for _ in range(5):
            if trainer.device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            trainer.update(fixed_b, level_mode="Level")
            if trainer.device.type == "cuda":
                torch.cuda.synchronize()
            fixed_gpu_ms.append((time.perf_counter() - t0) * 1000.0)

        # 2) Свежий сэмпл на каждом шаге (10 шагов — ловит WDDM PCIe paging)
        fresh_cpu_ms, fresh_gpu_ms = [], []
        for _ in range(10):
            t0 = time.perf_counter()
            b = buf.sample(bs)
            t1 = time.perf_counter()
            trainer.update(b, level_mode="Level")
            if trainer.device.type == "cuda":
                torch.cuda.synchronize()
            t2 = time.perf_counter()
            fresh_cpu_ms.append((t1 - t0) * 1000.0)
            fresh_gpu_ms.append((t2 - t1) * 1000.0)

        avg_fixed = float(np.mean(fixed_gpu_ms))
        avg_cpu = float(np.mean(fresh_cpu_ms))
        avg_gpu = float(np.mean(fresh_gpu_ms))
        avg_tot = avg_cpu + avg_gpu
        peak_vram = torch.cuda.max_memory_allocated(trainer.device) / (1024**2) if trainer.device.type == "cuda" else 0.0
        wddm_ratio = avg_gpu / max(1e-3, avg_fixed)

        print(f"\n--- Конфигурация batch_size = {bs}, seq_len = {seq_len} ---")
        print(f"  CPU (многопоточный JPEG-декод):      {avg_cpu:6.1f} мс")
        print(f"  GPU (фиксированный батч):            {avg_fixed:6.1f} мс")
        print(f"  GPU (свежий батч каждый шаг):        {avg_gpu:6.1f} мс (коэф. WDDM-замедления: {wddm_ratio:.2f}x)")
        print(f"  Итого 1 обновление (CPU + GPU):      {avg_tot:6.1f} мс (~{1000.0 / avg_tot:.2f} upd/сек)")
        print(f"  Пиковая VRAM PyTorch:                {peak_vram:6.1f} МБ из 8192 МБ")
        print(f"  Обновлений в окне {target_window_s:.2f} с:          ~{int(target_window_s / (avg_tot / 1000.0))} шт.")
        if wddm_ratio > 1.35:
            print("  [ВНИМАНИЕ] Обнаружена деградация скорости на свежих батчах (давление на WDDM VRAM)!")

    del trainer, buf
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
def test_cuda_events_breakdown(config_path: str = "config.yaml") -> None:
    """4. Поэтапный профилировщик ядер CUDA (torch.cuda.Event) для поиска узкого места на GPU."""
    print("\n" + "=" * 76)
    print("[ТЕСТ 4] ПОЭТАПНЫЙ ПРОФИЛИРОВЩИК ЯДЕР GPU (CUDA EVENTS, B=16, T=24)")
    print("=" * 76)

    if not torch.cuda.is_available():
        print("CUDA недоступна, пропуск теста.")
        return

    trainer = RecurrentSACTrainer(config_path)
    B, T = 16, 24
    batch = {
        "raw_seq_frames": np.random.randint(0, 256, size=(B, T + 4, 3, 144, 256), dtype=np.uint8),
        "hud": np.random.rand(B, T, 3).astype(np.float32),
        "next_hud": np.random.rand(B, T, 3).astype(np.float32),
        "actions": np.random.randint(0, 2, size=(B, T, 4), dtype=np.int64),
        "rewards": np.random.randn(B, T, 1).astype(np.float32),
        "dones": np.zeros((B, T, 1), dtype=np.float32),
    }

    for _ in range(3):
        trainer.update(batch, level_mode="Level")
    torch.cuda.synchronize()

    stages = ["h2d", "augment_unfold", "target_enc", "online_enc_critic", "backward_critic", "actor_alpha", "soft_update"]
    events = {s: (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for s in stages}
    aug_dtype = trainer._amp_dtype if trainer._use_amp else torch.float32

    # 1. H2D
    events["h2d"][0].record()
    raw_seq = torch.from_numpy(batch["raw_seq_frames"]).to(trainer.device, non_blocking=True)
    hud = torch.from_numpy(batch["hud"]).to(trainer.device, non_blocking=True)
    next_hud = torch.from_numpy(batch["next_hud"]).to(trainer.device, non_blocking=True)
    actions = torch.from_numpy(batch["actions"]).to(trainer.device, non_blocking=True)
    rewards = torch.from_numpy(batch["rewards"]).to(trainer.device, non_blocking=True)
    dones = torch.from_numpy(batch["dones"]).to(trainer.device, non_blocking=True)
    events["h2d"][1].record()

    # 2. Augment + Unfold
    events["augment_unfold"][0].record()
    aug_seq, _ = trainer.augmenter(raw_seq, None, out_dtype=aug_dtype)
    del raw_seq
    unfolded = aug_seq.unfold(1, 4, 1).permute(0, 1, 5, 2, 3, 4).reshape(B, T + 1, 12, 144, 256)
    del aug_seq
    frames = unfolded[:, :-1]
    next_frames = unfolded[:, 1:]
    del unfolded
    events["augment_unfold"][1].record()

    bi = min(trainer.burn_in, T - 2)
    act_train, rew_train, done_train = actions[:, bi:], rewards[:, bi:], dones[:, bi:]

    # 3. Target Encoder
    events["target_enc"][0].record()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=trainer._amp_dtype, enabled=trainer._use_amp):
        all_next_feat, _, _, _ = trainer.target_encoder(next_frames, next_hud, None)
        next_feat = all_next_feat[:, bi:]
    del next_frames
    events["target_enc"][1].record()

    # 4. Online Encoder + Critic Forward
    events["online_enc_critic"][0].record()
    with torch.amp.autocast("cuda", dtype=trainer._amp_dtype, enabled=trainer._use_amp):
        with torch.no_grad():
            next_q_denorm, next_ent = trainer._compute_expected_q_and_entropy(next_feat, trainer.target_critic, "Level", True)
            y_target = rew_train + trainer.gamma * (1.0 - done_train) * (torch.clamp(next_q_denorm, -50.0, 150.0) + trainer.alpha * next_ent)
        y_norm_q1 = trainer.critic.q1_head.normalize(y_target.float())
        y_norm_q2 = trainer.critic.q2_head.normalize(y_target.float())
        all_feat, _, all_z_emb, _ = trainer.encoder(frames, hud, None, burn_in=bi)
        feat, z_emb = all_feat[:, bi:], all_z_emb[:, bi:]
        q1_pred, q2_pred = trainer.critic(feat, act_train, level_mode="Level")
        critic_loss = F.smooth_l1_loss(q1_pred.float(), y_norm_q1, beta=1.0) + F.smooth_l1_loss(q2_pred.float(), y_norm_q2, beta=1.0)
        inv_logits = trainer.encoder.inverse_dynamics(z_emb[:, :-1], z_emb[:, 1:])
        loss_h = F.cross_entropy(inv_logits[0].reshape(-1, 3).float(), act_train[:, :-1, 0].reshape(-1).long())
        loss_j = F.cross_entropy(inv_logits[1].reshape(-1, 2).float(), act_train[:, :-1, 2].reshape(-1).long())
        inv_loss = 0.5 * (loss_h + loss_j)
        total_loss = critic_loss + trainer.inv_dyn_weight * inv_loss
    del frames
    events["online_enc_critic"][1].record()

    # 5. Critic + Encoder Backward
    events["backward_critic"][0].record()
    trainer.encoder_opt.zero_grad(set_to_none=True)
    trainer.critic_opt.zero_grad(set_to_none=True)
    total_loss.backward()
    torch.nn.utils.clip_grad_norm_(trainer.encoder.parameters(), trainer.grad_clip)
    torch.nn.utils.clip_grad_norm_(trainer.critic.parameters(), trainer.grad_clip)
    trainer.encoder_opt.step()
    trainer.critic_opt.step()
    events["backward_critic"][1].record()

    # 6. Actor + Alpha
    events["actor_alpha"][0].record()
    with torch.amp.autocast("cuda", dtype=trainer._amp_dtype, enabled=trainer._use_amp):
        q_pi, ent_pi = trainer._compute_expected_q_and_entropy(feat.detach(), trainer.critic, "Level", False)
        actor_loss = -(2.0 * q_pi + trainer.alpha * ent_pi).mean()
    trainer.actor_opt.zero_grad(set_to_none=True)
    actor_loss.backward()
    torch.nn.utils.clip_grad_norm_(trainer.actor.parameters(), trainer.grad_clip)
    trainer.actor_opt.step()
    events["actor_alpha"][1].record()

    # 7. Soft Update
    events["soft_update"][0].record()
    trainer._soft_update(trainer.encoder, trainer.target_encoder)
    trainer._soft_update(trainer.critic, trainer.target_critic)
    events["soft_update"][1].record()

    torch.cuda.synchronize()
    tot = 0.0
    for s in stages:
        ms = events[s][0].elapsed_time(events[s][1])
        tot += ms
        print(f"  {s:>20}: {ms:8.2f} ms")
    print(f"  {'TOTAL GPU':>20}: {tot:8.2f} ms")


def main() -> None:
    print("=" * 76)
    print("CUPHEAD RL — ЕДИНЫЙ ДИАГНОСТИЧЕСКИЙ КОМПЛЕКС")
    print("=" * 76)
    print("Выберите режим проверки:")
    print("  [1] Только GPU/RAM бенчмарки и CUDA Profiler (без игры, Тесты 3 + 4)")
    print("  [2] Только Live-проверка игры (SHM, Rewired, окно ресета, Тесты 1 + 2)")
    print("  [3] Прогнать ВСЁ подряд (полная сквозная проверка всех 4 тестов с игрой)")
    choice = input("Ваш выбор [1/2/3] (Enter = 3): ").strip() or "3"

    win_sec = 4.0
    if choice in ("2", "3"):
        test_live_pipeline("config.yaml")
        win_sec = test_death_to_combat_window("config.yaml", runs=3)

    if choice in ("1", "3"):
        test_buffer_and_wddm_gap("config.yaml", target_window_s=win_sec)
        test_cuda_events_breakdown("config.yaml")

    print("\n" + "=" * 76)
    print("ВСЕ ВЫБРАННЫЕ ПРОВЕРКИ ЗАВЕРШЕНЫ.")
    print("=" * 76)


if __name__ == "__main__":
    main()
