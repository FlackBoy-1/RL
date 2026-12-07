"""
bench_cpu_actor.py — Живой боевой бенчмарк: GPU Actor vs CPU Actor в реальной игре Cuphead.
Перед запуском откройте Cuphead (в бою или на карте мира).
Запуск: python bench_cpu_actor.py
"""

import copy
import threading
import time
import numpy as np
import torch

from env.cuphead_env import CupheadEnv
from training.sac_trainer import RecurrentSACTrainer
from training.seq_buffer import SequenceReplayBuffer


def _sync_weights_gpu_to_cpu(trainer: RecurrentSACTrainer, cpu_enc: torch.nn.Module, cpu_act: torch.nn.Module) -> float:
    t0 = time.perf_counter()
    enc_sd = {k: v.detach().cpu() for k, v in trainer.encoder.state_dict().items()}
    act_sd = {k: v.detach().cpu() for k, v in trainer.actor.state_dict().items()}
    cpu_enc.load_state_dict(enc_sd)
    cpu_act.load_state_dict(act_sd)
    return (time.perf_counter() - t0) * 1000.0


def main() -> None:
    print("=" * 76)
    print("ЖИВОЙ БОЕВОЙ БЕНЧМАРК: GPU ACTOR vs CPU ACTOR В РЕАЛЬНОЙ ИГРЕ CUPHEAD")
    print("=" * 76)

    trainer = RecurrentSACTrainer("config.yaml")
    device = trainer.device
    cpu_device = torch.device("cpu")

    env = CupheadEnv(config_path="config.yaml", mode="train", mock_mode=False)
    env.set_time_scale(1.0)

    gpu_enc = copy.deepcopy(trainer.encoder).to(device).eval()
    gpu_act = copy.deepcopy(trainer.actor).to(device).eval()

    cpu_enc = copy.deepcopy(trainer.encoder).to(cpu_device).float().eval()
    cpu_act = copy.deepcopy(trainer.actor).to(cpu_device).float().eval()
    for p in cpu_enc.parameters():
        p.requires_grad = False
    for p in cpu_act.parameters():
        p.requires_grad = False

    sync_ms = _sync_weights_gpu_to_cpu(trainer, cpu_enc, cpu_act)
    print(f"[0] Синхронизация весов GPU -> CPU: {sync_ms:.2f} ms")

    # 1. Эталонный живой бой на GPU без фонового обучения
    print("\n[1] Запуск Раунда 1 (живой бой на GPU без конкуренции)...")
    buf = SequenceReplayBuffer(capacity=5000, seq_len=24, jpeg_quality=85)
    obs, info = env.reset(options={"attempt": 0})
    h_gpu = gpu_enc.init_hidden(1, device)

    gpu_inf_ms = []
    gpu_step_ms = []
    done = False
    steps_r1 = 0
    t_r1_start = time.perf_counter()

    while not done and steps_r1 < 220:
        t_loop = time.perf_counter()
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=trainer._amp_dtype, enabled=trainer._use_amp):
            t0 = time.perf_counter()
            f_t = torch.from_numpy(obs["frames"]).unsqueeze(0).to(device, non_blocking=True)
            h_t = torch.from_numpy(obs["hud"]).unsqueeze(0).to(device, non_blocking=True)
            feat, h_gpu, _, attn = gpu_enc(f_t, h_t, h_gpu)
            acts_t, _, _ = gpu_act.sample(feat, level_mode="Level", deterministic=False)
            action = acts_t.squeeze(0).cpu().tolist()
            _ = attn.squeeze(0).squeeze(0).float().cpu().numpy()
            torch.cuda.synchronize()
            gpu_inf_ms.append((time.perf_counter() - t0) * 1000.0)

        next_obs, rew, term, trunc, step_info = env.step(action)
        done = term or trunc
        cur_rgb = np.transpose(obs["frames"][-3:], (1, 2, 0))
        recorded_action = step_info.get("applied_action", action)
        buf.add(latest_rgb=cur_rgb, hud=obs["hud"], action=recorded_action, reward=rew, done=done)

        obs = next_obs
        steps_r1 += 1
        elapsed = time.perf_counter() - t_loop
        if elapsed < 0.050:
            time.sleep(0.050 - elapsed)
        gpu_step_ms.append((time.perf_counter() - t_loop) * 1000.0)

    r1_hz = steps_r1 / max(0.05, time.perf_counter() - t_r1_start)
    print(
        f"    Итог GPU-боя ({steps_r1} шагов, {r1_hz:.2f} Hz): "
        f"инференс p50={np.percentile(gpu_inf_ms, 50):.2f} ms, p95={np.percentile(gpu_inf_ms, 95):.2f} ms | "
        f"полный шаг p50={np.percentile(gpu_step_ms, 50):.2f} ms, max={np.max(gpu_step_ms):.2f} ms"
    )

    # 2. Подбор оптимального числа потоков CPU при работающей игре Cuphead
    print("\n[2] Подбор потоков CPU при открытой игре Cuphead:")
    best_threads = 2
    best_p95 = 9999.0
    sample_frames = obs["frames"]
    sample_hud = obs["hud"]

    for n_thr in (1, 2, 4, 6):
        torch.set_num_threads(n_thr)
        h_c = cpu_enc.init_hidden(1, cpu_device)
        c_times = []
        with torch.inference_mode():
            for _ in range(10):
                feat_c, h_c, _, _ = cpu_enc(
                    torch.from_numpy(sample_frames).unsqueeze(0),
                    torch.from_numpy(sample_hud).unsqueeze(0),
                    h_c,
                )
                cpu_act.sample(feat_c, level_mode="Level", deterministic=False)
            for _ in range(80):
                t0 = time.perf_counter()
                feat_c, h_c, _, attn_c = cpu_enc(
                    torch.from_numpy(sample_frames).unsqueeze(0),
                    torch.from_numpy(sample_hud).unsqueeze(0),
                    h_c,
                )
                acts_c, _, _ = cpu_act.sample(feat_c, level_mode="Level", deterministic=False)
                _ = acts_c.squeeze(0).tolist()
                _ = attn_c.squeeze(0).squeeze(0).numpy()
                c_times.append((time.perf_counter() - t0) * 1000.0)
        p50 = float(np.percentile(c_times, 50))
        p95 = float(np.percentile(c_times, 95))
        mx = float(np.max(c_times))
        print(f"    threads={n_thr}: p50={p50:5.2f} ms | p95={p95:5.2f} ms | max={mx:5.2f} ms")
        if p95 < best_p95:
            best_p95 = p95
            best_threads = n_thr

    # 3. Живой бой на CPU Actor (threads=best_threads) + непрерывный GPU Learner B=16, T=24
    print(f"\n[3] Запуск Раунда 2 (живой бой на CPU threads={best_threads} + непрерывный GPU Learner B=16, T=24)...")
    torch.set_num_threads(best_threads)

    while len(buf) < 60:
        cur_rgb = np.transpose(sample_frames[-3:], (1, 2, 0))
        buf.add(latest_rgb=cur_rgb, hud=sample_hud, action=[0, 0, 0, 0], reward=0.0, done=False)

    stop_learner = threading.Event()
    gpu_upd_ms = []

    def _heavy_gpu_learner():
        while not stop_learner.is_set():
            batch = buf.sample(16)
            if not batch:
                time.sleep(0.01)
                continue
            t0 = time.perf_counter()
            trainer.update(batch, level_mode="Level")
            torch.cuda.synchronize()
            gpu_upd_ms.append((time.perf_counter() - t0) * 1000.0)

    obs, info = env.reset(options={"attempt": 1})
    h_c = cpu_enc.init_hidden(1, cpu_device)

    learner_thread = threading.Thread(target=_heavy_gpu_learner, daemon=True)
    learner_thread.start()

    cpu_inf_ms = []
    cpu_step_ms = []
    done = False
    steps_r2 = 0
    t_r2_start = time.perf_counter()

    while not done and steps_r2 < 220:
        t_loop = time.perf_counter()
        with torch.inference_mode():
            t0 = time.perf_counter()
            f_t = torch.from_numpy(obs["frames"]).unsqueeze(0)
            h_t = torch.from_numpy(obs["hud"]).unsqueeze(0)
            feat_c, h_c, _, attn_c = cpu_enc(f_t, h_t, h_c)
            acts_c, _, _ = cpu_act.sample(feat_c, level_mode="Level", deterministic=False)
            action = acts_c.squeeze(0).tolist()
            _ = attn_c.squeeze(0).squeeze(0).numpy()
            cpu_inf_ms.append((time.perf_counter() - t0) * 1000.0)

        next_obs, rew, term, trunc, step_info = env.step(action)
        done = term or trunc
        obs = next_obs
        steps_r2 += 1
        elapsed = time.perf_counter() - t_loop
        if elapsed < 0.050:
            time.sleep(0.050 - elapsed)
        cpu_step_ms.append((time.perf_counter() - t_loop) * 1000.0)

    r2_dur = max(0.05, time.perf_counter() - t_r2_start)
    r2_hz = steps_r2 / r2_dur

    stop_learner.set()
    learner_thread.join(timeout=3.0)
    env.close()

    print(
        f"    Итог CPU-боя под 100% GPU нагрузкой ({steps_r2} шагов, {r2_hz:.2f} Hz):\n"
        f"      CPU инференс: p50={np.percentile(cpu_inf_ms, 50):.2f} ms | p95={np.percentile(cpu_inf_ms, 95):.2f} ms | max={np.max(cpu_inf_ms):.2f} ms\n"
        f"      Полный шаг боя: p50={np.percentile(cpu_step_ms, 50):.2f} ms | p95={np.percentile(cpu_step_ms, 95):.2f} ms | max={np.max(cpu_step_ms):.2f} ms\n"
        f"      GPU Learner за время боя: сделал {len(gpu_upd_ms)} апдейтов (avg={np.mean(gpu_upd_ms) if gpu_upd_ms else 0:.1f} ms)"
    )
    print("=" * 76)


if __name__ == "__main__":
    main()
