import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.cuphead_env import CupheadEnv
from training.sac_trainer import RecurrentSACTrainer


def run_live_audit(
    config_path: str = "config.yaml",
    ckpt_path: str = r"checkpoints\latest.pt",
    episodes: int = 2,
) -> None:
    print("=" * 76)
    print(f"ЖИВОЙ БОЕВОЙ АУДИТ МОДЕЛИ В ИГРЕ ({ckpt_path})")
    print("=" * 76)

    if not Path(ckpt_path).exists():
        print(f"[ОШИБКА] Чекпоинт не найден: {ckpt_path}")
        return

    trainer = RecurrentSACTrainer(config_path)
    meta = trainer.load_checkpoint(ckpt_path)
    trainer.encoder.eval()
    trainer.actor.eval()
    trainer.critic.eval()

    q1_mu, q1_sig = trainer.critic.q1_head.mu.item(), trainer.critic.q1_head.sigma.item()
    alpha = trainer.alpha.item()
    print(f"1. Чекпоинт: Ep={meta.get('episode')}, Steps={meta.get('total_steps')}, Upd={trainer.update_steps}")
    print(f"   PopArt: mu={q1_mu:.4f}, sigma={q1_sig:.4f} | Alpha={alpha:.4f}")

    env = CupheadEnv(config_path=config_path, mode="train", target_boss="Veggies")
    try:
        all_probs = {0: [], 1: [], 2: [], 3: []}
        all_z = []
        all_actions = []
        all_q_vals = []
        attn_stds = []

        for ep in range(1, episodes + 1):
            obs, info = env.reset(options={"boss_name": "Veggies", "attempt": ep})
            env.set_time_scale(1.0)
            hidden = None
            ep_steps = 0
            done = False

            while not done and ep_steps < 600:
                with torch.inference_mode(), torch.amp.autocast(
                    "cuda", dtype=trainer._amp_dtype, enabled=trainer._use_amp
                ):
                    f_t = torch.from_numpy(obs["frames"]).unsqueeze(0).to(trainer.device)
                    h_t = torch.from_numpy(obs["hud"]).unsqueeze(0).to(trainer.device)
                    feat, hidden, z_t, attn_t = trainer.encoder(f_t, h_t, hidden)
                    probs_list, _ = trainer.actor.evaluate_probs(feat, level_mode=info.get("level_mode", "Level"))
                    acts_t, _, _ = trainer.actor.sample(
                        feat, level_mode=info.get("level_mode", "Level"), deterministic=False
                    )
                    q1_d, q2_d = trainer.critic.forward_denorm(
                        feat, acts_t, level_mode=info.get("level_mode", "Level")
                    )

                for ax_i, p_ax in enumerate(probs_list):
                    all_probs[ax_i].append(p_ax.squeeze(0).float().cpu().numpy())
                all_z.append(z_t.squeeze(0).float().cpu())
                all_q_vals.append(torch.min(q1_d, q2_d).item())
                attn_stds.append(float(attn_t.float().std().item()))

                act_list = acts_t.squeeze(0).cpu().tolist()
                obs, _, term, trunc, info = env.step(act_list)
                applied = info.get("applied_action", act_list)
                all_actions.append(applied)
                done = term or trunc
                ep_steps += 1

            print(
                f"   Бой #{ep}: шагов={ep_steps}, время={info.get('episode_timer', 0.0):.1f}s, "
                f"урон боссу={100.0 - info.get('boss_hp_percent', 100.0):.1f}%, награда={info.get('episode_reward', 0.0):.2f}"
            )

        z_seq = torch.stack(all_z, dim=0)
        z_norm = z_seq.norm(dim=-1).mean().item()
        z_step_diff = (z_seq[1:] - z_seq[:-1]).norm(dim=-1).mean().item()
        print(
            f"\n2. Живое восприятие (VisionCore): ||z||={z_norm:.2f} | Сдвиг за 1 тик={z_step_diff:.4f} "
            f"({(z_step_diff / max(z_norm, 1e-6)) * 100:.1f}%) | Attn std={np.mean(attn_stds):.4f}"
        )

        if len(all_z) >= 2:
            z_gpu = z_seq.to(trainer.device)
            acts_gpu = torch.tensor(all_actions, dtype=torch.long, device=trainer.device)
            with torch.no_grad():
                inv_logits = trainer.encoder.inverse_dynamics(z_gpu[:-1], z_gpu[1:])
                acc_h = (inv_logits[0].argmax(dim=-1) == acts_gpu[:-1, 0]).float().mean().item() * 100.0
                acc_j = (inv_logits[1].argmax(dim=-1) == acts_gpu[:-1, 2]).float().mean().item() * 100.0
                loss_h = F.cross_entropy(inv_logits[0].float(), acts_gpu[:-1, 0]).item()
                loss_j = F.cross_entropy(inv_logits[1].float(), acts_gpu[:-1, 2]).item()
            print(
                f"3. Inverse Dynamics в реальном бою: Loss={0.5 * (loss_h + loss_j):.4f} (случайно: 0.896) | "
                f"Точность Horiz={acc_h:.1f}% (случ. 33.3%), Jump={acc_j:.1f}% (случ. 50.0%)"
            )

        print("4. Реактивность политики (Среднее +- Разброс std по кадрам боя):")
        axis_names = [
            "Horiz [None, L, R]",
            "Vert  [None, U, D]",
            "Jump  [No, Jump] ",
            "Spec  [No,Dash,Lk,EX]",
        ]
        for ax_i, name in enumerate(axis_names):
            arr = np.stack(all_probs[ax_i], axis=0)
            mean_p = [round(float(x), 3) for x in arr.mean(axis=0)]
            std_p = [round(float(x), 3) for x in arr.std(axis=0)]
            max_conf = float(arr.max(axis=-1).mean())
            print(f"   - {name}: mean={mean_p} | std_по_времени={std_p} | ср.уверенность={max_conf * 100:.1f}%")

        print(
            f"5. Оценка критика Q(s, a) в бою: min={min(all_q_vals):.2f}, "
            f"mean={np.mean(all_q_vals):.2f}, max={max(all_q_vals):.2f}"
        )
    finally:
        env.close()


if __name__ == "__main__":
    run_live_audit()
