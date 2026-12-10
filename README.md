# Cuphead RL Agent — Автономный Deep RL для обучения игры в Cuphead на домашнем железе

[![Version](https://shields.io)]()
[![Python](https://shields.io)](https://python.org)
[![PyTorch](https://shields.io)](https://pytorch.org)
[![License](https://shields.io)](LICENSE)

> **Note for English readers:** Full English documentation is available at the bottom of this file — [jump to English Documentation](#english-documentation).  
> **Подробная архитектура, математика констант и 7 R&D-кейсов:** [ARCHITECTURE_AND_CASE_STUDIES.md](ARCHITECTURE_AND_CASE_STUDIES.md)

---

## 🇷🇺 Русская документация

**Cuphead RL** — автономный Off-Policy агент глубокого обучения с подкреплением (**Recurrent Multi-Discrete SAC**), спроектированный специально для обучения в реальном времени по пикселям экрана на одиночной потребительской видеокарте (**NVIDIA RTX 3050 8 ГБ** + **Intel Core i5-11400**, **16 ГБ ОЗУ**, Windows WDDM).

Агент воспринимает только RGB-поток (`256×144`, стек 4 кадров + каналы межкадровой разности движения) и базовые индикаторы HUD (`HP`, шкала карт `Super`, контакт с землёй `is_grounded`), а в режиме оценки (`EVAL`) полностью отключается от памяти игры и играет через внешний захват экрана (`BetterCam`) и виртуальный геймпад (`vgamepad`).

### ⚡ Аппаратный профиль и бенчмарки (`v1.8.1`)

| Компонент пайплайна | Конфигурация | Замеренная производительность |
| :--- | :--- | :--- |
| **Среда и транспорт** | Unity `60 FPS` (`frame_skip = 2`), Win32 `Shared Memory` | **`19.5–19.8 Hz`** (`50 мс/шаг`), задержка SHM `~4.2 мс` |
| **CPU Actor (инференс в бою)** | `Intel i5-11400`, `torch.set_num_threads(4)`, `FP32` | **`p50 = 17.50 мс`** (`p95 = 21.04 мс`), ноль фризов в бою |
| **GPU Learner (градиенты)** | `RTX 3050 8 ГБ`, `torch.bfloat16`, `channels_last`, `B=11, T=42` (`462` кадра) | **`978.54 мс` GPU** (`2.12 мс/кадр`), пик VRAM **`2.91 ГБ`**, WDDM `1.05x` |
| **Реплей-буфер в ОЗУ** | `80 000` шагов, `simplejpeg (q=85)` + сборка окон `torch.unfold` на GPU | **`~800 МБ` ОЗУ** (вместо `35 ГБ`), **`42.5 МБ`** по PCIe (вместо `283 МБ`) |
| **Окно перезагрузки сцены** | Пауза *Смерть -> Reset -> "Wallop!"* (`~4.0 с` на `1.0x`) | **`3` гарантированных апдейта** до появления первого хитбокса |

### 🧠 Ключевые инженерные решения

* **Зрение без `DrQ`-искажений (`IMPALA-ResNet + Spatial Softmax + Inverse Dynamics`):**
  * Вход сети состоит из текущего кадра и трёх центрированных межкадровых разностей `[I_t, dI_1, dI_2, dI_3]`, что мгновенно отделяет активный анимированный фон Cuphead от снарядов размером `4×4 px`.
  * Пространственный сдвиг `DrQ (±4 px)` намеренно отключён (`max_shift_px = 0`), так как на `256×144` он притягивает `64` ключевые точки `Spatial Softmax` к искусственным рамкам кадра и размывает тайминг прыжков.
  * Вспомогательная голова `InverseDynamicsHead` (`weight = 0.35`, `weight_decay = 0.0` у энкодера) предсказывает наблюдаемые оси (`Horizontal`, `Jump`), сохраняя остроту признаков на дистанции свыше `15 000` обновлений.
* **Рекуррентная память и многошаговый TD (`GRU(256)`, `seq_len = 42`, `n_step = 12`):**
  * Окно последовательности охватывает **`2.1 с`** боя (`10` шагов `burn-in` без градиентов в CNN + `32` шага обучения), что перекрывает полную длительность кадров неуязвимости (`2.0 с`) и телеграфы атак босса.
  * Векторизованный через `unfold` расчёт `n_step = 12` (`0.60 с`, `1.19 мс` на GPU) связывает получение контактного урона с моментом начала атаки.
* **Multi-Discrete SAC с `PopArt`, `Gumbel-Softmax` и `4×4` матрицей температур (`FARL`):**
  * Пространство действий факторизовано на 4 оси (`Ground`: `(3, 3, 2, 4)`, `Plane`: `(3, 3, 3)`) с автоматической стрельбой (`always_on_fire = true`).
  * Адаптивная нормализация наград `PopArtLayer` с инвариантным пересчётом весов в `_soft_update` удерживает устойчивый масштаб таргетов при росте наград от `0` до `+60+`.
  * Дифференцируемый проход критика через стохастический `Gumbel-Softmax (hard=True, tau=0.6)` при обучении исключает подачу OOD-векторов в критик и предотвращает вырождение редких кнопок (`Jump`, `Dash`).
  * Матрица `log_alpha[4 фазы × 4 головы]` поддерживает относительные доли от максимальной энтропии каждой кнопки `(0.26, 0.22, 0.22, 0.34)` с индивидуальными полами `[0.022, 0.032, 0.042]`.
* **Борьба с катастрофическим забыванием и Reward Hacking:**
  * Независимый **4-ступенчатый KL-якорь** (`visits >= 25`, `Base 65% -> Refined 80% -> Pro -> Master 95%`) фиксирует поведение актёра на освоенных фазах в пространстве вероятностей без заморозки общих весов сети.
  * Экономика наград закрывает известные эксплойты: уход в слепую зону за спиной босса (анти-АФК штраф + штраф за сгорание оставшихся HP при таймауте), «камикадзе-размен» (прогрессивные штрафы `-8 / -12 / -30`) и фальшивые награды при скрытом спидраннерском скипе фазы.
* **Единый R&D-дашборд (`Dashboard v2.1` на `DearPyGui`):**
  * Фоновый процесс с чтением SQLite (`WAL`, ветвление `branch_id` при откате чекпоинтов), аудитом распределения кнопок (`events_audit.jsonl`), сравнением прогонов (`[A]` vs `[B]`) и трансляцией тепловой карты внимания `Live X-Ray` по клавише **`F8`**.

### 📁 Структура репозитория / Repository Structure

```text
.
├── main.py                            # Async orchestrator (CPU Actor + GPU Learner), branch_id, checkpoints & CLI
├── config.yaml                        # Recurrent SAC hyperparameters (v1.8.1), reward shaping, hardware limits
├── ARCHITECTURE_AND_CASE_STUDIES.md   # Deep-dive architecture, constant rationale & 7 R&D post-mortem cases
├── CHANGELOG.md                       # Chronological experiment log (run_001 — run_026)
├── PROGRESS.md                        # Milestone checklist and roadmap
├── README.md                          # Bilingual documentation (RU + EN)
│
├── mod_bridge/                        # Custom C# BepInEx mod (CupheadRLBridge.dll)
│   ├── CupheadRLBridge.csproj
│   ├── Plugin.cs                      # Harmony hooks, Time.timeScale control, F8 overlay hotkey
│   ├── GameControl.cs                 # Damage, parry, phase, death hooks & SceneLoader soft-lock watchdog
│   ├── BridgeServer.cs                # Telemetry TCP server, Win32 Shared Memory (256x144), Rewired input injection
│   └── InGameOverlay.cs               # In-game HUD, input viewer & aspect-locked 16:9 window resizing
│
├── env/
│   ├── cuphead_env.py                 # gymnasium.Env (step, reset with auto-retry, Ground/Plane action mapping)
│   ├── frame_provider.py              # 256x144 capture (Shared Memory / BetterCam) + 4-frame stacker
│   ├── actuator.py                    # Factored action mapping (Ground/Plane) + Selective Sticky / vgamepad
│   └── telemetry_client.py            # Async TCP client for BridgeServer
│
├── models/
│   ├── vision_core.py                 # IMPALA-ResNet + Spatial Softmax (64) + Impoola + GRU(256) + InvDyn
│   └── policy_heads.py                # MultiDiscreteActor + TwinQCritic (Gumbel-Softmax) + PopArtLayer
│
├── training/
│   ├── sac_trainer.py                 # Recurrent Multi-Discrete SAC + alpha + KL-anchor + n_step=12
│   ├── seq_buffer.py                  # JPEG sequence replay buffer + GPU unfold + timeout isolation
│   └── rewards.py                     # Multi-phase reward calculator (damage, phase milestones, parry, anti-AFK)
│
├── utils/
│   ├── hardware_guard.py              # GPU/CPU/RAM thermal & memory watchdog
│   ├── hot_config.py                  # Hot-reloadable config.yaml manager
│   ├── run_logger.py                  # Isolated runs/run_XXX logging & policy distribution audit (events_audit.jsonl)
│   └── dashboard.py                   # DearPyGui R&D dashboard & Live X-Ray attention viewer (v2.1)
│
└── scripts/
    └── diagnose_all.py                # End-to-end SHM/Rewired check, CPU Actor benchmark & CUDA Events Profiler
```

---
## 🇬🇧 English Documentation

**Cuphead RL** is an autonomous, real-time off-policy Reinforcement Learning agent (**Recurrent Multi-Discrete SAC**) engineered from scratch to learn *Cuphead* directly from screen pixels on a single consumer GPU (**NVIDIA RTX 3050 8GB** + **Intel Core i5-11400**, **16GB RAM**, Windows WDDM).

The policy perceives only downscaled RGB frames (`256×144`, 4-frame stack with explicit inter-frame motion differences) and minimal HUD indicators (`HP`, `Super` meter, `is_grounded`). During evaluation (`EVAL` mode), all game-memory hooks are completely disabled: the agent plays strictly via external screen capture (`BetterCam`) and a virtual gamepad (`vgamepad`) at `1.0x` game speed.

### ⚡ Hardware Profile & Measured Benchmarks (`v1.8.1`)

| Subsystem | Configuration | Measured Performance |
| :--- | :--- | :--- |
| **Environment & IPC** | Unity `60 FPS` (`frame_skip = 2`), Win32 `Shared Memory` | **`19.5–19.8 Hz`** (`50 ms` step budget), `~4.2 ms` SHM latency |
| **CPU Actor (Combat Inference)** | `Intel i5-11400`, `torch.set_num_threads(4)`, `FP32` | **`p50 = 17.50 ms`** (`p95 = 21.04 ms`), zero combat freezes |
| **GPU Learner (Gradient Step)** | `RTX 3050 8GB`, `torch.bfloat16`, `channels_last`, `B=11, T=42` (`462` frames) | **`978.54 ms` GPU** (`2.12 ms/frame`), **`2.91 GB`** peak VRAM, `1.05x` WDDM ratio |
| **Compressed Replay Buffer** | `80,000` steps, `simplejpeg (q=85)` + GPU `torch.unfold` stacking | **`~800 MB` RAM** (vs `35 GB` raw), **`42.5 MB`** PCIe transfer (vs `283 MB`) |
| **Inter-Episode Reset Window** | *Death -> Scene Reload -> "Wallop!"* (`~4.0 s` at `1.0x`) | **`3` guaranteed gradient updates** before the first hitbox spawns |

### 🧠 Core Engineering & Algorithmic Highlights

* **Pure Vision Encoder without `DrQ` Artifacts (`IMPALA-ResNet + Spatial Softmax + Inverse Dynamics`):**
  * Input tensors combine the current RGB frame with three centered frame differences `[I_t, dI_1, dI_2, dI_3]`, immediately separating *Cuphead*'s heavily animated 2D backgrounds from `4×4 px` projectiles.
  * Random spatial shifts (`DrQ ±4 px`) are explicitly disabled (`max_shift_px = 0`): at `256×144`, `±4 px` border padding attracts `Spatial Softmax` (`64` keypoints) to artificial frame edges and blurs pixel-accurate jump timing.
  * An auxiliary `InverseDynamicsHead` (`weight = 0.35`, `weight_decay = 0.0` on the encoder) predicts observable movement axes (`Horizontal`, `Jump`), preventing representation collapse and loss of plasticity beyond `15,000` updates.
* **Recurrent Credit Assignment (`GRU(256)`, `seq_len = 42`, `n_step = 12`):**
  * Sequence chunks span **`2.1 s`** (`10` burn-in steps with `no_grad` through the CNN + `32` training steps), covering full `2.0 s` post-hit invulnerability frames (i-frames) and boss attack telegraphs.
  * Fully vectorized `n_step = 12` returns (`0.60 s`, `1.19 ms` on GPU via `F.pad` + `unfold` + `cumprod`) propagate contact damage penalties back to the onset of an attack.
* **Factored Multi-Discrete SAC with `PopArt`, `Gumbel-Softmax`, and `4×4` Temperature Matrix (`FARL`):**
  * Action heads are factored into 4 independent axes (`Ground`: `(3, 3, 2, 4)`, `Plane`: `(3, 3, 3)`) with `always_on_fire = true`.
  * `PopArtLayer` adaptively rescales Q-targets across multi-phase reward regimes (`0` to `+60+`) with strictly output-preserving target rescaling inside `_soft_update`.
  * Differentiable critic evaluation uses stochastic `Gumbel-Softmax (hard=True, tau=0.6)` during training (preventing out-of-distribution continuous inputs to the critic while preserving smooth gradients across all buttons) and deterministic `argmax` in `eval`.
  * A `4 phases × 4 heads` temperature matrix (`log_alpha`) maintains relative entropy targets `(0.26, 0.22, 0.22, 0.34)` of each head's `ln(K_i)` with phase-specific floors `[0.022, 0.032, 0.042]`.
* **Continual Learning & Anti-Reward-Hacking:**
  * A **4-stage functional KL-anchor** (`visits >= 25`, `Base 65% -> Refined 80% -> Pro -> Master 95%`) regularizes policy divergence exclusively on mastered phase frames without freezing shared network weights.
  * Reward shaping eliminates discovered exploits: blind-spot corner camping (anti-AFK penalty + remaining-HP burn penalty on episode timeout), close-range "kamikaze" trading (progressive HP penalties `-8 / -12 / -30`), and false damage spikes from triggering *Cuphead*'s secret Root Pack Onion skip.
* **Live R&D Observability (`Dashboard v2.1` on `DearPyGui`):**
  * Separate OS process polling SQLite (`WAL` mode with automatic `branch_id` branching on checkpoint rollbacks) and `events_audit.jsonl`, supporting side-by-side run comparison (`[A]` vs `[B]`) and real-time `Live X-Ray + Attention` visualization via `F8`.

---

## 🚀 Установка и запуск / Installation & Usage

### 1. Окружение Python / Python Environment (Python 3.10–3.11 + CUDA)
```cmd
python -m venv C:\RL\.venv
C:\RL\.venv\Scripts\pip.exe install torch torchvision torchaudio --index-url https://pytorch.org
C:\RL\.venv\Scripts\pip.exe install -r requirements.txt
```

### 2. Сборка C#-мода / Build C# Mod (BepInEx 5.x required in Cuphead folder)
```cmd
cd mod_bridge
dotnet build -c Release
cd ..
```

### 3. Основные команды / CLI Commands
```cmd
:: Интерактивное меню запуска / Interactive launcher menu
C:\RL\.venv\Scripts\python.exe main.py

:: Обучение с нуля с графиками и Live X-Ray (F8) / Train from scratch with Dashboard & X-Ray
C:\RL\.venv\Scripts\python.exe main.py train --boss Veggies --dashboard

:: Продолжение с чекпоинта (ветвление branch_id) / Resume from checkpoint
C:\RL\.venv\Scripts\python.exe main.py train --boss Veggies --checkpoint runs/run_024/checkpoints/best_damage.pt --dashboard

:: Автономный анализ прогона без запуска игры / Offline run inspection & A/B comparison
C:\RL\.venv\Scripts\python.exe utils/dashboard.py runs/run_026

:: Диагностика железа, CPU Actor и CUDA Profiler / Hardware & CUDA Events Profiler
C:\RL\.venv\Scripts\python.exe scripts/diagnose_all.py

:: Честный прогон на 1.0x (BetterCam + vgamepad) / Honest 1.0x evaluation
C:\RL\.venv\Scripts\python.exe main.py eval --checkpoint runs/run_024/checkpoints/best_winrate.pt --episodes 20
```

---

## 📝 Лицензия / License

Проект распространяется под лицензией MIT / Released under the MIT License.

---

## 💖 Поддержка проекта / Support the Project

* **🇷🇺 RU:** Все эксперименты в этом репозитории сейчас обучаются на одной домашней видеокарте **RTX 3050 (8 ГБ)** и **16 ГБ ОЗУ**. Если архитектура, бенчмарки или разбор R&D-кейсов оказались для вас полезными и вы хотите поддержать сбор на апгрейд железа для ускорения обучения на всех островах *Cuphead*, поддержать проект можно через **[DonationAlerts](https://www.donationalerts.com/r/flackboy)**.
* **🇬🇧 EN:** All experiments in this repository are currently trained on a single consumer **RTX 3050 (8GB)** and **16GB RAM**. If you find the architecture, benchmarks, or post-mortem case studies useful and would like to help fund a GPU/RAM upgrade for faster training across all *Cuphead* islands, you can support the project via **[DonationAlerts](https://www.donationalerts.com/r/flackboy)**.
