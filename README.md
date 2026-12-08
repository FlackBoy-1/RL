# Cuphead RL Agent — Автономный Deep RL для обучения игры в Cuphead

[![Version](https://shields.io)]()
[![Python](https://shields.io)](https://python.org)
[![PyTorch](https://shields.io)](https://pytorch.org)
[![License](https://shields.io)](LICENSE)

**Cuphead RL** — автономный Off-Policy агент глубокого обучения с подкреплением (End-to-End Deep RL), который обучается играть в [Cuphead](https://steampowered.com) исключительно на основе визуального потока (RGB-пиксели `256×144`, стек 4 кадра + межкадровые разности движения) и базовых HUD-параметров персонажа.

### Ключевые особенности и R&D-показатели (`v1.6.6`):
- **Честное зрение (Pure Vision, `InvDyn Loss = 0.33–0.46`):** Вся пространственная и тактическая информация извлекается нейросетью из видеопотока (`IMPALA-ResNet + Spatial Softmax Attention + LayerNorm + GRU(256) + Inverse Dynamics`) без аугментаций сдвига (`max_shift_px=0`), что сохраняет пиксельную точность траекторий мелких снарядов на `256×144`.
- **Асинхронный пайплайн без блокировок (`19.5–19.8 Hz` в реальном времени):** Инференс `Actor` вынесен на `CPU (threads=4)` с неблокирующей синхронизацией весов от `GPU Learner` (`RTX 3050`, `BF16`, `B=11, T=36`, `~2.4 ГБ VRAM`), что полностью устраняет фризы управления во время градиентных обновлений.
- **Длинная рекуррентная память и многошаговый TD (`seq_len=36`, `n_step=5`):** Окно GRU покрывает **`1.8 сек`** непрерывного боя (`10 Burn-in + 26 Train`), связывая телеграф-анимации босса с прилётом снарядов, а `n_step=5` (`0.25 сек`) быстро пробрасывает сигналы урона и гибели назад по времени.
- **Матричная авто-энтропия `alpha[phase, head]` (FARL) и защита освоенных фаз:** Индивидуальная температура энтропии для каждой фазы босса и каждой оси управления (`horiz`, `vert`, `jump`, `spec`) с KL-якорем освоенных фаз (`visits >= 15`), механизмом анти-стагнации `Alpha` и щадящим `[EXPLORE]` (`6.25%`, `temp=1.45`).
- **Сжатый JPEG-буфер с элитными карманами перехода (`~22x` сжатие RAM):** Кольцевой буфер (`simplejpeg`) с изоляцией `truncated`-таймаутов и защищёнными карманами для Фаз 2 и 3, включающими **`130`-шаговый мост перехода (`6.5 с`)** между фазами, лимит жизни записей (`TTL = 25` сэмплирований) и 4-ступенчатую лесенку плавного включения.
- **Единый R&D-дашборд и анализатор (`Dashboard v2.1` на `DearPyGui`):** Неблокирующий отдельный процесс ОС с фоновым опросом SQLite (`metrics.db`, поддержка веток `branch_id`) и инкрементальным чтением `events_audit.jsonl`, анти-шумовым сравнением двух прогонов на всех графиках (`[A]` vs `[B]`), выгрузкой PNG-скриншотов и визуализацией внимания нейросети (`Live X-Ray + Attention`) в реальном времени по клавише **`F8`**.

---

## 📁 Структура проекта (`v1.6.6`)

```text
.
├── main.py                  # Асинхронный оркестратор CPU Actor + GPU Learner, branch_id, чекпоинты и CLI
├── config.yaml              # Гиперпараметры Recurrent SAC (seq_len=36, n_step=5), награды, лимиты железа
├── CHANGELOG.md             # Хронологический R&D-журнал экспериментов и архитектурных решений
├── README.md                # Документация проекта (v1.6.6)
├── PROGRESS.md              # Чек-лист и дорожная карта итераций
│
├── mod_bridge/              # Кастомный C# мод для BepInEx (CupheadRLBridge.dll)
│   ├── CupheadRLBridge.csproj
│   ├── Plugin.cs            # Инициализация, Harmony, управление Time.timeScale и клавиша F8
│   ├── GameControl.cs       # Хуки урона, парирования, фаз, смертей, страховка рестарта SceneLoader
│   ├── BridgeServer.cs      # TCP-сервер телеметрии, Win32 Shared Memory (256x144), патч Rewired
│   └── InGameOverlay.cs     # Внутриигровой HUD, Input Viewer и свободный ресайз окна 16:9
│
├── env/
│   ├── cuphead_env.py       # gymnasium.Env (step, reset с авто-ретраем, нормализация фаз и осей Plane)
│   ├── frame_provider.py    # Захват 256x144 (Shared Memory / BetterCam) + стек 4 кадров
│   ├── actuator.py          # Факторизованные рычаги (Ground/Plane) + Selective Sticky / vgamepad
│   └── telemetry_client.py  # Асинхронный TCP-клиент связи с BridgeServer
│
├── models/
│   ├── vision_core.py       # IMPALA-ResNet + Spatial Softmax Attention + LayerNorm + GRU(256) + InvDyn
│   └── policy_heads.py      # MultiDiscreteActor (Ground/Plane) + TwinQCritic с PopArt-нормализацией
│
├── training/
│   ├── sac_trainer.py       # Recurrent Multi-Discrete SAC + alpha[phase, head] + KL-якорь + n_step=5
│   ├── seq_buffer.py        # Сжатый JPEG-буфер + элитные карманы со 130-шаговым мостом и TTL=25
│   └── rewards.py           # Система наград (урон, фазы, парирование, штраф таймаута)
│
└── utils/
    ├── hardware_guard.py    # Мониторинг GPU/CPU/RAM и контроль задержки шага
    ├── hot_config.py        # Двусторонняя горячая перезагрузка config.yaml
    ├── run_logger.py        # Изолированные прогоны runs/run_XXX и аудит политики (events_audit.jsonl)
    └── dashboard.py         # Единый GUI-дашборд и анализатор прогонов v2.1 на DearPyGui
```

---

## 🚀 Установка и запуск

### 1. Виртуальное окружение Python
```cmd
python -m venv C:\RL\.venv
C:\RL\.venv\Scripts\pip.exe install torch torchvision torchaudio --index-url https://pytorch.org
C:\RL\.venv\Scripts\pip.exe install -r requirements.txt
```

### 2. Сборка C#-мода (требуется установленный BepInEx 5.x в папке игры)
```cmd
cd mod_bridge
dotnet build -c Release
cd ..
```

### 3. Запуск обучения, анализа и оценки
```cmd
:: Интерактивное меню запуска (выбор режима, босса, чекпоинта и дашборда)
C:\RL\.venv\Scripts\python.exe main.py

:: Обучение с нуля на первом боссе с открытием окна графиков и Live X-Ray
C:\RL\.venv\Scripts\python.exe main.py train --boss Veggies --dashboard

:: Продолжение обучения с сохранённого чекпоинта (с автоматическим ветвлением branch_id при откате)
C:\RL\.venv\Scripts\python.exe main.py train --boss Veggies --checkpoint runs/run_020/checkpoints/best_damage.pt --dashboard

:: Автономный анализ любого прогона и сравнение графиков без запуска игры
C:\RL\.venv\Scripts\python.exe utils/dashboard.py runs/run_020

:: Честный прогон на 1.0x скорости через BetterCam + vgamepad
C:\RL\.venv\Scripts\python.exe main.py eval --checkpoint runs/run_020/checkpoints/best_winrate.pt --episodes 20
```

---

## 📊 Дорожная карта (Roadmap)

| Итерация | Цель                                                                 | Статус       |
|----------|----------------------------------------------------------------------|--------------|
| **1**    | Среда, C#-мод и HUD (`mod_bridge/`, `env/`)                         | ✅ Завершено |
| **2**    | Ядро зрения, Сжатый буфер, Асинхронный CPU/GPU пайплайн и Дашборд v2.1 | ✅ Завершено |
| **3**    | Фундамент 1-го острова (`base_island1.pt` — Veggies, Slime, Frogs)   | 🔄 В работе  |
| **4**    | Ветвление по 2–3 островам, Воздух (`PlaneHead`, `VisualOverworldNav`)| ⬜ TODO      |
| **5**    | Дистилляция политик и Честный прогон (`EVAL`)                        | ⬜ TODO      |

---

## 📝 Лицензия

Проект распространяется под лицензией MIT.
