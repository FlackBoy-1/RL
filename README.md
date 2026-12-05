# Cuphead RL Agent — Автономный Deep RL для обучения игры в Cuphead

[![Version](https://shields.io)]()
[![Python](https://shields.io)](https://python.org)
[![PyTorch](https://shields.io)](https://pytorch.org)
[![License](https://shields.io)](LICENSE)

**Cuphead RL** — автономный Off-Policy агент глубокого обучения с подкреплением (End-to-End Deep RL), который обучается играть в [Cuphead](https://steampowered.com) исключительно на основе визуального потока (RGB-пиксели `256×144`) и базовых HUD-параметров персонажа.

### Ключевые особенности и R&D-показатели (`v1.0.0`):
- **Честное зрение (Pure Vision):** Вся пространственная и тактическая информация извлекается нейросетью из видеопотока (`CoordConv + IMPALA-ResNet + Spatial Attention + LayerNorm + GRU(256) + Inverse Dynamics`).
- **Сверхнизкая задержка цикла (`Lat p95 = 1.7–2.2 мс`):** Захват кадра `256×144` напрямую из рендера Unity через Win32 Shared Memory + инференс в `FP16` на RTX 3050 + инжекция управления в `Rewired`.
- **Адаптивный разгон до `8.0x` (`HardwareGuard`):** Двусторонний контроль температуры GPU/CPU и задержки шага `p95` автоматически разгоняет движок `Time.timeScale` вплоть до `8.0x` (~60–180 шагов/сек) с мгновенным сбросом на `1.0x` по клавише **`F8`**.
- **Сжатие буфера RAM (`~22.4x`):** Хранение последовательностей реплеев (`8 Burn-in + 16 Train`) со сжатием JPEG на лету через `simplejpeg` + аугментации `GPU DrQ` и `Color Jitter`.
- **Нативный R&D-дашборд (`DearPyGui`):** Отдельный процесс ОС с KPI-плашками, графиками прогресса по боссам, аналитикой смертей по фазам и визуализацией внимания нейросети (`Live X-Ray + Attention`).

---

## 📁 Структура проекта (`v1.0.0`)

```text
.
├── main.py                  # Асинхронный цикл Actor-Learner, сквозные счётчики, SQLite и CLI
├── config.yaml              # Гиперпараметры SAC, награды, GRU, лимиты CPU/GPU/RAM
├── README.md                # Документация проекта
├── PROGRESS.md              # Чек-лист и дорожная карта итераций
│
├── mod_bridge/              # Кастомный C# мод для BepInEx (CupheadRLBridge.dll)
│   ├── CupheadRLBridge.csproj
│   ├── Plugin.cs            # Инициализация, Harmony, управление Time.timeScale и клавиша F8
│   ├── GameHooks.cs         # Хуки урона, парирования, фаз, смертей, телепортации SceneLoader
│   ├── BridgeServer.cs      # TCP-сервер телеметрии, Win32 Shared Memory (256x144), патч Rewired
│   └── InGameOverlay.cs     # Внутриигровой HUD, Input Viewer и свободный ресайз окна 16:9
│
├── env/
│   ├── cuphead_env.py       # gymnasium.Env (step, reset с авто-ретраем, пауза при Esc/выходе)
│   ├── frame_provider.py    # Захват 256x144 (Shared Memory / BetterCam) + стек 4 кадров
│   ├── actuator.py          # Факторизованные рычаги (Ground/Plane) + Selective Sticky / vgamepad
│   └── telemetry_client.py  # Асинхронный TCP-клиент связи с BridgeServer
│
├── models/
│   ├── vision_core.py       # CoordConv + IMPALA-ResNet + Spatial Attention + LayerNorm + GRU + InvDyn
│   └── policy_heads.py      # MultiDiscreteActor + TwinQCritic с нормализацией PopArt
│
├── training/
│   ├── sac_trainer.py       # Recurrent Multi-Discrete SAC + GPU DrQ + Color Jitter + freeze_cnn
│   ├── seq_buffer.py        # Сжатый JPEG-буфер последовательностей (simplejpeg + Burn-in)
│   └── rewards.py           # Двухфазная система наград + бонус перехода между фазами
│
└── utils/
    ├── hardware_guard.py    # Мониторинг GPU/CPU/RAM и адаптивный круиз-контроль скорости
    ├── hot_config.py        # Двусторонняя горячая перезагрузка config.yaml
    └── dashboard.py         # Нативный GUI-дашборд на DearPyGui (отдельный процесс ОС)
```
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

### 3. Запуск обучения и оценки
```cmd
:: Обучение с нуля на первом боссе с открытием окна графиков и Live X-Ray
C:\RL\.venv\Scripts\python.exe main.py train --boss Veggies --dashboard

:: Продолжение обучения с сохранённого чекпоинта
C:\RL\.venv\Scripts\python.exe main.py train --boss Veggies --checkpoint checkpoints/latest.pt --dashboard

:: Честный прогон на 1.0x скорости через BetterCam + vgamepad
C:\RL\.venv\Scripts\python.exe main.py eval --checkpoint checkpoints/best_winrate.pt --episodes 20
```

---

## 📊 Дорожная карта (Roadmap)

| Итерация | Цель                                                                 | Статус       |
|----------|----------------------------------------------------------------------|--------------|
| **1**    | Среда, C#-мод и HUD (`mod_bridge/`, `env/`)                         | ✅ Завершено |
| **2**    | Ядро зрения, Сжатый буфер и Дашборд (`models/`, `utils/`)           | ✅ Завершено |
| **3**    | Фундамент 1-го острова (`base_island1.pt` — Veggies, Slime, Frogs)   | 🔄 В работе  |
| **4**    | Ветвление по 2–3 островам, Воздух (`PlaneHead`, `VisualOverworldNav`)| ⬜ TODO      |
| **5**    | Дистилляция политик и Честный прогон (`EVAL`)                        | ⬜ TODO      |

---

## 📝 Лицензия

Проект распространяется под лицензией MIT.
