# Cuphead RL Agent — Автономный Deep RL для обучения игры в Cuphead

[![Python](https://shields.io)](https://python.org)
[![PyTorch](https://shields.io)](https://pytorch.org)
[![License](https://shields.io)](LICENSE)

**Cuphead RL** — это автономный Off-Policy агент глубокого обучения с подкреплением (End-to-End Deep RL), который обучается играть в [Cuphead](https://steampowered.com) исключительно на основе визуального потока (RGB-пиксели) и базовых HUD-параметров персонажа.

### Ключевые принципы:
- **Честное зрение (Pure Vision):** Вся тактическая информация извлекается нейросетью из видеопотока — без датасетов, ручной цветокоррекции или чтения координат врагов.
- **Двойной контур (`TRAIN` vs `EVAL`):**
  - `TRAIN`: Аппаратный захват кадров через Unity Shared Memory (`256×144`) + инжекция ввода в Rewired.
  - `EVAL`: Внешний захват окна Windows через BetterCam + управление через виртуальный геймпад Xbox 360 (`vgamepad`).
- **Кастомный C#-мод (`CupheadRLBridge`):** Читает базовые статусы героя (HP, супер-метр, grounded), перехватывает боевые события и управляет скоростью игры/телепортацией (только в `TRAIN`).
- **Оптимизация под домашний ПК:** Асинхронные потоки (`Actor-Learner`), GPU-аугментации (`DrQ`), динамический разгон `Time.timeScale` и сжатие кадров JPEG (`~60×`) для экономии RAM.

---

## 🏗 Архитектура системы

### Визуальный энкодер (`VisionCore`)
- **CoordConv + IMPALA-ResNet + Spatial Attention:** 3 остаточных блока с MaxPooling и картами координат `(X, Y)` → вектор признаков $z_t \in \mathbb{R}^{512}$.
- **LayerNorm + GRU (256 нейронов):** Нормализация входа для стабильной работы в `FP16` и рекуррентная память на горизонте 3–5 секунд для запоминания телеграфов атак.
- **Inverse Dynamics Auxiliary Loss:** Вспомогательная голова предсказания действия по переходу $z_t \to z_{t+1}$ для фильтрации анимированного фона без разметки.

### Управление (`Actuator`)
- **Факторизованные рычаги (Multi-Discrete):** Независимые «рычаги» (Горизонталь, Вертикаль, Прыжок/Парирование, Спецдействие).
- **Always-on Fire:** Стрельба зажата программно 100% времени в бою.
- **Selective Sticky Actions:** 6% вероятность повторения горизонтального движения (`TRAIN` только).

### Алгоритм обучения и R&D-метрики
- **Recurrent Multi-Discrete SAC + PopArt:** Off-Policy с адаптивной энтропией по осям, нормализацией наград и веховым бонусом смены фаз (`+5.0`).
- **Двухфазные награды:** Без штрафа за время в фазе изучения босса → активация при winrate ≥ 50%.
- **Стратегия чекпоинтов «Звезда»:** Обучение от простых к сложным боссам с заморозкой CNN и финальной дистилляцией политик.
- **Логирование бенчмарков (`metrics.db`):** Сбор `step_latency_ms` (p50/p95/p99), коэффициента сжатия RAM, Sample Efficiency трансфера и разрыва `TRAIN vs EVAL`.

## 💻 Требования к железу

| Компонент          | Минимум              | Рекомендовано        |
|--------------------|----------------------|---------------------|
| **CPU**            | Intel i5-11400       | 6C/12T, ~3.0 ГГц    |
| **RAM**            | 16 GB                | 16+ GB (~5 ГБ свободных) |
| **GPU**            | NVIDIA GTX 1660      | RTX 3050 (8 GB VRAM)|
| **OS**             | Windows 10/11        | —                   |

## 📁 Структура проекта

```text
.
├── main.py                  # Точка входа: train / eval / distill + Dashboard
├── config.yaml              # Гиперпараметры SAC, награды, GRU, лимиты CPU/GPU/RAM
│
├── mod_bridge/              # C#-мод для BepInEx (CupheadRLBridge.csproj)
│   ├── Plugin.cs            # Инициализация мода и Harmony-патчи
│   ├── GameHooks.cs         # Хуки урона, парирования, фаз, HUD
│   ├── BridgeServer.cs      # Сокет команд + инжекция Rewired + Graphics.Blit
│   └── InGameOverlay.cs     # Внутриигровой HUD (Attempt, Reward, HP%, Input Viewer)
│
├── env/
│   ├── cuphead_env.py       # gymnasium.Env (step, reset, авто-рестарт)
│   ├── frame_provider.py    # Захват 256x144 (Shared Memory / BetterCam) + стек кадров
│   ├── actuator.py          # Отправка рычагов в C# мод / vgamepad + Sticky
│   └── telemetry_client.py  # Асинхронный клиент связи с BridgeServer
│
├── models/
│   ├── vision_core.py       # CoordConv + IMPALA-ResNet + Attention + LayerNorm + GRU + Inverse Dynamics
│   ├── router.py            # Маршрутизатор режима (OVERWORLD / GROUND_BOSS / PLANE_BOSS)
│   ├── overworld_nav.py     # Визуальный A* + детекция иконок боссов
│   └── policy_heads.py      # Unified Actor-Critic с PopArt + Multi-Discrete головами
│
├── training/
│   ├── sac_trainer.py       # Асинхронный цикл Actor-Learner (SAC + GPU DrQ + Color Jitter)
│   ├── seq_buffer.py        # Сжатый буфер JPEG (~10 КБ/кадр) + Burn-in + RAM Guard
│   ├── rewards.py           # Двухфазный расчет наград + бонус смены фаз
│   ├── checkpoints.py       # Умное сохранение (best_winrate / best_damage) + заморозка CNN
│   └── distill.py           # Слияние экспертов в финальную модель (Policy Distillation)
│
└── utils/
    ├── hardware_guard.py    # Мониторинг CPU/GPU/RAM, авто-разгон Time.timeScale
    ├── hot_config.py        # Hot-Reload параметров config.yaml
    └── dashboard.py         # GUI на DearPyGui + SQLite metrics.db (Графики ХП, X-Ray, Бенчмарки)
```

---

## 🚀 Установка и запуск

### 1. Создание виртуального окружения Python
```cmd
python -m venv C:\RL\.venv
C:\RL\.venv\Scripts\pip.exe install torch torchvision torchaudio --index-url https://pytorch.org
C:\RL\.venv\Scripts\pip.exe install -r requirements.txt
```

### 2. Сборка C#-мода
```cmd
cd mod_bridge
dotnet restore
dotnet build -c Release
```

### 3. Запуск режимов
```cmd
C:\RL\.venv\Scripts\python.exe main.py train --config config.yaml
C:\RL\.venv\Scripts\python.exe main.py eval --config config.yaml
C:\RL\.venv\Scripts\python.exe main.py distill --expert-paths model_a.pt model_b.pt model_c.pt
```

---

## 📊 План итераций (Roadmap)

| Итерация | Цель                                                                 | Статус       |
|----------|----------------------------------------------------------------------|--------------|
| **1**    | Среда, C#-мод и HUD (`mod_bridge/`, `env/`)                         | 🔄 В работе  |
| **2**    | Ядро зрения, Сжатый буфер и Дашборд (`models/`, `utils/`)           | 🔄 В работе  |
| **3**    | Фундамент 1-го острова (`base_island1.pt`)                          | ⬜ TODO      |
| **4**    | Ветвление по 2–3 островам, Воздух (`PlaneHead`, `VisualOverworldNav`)| ⬜ TODO      |
| **5**    | Дистилляция и Честный прогон (`EVAL`)                               | ⬜ TODO      |

---

## 📝 Лицензия

Этот проект открыт под лицензией MIT. См. файл [LICENSE](LICENSE) для деталей.