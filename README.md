# Cuphead RL Agent — Автономный Deep RL для обучения игры в Cuphead

[![Python](https://img.shields.io/badge/python-3.8+-blue.svg)]()
[![PyTorch](https://img.shields.io/badge/pytorch-2.0+-red.svg)]()
[![License](https://img.shields.io/badge/license-MIT-yellow.svg)]()

---

## 🎮 Концепция проекта

**Cuphead RL** — это автономный Off-Policy агент глубокого обучения с подкреплением (End-to-End Deep RL), который обучается играть в [Cuphead](https://store.steampowered.com/app/268200/Cuphead/) исключительно на основе визуального потока (RGB-пиксели) и базовых HUD-параметров персонажа.

### Ключевые принципы:
- **Честное зрение (Pure Vision):** Вся тактическая информация извлекается нейросетью из видеопотока — без датасетов, ручной цветокоррекции или чтения координат врагов.
- **Двойной контур (`TRAIN` vs `EVAL`):**
  - `TRAIN`: Аппаратный захват кадров через Unity Shared Memory (`256×144`) + инжекция ввода в Rewired.
  - `EVAL`: Внешний захват окна Windows через BetterCam + управление через виртуальный геймпад Xbox 360.
- **Кастомный C#-мод (`CupheadRLBridge`):** Читает базовые статусы героя (HP, супер-метр, grounded), перехватывает боевые события и управляет скоростью игры/телепортацией (только в `TRAIN`).
- **Оптимизация под домашний ПК:** Асинхронные потоки, динамический разгон GPU/CPU, сжатие кадров JPEG для экономии RAM.

---

## 🏗 Архитектура системы

### Визуальный энкодер (`VisionCore`)
- **IMPALA-ResNet + Spatial Attention:** 3 остаточных блока с MaxPooling → вектор признаков \(z_t \in \mathbb{R}^{512}\).
- **CoordConv:** Подмешивание каналов координат `(X, Y)` для понимания абсолютного положения героя.
- **GRU (256 нейронов):** Рекуррентная память на горизонте 3–5 секунд для запоминания телеграфов атак.
- **Inverse Dynamics Auxiliary Loss:** Отфильтровывает анимированный фон без разметки.

### Управление (`Actuator`)
- **Факторизованные рычаги (Multi-Discrete):** Независимые «рычаги» (Горизонталь, Вертикаль, Прыжок/Парирование, Спецдействие).
- **Always-on Fire:** Стрельба зажата программно 100% времени в бою.
- **Selective Sticky Actions:** 6% вероятность повторения горизонтального движения (`TRAIN` только).

### Алгоритм обучения
- **Recurrent Multi-Discrete SAC + PopArt + RND:** Off-Policy с адаптивной энтропией, нормализацией наград и модулем любопытства.
- **Двухфазные награды:** Без штрафа за время в фазе изучения босса → активация при winrate ≥ 50%.
- **Стратегия чекпоинтов «Звезда»:** Обучение от простых к сложным боссам с заморозкой CNN.

## 💻 Требования к железу

| Компонент          | Минимум              | Рекомендовано        |
|--------------------|----------------------|---------------------|
| **CPU**            | Intel i5-11400       | 6C/12T, ~3.0 ГГц    |
| **RAM**            | 16 GB                | 16+ GB (~5 ГБ свободных) |
| **GPU**            | NVIDIA GTX 1660      | RTX 3050 (8 GB VRAM)|
| **OS**             | Windows 10/11        | —                   |

---

## 📁 Структура проекта

```text
cuphead_rl/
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
│   ├── vision_core.py       # CoordConv + IMPALA-ResNet + Attention + GRU + Inverse Dynamics
│   ├── rnd_module.py        # Модуль любопытства (RND) для многофазных боссов
│   ├── router.py            # Маршрутизатор режима (OVERWORLD / GROUND_BOSS / PLANE_BOSS)
│   ├── overworld_nav.py     # Визуальный A* + детекция иконок боссов
│   └── policy_heads.py      # Unified Actor-Critic с PopArt + Multi-Discrete головами
│
├── training/
│   ├── sac_trainer.py       # Асинхронный цикл Actor-Learner (SAC + DrQ + Color Jitter)
│   ├── seq_buffer.py        # Сжатый буфер JPEG (~10 КБ/кадр) + Burn-in + RAM Guard
│   ├── rewards.py           # Двухфазный расчет наград
│   ├── checkpoints.py       # Умное сохранение (best_winrate / best_damage) + заморозка CNN
│   └── distill.py          # Слияние экспертов в финальную модель (Policy Distillation)
│
└── utils/
    ├── hardware_guard.py    # Мониторинг CPU/GPU/RAM, авто-разгон Time.timeScale, Toast
    ├── hot_config.py        # Hot-Reload параметров config.yaml
    └── dashboard.py         # GUI на DearPyGui + SQLite (Графики ХП, X-Ray, Пульт)
```

---

## 🚀 Установка и запуск

### 1. Клонирование/создание проекта
```bash
cd c:/RL
mkdir -p cuphead_rl
cd cuphead_rl
git init
```

### 2. Создание виртуального окружения Python
```bash
python -m venv .venv
.venv\Scripts\activate
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install gymnasium pygame simplejpeg pynvml psutil dearpygui sqlite3
```

### 3. Сборка C#-мода (опционально, если есть .NET SDK)
```bash
cd mod_bridge
dotnet restore
dotnet build -c Release
```

### 4. Запуск обучения
```bash
python main.py train --config config.yaml
```

### 5. Запуск в режиме EVAL (честный прогон)
```bash
python main.py eval --config config.yaml
```

### 6. Дистилляция финальной модели
```bash
python main.py distill --expert_paths model_a.pt model_b.pt model_c.pt
```

---

## 📊 План итераций (Roadmap)

| Итерация | Цель                                                                 | Статус    |
|----------|----------------------------------------------------------------------|-----------|
| **1**    | Среда, C#-мод и HUD (`mod_bridge/`, `env/`)                         | ⬜ TODO   |
| **2**    | Ядро зрения, Сжатый буфер и Дашборд (`models/`, `utils/`)           | ⬜ TODO   |
| **3**    | Фундамент 1-го острова (`base_island1.pt`)                          | ⬜ TODO   |
| **4**    | Ветвление по 2–3 островам, Воздух (`PlaneHead`, `VisualOverworldNav`)| ⬜ TODO   |
| **5**    | Дистилляция и Честный прогон (`EVAL`)                               | ⬜ TODO   |

---

## 📝 Лицензия

Этот проект открыт под лицензией MIT. См. файл [LICENSE](LICENSE) для деталей.

---

## 🤝 Вклад в проект

Вклады приветствуются! Пожалуйста, открывайте [issue](https://github.com/FlackBoy-1/cuphead-rl-agent/issues) для отчета об ошибках или предложений по улучшению.
