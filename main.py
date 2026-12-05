"""
main.py — Точка входа для Cuphead RL Agent

Режимы:
  - train: Обучение в режиме TRAIN (Shared Memory + Rewired)
  - eval: Инференс в режиме EVAL (BetterCam + vgamepad)
  - distill: Дистилляция нескольких экспертов в одну модель
"""

import argparse
import multiprocessing
import os
import sys

# Проверка наличия GPU CUDA
try:
    import torch
    if not torch.cuda.is_available():
        print("⚠️  CUDA не доступен! Требуется NVIDIA GPU для обучения.")
        sys.exit(1)
    print(f"✅ PyTorch {torch.__version__} + CUDA {torch.version.cuda}")
except ImportError:
    print("❌ PyTorch не установлен! Установите: pip install torch torchvision torchaudio")
    sys.exit(1)


def load_config(config_path="config.yaml"):
    """Загрузка конфигурации из YAML файла."""
    import yaml
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_training(config=None):
    """Функция для запуска обучения (будет реализована в training/sac_trainer.py)."""
    print("\n🎮 Режим: TRAINING")
    print("=" * 50)
    # Здесь будет асинхронный цикл Actor-Learner
    pass


def run_eval(config=None):
    """Функция для запуска инференса в режиме EVAL."""
    print("\n👁️  Режим: EVAL (BetterCam + vgamepad)")
    print("=" * 50)
    # Здесь будет запуск инференса с внешним захватом
    pass


def run_distillation(expert_paths=None, output_path="final_model.pt"):
    """Функция для дистилляции нескольких экспертов в одну модель."""
    print("\n🧪 Режим: DISTILLATION")
    print("=" * 50)
    # Здесь будет сбор реплеев и обучение монолитной модели
    pass


def main():
    parser = argparse.ArgumentParser(description="Cuphead RL Agent — Main Entry Point")
    parser.add_argument("mode", choices=["train", "eval", "distill"], help="Режим работы: train / eval / distill")
    parser.add_argument("--config", type=str, default="config.yaml", help="Путь к config.yaml")
    parser.add_argument("--expert-paths", type=str, nargs="+", help="Пути к чекпоинтам экспертов для дистилляции")
    
    args = parser.parse_args()
    config = load_config(args.config) if args.mode != "distill" else None
    
    # Запуск соответствующего режима
    if args.mode == "train":
        run_training(config)
    elif args.mode == "eval":
        run_eval(config)
    elif args.mode == "distill":
        run_distillation(expert_paths=args.expert_paths)


if __name__ == "__main__":
    # Smoke-тест: проверка окружения и конфигурации
    print("\n🔍 Запуск smoke-теста...")
    
    # Проверка PyTorch + CUDA
    try:
        import torch
        if not torch.cuda.is_available():
            print("⚠️  CUDA не доступен! Требуется NVIDIA GPU для обучения.")
            sys.exit(1)
        print(f"✅ PyTorch {torch.__version__} + CUDA {torch.version.cuda}")
    except ImportError:
        print("❌ PyTorch не установлен! Установите: pip install torch torchvision torchaudio")
        sys.exit(1)
    
    # Проверка загрузки конфигурации
    config = load_config()
    print(f"✅ Конфигурация загружена: {config['env']['screen_resolution']}")
    
    # Проверка гиперпараметров
    assert config['model']['encoder']['feature_dim'] == 512, "Ошибка: feature_dim должен быть 512"
    assert config['gru']['hidden_size'] == 256, "Ошибка: hidden_size GRU должен быть 256"
    print("✅ Гиперпараметры валидны")
    
    # Проверка времени инференса (замер скорости)
    tensor = torch.randn(1, 4, 256, 144, 4).half().cuda()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    _ = tensor.sum()  # dummy operation
    end.record()
    torch.cuda.synchronize()
    elapsed_ms = start.elapsed_time(end)
    print(f"✅ Инференс (dummy): {elapsed_ms:.2f} мс")
    
    print("\n✨ Все проверки пройдены! Готов к работе.")
