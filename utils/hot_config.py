"""
Модуль для потокобезопасной горячей перезагрузки config.yaml.
Поддерживает подписки на изменения и валидацию параметров.
"""

import os
import time
import threading
import tempfile
import copy
from typing import Callable, Dict, Any, Optional, List

import yaml


class HotConfig:
    """Потокобезопасный конфиг с горячей перезагрузкой по изменению st_mtime."""

    def __init__(self, config_path: str = "config.yaml", check_interval: float = 1.0):
        """
        Инициализация HotConfig.

        Args:
            config_path: Путь к файлу config.yaml (относительно рабочей директории).
            check_interval: Интервал проверки изменений файла в секундах.
        """
        self.config_path = os.path.abspath(config_path)
        self.check_interval = check_interval
        self._lock = threading.RLock()  # Мьютекс для потокобезопасности
        self._config: Dict[str, Any] = {}
        self._prev_mtime: Optional[float] = None
        self._last_check: float = 0.0
        self._callbacks: List[Callable[[str, Any], None]] = []
        self._updated_flag = False
        self._backup_config: Dict[str, Any] = {}  # Копия конфига для отката при ошибках

        # Загрузка начального конфига
        self._load_config()

    def _load_config(self) -> None:
        """Загрузка и валидация конфигурации."""
        with self._lock:
            try:
                if not os.path.exists(self.config_path):
                    raise FileNotFoundError(f"Файл {self.config_path} не найден.")

                with open(self.config_path, "r", encoding="utf-8") as f:
                    content = f.read()

                self._config = yaml.safe_load(content) or {}
                self._prev_mtime = os.path.getmtime(self.config_path)
                self._updated_flag = False
                self._notify_callbacks("init", self._config)

            except yaml.YAMLError as e:
                raise ValueError(f"Ошибка парсинга YAML в {self.config_path}: {e}") from e

    def _check_config_change(self) -> bool:
        """Проверка изменения файла по mtime. Возвращает True, если файл изменился."""
        current_mtime = os.path.getmtime(self.config_path)
        if self._prev_mtime is None or current_mtime > self._prev_mtime:
            return True
        return False

    def reload(self) -> bool:
        """
        Проверка и загрузка обновлённого config.yaml.

        Возвращает True, если файл изменился и успешно загружен.
        """
        with self._lock:
            current_time = time.monotonic()
            if current_time - self._last_check < self.check_interval:
                return False

            if not self._check_config_change():
                return False

            # Сохраняем копию текущего конфига для отката (с нормализацией строк lr)
            self._backup_config = self._normalize_config(copy.deepcopy(self._config))

            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    content = f.read()

                new_config = yaml.safe_load(content) or {}

                # Валидация структуры (минимальная проверка наличия ключей)
                if not isinstance(new_config, dict):
                    raise ValueError("Конфиг должен быть словарём.")

                # Проверка обязательных секций
                required_sections = ["env", "model", "rewards", "training", "actions", "buffer", "hardware_guard"]
                for section in required_sections:
                    if section not in new_config:
                        raise ValueError(f"Отсутствует обязательная секция '{section}' в config.yaml.")

                # Валидация типов и диапазонов для критических параметров
                self._validate_params(new_config)

                # Замена текущего конфига на новый
                self._config = new_config
                self._prev_mtime = os.path.getmtime(self.config_path)
                self._updated_flag = True
                self._last_check = current_time
                self._notify_callbacks("reload", self._config)

            except yaml.YAMLError as e:
                # Откат к предыдущему валидному словарю при синтаксической ошибке YAML (с нормализацией)
                print(f"⚠️  Ошибка парсинга config.yaml: {e}. Используется предыдущая версия.")
                self._config = self._normalize_config(copy.deepcopy(self._backup_config)) if self._backup_config else self._config
                self._updated_flag = False
                self._prev_mtime = os.path.getmtime(self.config_path)

            except ValueError as e:
                # Откат при валидационной ошибке (с нормализацией)
                print(f"⚠️  Валидационная ошибка: {e}. Используется предыдущая версия.")
                self._config = self._normalize_config(copy.deepcopy(self._backup_config)) if self._backup_config else self._config
                self._updated_flag = False
                self._prev_mtime = os.path.getmtime(self.config_path)

        return self._updated_flag

    def _validate_params(self, config: Dict[str, Any]) -> None:
        """Валидация параметров конфига."""
        # Валидация rewards
        if "rewards" in config:
            rewards = config["rewards"]
            if isinstance(rewards.get("boss_damage_scale"), (int, float)) and not -10 < rewards["boss_damage_scale"] < 10:
                raise ValueError("boss_damage_scale должен быть в диапазоне (-10, 10).")
            if "hp_penalties" in rewards:
                for key, val in rewards["hp_penalties"].items():
                    if not isinstance(val, (int, float)) or val < -100 or val > 0:
                        raise ValueError(f"Некорректное значение hp_penalties[{key}]: {val}")

        # Валидация time_scale в hardware_guard
        if "hardware_guard" in config and "time_scale_control" in config["hardware_guard"]:
            ts = config["hardware_guard"]["time_scale_control"]
            if not (1.0 <= ts.get("min_multiplier", 1.0) <= ts.get("max_multiplier", 4.0)):
                raise ValueError("min_multiplier должен быть <= max_multiplier.")

        # Валидация lr в training
        if "training" in config:
            lr_actor = config["training"].get("lr_actor")
            lr_critic = config["training"].get("lr_critic")
            # Преобразуем строки научной нотации в float
            def normalize_lr(val):
                if isinstance(val, str):
                    try:
                        val = float(val)
                    except ValueError:
                        return None
                return val
            lr_actor_norm = normalize_lr(lr_actor)
            lr_critic_norm = normalize_lr(lr_critic)
            if lr_actor_norm is not None and (not isinstance(lr_actor_norm, (int, float)) or lr_actor_norm <= 0 or lr_actor_norm > 1.0):
                raise ValueError(f"Некорректный lr_actor: {lr_actor}")
            if lr_critic_norm is not None and (not isinstance(lr_critic_norm, (int, float)) or lr_critic_norm <= 0 or lr_critic_norm > 1.0):
                raise ValueError(f"Некорректный lr_critic: {lr_critic}")

        # Валидация screen_resolution в env
        if "env" in config and "screen_resolution" in config["env"]:
            res = config["env"]["screen_resolution"]
            if not isinstance(res, list) or len(res) != 2 or not all(isinstance(x, int) for x in res):
                raise ValueError("screen_resolution должен быть списком из двух целых чисел.")

    def _normalize_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Нормализация конфига (преобразование строк lr в float)."""
        normalized = copy.deepcopy(config)
        if "training" in normalized:
            training = normalized["training"]
            if isinstance(training.get("lr_actor"), str):
                try:
                    training["lr_actor"] = float(training["lr_actor"])
                except ValueError:
                    pass  # Оставляем как есть, если не удалось преобразовать
            if isinstance(training.get("lr_critic"), str):
                try:
                    training["lr_critic"] = float(training["lr_critic"])
                except ValueError:
                    pass
        return normalized

    def _notify_callbacks(self, event: str, config: Dict[str, Any]) -> None:
        """Вызов всех подписанных коллбэков."""
        for callback in self._callbacks:
            try:
                callback(event, config)
            except Exception as e:
                print(f"Ошибка в коллбэке при событии {event}: {e}")

    def on_change(self, callback: Callable[[str, Any], None]) -> None:
        """
        Регистрация коллбэка на изменения конфига.

        Args:
            callback: Функция (event, config) -> None, вызываемая при изменении.
        """
        with self._lock:
            self._callbacks.append(callback)

    def get(self, key: str, default: Any = None) -> Any:
        """Получение значения по ключу (поддерживает вложенность)."""
        with self._lock:
            return self._config.get(key, default)

    def get_nested(self, *keys, default: Any = None) -> Any:
        """Получение вложенного значения (get('env', 'screen_resolution'))."""
        with self._lock:
            value = self._config
            for key in keys:
                if isinstance(value, dict):
                    value = value.get(key, default)
                else:
                    return default
            return value

    def set(self, key: str, value: Any, persist: bool = True) -> None:
        """
        Установка значения по ключу (для синхронизации с GUI).
        Сохраняет изменение на диск (атомарно), чтобы соседние процессы (main.py) увидели его.
        """
        with self._lock:
            if isinstance(self._config, dict):
                parts = key.split(".")
                obj = self._config
                for part in parts[:-1]:
                    if part not in obj or not isinstance(obj[part], dict):
                        raise KeyError(f"Ключ '{key}' не существует.")
                    obj = obj[part]
                obj[parts[-1]] = value
                self._updated_flag = True
                if persist and os.path.exists(self.config_path):
                    tmp_path = None
                    try:
                        cfg_dir = os.path.dirname(self.config_path)
                        fd, tmp_path = tempfile.mkstemp(prefix=".cfg_tmp_", suffix=".yaml", dir=cfg_dir)
                        with os.fdopen(fd, "w", encoding="utf-8") as f:
                            yaml.safe_dump(self._config, f, allow_unicode=True, sort_keys=False)
                        os.replace(tmp_path, self.config_path)
                        tmp_path = None
                        self._prev_mtime = os.path.getmtime(self.config_path)
                    except Exception as e:
                        print(f"[HotConfig] Не удалось сохранить {self.config_path}: {e}")
                    finally:
                        if tmp_path and os.path.exists(tmp_path):
                            try:
                                os.remove(tmp_path)
                            except Exception:
                                pass
                self._notify_callbacks("manual_set", self._config)

    def get_config(self) -> Dict[str, Any]:
        """Возврат полной копии текущего конфига."""
        with self._lock:
            import copy
            return copy.deepcopy(self._config)

    def is_updated(self) -> bool:
        """Проверка флага обновления (для GUI)."""
        with self._lock:
            return self._updated_flag


if __name__ == "__main__":
    # Smoke-тест HotConfig
    import shutil

    print("=" * 60)
    print("Smoke-тест модуля hot_config.py")
    print("=" * 60)

    # Создаём временную копию config.yaml
    temp_dir = tempfile.gettempdir()
    temp_config_path = os.path.join(temp_dir, "test_hot_config.yaml")

    try:
        shutil.copy("config.yaml", temp_config_path)
        original_mtime = os.path.getmtime(temp_config_path)

        # Инициализация HotConfig с временным путём
        hc = HotConfig(config_path=temp_config_path, check_interval=0.5)
        print(f"✅ Начальная загрузка: {hc.get('training', 'lr_actor')}")

        # Тест 1: Проверка флага updated после инициализации (должен быть False)
        assert not hc.is_updated(), "Флаг updated должен быть False после инициализации."
        print("✅ Тест 1 пройден: is_updated() = False после инициализации.")

        # Тест 2: Изменение файла и проверка обновления
        time.sleep(0.6)  # Ждём больше check_interval
        new_lr = 1e-3
        with open(temp_config_path, "r", encoding="utf-8") as f:
            content = f.read()
        content = content.replace("lr_actor: 3e-4", f"lr_actor: {new_lr}")
        with open(temp_config_path, "w", encoding="utf-8") as f:
            f.write(content)

        # Проверка обновления через reload()
        updated = hc.reload()
        assert updated, "reload() должен вернуть True после изменения файла."
        print(f"✅ Тест 2 пройден: reload() вернул True, новое lr_actor = {hc.get('training', 'lr_actor')}")

        # Тест 3: Проверка коллбэков
        callback_called = [False]  # Используем список для обхода ограничения scope

        def on_reload(event, cfg):
            callback_called[0] = True
            assert event == "reload"
            assert cfg["training"]["lr_actor"] == 2e-3

        hc.on_change(on_reload)
        # Коллбэки сработают при следующем обновлении (изменение файла)
        time.sleep(0.6)
        with open(temp_config_path, "r", encoding="utf-8") as f:
            content = f.read()
        content = content.replace(f"lr_actor: {new_lr}", "lr_actor: 2e-3")
        with open(temp_config_path, "w", encoding="utf-8") as f:
            f.write(content)

        hc.reload()
        assert callback_called[0], "Коллбэк должен был сработать."
        print("✅ Тест 3 пройден: коллбэки срабатывают корректно.")

        # Тест 4: Защита от битого YAML
        time.sleep(0.6)
        with open(temp_config_path, "r", encoding="utf-8") as f:
            content = f.read()
        content += "\n  invalid: [yaml"  # Синтаксическая ошибка
        with open(temp_config_path, "w", encoding="utf-8") as f:
            f.write(content)

        updated = hc.reload()
        assert not updated, "reload() должен вернуть False при ошибке YAML."
        current_lr = hc.get_nested("training", "lr_actor")
        assert current_lr == 2e-3, f"Конфиг должен остаться прежним после отката (ожидалось {2e-3}, получил {current_lr})."
        print(f"✅ Тест 4 пройден: защита от битого YAML сработала (lr_actor остался {current_lr}).")

        # Тест 5: Валидация параметров (некорректный lr)
        time.sleep(0.6)
        # Заново копируем валидный config.yaml в temp_config_path перед заменой lr_actor на 10.0
        shutil.copy("config.yaml", temp_config_path)
        with open(temp_config_path, "r", encoding="utf-8") as f:
            content = f.read()
        content = content.replace("lr_actor: 3e-4", "lr_actor: 10.0")  # Слишком большое значение
        with open(temp_config_path, "w", encoding="utf-8") as f:
            f.write(content)

        updated = hc.reload()
        assert not updated, "reload() должен вернуть False при валидационной ошибке."
        current_lr = hc.get_nested("training", "lr_actor")
        assert current_lr == 2e-3, f"Конфиг должен остаться прежним после отката (ожидалось {2e-3}, получил {current_lr})."
        print(f"✅ Тест 5 пройден: валидация параметров сработала (lr_actor остался {current_lr}).")

        # Тест 6: get_nested
        assert hc.get_nested("env", "screen_resolution") == [256, 144], "get_nested должен работать."
        print("✅ Тест 6 пройден: get_nested() работает корректно.")

        # Тест 7: set (ручное изменение)
        hc.set("training.gamma", 0.95)
        assert hc.get_nested("training", "gamma") == 0.95, "set должен обновить значение."
        print("✅ Тест 7 пройден: set() работает корректно.")

        print("\n" + "=" * 60)
        print("Все тесты прошли успешно! ✅")
        print("=" * 60)

    finally:
        # Очистка временного файла
        if os.path.exists(temp_config_path):
            os.remove(temp_config_path)
            print(f"🗑️  Удалён временный файл: {temp_config_path}")