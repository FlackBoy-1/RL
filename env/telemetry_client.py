"""
env/telemetry_client.py — Асинхронный клиент связи с BridgeServer C#-мода.
Протокол: 4-байтовый big-endian заголовок длины (uint32) + UTF-8 JSON payload.
"""

import asyncio
import json
import struct
import time
from typing import Any, Callable, Optional


class TelemetryClient:
    """Асинхронный TCP-клиент телеметрии и управления для C#-мода Cuphead."""

    def __init__(self, host: str = "127.0.0.1", port: int = 5000, reconnect_delay: float = 0.5):
        self.host = host
        self.port = port
        self.reconnect_delay = reconnect_delay
        self.reader: Optional[asyncio.StreamReader] = None
        self.writer: Optional[asyncio.StreamWriter] = None
        self._reconnect_lock = asyncio.Lock()
        self._callbacks: dict[str, list[Callable[[dict[str, Any]], Any]]] = {
            "telemetry": [],
            "damage": [],
            "parry": [],
            "phase_change": [],
            "episode_start": [],
            "episode_end": [],
        }

    @property
    def is_connected(self) -> bool:
        return self.writer is not None and not self.writer.is_closing()

    async def connect(self) -> bool:
        """Подключение к BridgeServer с отправкой handshake и отключением алгоритма Нейгла."""
        try:
            import socket
            self.reader, self.writer = await asyncio.wait_for(
                asyncio.open_connection(self.host, self.port), timeout=2.0
            )
            sock = self.writer.get_extra_info("socket")
            if sock is not None:
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            await self._send_raw({"type": "init", "version": 1})
            return True
        except Exception as e:
            self.reader = None
            self.writer = None
            print(f"[TelemetryClient] Ошибка подключения к {self.host}:{self.port}: {e}")
            return False

    async def ensure_connected(self) -> bool:
        """Гарантирует активное соединение (с автопереподключением при обрыве)."""
        if self.is_connected:
            return True
        async with self._reconnect_lock:
            if self.is_connected:
                return True
            await self.close()
            return await self.connect()

    def on(self, event_type: str, callback: Callable[[dict[str, Any]], Any]) -> None:
        """Подписка на входящие события телеметрии."""
        if event_type not in self._callbacks:
            self._callbacks[event_type] = []
        self._callbacks[event_type].append(callback)

    async def _dispatch_event(self, event_type: str, data: dict[str, Any]) -> None:
        for cb in self._callbacks.get(event_type, []):
            res = cb(data)
            if asyncio.iscoroutine(res):
                await res

    async def _send_raw(self, message: dict[str, Any]) -> bool:
        if not self.writer or self.writer.is_closing():
            return False
        try:
            body = json.dumps(message, ensure_ascii=False).encode("utf-8")
            header = struct.pack(">I", len(body))
            self.writer.write(header + body)
            await self.writer.drain()
            return True
        except Exception as e:
            print(f"[TelemetryClient] Ошибка отправки: {e}")
            await self.close()
            return False

    async def send_message(self, message: dict[str, Any]) -> bool:
        """Отправка JSON-пакета с автоматическим переподключением при сбое."""
        if not await self.ensure_connected():
            return False
        ok = await self._send_raw(message)
        if not ok and await self.ensure_connected():
            ok = await self._send_raw(message)
        return ok

    async def read_message(self, timeout: float = 2.0) -> Optional[dict[str, Any]]:
        """Чтение одного фрейма (4 байта длины + JSON) с защитой от зависания."""
        if not self.reader:
            return None
        try:
            header = await asyncio.wait_for(self.reader.readexactly(4), timeout=timeout)
            (length,) = struct.unpack(">I", header)
            if length > 10 * 1024 * 1024:
                raise ValueError(f"Слишком большой пакет: {length} байт")
            body = await asyncio.wait_for(self.reader.readexactly(length), timeout=timeout)
            msg = json.loads(body.decode("utf-8"))
            msg_type = msg.get("type", "telemetry")
            await self._dispatch_event(msg_type, msg)
            return msg
        except (asyncio.IncompleteReadError, ConnectionResetError, asyncio.TimeoutError):
            await self.close()
            return None
        except Exception as e:
            print(f"[TelemetryClient] Ошибка чтения: {e}")
            await self.close()
            return None

    async def send_action(self, action: dict[str, Any]) -> bool:
        """Отправка вектора действий агента."""
        return await self.send_message({"type": "action", "timestamp": time.time(), "action": action})

    async def query_telemetry(self) -> Optional[dict[str, Any]]:
        """Запрос актуальной телеметрии после физического тика игры."""
        if not await self.send_message({"type": "query"}):
            return None
        for _ in range(3):
            msg = await self.read_message(timeout=1.5)
            if msg is None or msg.get("type") == "telemetry":
                return msg
        return None

    async def reset(self, attempt: int = -1) -> bool:
        """Сброс эпизода."""
        payload: dict[str, Any] = {"type": "reset"}
        if attempt >= 0:
            payload["attempt"] = int(attempt)
        return await self.send_message(payload)

    async def set_time_scale(self, multiplier: float) -> bool:
        """Установка ускорения времени в Unity."""
        return await self.send_message({"type": "time_scale", "multiplier": float(multiplier)})

    async def teleport(self, boss_name: str, attempt: int = -1) -> bool:
        """Телепортация к боссу (режим TRAIN)."""
        payload: dict[str, Any] = {"type": "teleport", "boss_name": boss_name}
        if attempt >= 0:
            payload["attempt"] = int(attempt)
        return await self.send_message(payload)

    async def close(self) -> None:
        """Корректное закрытие сокета."""
        if self.writer:
            try:
                if not self.writer.is_closing():
                    self.writer.close()
                await asyncio.wait_for(self.writer.wait_closed(), timeout=1.0)
            except Exception:
                pass
        self.writer = None
        self.reader = None


async def _handle_mock_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """Обработчик подключения для локального mock-сервера."""
    step = 0
    try:
        while True:
            header = await reader.readexactly(4)
            (length,) = struct.unpack(">I", header)
            body = await reader.readexactly(length)
            msg = json.loads(body.decode("utf-8"))
            msg_type = msg.get("type")

            if msg_type == "init":
                continue

            if msg_type == "query":
                step += 1
                reply = {
                    "type": "telemetry",
                    "step": step,
                    "hero_hp": 3,
                    "super_meter": min(5.0, step * 0.05),
                    "is_grounded": step % 2 == 0,
                    "phase": 1 if step < 50 else 2,
                    "boss_hp_percent": max(0.0, 100.0 - step * 0.8),
                    "episode_done": False,
                }
            else:
                reply = {"type": "ack", "cmd": msg_type, "ok": True}

            out = json.dumps(reply, ensure_ascii=False).encode("utf-8")
            writer.write(struct.pack(">I", len(out)) + out)
            await writer.drain()
    except (asyncio.IncompleteReadError, ConnectionResetError):
        pass
    finally:
        writer.close()
        await writer.wait_closed()


async def smoke_test() -> None:
    """Smoke-тест: запуск mock-сервера, прогон 100 пакетов, замер RTT и проверка команд."""
    print("=" * 60)
    print("SMOKE-ТЕСТ: env/telemetry_client.py")
    print("=" * 60)

    server = await asyncio.start_server(_handle_mock_client, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]

    client = TelemetryClient(host="127.0.0.1", port=port)
    received_telemetry: list[dict[str, Any]] = []
    client.on("telemetry", lambda data: received_telemetry.append(data))

    async with server:
        connected = await client.connect()
        assert connected, "Не удалось подключиться к mock-серверу"

        rtts_ms: list[float] = []
        for i in range(100):
            t0 = time.perf_counter()
            ok = await client.send_action({
                "horizontal": i % 3,
                "vertical": 0,
                "jump_parry": i % 2,
                "special": 0,
            })
            assert ok, f"Сбой отправки на шаге {i}"
            ack = await client.read_message()
            assert ack is not None and ack.get("ok") is True, f"Нет ack на action: {ack}"
            msg = await client.query_telemetry()
            assert msg is not None and msg["type"] == "telemetry", f"Некорректный ответ: {msg}"
            rtts_ms.append((time.perf_counter() - t0) * 1000.0)

        assert len(received_telemetry) == 100, f"Потеря пакетов: {len(received_telemetry)}/100"

        for cmd_coro in (
            client.reset(),
            client.set_time_scale(4.0),
            client.teleport("Goopy Le Grande"),
        ):
            assert await cmd_coro, "Ошибка отправки служебной команды"
            ack = await asyncio.wait_for(client.read_message(), timeout=2.0)
            assert ack is not None and ack.get("ok") is True, f"Нет подтверждения команды: {ack}"

        await client.close()

    avg_rtt = sum(rtts_ms) / len(rtts_ms)
    print(f"Пакеты: 100/100 (потерь: 0)")
    print(f"Средний RTT: {avg_rtt:.3f} мс | Макс RTT: {max(rtts_ms):.3f} мс")
    print("Служебные команды (reset / time_scale / teleport): OK")
    print("SMOKE-ТЕСТ ПРОЙДЕН УСПЕШНО!")


if __name__ == "__main__":
    asyncio.run(smoke_test())
