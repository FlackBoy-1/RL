"""
utils/dashboard.py — Нативный десктопный дашборд на DearPyGui (отдельный процесс ОС).
Компоновка:
- Сверху: 5 системных KPI-плашек (без повторения игрового HUD).
- Слева: главный экран вывода (переключается из списка справа), графики всегда заполнены от края до края
  и обновляются сразу после каждой попытки.
- Справа: выбор режима вывода + пульт управления (слой глаз нейросети, скорость, выбор босса).
- Глаза нейросети (Live X-Ray + Attention) работают в реальном времени строго на скорости 1.0x (клавиша F8).
"""

import mmap
import multiprocessing as mp
from pathlib import Path
import sqlite3
import struct
import sys
import time
from typing import Any, Optional

import cv2
import numpy as np

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

try:
    import dearpygui.dearpygui as dpg
    DPG_AVAILABLE = True
except ImportError:
    DPG_AVAILABLE = False

from utils.hot_config import HotConfig


def _get_latest_row_id(db_path: Path) -> int:
    if not db_path.exists():
        return 0
    try:
        with sqlite3.connect(db_path, timeout=0.3) as conn:
            row = conn.execute("SELECT MAX(id) FROM episodes").fetchone()
            return int(row[0]) if (row and row[0] is not None) else 0
    except Exception:
        return 0


def _fetch_dashboard_data(db_path: Path, limit: int = 300) -> Optional[dict[str, Any]]:
    if not db_path.exists():
        return None
    try:
        with sqlite3.connect(db_path, timeout=0.5) as conn:
            rows = conn.execute(
                """
                SELECT episode, total_steps, won, winrate, boss_hp_left, phase_reached, reward,
                       latency_p50_ms, latency_p95_ms, steps_per_sec, ram_compressed_mb, ram_ratio,
                       time_scale, critic_loss, actor_loss, inv_loss, alpha, gpu_temp, vram_used_mb, is_warmup, boss
                FROM episodes
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            best_dmg_row = conn.execute("SELECT MAX(100.0 - boss_hp_left) FROM episodes").fetchone()
            first_kill_row = conn.execute("SELECT MIN(total_steps) FROM episodes WHERE won = 1").fetchone()
            phase_rows = conn.execute(
                "SELECT phase_reached, COUNT(*) FROM episodes WHERE won = 0 GROUP BY phase_reached"
            ).fetchall()
    except Exception:
        return None

    if not rows:
        return None

    asc = list(reversed(rows))
    episodes = [float(r[0]) for r in asc]
    damages = [max(0.0, 100.0 - float(r[4])) for r in asc]
    winrates = [float(r[3]) * 100.0 for r in asc]
    critic_losses = [float(r[13] or 0.0) for r in asc]
    actor_losses = [float(r[14] or 0.0) for r in asc]
    inv_losses = [float(r[15] or 0.0) for r in asc]

    # Скользящее среднее урона по 10 попыткам для сглаженного тренда
    dmg_ma: list[float] = []
    for i in range(len(damages)):
        window = damages[max(0, i - 9) : i + 1]
        dmg_ma.append(sum(window) / len(window))

    phase_deaths = {1: 0, 2: 0, 3: 0}
    for ph, cnt in phase_rows:
        p_idx = max(1, min(3, int(ph)))
        phase_deaths[p_idx] += int(cnt)

    return {
        "episodes": episodes,
        "damages": damages,
        "dmg_ma": dmg_ma,
        "winrates": winrates,
        "critic_losses": critic_losses,
        "actor_losses": actor_losses,
        "inv_losses": inv_losses,
        "phase_deaths": phase_deaths,
        "latest": rows[0],
        "best_dmg": float(best_dmg_row[0]) if (best_dmg_row and best_dmg_row[0] is not None) else max(damages),
        "first_kill_steps": int(first_kill_row[0]) if (first_kill_row and first_kill_row[0] is not None) else None,
    }


def _render_xray_rgba(rgb_frame: np.ndarray, attn_9x16: Optional[np.ndarray], view_mode: str) -> np.ndarray:
    """Строит RGBA float32 текстуру (144, 256, 4) в палитре COLORMAP_JET с подавлением фонового шума."""
    h, w = 144, 256
    if attn_9x16 is not None and view_mode != "Только кадр":
        attn_f = np.nan_to_num(attn_9x16.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        lo = float(np.percentile(attn_f, 10))
        hi = float(np.percentile(attn_f, 99))
        if hi - lo > 1e-4:
            attn_norm = np.clip((attn_f - lo) / (hi - lo), 0.0, 1.0)
            # Гамма-коррекция подавляет слабый фон в синий (0.0) и подсвечивает пики в красный (1.0)
            attn_norm = np.power(attn_norm, 1.35)
        else:
            attn_norm = np.zeros_like(attn_f, dtype=np.float32)

        attn_up = cv2.resize(attn_norm, (w, h), interpolation=cv2.INTER_CUBIC)
        heat_u8 = np.clip(attn_up * 255.0, 0, 255).astype(np.uint8)
        heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
        if view_mode == "Только карта внимания":
            vis_rgb = heat_rgb
        else:
            vis_rgb = cv2.addWeighted(rgb_frame, 0.62, heat_rgb, 0.38, 0.0)
    else:
        vis_rgb = rgb_frame

    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = vis_rgb.astype(np.float32) * (1.0 / 255.0)
    return rgba
def _dashboard_process_entry(
    db_path_str: str, config_path_str: str, shm_name: str, stop_event: Optional[Any] = None
) -> None:
    if not DPG_AVAILABLE:
        print("[Dashboard] DearPyGui не установлен.")
        return

    db_path = Path(db_path_str)
    hot_cfg = HotConfig(config_path_str)
    state: dict[str, Any] = {
        "active_view": "Прогресс по боссу",
        "eye_layer": "Кадр + Внимание (Attention)",
        "phase_deaths": {1: 0, 2: 0, 3: 0},
        "episodes": [],
        "damages": [],
        "dmg_ma": [],
        "winrates": [],
    }

    dpg.create_context()

    # Подключаем системный шрифт Windows с поддержкой кириллицы (убираем '????')
    with dpg.font_registry():
        font_candidates = [
            Path("C:/Windows/Fonts/segoeui.ttf"),
            Path("C:/Windows/Fonts/arial.ttf"),
            Path("C:/Windows/Fonts/tahoma.ttf"),
        ]
        for fp in font_candidates:
            if fp.exists():
                with dpg.font(str(fp), 16) as default_font:
                    dpg.add_font_range_hint(dpg.mvFontRangeHint_Default)
                    dpg.add_font_range_hint(dpg.mvFontRangeHint_Cyrillic)
                dpg.bind_font(default_font)
                break

    dpg.create_viewport(title="Cuphead RL - R&D Telemetry & Neural Vision", width=1160, height=700)

    w, h = 256, 144
    init_tex = np.zeros((h, w, 4), dtype=np.float32)
    init_tex[:, :, 3] = 1.0
    with dpg.texture_registry():
        dpg.add_raw_texture(width=w, height=h, default_value=init_tex.ravel(), format=dpg.mvFormat_Float_rgba, tag="xray_tex")

    def _on_select_view(sender: Any, app_data: str) -> None:
        state["active_view"] = app_data
        views = {
            "Прогресс по боссу": "view_progress",
            "Смерти по фазам": "view_phases",
            "Глаза нейросети (1x / F8)": "view_eyes",
            "Нейросеть (Лоссы SAC)": "view_losses",
            "R&D-бенчмарки (Таблица)": "view_benchmarks",
        }
        for label, tag in views.items():
            dpg.configure_item(tag, show=(label == app_data))
        dpg.configure_item("eye_controls_panel", show=(app_data == "Глаза нейросети (1x / F8)"))

    with dpg.window(tag="main_win", no_title_bar=True, no_resize=True, no_move=True):
        # Верхний ряд: 5 системных KPI-плашек (строго без повторения игрового HUD)
        with dpg.group(horizontal=True):
            with dpg.child_window(width=220, height=76, border=True):
                dpg.add_text("WINRATE / РЕКОРД УРОНА", color=(165, 175, 190))
                dpg.add_text("0.0%  |  0.0%", tag="kpi_wr_dmg", color=(80, 240, 140))
                dpg.add_text("Босс: —", tag="kpi_boss", color=(135, 145, 160))

            with dpg.child_window(width=235, height=76, border=True):
                dpg.add_text("ЭТАП / ШАГИ / ALPHA", color=(165, 175, 190))
                dpg.add_text("0 шагов", tag="kpi_steps", color=(100, 210, 255))
                dpg.add_text("Ожидание старта...", tag="kpi_stage", color=(255, 200, 80))

            with dpg.child_window(width=220, height=76, border=True):
                dpg.add_text("ЗАДЕРЖКА (p95) / СКОРОСТЬ", color=(165, 175, 190))
                dpg.add_text("0.0 мс  |  0 ш/с", tag="kpi_lat_sps", color=(110, 230, 255))
                dpg.add_text("Лимит цикла: < 5.0 мс", color=(135, 145, 160))

            with dpg.child_window(width=225, height=76, border=True):
                dpg.add_text("БУФЕР RAM / СЖАТИЕ", color=(165, 175, 190))
                dpg.add_text("0.0 МБ (0.0x)", tag="kpi_ram", color=(205, 155, 255))
                dpg.add_text("simplejpeg RGB (144p)", color=(135, 145, 160))

            with dpg.child_window(width=215, height=76, border=True):
                dpg.add_text("ЖЕЛЕЗО (GPU / VRAM)", color=(165, 175, 190))
                dpg.add_text("0°C  |  0 МБ", tag="kpi_gpu", color=(255, 145, 115))
                dpg.add_text("RTX 3050 FP16", color=(135, 145, 160))

        dpg.add_spacer(height=6)
        # Основная область: слева главный экран вывода (825px), справа выбор + пульт (295px)
        with dpg.group(horizontal=True):
            with dpg.child_window(width=825, height=575, border=True):
                # Экран 1: Прогресс по боссу (графики всегда заполнены от края до края)
                with dpg.group(tag="view_progress", show=True):
                    dpg.add_text("Наведите курсор на график, чтобы увидеть точные значения попытки", tag="progress_hover_info", color=(140, 220, 255))
                    with dpg.plot(label="Урон по боссу (% снятого HP за попытку)", height=252, width=805, tag="plot_dmg", crosshairs=True):
                        dpg.add_plot_legend()
                        dpg.add_plot_axis(dpg.mvXAxis, label="Попытка", tag="x_dmg")
                        with dpg.plot_axis(dpg.mvYAxis, label="Урон %", tag="y_dmg"):
                            dpg.set_axis_limits("y_dmg", 0, 105)
                            dpg.add_line_series([], [], label="Урон за попытку", parent="y_dmg", tag="series_dmg")
                            dpg.add_line_series([], [], label="Тренд (среднее за 10)", parent="y_dmg", tag="series_dmg_ma")

                    with dpg.plot(label="Скользящий WinRate (%) за последние 50 попыток", height=252, width=805, tag="plot_wr", crosshairs=True):
                        dpg.add_plot_axis(dpg.mvXAxis, label="Попытка", tag="x_wr")
                        with dpg.plot_axis(dpg.mvYAxis, label="WinRate %", tag="y_wr"):
                            dpg.set_axis_limits("y_wr", 0, 105)
                            dpg.add_line_series([], [], label="WinRate %", parent="y_wr", tag="series_wr")

                # Экран 2: Смерти по фазам босса
                with dpg.group(tag="view_phases", show=False):
                    dpg.add_text("РАСПРЕДЕЛЕНИЕ ПОРАЖЕНИЙ ПО ФАЗАМ БОССА", color=(255, 200, 80))
                    dpg.add_text("Наведите курсор на столбец фазы для просмотра точной статистики", tag="phase_hover_info", color=(140, 220, 255))
                    with dpg.plot(label="Количество смертей на каждой фазе", height=465, width=805, tag="plot_phases"):
                        dpg.add_plot_axis(dpg.mvXAxis, label="Фаза босса", tag="x_phases")
                        dpg.set_axis_limits("x_phases", 0.4, 3.6)
                        dpg.set_axis_ticks("x_phases", (("Фаза 1", 1.0), ("Фаза 2", 2.0), ("Фаза 3", 3.0)))
                        with dpg.plot_axis(dpg.mvYAxis, label="Смертей", tag="y_phases"):
                            dpg.add_bar_series([1.0, 2.0, 3.0], [0.0, 0.0, 0.0], weight=0.45, parent="y_phases", tag="series_phases")
                        dpg.add_plot_annotation(label="0", default_value=(1.0, 0.0), offset=(0, -14), color=(255, 255, 255, 230), tag="ann_phase_1")
                        dpg.add_plot_annotation(label="0", default_value=(2.0, 0.0), offset=(0, -14), color=(255, 255, 255, 230), tag="ann_phase_2")
                        dpg.add_plot_annotation(label="0", default_value=(3.0, 0.0), offset=(0, -14), color=(255, 255, 255, 230), tag="ann_phase_3")

                # Экран 3: Глаза нейросети (работают в реальном времени только на 1.0x / F8)
                with dpg.group(tag="view_eyes", show=False):
                    dpg.add_text("ГЛАЗА НЕЙРОСЕТИ (LIVE X-RAY + SPATIAL ATTENTION)", color=(100, 220, 255))
                    dpg.add_text("Нажмите F8 в окне Cuphead (скорость 1.0x), чтобы включить поток в реальном времени.", tag="eyes_hint", color=(255, 200, 80))
                    dpg.add_spacer(height=4)
                    dpg.add_image("xray_tex", width=784, height=441)
                    dpg.add_text("Статус потока: ожидание режима 1.0x (F8)...", tag="eyes_status", color=(150, 160, 175))

                # Экран 4: Лоссы SAC (после окончания прогрева)
                with dpg.group(tag="view_losses", show=False):
                    with dpg.plot(label="Critic Loss & Inverse Dynamics Loss", height=265, width=805):
                        dpg.add_plot_legend()
                        dpg.add_plot_axis(dpg.mvXAxis, label="Попытка", tag="x_loss1")
                        with dpg.plot_axis(dpg.mvYAxis, label="Loss", tag="y_loss1"):
                            dpg.add_line_series([], [], label="Critic Loss", parent="y_loss1", tag="series_closs")
                            dpg.add_line_series([], [], label="Inverse Dynamics", parent="y_loss1", tag="series_iloss")

                    with dpg.plot(label="Actor Loss (политика)", height=265, width=805):
                        dpg.add_plot_axis(dpg.mvXAxis, label="Попытка", tag="x_loss2")
                        with dpg.plot_axis(dpg.mvYAxis, label="Actor Loss", tag="y_loss2"):
                            dpg.add_line_series([], [], label="Actor Loss", parent="y_loss2", tag="series_aloss")

                # Экран 5: Сводная таблица R&D-бенчмарков
                with dpg.group(tag="view_benchmarks", show=False):
                    dpg.add_text("СВОДНЫЕ ИНЖЕНЕРНЫЕ БЕНЧМАРКИ (ДЛЯ КЕЙСА И ОТЧЁТОВ)", color=(100, 220, 255))
                    dpg.add_spacer(height=8)
                    with dpg.table(header_row=True, borders_innerH=True, borders_outerH=True, borders_innerV=True, borders_outerV=True):
                        dpg.add_table_column(label="Метрика")
                        dpg.add_table_column(label="Текущее значение")
                        dpg.add_table_column(label="Инженерный смысл")
                        for tag_id, name, desc in [
                            ("bm_lat", "Задержка цикла (p50 / p95)", "Скорость полного шага Unity -> GPU -> Rewired"),
                            ("bm_ram", "Экономия RAM (simplejpeg)", "Сжатие буфера против сырых 4-кадровых стеков"),
                            ("bm_kill", "Шагов до 1-й победы", "Sample Efficiency алгоритма Recurrent SAC"),
                            ("bm_best", "Макс. прогресс по боссу", "Пиковый снятый процент здоровья за сессию"),
                            ("bm_sps", "Пропускная способность", "Реальных шагов среды в секунду на текущем железе"),
                        ]:
                            with dpg.table_row():
                                dpg.add_text(name)
                                dpg.add_text("—", tag=tag_id, color=(80, 240, 140))
                                dpg.add_text(desc, color=(160, 165, 175))

            # Правая колонка: Выбор экрана вывода + Пульт управления
            with dpg.group(width=295):
                with dpg.child_window(width=295, height=230, border=True):
                    dpg.add_text("РЕЖИМ ВЫВОДА", color=(100, 220, 255))
                    dpg.add_separator()
                    dpg.add_spacer(height=4)
                    dpg.add_radio_button(
                        items=[
                            "Прогресс по боссу",
                            "Смерти по фазам",
                            "Глаза нейросети (1x / F8)",
                            "Нейросеть (Лоссы SAC)",
                            "R&D-бенчмарки (Таблица)",
                        ],
                        default_value="Прогресс по боссу",
                        callback=_on_select_view,
                    )

                with dpg.child_window(width=295, height=337, border=True):
                    dpg.add_text("ПУЛЬТ УПРАВЛЕНИЯ", color=(255, 200, 80))
                    dpg.add_separator()
                    dpg.add_spacer(height=4)
                    cur_max_spd = float(hot_cfg.get_nested("hardware_guard", "time_scale_control", "max_multiplier") or 8.0)
                    dpg.add_text("Потолок авто-разгона:")
                    dpg.add_slider_float(
                        default_value=cur_max_spd,
                        min_value=1.0,
                        max_value=8.0,
                        format="%.1fx",
                        width=265,
                        callback=lambda s, a: hot_cfg.set("hardware_guard.time_scale_control.max_multiplier", round(float(a), 1)),
                    )
                    dpg.add_spacer(height=8)

                    # Блок управления слоями глаз (появляется в режиме "Глаза нейросети")
                    with dpg.group(tag="eye_controls_panel", show=False):
                        dpg.add_text("Слой визуализации глаз:", color=(100, 220, 255))
                        dpg.add_radio_button(
                            items=["Кадр + Внимание (Attention)", "Только кадр", "Только карта внимания"],
                            default_value="Кадр + Внимание (Attention)",
                            callback=lambda s, a: state.__setitem__("eye_layer", a),
                        )
                        dpg.add_spacer(height=6)

                    dpg.add_text("Горячая клавиша в игре:\n[F8] — переключить 1.0x / Auto", color=(155, 165, 180))
    dpg.setup_dearpygui()
    dpg.show_viewport()
    dpg.set_primary_window("main_win", True)

    frame_mm: Optional[mmap.mmap] = None
    attn_mm: Optional[mmap.mmap] = None
    frame_bytes = w * h * 3
    attn_bytes = 9 * 16 * 4

    last_row_id = -1
    last_db_check = 0.0
    last_eye_draw = 0.0

    def _fit_dense_x(axis_tag: str, xs: list[float]) -> None:
        if not xs:
            return
        if len(xs) == 1:
            dpg.set_axis_limits(axis_tag, xs[0] - 0.5, xs[0] + 0.5)
        else:
            dpg.set_axis_limits(axis_tag, xs[0], xs[-1])

    try:
        while dpg.is_dearpygui_running():
            if stop_event is not None and stop_event.is_set():
                dpg.stop_dearpygui()
                break
            now = time.perf_counter()

            # 1. Проверяем появление новой завершённой попытки каждые 0.25 сек -> мгновенное обновление
            if now - last_db_check >= 0.25:
                last_db_check = now
                cur_id = _get_latest_row_id(db_path)
                if cur_id != last_row_id and cur_id > 0:
                    data = _fetch_dashboard_data(db_path, limit=300)
                    if data is not None:
                        last_row_id = cur_id
                        (
                            ep, steps, _, wr, _, _, _, p50, p95, sps,
                            ram_mb, ram_ratio, spd, closs, aloss, iloss, alpha, gpu_t, vram_mb, is_warm, boss
                        ) = data["latest"]

                        dpg.set_value("kpi_wr_dmg", f"{wr * 100.0:.1f}%  |  {data['best_dmg']:.1f}%")
                        dpg.set_value("kpi_boss", f"Босс: {boss} (попытка #{int(ep)})")
                        dpg.set_value("kpi_steps", f"{int(steps):,} шагов")
                        stage_txt = "Прогрев буфера..." if is_warm else f"Обучение GPU | Alpha: {alpha:.3f}"
                        dpg.set_value("kpi_stage", stage_txt)
                        dpg.set_value("kpi_lat_sps", f"{p95:.2f} мс  |  {sps:.0f} ш/с")
                        dpg.set_value("kpi_ram", f"{ram_mb:.1f} МБ ({ram_ratio:.1f}x)")
                        dpg.set_value("kpi_gpu", f"{gpu_t:.0f}°C  |  {int(vram_mb)} МБ")

                        xs = data["episodes"]
                        dpg.set_value("series_dmg", [xs, data["damages"]])
                        dpg.set_value("series_dmg_ma", [xs, data["dmg_ma"]])
                        dpg.set_value("series_wr", [xs, data["winrates"]])
                        dpg.set_value("series_closs", [xs, data["critic_losses"]])
                        dpg.set_value("series_iloss", [xs, data["inv_losses"]])
                        dpg.set_value("series_aloss", [xs, data["actor_losses"]])

                        # Плотно заполняем оси от левого до правого края
                        for ax in ("x_dmg", "x_wr", "x_loss1", "x_loss2"):
                            _fit_dense_x(ax, xs)

                        pd = data["phase_deaths"]
                        state["phase_deaths"] = pd
                        state["episodes"] = xs
                        state["damages"] = data["damages"]
                        state["dmg_ma"] = data["dmg_ma"]
                        state["winrates"] = data["winrates"]

                        total_d = max(1, pd[1] + pd[2] + pd[3])
                        dpg.set_value("series_phases", [[1.0, 2.0, 3.0], [float(pd[1]), float(pd[2]), float(pd[3])]])
                        for p_idx in (1, 2, 3):
                            cnt = pd[p_idx]
                            pct = (cnt / total_d) * 100.0 if (pd[1] + pd[2] + pd[3]) > 0 else 0.0
                            dpg.configure_item(
                                f"ann_phase_{p_idx}",
                                label=f"{cnt} ({pct:.0f}%)",
                                default_value=(float(p_idx), float(cnt)),
                            )
                        dpg.fit_axis_data("y_phases")
                        y_max = max(5.0, float(max(pd.values())) * 1.2)
                        dpg.set_axis_limits("y_phases", 0.0, y_max)
                        dpg.fit_axis_data("y_loss1")
                        dpg.fit_axis_data("y_loss2")

                        # Обновляем таблицу R&D-бенчмарков
                        dpg.set_value("bm_lat", f"{p50:.2f} мс / {p95:.2f} мс")
                        dpg.set_value("bm_ram", f"{ram_mb:.1f} МБ (сжатие {ram_ratio:.1f}x)")
                        fk = data["first_kill_steps"]
                        dpg.set_value("bm_kill", f"{fk:,} шагов" if fk is not None else "Ещё не достигнуто")
                        dpg.set_value("bm_best", f"{data['best_dmg']:.1f}% снятого HP")
                        dpg.set_value("bm_sps", f"{sps:.1f} шагов/сек (при {spd:.1f}x)")

            # 2. Глаза нейросети (работают в реальном времени строго когда active_view == 'Глаза' и нажата F8 / 1.0x)
            if state["active_view"] == "Глаза нейросети (1x / F8)" and (now - last_eye_draw >= 0.05):
                last_eye_draw = now
                try:
                    if attn_mm is None:
                        attn_mm = mmap.mmap(-1, 1 + attn_bytes, "CupheadRL_AttnMem")
                    eye_active = attn_mm[0] == 1
                    if not eye_active:
                        dpg.set_value("eyes_status", "Пауза потока: нажмите F8 в окне Cuphead (включить 1.0x).")
                    else:
                        if frame_mm is None:
                            frame_mm = mmap.mmap(-1, 8 + frame_bytes, shm_name)
                        fid = struct.unpack("<i", frame_mm[:4])[0]
                        raw = np.frombuffer(frame_mm[8 : 8 + frame_bytes], dtype=np.uint8).reshape((h, w, 3))
                        rgb = np.flipud(raw)
                        attn_arr = np.frombuffer(attn_mm[1 : 1 + attn_bytes], dtype=np.float32).reshape((9, 16))
                        rgba = _render_xray_rgba(rgb, attn_arr, state["eye_layer"])
                        dpg.set_value("xray_tex", rgba.ravel())
                        dpg.set_value("eyes_status", f"LIVE 1.0x | Кадр #{fid} | Слой: {state['eye_layer']}")
                except Exception:
                    dpg.set_value("eyes_status", "Ожидание подключения запущенной игры и main.py...")

            # 3. Интерактивные подсказки при наведении курсора на графики и столбцы
            if state["active_view"] == "Смерти по фазам" and dpg.is_item_hovered("plot_phases"):
                mx, _ = dpg.get_plot_mouse_pos()
                pd = state["phase_deaths"]
                total_d = pd[1] + pd[2] + pd[3]
                hovered_phase = None
                for p_idx in (1, 2, 3):
                    if abs(mx - float(p_idx)) <= 0.35:
                        hovered_phase = p_idx
                        break
                if hovered_phase is not None:
                    cnt = pd[hovered_phase]
                    pct = (cnt / total_d) * 100.0 if total_d > 0 else 0.0
                    dpg.set_value(
                        "phase_hover_info",
                        f"Выбрано: Фаза {hovered_phase} — {cnt} смертей ({pct:.1f}% от всех {total_d} поражений)",
                    )
                else:
                    dpg.set_value(
                        "phase_hover_info",
                        f"Всего поражений: {total_d} (Фаза 1: {pd[1]} | Фаза 2: {pd[2]} | Фаза 3: {pd[3]})",
                    )

            elif state["active_view"] == "Прогресс по боссу" and state["episodes"]:
                hovered_plot = None
                if dpg.is_item_hovered("plot_dmg"):
                    hovered_plot = "plot_dmg"
                elif dpg.is_item_hovered("plot_wr"):
                    hovered_plot = "plot_wr"
                if hovered_plot is not None:
                    mx, _ = dpg.get_plot_mouse_pos()
                    eps = state["episodes"]
                    idx = min(range(len(eps)), key=lambda i: abs(eps[i] - mx))
                    ep_num = int(eps[idx])
                    dmg_v = state["damages"][idx]
                    ma_v = state["dmg_ma"][idx]
                    wr_v = state["winrates"][idx]
                    dpg.set_value(
                        "progress_hover_info",
                        f"Попытка #{ep_num}  |  Урон: {dmg_v:.1f}%  |  Тренд (10): {ma_v:.1f}%  |  WinRate: {wr_v:.1f}%",
                    )

            dpg.render_dearpygui_frame()
    finally:
        for m in (frame_mm, attn_mm):
            if m is not None:
                try:
                    m.close()
                except Exception:
                    pass
        dpg.destroy_context()


class DashboardProcess:
    """Обёртка для запуска дашборда в отдельном процессе ОС из main.py."""

    def __init__(
        self,
        db_path: str | Path = "metrics.db",
        config_path: str | Path = "config.yaml",
        shm_name: str = "CupheadRL_FrameMem",
    ):
        self.db_path = str(db_path)
        self.config_path = str(config_path)
        self.shm_name = shm_name
        self._proc: Optional[mp.Process] = None
        self._stop_event = mp.Event()

    def start(self) -> None:
        if not DPG_AVAILABLE:
            print("[Dashboard] Пропуск запуска GUI: пакет dearpygui не установлен.")
            return
        if self._proc is not None and self._proc.is_alive():
            return
        self._stop_event.clear()
        self._proc = mp.Process(
            target=_dashboard_process_entry,
            args=(self.db_path, self.config_path, self.shm_name, self._stop_event),
            daemon=True,
        )
        self._proc.start()
        print(f"[Dashboard] Окно DearPyGui запущено в отдельном процессе (PID={self._proc.pid}).")

    def stop(self) -> None:
        if self._proc is not None and self._proc.is_alive():
            self._stop_event.set()
            self._proc.join(timeout=1.5)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=1.0)


if __name__ == "__main__":
    print("=" * 60)
    print("SMOKE-ТЕСТ: utils/dashboard.py")
    print("=" * 60)
    assert DPG_AVAILABLE, "DearPyGui не установлен!"
    dash = DashboardProcess("metrics.db", "config.yaml")
    dash.start()
    time.sleep(2.5)
    assert dash._proc is not None and dash._proc.is_alive(), "Процесс дашборда неожиданно завершился!"
    dash.stop()
    print("Окно DearPyGui успешно стартовало в отдельном процессе и корректно закрылось.")
    print("SMOKE-ТЕСТ ПРОЙДЕН УСПЕШНО!")
