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
import threading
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


def _resolve_latest_db(default_path: Path) -> Path:
    runs_dir = Path("runs")
    if runs_dir.exists():
        run_folders = sorted(
            [p for p in runs_dir.iterdir() if p.is_dir() and p.name.startswith("run_") and p.name[4:].isdigit()],
            key=lambda p: int(p.name[4:]),
        )
        if run_folders and (run_folders[-1] / "metrics.db").exists():
            return run_folders[-1] / "metrics.db"
    return default_path


def _compute_ema_bands(vals: list[float], window: int) -> tuple[list[float], list[float], list[float]]:
    if not vals:
        return [], [], []
    w = max(2, int(window))
    alpha = 2.0 / (w + 1.0)
    ema_list, upper_list, lower_list = [], [], []
    ema = vals[0]
    var = 0.0
    for v in vals:
        diff = v - ema
        ema = ema + alpha * diff
        var = (1.0 - alpha) * (var + alpha * diff * diff)
        std = var ** 0.5
        ema_list.append(ema)
        upper_list.append(ema + std)
        lower_list.append(ema - std)
    return ema_list, upper_list, lower_list


def _get_latest_row_id(db_path: Path) -> int:
    if not db_path.exists():
        return 0
    try:
        with sqlite3.connect(db_path, timeout=0.3) as conn:
            row = conn.execute("SELECT MAX(id) FROM episodes").fetchone()
            return int(row[0]) if (row and row[0] is not None) else 0
    except Exception:
        return 0


def _fetch_dashboard_data(db_path: Path, limit: int = 300, ema_window: int = 15) -> Optional[dict[str, Any]]:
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
    survivals = [float(r[5] or 0.0) for r in asc]
    winrates = [float(r[3]) * 100.0 for r in asc]

    # Для лоссов берём только шаги ПОСЛЕ прогрева (убираем нули 0.0 и вертикальный скачок)
    train_rows = [
        r for r in asc
        if not bool(r[19]) and (abs(float(r[13] or 0.0)) + abs(float(r[14] or 0.0)) + abs(float(r[15] or 0.0))) > 1e-8
    ]
    loss_episodes = [float(r[0]) for r in train_rows]
    critic_losses = [float(r[13] or 0.0) for r in train_rows]
    actor_losses = [float(r[14] or 0.0) for r in train_rows]
    inv_losses = [float(r[15] or 0.0) for r in train_rows]
    # Считываем реальную энтропию политики из events_audit.jsonl или оцениваем по alpha
    entropies: list[float] = []
    audit_file = db_path.parent / "events_audit.jsonl"
    audit_ent_map: dict[int, float] = {}
    if audit_file.exists():
        try:
            import json
            with open(audit_file, "r", encoding="utf-8") as af:
                for line in af:
                    rec = json.loads(line)
                    ep_k = int(rec.get("episode", -1))
                    ent_v = rec.get("losses", {}).get("entropy")
                    if ep_k > 0 and ent_v is not None:
                        audit_ent_map[ep_k] = float(ent_v)
        except Exception:
            pass
    last_known_ent = 4.26
    for r in train_rows:
        ep_num = int(r[0])
        if ep_num in audit_ent_map:
            last_known_ent = audit_ent_map[ep_num]
        entropies.append(last_known_ent)

    dmg_ma, dmg_up, dmg_lo = _compute_ema_bands(damages, ema_window)
    surv_ema, surv_up, surv_lo = _compute_ema_bands(survivals, ema_window)
    inv_ema, inv_up, inv_lo = _compute_ema_bands(inv_losses, ema_window)
    act_ema, act_up, act_lo = _compute_ema_bands(actor_losses, ema_window)

    phase_deaths = {1: 0, 2: 0, 3: 0}
    for ph, cnt in phase_rows:
        p_idx = max(1, min(3, int(ph)))
        phase_deaths[p_idx] += int(cnt)

    return {
        "episodes": episodes,
        "loss_episodes": loss_episodes,
        "damages": damages,
        "dmg_ma": dmg_ma,
        "dmg_up": dmg_up,
        "dmg_lo": dmg_lo,
        "survivals": survivals,
        "surv_ema": surv_ema,
        "surv_up": surv_up,
        "surv_lo": surv_lo,
        "winrates": winrates,
        "critic_losses": critic_losses,
        "actor_losses": actor_losses,
        "act_ema": act_ema,
        "act_up": act_up,
        "act_lo": act_lo,
        "inv_losses": inv_losses,
        "inv_ema": inv_ema,
        "inv_up": inv_up,
        "inv_lo": inv_lo,
        "entropies": entropies,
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

    default_db_path = Path(db_path_str)
    db_path = _resolve_latest_db(default_db_path)
    hot_cfg = HotConfig(config_path_str)
    state: dict[str, Any] = {
        "active_view": "Прогресс по боссу",
        "eye_layer": "Кадр + Внимание (Attention)",
        "ema_window": 15,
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

    dpg.create_viewport(title="Cuphead RL - R&D Telemetry & Neural Vision", width=1180, height=720, min_width=900, min_height=560)

    def _make_line_theme(rgba: tuple[int, int, int, int], thickness: float = 1.5) -> int:
        with dpg.theme() as th:
            with dpg.theme_component(dpg.mvLineSeries):
                dpg.add_theme_color(dpg.mvPlotCol_Line, rgba, category=dpg.mvThemeCat_Plots)
                dpg.add_theme_style(dpg.mvPlotStyleVar_LineWeight, thickness, category=dpg.mvThemeCat_Plots)
        return th

    th_raw = _make_line_theme((150, 165, 185, 85), 1.0)
    th_ema_gold = _make_line_theme((255, 205, 65, 255), 2.6)
    th_band_gold = _make_line_theme((255, 205, 65, 65), 1.0)
    th_ema_cyan = _make_line_theme((65, 225, 255, 255), 2.6)
    th_band_cyan = _make_line_theme((65, 225, 255, 65), 1.0)
    th_critic = _make_line_theme((185, 120, 255, 200), 1.5)
    th_wr = _make_line_theme((80, 240, 140, 240), 2.2)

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
            with dpg.child_window(width=224, height=84, border=True, no_scrollbar=True):
                dpg.add_text("WINRATE / РЕКОРД УРОНА", color=(165, 175, 190))
                dpg.add_text("0.0% | 0.0%", tag="kpi_wr_dmg", color=(80, 240, 140))
                dpg.add_text("Босс: —", tag="kpi_boss", color=(135, 145, 160))

            with dpg.child_window(width=238, height=84, border=True, no_scrollbar=True):
                dpg.add_text("ЭТАП / ШАГИ / ALPHA", color=(165, 175, 190))
                dpg.add_text("0 шагов", tag="kpi_steps", color=(100, 210, 255))
                dpg.add_text("Ожидание старта...", tag="kpi_stage", color=(255, 200, 80))

            with dpg.child_window(width=224, height=84, border=True, no_scrollbar=True):
                dpg.add_text("ЗАДЕРЖКА (p95) / СКОРОСТЬ", color=(165, 175, 190))
                dpg.add_text("0.0 мс | 0 ш/с", tag="kpi_lat_sps", color=(110, 230, 255))
                dpg.add_text("Лимит цикла: < 5.0 мс", color=(135, 145, 160))

            with dpg.child_window(width=224, height=84, border=True, no_scrollbar=True):
                dpg.add_text("БУФЕР RAM / СЖАТИЕ", color=(165, 175, 190))
                dpg.add_text("0.0 МБ (0.0x)", tag="kpi_ram", color=(205, 155, 255))
                dpg.add_text("simplejpeg RGB (144p)", color=(135, 145, 160))

            with dpg.child_window(width=216, height=84, border=True, no_scrollbar=True):
                dpg.add_text("ЖЕЛЕЗО (GPU / VRAM)", color=(165, 175, 190))
                dpg.add_text("0°C | 0 МБ", tag="kpi_gpu", color=(255, 145, 115))
                dpg.add_text("RTX 3050 FP16", color=(135, 145, 160))

        dpg.add_spacer(height=6)
        # Основная область: слева главный экран вывода (адаптивный), справа выбор + пульт (295px)
        with dpg.group(horizontal=True):
            with dpg.child_window(width=845, height=595, border=True, tag="left_panel"):
                # Экран 1: Прогресс по боссу
                with dpg.group(tag="view_progress", show=True):
                    dpg.add_text("Наведите курсор на график для деталей | [Серая] бой  [Жёлтая] EMA тренд  [Коридор] +-1 std", tag="progress_hover_info", color=(165, 215, 245))
                    with dpg.plot(label="Урон по боссу (% снятого HP за попытку)", height=255, width=825, tag="plot_dmg", crosshairs=True):
                        dpg.add_plot_legend(location=dpg.mvPlot_Location_NorthWest)
                        dpg.add_plot_axis(dpg.mvXAxis, label="Попытка", tag="x_dmg")
                        with dpg.plot_axis(dpg.mvYAxis, label="Урон %", tag="y_dmg"):
                            dpg.set_axis_limits("y_dmg", 0, 105)
                            dpg.add_line_series([], [], label="Урон за бой", parent="y_dmg", tag="series_dmg")
                            dpg.add_line_series([], [], label="EMA Тренд", parent="y_dmg", tag="series_dmg_ma")
                            dpg.add_line_series([], [], label="+1 std", parent="y_dmg", tag="series_dmg_up")
                            dpg.add_line_series([], [], label="-1 std", parent="y_dmg", tag="series_dmg_lo")
                            dpg.bind_item_theme("series_dmg", th_raw)
                            dpg.bind_item_theme("series_dmg_ma", th_ema_gold)
                            dpg.bind_item_theme("series_dmg_up", th_band_gold)
                            dpg.bind_item_theme("series_dmg_lo", th_band_gold)

                    with dpg.plot(label="Время выживания (сек) и WinRate (%)", height=255, width=825, tag="plot_wr", crosshairs=True):
                        dpg.add_plot_legend(location=dpg.mvPlot_Location_NorthWest)
                        dpg.add_plot_axis(dpg.mvXAxis, label="Попытка", tag="x_wr")
                        with dpg.plot_axis(dpg.mvYAxis, label="Время (с) / WinRate %", tag="y_wr"):
                            dpg.add_line_series([], [], label="Время боя (с)", parent="y_wr", tag="series_surv")
                            dpg.add_line_series([], [], label="Время EMA (тренд)", parent="y_wr", tag="series_surv_ema")
                            dpg.add_line_series([], [], label="Время +1 std", parent="y_wr", tag="series_surv_up")
                            dpg.add_line_series([], [], label="Время -1 std", parent="y_wr", tag="series_surv_lo")
                            dpg.add_line_series([], [], label="WinRate %", parent="y_wr", tag="series_wr")
                            dpg.bind_item_theme("series_surv", th_raw)
                            dpg.bind_item_theme("series_surv_ema", th_ema_cyan)
                            dpg.bind_item_theme("series_surv_up", th_band_cyan)
                            dpg.bind_item_theme("series_surv_lo", th_band_cyan)
                            dpg.bind_item_theme("series_wr", th_wr)

                # Экран 2: Смерти по фазам босса
                with dpg.group(tag="view_phases", show=False):
                    dpg.add_text("РАСПРЕДЕЛЕНИЕ ПОРАЖЕНИЙ ПО ФАЗАМ БОССА", color=(255, 200, 80))
                    dpg.add_text("Наведите курсор на столбец фазы для просмотра точной статистики", tag="phase_hover_info", color=(140, 220, 255))
                    with dpg.plot(label="Количество смертей на каждой фазе", height=485, width=825, tag="plot_phases"):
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
                    dpg.add_image("xray_tex", width=784, height=441, tag="xray_img")
                    dpg.add_text("Статус потока: ожидание режима 1.0x (F8)...", tag="eyes_status", color=(150, 160, 175))

                # Экран 4: Лоссы SAC (после окончания прогрева)
                with dpg.group(tag="view_losses", show=False):
                    dpg.add_text("Наведите курсор на график нейросети, чтобы увидеть точные значения лоссов попытки", tag="losses_hover_info", color=(140, 220, 255))
                    dpg.add_text("Шпаргалка: [Бирюзовая EMA] Зрение (цель: < 0.55) | [Фиолетовая] Критик (к 0) | [Жёлтая EMA] Политика (вниз)", color=(165, 215, 245))
                    with dpg.plot(label="Зрение (Inverse Dynamics) и Критик (Critic Loss)", height=255, width=825, tag="plot_loss1", crosshairs=True):
                        dpg.add_plot_legend(location=dpg.mvPlot_Location_NorthWest)
                        dpg.add_plot_axis(dpg.mvXAxis, label="Попытка (после прогрева)", tag="x_loss1")
                        with dpg.plot_axis(dpg.mvYAxis, label="Loss", tag="y_loss1"):
                            dpg.add_line_series([], [], label="Critic Loss", parent="y_loss1", tag="series_closs")
                            dpg.add_line_series([], [], label="InvDyn (сырой)", parent="y_loss1", tag="series_iloss")
                            dpg.add_line_series([], [], label="InvDyn EMA (тренд)", parent="y_loss1", tag="series_iloss_ema")
                            dpg.add_line_series([], [], label="InvDyn +1 std", parent="y_loss1", tag="series_iloss_up")
                            dpg.add_line_series([], [], label="InvDyn -1 std", parent="y_loss1", tag="series_iloss_lo")
                            dpg.bind_item_theme("series_closs", th_critic)
                            dpg.bind_item_theme("series_iloss", th_raw)
                            dpg.bind_item_theme("series_iloss_ema", th_ema_cyan)
                            dpg.bind_item_theme("series_iloss_up", th_band_cyan)
                            dpg.bind_item_theme("series_iloss_lo", th_band_cyan)

                    with dpg.plot(label="Политика (Actor Loss) и Энтропия (Entropy)", height=255, width=825, tag="plot_loss2", crosshairs=True):
                        dpg.add_plot_legend(location=dpg.mvPlot_Location_NorthWest)
                        dpg.add_plot_axis(dpg.mvXAxis, label="Попытка (после прогрева)", tag="x_loss2")
                        with dpg.plot_axis(dpg.mvYAxis, label="Actor Loss / Entropy", tag="y_loss2"):
                            dpg.add_line_series([], [], label="Actor (сырой)", parent="y_loss2", tag="series_aloss")
                            dpg.add_line_series([], [], label="Actor EMA (тренд)", parent="y_loss2", tag="series_aloss_ema")
                            dpg.add_line_series([], [], label="Actor +1 std", parent="y_loss2", tag="series_aloss_up")
                            dpg.add_line_series([], [], label="Actor -1 std", parent="y_loss2", tag="series_aloss_lo")
                            dpg.add_line_series([], [], label="Policy Entropy (цель: 0.85–1.5)", parent="y_loss2", tag="series_entropy")
                            dpg.bind_item_theme("series_aloss", th_raw)
                            dpg.bind_item_theme("series_aloss_ema", th_ema_gold)
                            dpg.bind_item_theme("series_aloss_up", th_band_gold)
                            dpg.bind_item_theme("series_aloss_lo", th_band_gold)
                            dpg.bind_item_theme("series_entropy", th_wr)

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
                    dpg.add_spacer(height=6)
                    dpg.add_text("Окно тренда (EMA +- std):")
                    dpg.add_slider_int(
                        default_value=15,
                        min_value=5,
                        max_value=50,
                        format="%d поп.",
                        width=265,
                        callback=lambda s, a: state.__setitem__("ema_window", int(a)),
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
    def _on_viewport_resize() -> None:
        vw = max(900, dpg.get_viewport_client_width())
        vh = max(560, dpg.get_viewport_client_height())
        left_w = max(540, vw - 335)
        left_h = max(420, vh - 125)
        plot_w = max(520, left_w - 20)
        half_plot_h = max(180, (left_h - 65) // 2)

        dpg.configure_item("left_panel", width=left_w, height=left_h)
        dpg.configure_item("plot_dmg", width=plot_w, height=half_plot_h)
        dpg.configure_item("plot_wr", width=plot_w, height=half_plot_h)
        dpg.configure_item("plot_loss1", width=plot_w, height=half_plot_h)
        dpg.configure_item("plot_loss2", width=plot_w, height=half_plot_h)
        dpg.configure_item("plot_phases", width=plot_w, height=max(320, left_h - 85))

        img_h = max(240, left_h - 115)
        img_w = int(img_h * 16 / 9)
        if img_w > plot_w:
            img_w = plot_w
            img_h = int(img_w * 9 / 16)
        dpg.configure_item("xray_img", width=img_w, height=img_h)

    dpg.set_viewport_resize_callback(_on_viewport_resize)
    dpg.setup_dearpygui()
    dpg.show_viewport()
    dpg.set_primary_window("main_win", True)
    _on_viewport_resize()

    frame_mm: Optional[mmap.mmap] = None
    attn_mm: Optional[mmap.mmap] = None
    frame_bytes = w * h * 3
    attn_bytes = 18 * 32 * 4

    def _fit_dense_x(axis_tag: str, xs: list[float]) -> None:
        if not xs:
            return
        if len(xs) == 1:
            dpg.set_axis_limits(axis_tag, xs[0] - 0.5, xs[0] + 0.5)
        else:
            dpg.set_axis_limits(axis_tag, xs[0], xs[-1])

    db_lock = threading.Lock()
    db_holder: dict[str, Any] = {"data": None, "version": 0}
    bg_stop = threading.Event()

    def _db_poll_worker() -> None:
        local_db = db_path
        local_last_id = -1
        local_last_ema = -1
        while not bg_stop.is_set():
            if stop_event is not None and stop_event.is_set():
                break
            latest_db = _resolve_latest_db(default_db_path)
            if latest_db != local_db:
                local_db = latest_db
                local_last_id = -1
            cur_id = _get_latest_row_id(local_db)
            cur_ema = int(state.get("ema_window", 15))
            if (cur_id != local_last_id or cur_ema != local_last_ema) and cur_id > 0:
                fetched = _fetch_dashboard_data(local_db, limit=300, ema_window=cur_ema)
                if fetched is not None:
                    local_last_id = cur_id
                    local_last_ema = cur_ema
                    with db_lock:
                        db_holder["data"] = fetched
                        db_holder["version"] += 1
            time.sleep(0.35)

    threading.Thread(target=_db_poll_worker, daemon=True).start()
    drawn_version = 0
    last_eye_draw = 0.0

    try:
        while dpg.is_dearpygui_running():
            if stop_event is not None and stop_event.is_set():
                dpg.stop_dearpygui()
                break
            now = time.perf_counter()

            # 1. Забираем готовые данные из фонового потока без единого обращения к диску в GUI
            data = None
            with db_lock:
                if db_holder["version"] != drawn_version and db_holder["data"] is not None:
                    data = db_holder["data"]
                    drawn_version = db_holder["version"]
            if data is not None:
                if True:
                    if True:
                        (
                            ep, steps, _, wr, _, _, _, p50, p95, sps,
                            ram_mb, ram_ratio, spd, closs, aloss, iloss, alpha, gpu_t, vram_mb, is_warm, boss
                        ) = data["latest"]

                        dpg.set_value("kpi_wr_dmg", f"{wr * 100.0:.1f}% | {data['best_dmg']:.1f}%")
                        dpg.set_value("kpi_boss", f"Босс: {boss} (#{int(ep)})")
                        dpg.set_value("kpi_steps", f"{int(steps):,} шагов")
                        stage_txt = "Прогрев буфера..." if is_warm else f"Обучение | Alpha: {alpha:.3f}"
                        dpg.set_value("kpi_stage", stage_txt)
                        dpg.set_value("kpi_lat_sps", f"{p95:.2f} мс | {sps:.0f} ш/с")
                        dpg.set_value("kpi_ram", f"{ram_mb:.1f} МБ ({ram_ratio:.1f}x)")
                        dpg.set_value("kpi_gpu", f"{gpu_t:.0f}°C | {int(vram_mb)} МБ")

                        xs = data["episodes"]
                        lxs = data["loss_episodes"]
                        dpg.set_value("series_dmg", [xs, data["damages"]])
                        dpg.set_value("series_dmg_ma", [xs, data["dmg_ma"]])
                        dpg.set_value("series_dmg_up", [xs, data["dmg_up"]])
                        dpg.set_value("series_dmg_lo", [xs, data["dmg_lo"]])
                        dpg.set_value("series_surv", [xs, data["survivals"]])
                        dpg.set_value("series_surv_ema", [xs, data["surv_ema"]])
                        dpg.set_value("series_surv_up", [xs, data["surv_up"]])
                        dpg.set_value("series_surv_lo", [xs, data["surv_lo"]])
                        dpg.set_value("series_wr", [xs, data["winrates"]])
                        dpg.set_value("series_closs", [lxs, data["critic_losses"]])
                        dpg.set_value("series_iloss", [lxs, data["inv_losses"]])
                        dpg.set_value("series_iloss_ema", [lxs, data["inv_ema"]])
                        dpg.set_value("series_iloss_up", [lxs, data["inv_up"]])
                        dpg.set_value("series_iloss_lo", [lxs, data["inv_lo"]])
                        dpg.set_value("series_aloss", [lxs, data["actor_losses"]])
                        dpg.set_value("series_aloss_ema", [lxs, data["act_ema"]])
                        dpg.set_value("series_aloss_up", [lxs, data["act_up"]])
                        dpg.set_value("series_aloss_lo", [lxs, data["act_lo"]])
                        dpg.set_value("series_entropy", [lxs, data["entropies"]])

                        # Плотно заполняем оси от левого до правого края
                        for ax in ("x_dmg", "x_wr"):
                            _fit_dense_x(ax, xs)
                        for ax in ("x_loss1", "x_loss2"):
                            _fit_dense_x(ax, lxs)

                        pd = data["phase_deaths"]
                        state["phase_deaths"] = pd
                        state["episodes"] = xs
                        state["damages"] = data["damages"]
                        state["dmg_ma"] = data["dmg_ma"]
                        state["survivals"] = data["survivals"]
                        state["surv_ema"] = data["surv_ema"]
                        state["winrates"] = data["winrates"]
                        state["loss_episodes"] = lxs
                        state["critic_losses"] = data["critic_losses"]
                        state["inv_losses"] = data["inv_losses"]
                        state["inv_ema"] = data["inv_ema"]
                        state["actor_losses"] = data["actor_losses"]
                        state["act_ema"] = data["act_ema"]
                        state["entropies"] = data["entropies"]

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
                        attn_arr = np.frombuffer(attn_mm[1 : 1 + attn_bytes], dtype=np.float32).reshape((18, 32))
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
                    surv_v = state["survivals"][idx] if state.get("survivals") else 0.0
                    surv_e = state["surv_ema"][idx] if state.get("surv_ema") else 0.0
                    wr_v = state["winrates"][idx]
                    dpg.set_value(
                        "progress_hover_info",
                        f"Попытка #{ep_num}  |  Урон: {dmg_v:.1f}% (EMA: {ma_v:.1f}%)  |  Время: {surv_v:.1f}с (EMA: {surv_e:.1f}с)  |  WinRate: {wr_v:.1f}%",
                    )

            elif state["active_view"] == "Нейросеть (Лоссы SAC)" and state.get("loss_episodes"):
                hovered_loss_plot = None
                if dpg.is_item_hovered("plot_loss1"):
                    hovered_loss_plot = "plot_loss1"
                elif dpg.is_item_hovered("plot_loss2"):
                    hovered_loss_plot = "plot_loss2"
                if hovered_loss_plot is not None:
                    mx, _ = dpg.get_plot_mouse_pos()
                    lxs = state["loss_episodes"]
                    idx = min(range(len(lxs)), key=lambda i: abs(lxs[i] - mx))
                    ep_num = int(lxs[idx])
                    c_v = state["critic_losses"][idx]
                    i_v = state["inv_losses"][idx]
                    ie_v = state["inv_ema"][idx]
                    a_v = state["actor_losses"][idx]
                    ae_v = state["act_ema"][idx]
                    ent_v = state["entropies"][idx] if state.get("entropies") else 0.0
                    dpg.set_value(
                        "losses_hover_info",
                        f"Попытка #{ep_num}  |  Critic: {c_v:.4f}  |  InvDyn: {i_v:.4f} (EMA: {ie_v:.4f})  |  Actor: {a_v:.4f} (EMA: {ae_v:.4f})  |  Entropy: {ent_v:.3f}",
                    )

            dpg.render_dearpygui_frame()
            time.sleep(0.015)
    finally:
        bg_stop.set()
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
    assert DPG_AVAILABLE, "DearPyGui не установлен!"
    print("[Dashboard] Запуск постоянного окна телеметрии (подключение к последнему runs/run_XXX)...")
    _dashboard_process_entry("metrics.db", "config.yaml", "CupheadRL_FrameMem")
