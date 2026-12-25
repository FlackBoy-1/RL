"""
utils/dashboard.py — Единый универсальный Dashboard v2.1 (DearPyGui).
Объединяет:
- Живой монитор обучения (metrics.db + инкрементальный парсинг events_audit.jsonl).
- Офлайн-анализатор любого прогона и ветки (python utils/dashboard.py [runs/run_019]).
- Скриншоты PNG и анти-шумовое сравнение прогонов на всех графиках (обрезка по min_len).
- Полный набор вкладок: Прогресс, Смерти по фазам, Зрение/Критик, Политика/Alpha, Кнопки, Глаза нейросети (1x/F8) и R&D-бенчмарки.
"""

import argparse
import json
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


_BRANCHES_CACHE: dict[Path, list[int]] = {}


def _list_available_runs(default_db: Path, force_rescan: bool = False) -> list[tuple[str, Path, int]]:
    """Возвращает список (label, db_path, branch_id) с кэшированием старых прогонов без блокировки SQLite."""
    items: list[tuple[str, Path, int]] = []
    runs_dir = Path("runs")
    if runs_dir.exists():
        folders = sorted(
            [p for p in runs_dir.iterdir() if p.is_dir() and p.name.startswith("run_") and p.name[4:].isdigit()],
            key=lambda p: int(p.name[4:]),
        )
        last_idx = len(folders) - 1
        for idx, fld in enumerate(folders):
            db_p = fld / "metrics.db"
            if not db_p.exists():
                continue
            # Перечитываем ветки только для самого свежего прогона или при принудительном обновлении
            if force_rescan or idx == last_idx or db_p not in _BRANCHES_CACHE:
                branches = _BRANCHES_CACHE.get(db_p, [1])
                try:
                    uri = f"{db_p.resolve().as_uri()}?mode=ro"
                    with sqlite3.connect(uri, uri=True, timeout=0.2) as conn:
                        cols = {c[1] for c in conn.execute("PRAGMA table_info(episodes)").fetchall()}
                        if "branch_id" in cols:
                            rows = conn.execute(
                                "SELECT DISTINCT COALESCE(branch_id, 1) FROM episodes ORDER BY 1 ASC"
                            ).fetchall()
                            if rows:
                                branches = [int(r[0]) for r in rows]
                    _BRANCHES_CACHE[db_p] = branches
                except Exception:
                    pass
            for b_id in _BRANCHES_CACHE.get(db_p, [1]):
                lbl = f"{fld.name} (ветка #{b_id})" if len(_BRANCHES_CACHE.get(db_p, [1])) > 1 else fld.name
                items.append((lbl, db_p, b_id))
    if not items and default_db.exists():
        items.append(("default", default_db, 1))
    return items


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
class IncrementalAuditReader:
    """Инкрементально дочитывает новые строки из events_audit.jsonl по смещению seek()."""

    def __init__(self) -> None:
        self._path: Optional[Path] = None
        self._offset: int = 0
        self.records: list[dict[str, Any]] = []
        self.restart_eps: list[int] = []
        self._last_ep: int = 0
        self._seen_start: bool = False

    def poll(self, audit_path: Path) -> bool:
        if self._path != audit_path or (audit_path.exists() and audit_path.stat().st_size < self._offset):
            self._path = audit_path
            self._offset = 0
            self.records.clear()
            self.restart_eps.clear()
            self._last_ep = 0
            self._seen_start = False

        if not audit_path.exists():
            return False
        size = audit_path.stat().st_size
        if size == self._offset:
            return False

        changed = False
        try:
            with open(audit_path, "r", encoding="utf-8") as f:
                f.seek(self._offset)
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    ev = str(rec.get("event", ""))
                    if ev == "run_started":
                        if self._seen_start and self._last_ep > 1 and self._last_ep not in self.restart_eps:
                            self.restart_eps.append(self._last_ep)
                        self._seen_start = True
                        changed = True
                        continue
                    if ev == "run_resumed":
                        res_ep = int(rec.get("episode", self._last_ep))
                        if res_ep > 1 and res_ep not in self.restart_eps:
                            self.restart_eps.append(res_ep)
                        if res_ep > 0 and self._last_ep > res_ep:
                            self.records = [r for r in self.records if int(r.get("episode", 0)) <= res_ep]
                            self.restart_eps = [e for e in self.restart_eps if e <= res_ep]
                        self._last_ep = res_ep
                        changed = True
                        continue
                    if "episode" in rec:
                        self._last_ep = int(rec["episode"])
                        self.records.append(rec)
                        changed = True
                self._offset = f.tell()
        except Exception:
            pass
        return changed
def _fetch_run_bundle(
    db_path: Path,
    branch_id: int,
    audit_reader: IncrementalAuditReader,
    ema_window: int = 15,
    max_points: int = 2500,
) -> Optional[dict[str, Any]]:
    if not db_path.exists():
        return None
    audit_reader.poll(db_path.parent / "events_audit.jsonl")
    try:
        uri = f"{db_path.resolve().as_uri()}?mode=ro"
        with sqlite3.connect(uri, uri=True, timeout=0.25) as conn:
            cols = {c[1] for c in conn.execute("PRAGMA table_info(episodes)").fetchall()}
            surv_col = "survival_sec" if "survival_sec" in cols else "0.0"
            ent_col = "entropy" if "entropy" in cols else "0.0"
            b_filt = "AND COALESCE(branch_id, 1) = ?" if "branch_id" in cols else ""
            b_p: tuple[Any, ...] = (int(branch_id),) if b_filt else ()
            rows = conn.execute(
                f"""
                SELECT id, episode, total_steps, won, winrate, boss_hp_left, phase_reached, reward,
                       latency_p50_ms, latency_p95_ms, steps_per_sec, ram_compressed_mb, ram_ratio,
                       time_scale, critic_loss, actor_loss, inv_loss, alpha, gpu_temp, vram_used_mb,
                       is_warmup, boss, {surv_col}, {ent_col}
                FROM episodes
                WHERE mode = 'train' {b_filt}
                ORDER BY id ASC
                """,
                b_p,
            ).fetchall()
            best_dmg_row = conn.execute(
                f"SELECT MAX(100.0 - boss_hp_left) FROM episodes WHERE mode = 'train' {b_filt}", b_p
            ).fetchone()
            first_kill_row = conn.execute(
                f"SELECT MIN(total_steps) FROM episodes WHERE mode = 'train' AND won = 1 {b_filt}", b_p
            ).fetchone()
            phase_rows = conn.execute(
                f"SELECT phase_reached, COUNT(*) FROM episodes WHERE mode = 'train' AND won = 0 {b_filt} GROUP BY phase_reached",
                b_p,
            ).fetchall()
    except Exception:
        return None

    if not rows:
        return None

    asc = list(rows)
    episodes = [float(r[1]) for r in asc]
    damages = [max(0.0, 100.0 - float(r[5])) for r in asc]
    survivals: list[float] = []
    prev_steps = 0
    for r in asc:
        s_val = float(r[22] or 0.0)
        cur_steps = int(r[2] or 0)
        if s_val <= 0.01 and cur_steps > prev_steps:
            s_val = min(180.0, float(cur_steps - prev_steps) / 20.0)
        prev_steps = cur_steps
        survivals.append(s_val)
    winrates = [float(r[4]) * 100.0 for r in asc]

    ph_hist: dict[int, list[int]] = {1: [], 2: [], 3: []}
    ph1_wrs, ph2_wrs, ph3_wrs = [], [], []
    for r in asc:
        won_ep = bool(r[3])
        ph_r = max(1, min(3, int(r[6] or 1)))
        ph_hist[1].append(1 if (ph_r >= 2 or won_ep) else 0)
        if ph_r >= 2:
            ph_hist[2].append(1 if (ph_r >= 3 or won_ep) else 0)
        if ph_r >= 3:
            ph_hist[3].append(1 if won_ep else 0)
        ph1_wrs.append((sum(ph_hist[1][-60:]) / len(ph_hist[1][-60:]) * 100.0) if ph_hist[1] else 0.0)
        ph2_wrs.append((sum(ph_hist[2][-60:]) / len(ph_hist[2][-60:]) * 100.0) if ph_hist[2] else 0.0)
        ph3_wrs.append((sum(ph_hist[3][-60:]) / len(ph_hist[3][-60:]) * 100.0) if ph_hist[3] else 0.0)
    train_rows = [
        r for r in asc
        if not bool(r[20]) and (abs(float(r[14] or 0.0)) + abs(float(r[15] or 0.0)) + abs(float(r[16] or 0.0))) > 1e-8
    ]
    loss_eps = [float(r[1]) for r in train_rows]
    c_losses = [float(r[14] or 0.0) for r in train_rows]
    a_losses = [float(r[15] or 0.0) for r in train_rows]
    i_losses = [float(r[16] or 0.0) for r in train_rows]
    entropies = [float(r[23] or 0.0) for r in train_rows]

    dmg_ma, dmg_up, dmg_lo = _compute_ema_bands(damages, ema_window)
    surv_ema, _, _ = _compute_ema_bands(survivals, ema_window)
    crt_ema, _, _ = _compute_ema_bands(c_losses, ema_window)
    inv_ema, _, _ = _compute_ema_bands(i_losses, ema_window)
    act_ema, _, _ = _compute_ema_bands(a_losses, ema_window)
    ent_ema, _, _ = _compute_ema_bands(entropies, ema_window)

    a_eps, a1_s, a2_s, a3_s = [], [], [], []
    sig1_s, sig2_s, sig3_s = [], [], []
    crt_ph_eps, crt1_s, crt2_s, crt3_s = [], [], [], []
    ent1_s, ent2_s, ent3_s = [], [], []
    last_suc_ph = [0.0, 0.0, 0.0]
    btn_by_scope: dict[str, dict[str, list[float]]] = {
        sc: {"eps": [], "right": [], "left": [], "jump": [], "up": [], "dash": [], "ex": []}
        for sc in ("all", "ph1", "ph2", "ph3")
    }
    scope_key_map = {
        "all": "policy_distribution",
        "ph1": "policy_distribution_ph1",
        "ph2": "policy_distribution_ph2",
        "ph3": "policy_distribution_ph3",
    }
    for rec in audit_reader.records:
        ep_k = float(rec.get("episode", 0))
        aph = rec.get("alpha_phases", [])
        if len(aph) >= 3:
            a_eps.append(ep_k)
            a1_s.append(float(aph[0]))
            a2_s.append(float(aph[1]))
            a3_s.append(float(aph[2]))
            psig = rec.get("popart_sigma_ph")
            if isinstance(psig, list) and len(psig) >= 3:
                sig1_s.append(float(psig[0]))
                sig2_s.append(float(psig[1]))
                sig3_s.append(float(psig[2]))
            else:
                s_def = float(rec.get("popart_sigma", 1.0))
                sig1_s.append(s_def)
                sig2_s.append(s_def)
                sig3_s.append(s_def)
        suc_raw = rec.get("success_score_ph")
        if isinstance(suc_raw, list) and len(suc_raw) >= 3:
            last_suc_ph = [float(suc_raw[0]) * 100.0, float(suc_raw[1]) * 100.0, float(suc_raw[2]) * 100.0]
        cph = rec.get("critic_loss_ph")
        eph = rec.get("entropy_ph")
        if isinstance(cph, list) and len(cph) >= 3 and isinstance(eph, list) and len(eph) >= 3:
            crt_ph_eps.append(ep_k)
            crt1_s.append(float(cph[0]) if cph[0] is not None else (crt1_s[-1] if crt1_s else 0.0))
            crt2_s.append(float(cph[1]) if cph[1] is not None else (crt2_s[-1] if crt2_s else 0.0))
            crt3_s.append(float(cph[2]) if cph[2] is not None else (crt3_s[-1] if crt3_s else 0.0))
            ent1_s.append(float(eph[0]) if eph[0] is not None else (ent1_s[-1] if ent1_s else 0.0))
            ent2_s.append(float(eph[1]) if eph[1] is not None else (ent2_s[-1] if ent2_s else 0.0))
            ent3_s.append(float(eph[2]) if eph[2] is not None else (ent3_s[-1] if ent3_s else 0.0))
        for sc_name, rec_key in scope_key_map.items():
            pol = rec.get(rec_key)
            if isinstance(pol, dict) and pol:
                h_m = pol.get("horiz", {}).get("mean", [0.0, 0.0, 0.0])
                v_m = pol.get("vert", {}).get("mean", [0.0, 0.0, 0.0])
                j_m = pol.get("jump", {}).get("mean", [0.0, 0.0])
                s_m = pol.get("spec", {}).get("mean", [0.0, 0.0, 0.0, 0.0])
                bucket = btn_by_scope[sc_name]
                bucket["eps"].append(ep_k)
                bucket["left"].append((float(h_m[1]) if len(h_m) > 1 else 0.0) * 100.0)
                bucket["right"].append((float(h_m[2]) if len(h_m) > 2 else 0.0) * 100.0)
                bucket["up"].append((float(v_m[1]) if len(v_m) > 1 else 0.0) * 100.0)
                bucket["jump"].append((float(j_m[1]) if len(j_m) > 1 else 0.0) * 100.0)
                bucket["dash"].append((float(s_m[1]) if len(s_m) > 1 else 0.0) * 100.0)
                ex_idx = 3 if len(s_m) >= 4 else (2 if len(s_m) == 3 else -1)
                bucket["ex"].append((float(s_m[ex_idx]) if ex_idx >= 0 else 0.0) * 100.0)

    phase_deaths = {1: 0, 2: 0, 3: 0}
    for ph, cnt in phase_rows:
        p_idx = max(1, min(3, int(ph or 1)))
        phase_deaths[p_idx] += int(cnt)

    def _decimate(arr: list[float], limit: int = 1800) -> list[float]:
        n = len(arr)
        if n <= limit:
            return arr
        step = n / float(limit - 1)
        out = [arr[int(i * step)] for i in range(limit - 1)]
        out.append(arr[-1])
        return out

    return {
        "max_row_id": int(asc[-1][0]),
        "latest": asc[-1],
        "episodes": _decimate(episodes),
        "damages": _decimate(damages),
        "dmg_ma": _decimate(dmg_ma),
        "dmg_up": _decimate(dmg_up),
        "dmg_lo": _decimate(dmg_lo),
        "survivals": _decimate(survivals),
        "surv_ema": _decimate(surv_ema),
        "winrates": _decimate(winrates),
        "ph1_wrs": _decimate(ph1_wrs),
        "ph2_wrs": _decimate(ph2_wrs),
        "ph3_wrs": _decimate(ph3_wrs),
        "phase_clear_pcts": {1: ph1_wrs[-1], 2: ph2_wrs[-1], 3: ph3_wrs[-1]},
        "loss_episodes": _decimate(loss_eps),
        "critic_losses": _decimate(c_losses),
        "crt_ema": _decimate(crt_ema),
        "actor_losses": _decimate(a_losses),
        "act_ema": _decimate(act_ema),
        "inv_losses": _decimate(i_losses),
        "inv_ema": _decimate(inv_ema),
        "entropies": _decimate(entropies),
        "ent_ema": _decimate(ent_ema),
        "alpha_eps": a_eps,
        "alpha_1": a1_s,
        "alpha_2": a2_s,
        "alpha_3": a3_s,
        "popart_sigma": sig1_s,
        "popart_sigma_2": sig2_s,
        "popart_sigma_3": sig3_s,
        "ph_metric_eps": crt_ph_eps,
        "crt_ph1": crt1_s,
        "crt_ph2": crt2_s,
        "crt_ph3": crt3_s,
        "ent_ph1": ent1_s,
        "ent_ph2": ent2_s,
        "ent_ph3": ent3_s,
        "success_ph_pcts": {1: last_suc_ph[0], 2: last_suc_ph[1], 3: last_suc_ph[2]},
        "btn_by_scope": btn_by_scope,
        "phase_deaths": phase_deaths,
        "best_dmg": float(best_dmg_row[0]) if (best_dmg_row and best_dmg_row[0] is not None) else max(damages),
        "first_kill_steps": int(first_kill_row[0]) if (first_kill_row and first_kill_row[0] is not None) else None,
    }


def _render_xray_rgba(
    rgb_frame: np.ndarray,
    attn_18x32: Optional[np.ndarray],
    view_mode: str,
    hd_mode: bool = False,
) -> np.ndarray:
    """Строит RGBA float32 текстуру (432, 768, 4) в честном 256x144 (nearest) или HD-сглаженном 768x432 режиме."""
    out_w, out_h = 768, 432
    interp = cv2.INTER_CUBIC if hd_mode else cv2.INTER_NEAREST
    base_rgb = cv2.resize(rgb_frame, (out_w, out_h), interpolation=interp)
    if attn_18x32 is not None and view_mode != "Только кадр":
        attn_f = np.nan_to_num(attn_18x32.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        lo = float(np.percentile(attn_f, 10))
        hi = float(np.percentile(attn_f, 99))
        if hi - lo > 1e-4:
            attn_norm = np.power(np.clip((attn_f - lo) / (hi - lo), 0.0, 1.0), 1.35)
        else:
            attn_norm = np.zeros_like(attn_f, dtype=np.float32)
        attn_up = cv2.resize(attn_norm, (out_w, out_h), interpolation=cv2.INTER_CUBIC)
        heat_u8 = np.clip(attn_up * 255.0, 0, 255).astype(np.uint8)
        heat_rgb = cv2.cvtColor(cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
        vis_rgb = heat_rgb if view_mode == "Только карта внимания" else cv2.addWeighted(base_rgb, 0.62, heat_rgb, 0.38, 0.0)
    else:
        vis_rgb = base_rgb
    rgba = np.ones((out_h, out_w, 4), dtype=np.float32)
    rgba[:, :, :3] = vis_rgb.astype(np.float32) * (1.0 / 255.0)
    return rgba

def _dashboard_process_entry(
    db_path_str: str, config_path_str: str, shm_name: str, stop_event: Optional[Any] = None
) -> None:
    if not DPG_AVAILABLE:
        print("[Dashboard] DearPyGui не установлен.")
        return

    default_db_path = Path(db_path_str)
    hot_cfg = HotConfig(config_path_str)
    runs_catalog = _list_available_runs(default_db_path)
    initial_label = runs_catalog[-1][0] if runs_catalog else "default"

    state: dict[str, Any] = {
        "active_view": "1. Прогресс и Фазы",
        "btn_scope": "Общее (весь батч)",
        "eye_layer": "Кадр + Внимание (Attention)",
        "eye_hd": False,
        "ema_window": 15,
        "selected_run_lbl": initial_label,
        "compare_enabled": False,
        "compare_run_lbl": "Нет",
        "pause_autoscroll": False,
        "force_refresh": True,
        "cur_db_dir": default_db_path.parent,
        "cur_ep": 0,
        "phase_deaths": {1: 0, 2: 0, 3: 0},
        "hover_cache": {},
    }

    dpg.create_context()
    with dpg.font_registry():
        for fp in (Path("C:/Windows/Fonts/segoeui.ttf"), Path("C:/Windows/Fonts/arial.ttf"), Path("C:/Windows/Fonts/tahoma.ttf")):
            if fp.exists():
                dpg.bind_font(dpg.add_font(str(fp), 16))
                break

    dpg.create_viewport(title="Cuphead RL — Unified Telemetry & Analyzer v2.1", width=1240, height=780, min_width=940, min_height=580)

    def _th(rgba: tuple[int, int, int, int], w_px: float = 1.6) -> int:
        with dpg.theme() as th:
            with dpg.theme_component(dpg.mvLineSeries):
                dpg.add_theme_color(dpg.mvPlotCol_Line, rgba, category=dpg.mvThemeCat_Plots)
                dpg.add_theme_style(dpg.mvPlotStyleVar_LineWeight, w_px, category=dpg.mvThemeCat_Plots)
        return th

    th_raw = _th((150, 165, 185, 75), 1.0)
    th_band = _th((255, 205, 65, 55), 1.0)
    th_gold = _th((255, 205, 65, 255), 2.5)
    th_cyan = _th((65, 225, 255, 255), 2.5)
    th_green = _th((80, 240, 140, 255), 2.3)
    th_purp = _th((185, 120, 255, 220), 2.0)
    th_ph1 = _th((130, 230, 110, 180), 1.4)
    th_ph2 = _th((100, 190, 255, 180), 1.4)
    th_ph3 = _th((255, 145, 115, 180), 1.4)
    th_cmp_pink = _th((255, 95, 175, 235), 2.1)
    th_cmp_org = _th((255, 150, 60, 235), 2.1)
    th_cmp_sky = _th((90, 175, 255, 225), 2.0)
    th_cmp_lav = _th((225, 125, 255, 225), 2.0)

    w, h = 256, 144
    tex_w, tex_h = 768, 432
    init_tex = np.zeros((tex_h, tex_w, 4), dtype=np.float32)
    init_tex[:, :, 3] = 1.0
    with dpg.texture_registry():
        dpg.add_raw_texture(width=tex_w, height=tex_h, default_value=init_tex.ravel(), format=dpg.mvFormat_Float_rgba, tag="xray_tex")

    def _on_save_png() -> None:
        out_dir = Path(state["cur_db_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        out_p = out_dir / f"dashboard_ep{int(state['cur_ep']):04d}_{int(time.time()) % 10000}.png"
        try:
            dpg.output_frame_buffer(str(out_p))
            dpg.set_value("top_status_msg", f"Скриншот сохранён: {out_p}")
        except Exception as ex:
            dpg.set_value("top_status_msg", f"Ошибка сохранения PNG: {ex}")

    def _on_toggle_compare(sender: Any, app_data: bool) -> None:
        state["compare_enabled"] = bool(app_data)
        dpg.configure_item("combo_cmp_top", show=bool(app_data))
        if app_data and state["compare_run_lbl"] == "Нет":
            items = dpg.get_item_configuration("combo_cmp_top")["items"]
            for it in items:
                if it != "Нет" and it != state["selected_run_lbl"]:
                    state["compare_run_lbl"] = it
                    dpg.set_value("combo_cmp_top", it)
                    break
        state["force_refresh"] = True

    def _on_select_view(sender: Any, app_data: str) -> None:
        state["active_view"] = app_data
        view_map = {
            "1. Прогресс и Фазы": "view_progress",
            "2. Смерти по фазам": "view_phases",
            "3. Зрение и Критик": "view_vc",
            "4. Политика и Alpha": "view_pa",
            "5. Управление (Кнопки)": "view_btns",
            "6. Глаза нейросети (1x/F8)": "view_eyes",
            "7. R&D-бенчмарки (Таблица)": "view_benchmarks",
        }
        for lbl, tag in view_map.items():
            dpg.configure_item(tag, show=(lbl == app_data))
        dpg.configure_item("eye_controls_panel", show=(app_data == "6. Глаза нейросети (1x/F8)"))
    with dpg.window(tag="main_win", no_title_bar=True, no_resize=True, no_move=True):
        # Верхний ряд: 5 системных KPI-плашек
        with dpg.group(horizontal=True):
            with dpg.child_window(width=235, height=82, border=True, no_scrollbar=True):
                dpg.add_text("WINRATE / РЕКОРД УРОНА", color=(165, 175, 190))
                dpg.add_text("0.0% | 0.0%", tag="kpi_wr_dmg", color=(80, 240, 140))
                dpg.add_text("Босс: —", tag="kpi_boss", color=(135, 145, 160))

            with dpg.child_window(width=245, height=82, border=True, no_scrollbar=True):
                dpg.add_text("ЭТАП / ШАГИ / ALPHA", color=(165, 175, 190))
                dpg.add_text("0 шагов", tag="kpi_steps", color=(100, 210, 255))
                dpg.add_text("Ожидание старта...", tag="kpi_stage", color=(255, 200, 80))

            with dpg.child_window(width=235, height=82, border=True, no_scrollbar=True):
                dpg.add_text("ЗАДЕРЖКА (p95) / СКОРОСТЬ", color=(165, 175, 190))
                dpg.add_text("0.0 мс | 0 ш/с", tag="kpi_lat_sps", color=(110, 230, 255))
                dpg.add_text("Лимит цикла: < 23.0 мс", color=(135, 145, 160))

            with dpg.child_window(width=235, height=82, border=True, no_scrollbar=True):
                dpg.add_text("БУФЕР RAM / СЖАТИЕ", color=(165, 175, 190))
                dpg.add_text("0.0 МБ (0.0x)", tag="kpi_ram", color=(205, 155, 255))
                dpg.add_text("simplejpeg RGB (144p)", color=(135, 145, 160))

            with dpg.child_window(width=225, height=82, border=True, no_scrollbar=True):
                dpg.add_text("ЖЕЛЕЗО (GPU / VRAM)", color=(165, 175, 190))
                dpg.add_text("0°C | 0 МБ", tag="kpi_gpu", color=(255, 145, 115))
                dpg.add_text("RTX 3050 BF16", color=(135, 145, 160))

        dpg.add_spacer(height=4)

        def _on_reset_zoom() -> None:
            state["pause_autoscroll"] = False
            dpg.set_value("chk_pause_scroll", False)
            state["force_refresh"] = True
            for y_t in ("y_wr", "y_inv", "y_crt", "y_act", "y_alp_sig"):
                dpg.fit_axis_data(y_t)
            dpg.set_axis_limits("y_dmg", 0, 105)
            dpg.fit_axis_data("y_alp")

        # Верхний тулбар: [Сохранить PNG] + [Сбросить зум] + [Сравнить с прогоном]
        run_labels = [it[0] for it in runs_catalog] or ["default"]
        with dpg.group(horizontal=True):
            dpg.add_button(label="Сохранить PNG", callback=_on_save_png)
            dpg.add_spacer(width=6)
            dpg.add_button(label="Сбросить зум", callback=_on_reset_zoom)
            dpg.add_spacer(width=8)
            dpg.add_checkbox(label="Сравнить с прогоном", default_value=False, callback=_on_toggle_compare)
            dpg.add_combo(
                items=["Нет"] + run_labels,
                default_value="Нет",
                width=230,
                tag="combo_cmp_top",
                show=False,
                callback=lambda s, a: state.update({"compare_run_lbl": a, "force_refresh": True}),
            )
            dpg.add_spacer(width=10)
            dpg.add_text("", tag="top_status_msg", color=(255, 140, 200))

        dpg.add_spacer(height=4)

        with dpg.group(horizontal=True):
            with dpg.child_window(width=900, height=620, border=True, tag="left_panel"):
                # Вкладка 1: Прогресс и Фазы
                with dpg.group(tag="view_progress", show=True):
                    dpg.add_text("Наведите курсор на график для деталей", tag="hover_progress", color=(165, 215, 245))
                    with dpg.plot(label="Урон по боссу (% снятого HP)", height=265, width=880, tag="plot_dmg", crosshairs=True):
                        dpg.add_plot_legend(location=dpg.mvPlot_Location_NorthWest)
                        dpg.add_plot_axis(dpg.mvXAxis, label="Попытка", tag="x_dmg")
                        with dpg.plot_axis(dpg.mvYAxis, label="Урон %", tag="y_dmg"):
                            dpg.set_axis_limits("y_dmg", 0, 105)
                            for t_id, lbl, th in [
                                ("s_dmg", "Урон (бой)", th_raw),
                                ("s_dmg_up", "+1 std", th_band),
                                ("s_dmg_lo", "-1 std", th_band),
                                ("s_dmg_ma", "[A] Урон EMA", th_gold),
                                ("s_dmg_cmp", "[B] Урон EMA", th_cmp_pink),
                            ]:
                                dpg.add_line_series([], [], label=lbl, parent="y_dmg", tag=t_id)
                                dpg.bind_item_theme(t_id, th)

                    with dpg.plot(label="Выживаемость (с), WinRate (%) и Фазы", height=265, width=880, tag="plot_wr", crosshairs=True):
                        dpg.add_plot_legend(location=dpg.mvPlot_Location_NorthWest)
                        dpg.add_plot_axis(dpg.mvXAxis, label="Попытка", tag="x_wr")
                        with dpg.plot_axis(dpg.mvYAxis, label="Время (с) / %", tag="y_wr"):
                            for t_id, lbl, th in [
                                ("s_surv_ema", "[A] Время EMA", th_cyan),
                                ("s_surv_cmp", "[B] Время EMA", th_cmp_sky),
                                ("s_wr", "[A] WinRate %", th_green),
                                ("s_wr_cmp", "[B] WinRate %", th_cmp_pink),
                                ("s_ph1", "Ph1 Clear %", th_ph1),
                                ("s_ph2", "Ph2 Clear %", th_ph2),
                                ("s_ph3", "Ph3 Clear %", th_ph3),
                            ]:
                                dpg.add_line_series([], [], label=lbl, parent="y_wr", tag=t_id)
                                dpg.bind_item_theme(t_id, th)

                # Вкладка 2: Смерти по фазам босса
                with dpg.group(tag="view_phases", show=False):
                    dpg.add_text("РАСПРЕДЕЛЕНИЕ ПОРАЖЕНИЙ ПО ФАЗАМ БОССА", color=(255, 200, 80))
                    dpg.add_text("Наведите курсор на столбец фазы для просмотра статистики", tag="phase_hover_info", color=(140, 220, 255))
                    with dpg.plot(label="Количество смертей на каждой фазе", height=485, width=880, tag="plot_phases"):
                        dpg.add_plot_axis(dpg.mvXAxis, label="Фаза босса", tag="x_phases")
                        dpg.set_axis_limits("x_phases", 0.4, 3.6)
                        dpg.set_axis_ticks("x_phases", (("Фаза 1", 1.0), ("Фаза 2", 2.0), ("Фаза 3", 3.0)))
                        with dpg.plot_axis(dpg.mvYAxis, label="Смертей", tag="y_phases"):
                            dpg.add_bar_series([1.0, 2.0, 3.0], [0.0, 0.0, 0.0], weight=0.45, parent="y_phases", tag="series_phases")
                        dpg.add_plot_annotation(label="0", default_value=(1.0, 0.0), offset=(0, -14), color=(255, 255, 255, 230), tag="ann_phase_1")
                        dpg.add_plot_annotation(label="0", default_value=(2.0, 0.0), offset=(0, -14), color=(255, 255, 255, 230), tag="ann_phase_2")
                        dpg.add_plot_annotation(label="0", default_value=(3.0, 0.0), offset=(0, -14), color=(255, 255, 255, 230), tag="ann_phase_3")
                # Вкладка 3: Зрение и Критик
                with dpg.group(tag="view_vc", show=False):
                    dpg.add_text("ЗРЕНИЕ (INVERSE DYNAMICS, ЦЕЛЬ < 0.55) И КРИТИК (CRITIC LOSS)", tag="hover_vc", color=(140, 220, 255))
                    with dpg.plot(label="Inverse Dynamics Loss (Зрение)", height=265, width=880, tag="plot_inv", crosshairs=True):
                        dpg.add_plot_legend(location=dpg.mvPlot_Location_NorthWest)
                        dpg.add_plot_axis(dpg.mvXAxis, label="Попытка", tag="x_inv")
                        with dpg.plot_axis(dpg.mvYAxis, label="InvDyn", tag="y_inv"):
                            dpg.add_hline_series([0.55], label="Цель 0.55", parent="y_inv")
                            for t_id, lbl, th in [
                                ("s_inv", "InvDyn (сырой)", th_raw),
                                ("s_inv_ema", "[A] InvDyn EMA", th_cyan),
                                ("s_inv_cmp", "[B] InvDyn EMA", th_cmp_pink),
                            ]:
                                dpg.add_line_series([], [], label=lbl, parent="y_inv", tag=t_id)
                                dpg.bind_item_theme(t_id, th)

                    with dpg.plot(label="Critic Loss (общий и по фазам Ph1 / Ph2 / Ph3)", height=265, width=880, tag="plot_crt", crosshairs=True):
                        dpg.add_plot_legend(location=dpg.mvPlot_Location_NorthWest)
                        dpg.add_plot_axis(dpg.mvXAxis, label="Попытка", tag="x_crt")
                        with dpg.plot_axis(dpg.mvYAxis, label="Critic Loss", tag="y_crt"):
                            for t_id, lbl, th in [
                                ("s_crt", "Critic (сырой)", th_raw),
                                ("s_crt_ema", "[A] Critic EMA", th_purp),
                                ("s_crt_ph1", "Critic Ph1", th_ph1),
                                ("s_crt_ph2", "Critic Ph2", th_cyan),
                                ("s_crt_ph3", "Critic Ph3", th_ph3),
                                ("s_crt_cmp", "[B] Critic EMA", th_cmp_org),
                            ]:
                                dpg.add_line_series([], [], label=lbl, parent="y_crt", tag=t_id)
                                dpg.bind_item_theme(t_id, th)

                # Вкладка 4: Политика, Энтропия и Alpha
                with dpg.group(tag="view_pa", show=False):
                    dpg.add_text("ПОЛИТИКА (ACTOR LOSS), ПОФАЗНАЯ ЭНТРОПИЯ И ALPHA", tag="hover_pa", color=(140, 220, 255))
                    with dpg.plot(label="Actor Loss и Policy Entropy (по фазам Ph1 / Ph2 / Ph3)", height=265, width=880, tag="plot_act", crosshairs=True):
                        dpg.add_plot_legend(location=dpg.mvPlot_Location_NorthWest)
                        dpg.add_plot_axis(dpg.mvXAxis, label="Попытка", tag="x_act")
                        with dpg.plot_axis(dpg.mvYAxis, label="Loss / Наты", tag="y_act"):
                            for t_id, lbl, th in [
                                ("s_act_ema", "[A] Actor EMA", th_gold),
                                ("s_act_cmp", "[B] Actor EMA", th_cmp_org),
                                ("s_ent_ema", "[A] Entropy EMA", th_green),
                                ("s_ent_ph1", "Entropy Ph1", th_ph1),
                                ("s_ent_ph2", "Entropy Ph2", th_cyan),
                                ("s_ent_ph3", "Entropy Ph3", th_ph3),
                                ("s_ent_cmp", "[B] Entropy EMA", th_cmp_pink),
                            ]:
                                dpg.add_line_series([], [], label=lbl, parent="y_act", tag=t_id)
                                dpg.bind_item_theme(t_id, th)

                    with dpg.plot(label="Пофазная Alpha Ph1/2/3 (слева) и PopArt Sigma Ph1/2/3 (справа)", height=265, width=880, tag="plot_alp", crosshairs=True):
                        dpg.add_plot_legend(location=dpg.mvPlot_Location_NorthWest)
                        dpg.add_plot_axis(dpg.mvXAxis, label="Попытка", tag="x_alp")
                        with dpg.plot_axis(dpg.mvYAxis, label="Alpha", tag="y_alp"):
                            dpg.set_axis_limits("y_alp", 0.0, 0.012)
                            for t_id, lbl, th in [
                                ("s_a1", "[A] Alpha Ph1", th_ph1),
                                ("s_a2", "[A] Alpha Ph2", th_cyan),
                                ("s_a3", "[A] Alpha Ph3", th_ph3),
                                ("s_a1_cmp", "[B] Alpha Ph1", th_cmp_sky),
                                ("s_a2_cmp", "[B] Alpha Ph2", th_cmp_pink),
                                ("s_a3_cmp", "[B] Alpha Ph3", th_cmp_org),
                            ]:
                                dpg.add_line_series([], [], label=lbl, parent="y_alp", tag=t_id)
                                dpg.bind_item_theme(t_id, th)
                        with dpg.plot_axis(dpg.mvYAxis, label="PopArt Sigma", tag="y_alp_sig"):
                            for t_id, lbl, th in [
                                ("s_sig", "Sigma Ph1", th_purp),
                                ("s_sig2", "Sigma Ph2", th_gold),
                                ("s_sig3", "Sigma Ph3", th_band),
                                ("s_sig_cmp", "[B] Sigma", th_cmp_lav),
                            ]:
                                dpg.add_line_series([], [], label=lbl, parent="y_alp_sig", tag=t_id)
                                dpg.bind_item_theme(t_id, th)

                # Вкладка 5: Управление (Кнопки)
                with dpg.group(tag="view_btns", show=False):
                    with dpg.group(horizontal=True):
                        dpg.add_text("РАСПРЕДЕЛЕНИЕ КНОПОК (%):", color=(140, 220, 255))
                        dpg.add_spacer(width=10)
                        dpg.add_radio_button(
                            items=["Общее (весь батч)", "Фаза 1", "Фаза 2", "Фаза 3"],
                            default_value="Общее (весь батч)",
                            horizontal=True,
                            callback=lambda s, a: state.update({"btn_scope": a, "force_refresh": True}),
                        )
                    with dpg.plot(label="Вероятности действий (%)", height=530, width=880, tag="plot_btns", crosshairs=True):
                        dpg.add_plot_legend(location=dpg.mvPlot_Location_NorthWest)
                        dpg.add_plot_axis(dpg.mvXAxis, label="Попытка", tag="x_btns")
                        with dpg.plot_axis(dpg.mvYAxis, label="Вероятность %", tag="y_btns"):
                            dpg.set_axis_limits("y_btns", 0, 100)
                            for t_id, lbl, th in [
                                ("s_b_right", "[A] Right %", th_gold),
                                ("s_b_left", "[A] Left %", th_cyan),
                                ("s_b_jump", "[A] Jump %", th_green),
                                ("s_b_up", "[A] Aim Up %", th_ph3),
                                ("s_b_dash", "[A] Dash %", th_purp),
                                ("s_b_ex", "[A] EX %", th_ph1),
                                ("s_b_r_cmp", "[B] Right %", th_cmp_pink),
                                ("s_b_j_cmp", "[B] Jump %", th_cmp_org),
                            ]:
                                dpg.add_line_series([], [], label=lbl, parent="y_btns", tag=t_id)
                                dpg.bind_item_theme(t_id, th)
                # Вкладка 6: Глаза нейросети (Live X-Ray)
                with dpg.group(tag="view_eyes", show=False):
                    dpg.add_text("ГЛАЗА НЕЙРОСЕТИ (LIVE X-RAY + SPATIAL SOFTMAX ATTENTION)", color=(100, 220, 255))
                    dpg.add_text("Нажмите F8 в окне Cuphead (скорость 1.0x), чтобы включить поток в реальном времени.", color=(255, 200, 80))
                    dpg.add_image("xray_tex", width=800, height=450, tag="xray_img")
                    dpg.add_text("Статус потока: ожидание 1.0x (F8)...", tag="eyes_status", color=(150, 160, 175))

                # Вкладка 7: Сводная таблица R&D-бенчмарков
                with dpg.group(tag="view_benchmarks", show=False):
                    dpg.add_text("СВОДНЫЕ ИНЖЕНЕРНЫЕ БЕНЧМАРКИ (ДЛЯ КЕЙСА И ОТЧЁТОВ)", color=(100, 220, 255))
                    dpg.add_spacer(height=8)
                    with dpg.table(header_row=True, borders_innerH=True, borders_outerH=True, borders_innerV=True, borders_outerV=True, width=880, tag="bm_table"):
                        dpg.add_table_column(label="Метрика")
                        dpg.add_table_column(label="Текущее значение")
                        dpg.add_table_column(label="Инженерный смысл")
                        for tag_id, name, desc in [
                            ("bm_lat", "Задержка цикла (p50 / p95)", "Скорость полного шага Unity -> CPU -> Rewired"),
                            ("bm_ram", "Экономия RAM (simplejpeg)", "Сжатие буфера против сырых 4-кадровых стеков"),
                            ("bm_kill", "Шагов до 1-й победы", "Sample Efficiency алгоритма Recurrent SAC"),
                            ("bm_best", "Макс. прогресс по боссу", "Пиковый снятый процент здоровья за сессию"),
                            ("bm_sps", "Пропускная способность", "Реальных шагов среды в секунду на текущем железе"),
                        ]:
                            with dpg.table_row():
                                dpg.add_text(name)
                                dpg.add_text("—", tag=tag_id, color=(80, 240, 140))
                                dpg.add_text(desc, color=(160, 165, 175))

            # Правая колонка: Навигация + Пульт управления
            with dpg.group(width=305):
                with dpg.child_window(width=305, height=235, border=True):
                    dpg.add_text("ВКЛАДКИ АНАЛИТИКИ", color=(100, 220, 255))
                    dpg.add_separator()
                    dpg.add_radio_button(
                        items=[
                            "1. Прогресс и Фазы",
                            "2. Смерти по фазам",
                            "3. Зрение и Критик",
                            "4. Политика и Alpha",
                            "5. Управление (Кнопки)",
                            "6. Глаза нейросети (1x/F8)",
                            "7. R&D-бенчмарки (Таблица)",
                        ],
                        default_value="1. Прогресс и Фазы",
                        callback=_on_select_view,
                    )

                with dpg.child_window(width=305, height=375, border=True):
                    dpg.add_text("ПУЛЬТ УПРАВЛЕНИЯ", color=(255, 200, 80))
                    dpg.add_separator()
                    dpg.add_text("Основной прогон / ветка:")
                    dpg.add_combo(
                        items=run_labels,
                        default_value=initial_label,
                        width=280,
                        callback=lambda s, a: state.update({"selected_run_lbl": a, "force_refresh": True}),
                    )
                    dpg.add_spacer(height=4)
                    cur_max_spd = min(2.0, float(hot_cfg.get_nested("hardware_guard", "time_scale_control", "max_multiplier") or 1.0))
                    dpg.add_text("Потолок авто-разгона:")
                    dpg.add_slider_float(
                        default_value=cur_max_spd,
                        min_value=1.0,
                        max_value=2.0,
                        format="%.1fx",
                        width=280,
                        callback=lambda s, a: hot_cfg.set("hardware_guard.time_scale_control.max_multiplier", round(min(2.0, float(a)), 1)),
                    )
                    dpg.add_spacer(height=4)
                    dpg.add_text("Окно EMA сглаживания:")
                    dpg.add_slider_int(
                        default_value=15,
                        min_value=5,
                        max_value=50,
                        format="%d поп.",
                        width=280,
                        callback=lambda s, a: state.update({"ema_window": int(a), "force_refresh": True}),
                    )
                    dpg.add_spacer(height=4)
                    dpg.add_checkbox(
                        label="Пауза авто-обновления (зум)",
                        default_value=False,
                        tag="chk_pause_scroll",
                        callback=lambda s, a: state.__setitem__("pause_autoscroll", bool(a)),
                    )
                    with dpg.group(tag="eye_controls_panel", show=False):
                        dpg.add_spacer(height=6)
                        dpg.add_text("Слой глаз нейросети:", color=(100, 220, 255))
                        dpg.add_radio_button(
                            items=["Кадр + Внимание (Attention)", "Только кадр", "Только карта внимания"],
                            default_value="Кадр + Внимание (Attention)",
                            callback=lambda s, a: state.__setitem__("eye_layer", a),
                        )
                        dpg.add_spacer(height=6)
                        dpg.add_text("Режим разрешения:", color=(100, 220, 255))
                        dpg.add_radio_button(
                            items=["Честный вход (256x144)", "HD-сглаженный (768x432)"],
                            default_value="Честный вход (256x144)",
                            callback=lambda s, a: state.__setitem__("eye_hd", a == "HD-сглаженный (768x432)"),
                        )
    def _on_resize() -> None:
        vw = max(940, dpg.get_viewport_client_width())
        vh = max(580, dpg.get_viewport_client_height())
        lw = max(580, vw - 345)
        lh = max(440, vh - 155)
        pw = max(560, lw - 20)
        hh = max(180, (lh - 65) // 2)
        dpg.configure_item("left_panel", width=lw, height=lh)
        for p in ("plot_dmg", "plot_wr", "plot_inv", "plot_crt", "plot_act", "plot_alp"):
            dpg.configure_item(p, width=pw, height=hh)
        dpg.configure_item("plot_btns", width=pw, height=max(320, lh - 55))
        dpg.configure_item("plot_phases", width=pw, height=max(320, lh - 85))
        dpg.configure_item("bm_table", width=pw)

        max_eye_h = max(270, lh - 105)
        eye_w = min(pw, int(max_eye_h * 16.0 / 9.0))
        eye_h = int(eye_w * 9.0 / 16.0)
        dpg.configure_item("xray_img", width=eye_w, height=eye_h)

    dpg.set_viewport_resize_callback(_on_resize)
    dpg.setup_dearpygui()
    dpg.show_viewport()
    dpg.set_primary_window("main_win", True)
    _on_resize()

    m_aud = IncrementalAuditReader()
    c_aud = IncrementalAuditReader()
    db_lock = threading.Lock()
    shared: dict[str, Any] = {"main": None, "cmp": None, "ver": 0}
    bg_stop = threading.Event()

    def _poll_worker() -> None:
        last_k = None
        while not bg_stop.is_set() and (stop_event is None or not stop_event.is_set()):
            if state["pause_autoscroll"] and not state["force_refresh"]:
                time.sleep(0.3)
                continue
            cat = _list_available_runs(default_db_path)
            lmap = {it[0]: (it[1], it[2]) for it in cat}
            slbl = state["selected_run_lbl"] if state["selected_run_lbl"] in lmap else (cat[-1][0] if cat else "default")
            mdb, mbr = lmap.get(slbl, (default_db_path, 1))
            state["cur_db_dir"] = mdb.parent
            emaw = int(state["ema_window"])
            md = _fetch_run_bundle(mdb, mbr, m_aud, ema_window=emaw)
            clbl = state["compare_run_lbl"] if state["compare_enabled"] else "Нет"
            cd = _fetch_run_bundle(*lmap[clbl], c_aud, ema_window=emaw) if (clbl != "Нет" and clbl in lmap) else None
            vk = (slbl, clbl, emaw, md["max_row_id"] if md else 0, len(md["alpha_eps"]) if md else 0, cd["max_row_id"] if cd else 0)
            if vk != last_k or state["force_refresh"]:
                last_k = vk
                state["force_refresh"] = False
                with db_lock:
                    shared["main"], shared["cmp"], shared["ver"] = md, cd, shared["ver"] + 1
            time.sleep(0.65)

    threading.Thread(target=_poll_worker, daemon=True).start()
    frame_mm: Optional[mmap.mmap] = None
    attn_mm: Optional[mmap.mmap] = None
    drawn_ver = 0
    last_eye_t = 0.0

    try:
        while dpg.is_dearpygui_running() and (stop_event is None or not stop_event.is_set()):
            md, cd = None, None
            with db_lock:
                if shared["ver"] != drawn_ver and shared["main"] is not None:
                    md, cd, drawn_ver = shared["main"], shared["cmp"], shared["ver"]

            if md is not None:
                (_, ep, steps, _, wr, _, _, _, p50, p95, sps, ram_mb, ram_r, spd, _, _, _, alpha, gpu_t, vram, is_warm, boss, _, _) = md["latest"]
                state["cur_ep"] = int(ep)
                state["phase_deaths"] = md["phase_deaths"]
                state["hover_cache"] = md
                pcp = md["phase_clear_pcts"]
                scp = md.get("success_ph_pcts", {1: 0.0, 2: 0.0, 3: 0.0})

                anc_tags = [
                    f"Ph{p}:{'Feat' if pcp[p] >= 65.0 else '—'}"
                    for p in (1, 2, 3)
                ]
                dpg.set_value("kpi_wr_dmg", f"WR:{wr * 100:.0f}% | Max:{md['best_dmg']:.1f}%")
                dpg.set_value("kpi_boss", f"{boss} (#{int(ep)}) | Clr:{pcp[1]:.0f}/{pcp[2]:.0f}/{pcp[3]:.0f}%")
                dpg.set_value("kpi_steps", f"{int(steps):,} шагов | Suc:{scp[1]:.0f}/{scp[2]:.0f}/{scp[3]:.0f}%")
                dpg.set_value("kpi_stage", "Прогрев буфера..." if is_warm else f"Якорь: {' '.join(anc_tags)}")
                dpg.set_value("kpi_lat_sps", f"{p95:.2f} мс | {sps:.0f} ш/с")
                dpg.set_value("kpi_ram", f"{ram_mb:.1f} МБ ({ram_r:.1f}x)")
                dpg.set_value("kpi_gpu", f"{gpu_t:.0f}°C | {int(vram)} МБ")

                dpg.set_value("bm_lat", f"{p50:.2f} мс / {p95:.2f} мс")
                dpg.set_value("bm_ram", f"{ram_mb:.1f} МБ (сжатие {ram_r:.1f}x)")
                fk = md["first_kill_steps"]
                dpg.set_value("bm_kill", f"{fk:,} шагов" if fk is not None else "Ещё не достигнуто")
                dpg.set_value("bm_best", f"{md['best_dmg']:.1f}% снятого HP")
                dpg.set_value("bm_sps", f"{sps:.1f} шагов/сек (при {spd:.1f}x)")

                pd = md["phase_deaths"]
                tot_d = max(1, pd[1] + pd[2] + pd[3])
                dpg.set_value("series_phases", [[1.0, 2.0, 3.0], [float(pd[1]), float(pd[2]), float(pd[3])]])
                for p_i in (1, 2, 3):
                    cnt = pd[p_i]
                    pct = (cnt / tot_d) * 100.0 if (pd[1] + pd[2] + pd[3]) > 0 else 0.0
                    dpg.configure_item(f"ann_phase_{p_i}", label=f"{cnt} ({pct:.0f}%)", default_value=(float(p_i), float(cnt)))
                dpg.set_axis_limits("y_phases", 0.0, max(5.0, float(max(pd.values())) * 1.2))
                is_cmp = (cd is not None and len(cd["episodes"]) > 0)
                if is_cmp:
                    ml = min(len(md["episodes"]), len(cd["episodes"]))
                    xp = [float(i + 1) for i in range(ml)]
                    dpg.set_value("s_dmg", [[], []])
                    dpg.set_value("s_dmg_up", [[], []])
                    dpg.set_value("s_dmg_lo", [[], []])
                    dpg.set_value("s_dmg_ma", [xp, md["dmg_ma"][:ml]])
                    dpg.set_value("s_dmg_cmp", [xp, cd["dmg_ma"][:ml]])
                    dpg.set_value("s_surv_ema", [xp, md["surv_ema"][:ml]])
                    dpg.set_value("s_surv_cmp", [xp, cd["surv_ema"][:ml]])
                    dpg.set_value("s_wr", [xp, md["winrates"][:ml]])
                    dpg.set_value("s_wr_cmp", [xp, cd["winrates"][:ml]])
                    dpg.set_value("s_ph1", [[], []])
                    dpg.set_value("s_ph2", [[], []])
                    dpg.set_value("s_ph3", [[], []])

                    mll = min(len(md["loss_episodes"]), len(cd["loss_episodes"]))
                    xlp = [float(i + 1) for i in range(mll)]
                    dpg.set_value("s_inv", [[], []])
                    dpg.set_value("s_inv_ema", [xlp, md["inv_ema"][:mll]])
                    dpg.set_value("s_inv_cmp", [xlp, cd["inv_ema"][:mll]])
                    dpg.set_value("s_crt", [[], []])
                    dpg.set_value("s_crt_ema", [xlp, md["crt_ema"][:mll]])
                    dpg.set_value("s_crt_ph1", [[], []])
                    dpg.set_value("s_crt_ph2", [[], []])
                    dpg.set_value("s_crt_ph3", [[], []])
                    dpg.set_value("s_crt_cmp", [xlp, cd["crt_ema"][:mll]])
                    dpg.set_value("s_act_ema", [xlp, md["act_ema"][:mll]])
                    dpg.set_value("s_act_cmp", [xlp, cd["act_ema"][:mll]])
                    dpg.set_value("s_ent_ema", [xlp, md["ent_ema"][:mll]])
                    dpg.set_value("s_ent_ph1", [[], []])
                    dpg.set_value("s_ent_ph2", [[], []])
                    dpg.set_value("s_ent_ph3", [[], []])
                    dpg.set_value("s_ent_cmp", [xlp, cd["ent_ema"][:mll]])

                    mal = min(len(md["alpha_eps"]), len(cd["alpha_eps"]))
                    xap = [float(i + 1) for i in range(mal)]
                    dpg.set_value("s_a1", [xap, md["alpha_1"][:mal]])
                    dpg.set_value("s_a2", [xap, md["alpha_2"][:mal]])
                    dpg.set_value("s_a3", [xap, md["alpha_3"][:mal]])
                    dpg.set_value("s_a1_cmp", [xap, cd["alpha_1"][:mal]])
                    dpg.set_value("s_a2_cmp", [xap, cd["alpha_2"][:mal]])
                    dpg.set_value("s_a3_cmp", [xap, cd["alpha_3"][:mal]])
                    dpg.set_value("s_sig", [xap, md["popart_sigma"][:mal]])
                    dpg.set_value("s_sig2", [[], []])
                    dpg.set_value("s_sig3", [[], []])
                    dpg.set_value("s_sig_cmp", [xap, cd["popart_sigma"][:mal]])

                    sc_map = {"Общее (весь батч)": "all", "Фаза 1": "ph1", "Фаза 2": "ph2", "Фаза 3": "ph3"}
                    sc_key = sc_map.get(state["btn_scope"], "all")
                    m_b = md["btn_by_scope"][sc_key]
                    c_b = cd["btn_by_scope"][sc_key]
                    mbl = min(len(m_b["eps"]), len(c_b["eps"]))
                    xbp = [float(i + 1) for i in range(mbl)]
                    dpg.set_value("s_b_right", [xbp, m_b["right"][:mbl]])
                    dpg.set_value("s_b_jump", [xbp, m_b["jump"][:mbl]])
                    dpg.set_value("s_b_r_cmp", [xbp, c_b["right"][:mbl]])
                    dpg.set_value("s_b_j_cmp", [xbp, c_b["jump"][:mbl]])
                    for hid_b in ("s_b_left", "s_b_up", "s_b_dash", "s_b_ex"):
                        dpg.set_value(hid_b, [[], []])
                    dpg.set_value(
                        "top_status_msg",
                        f"Режим сравнения [A] vs [B] (обрезка по {ml} поп. — наведите курсор на любой график)",
                    )
                else:
                    sc_map = {"Общее (весь батч)": "all", "Фаза 1": "ph1", "Фаза 2": "ph2", "Фаза 3": "ph3"}
                    sc_key = sc_map.get(state["btn_scope"], "all")
                    m_b = md["btn_by_scope"][sc_key]
                    xp, xlp, xap, xbp = md["episodes"], md["loss_episodes"], md["alpha_eps"], m_b["eps"]
                    dpg.set_value("s_dmg", [xp, md["damages"]])
                    dpg.set_value("s_dmg_up", [xp, md["dmg_up"]])
                    dpg.set_value("s_dmg_lo", [xp, md["dmg_lo"]])
                    dpg.set_value("s_dmg_ma", [xp, md["dmg_ma"]])
                    dpg.set_value("s_dmg_cmp", [[], []])
                    dpg.set_value("s_surv_ema", [xp, md["surv_ema"]])
                    dpg.set_value("s_surv_cmp", [[], []])
                    dpg.set_value("s_wr", [xp, md["winrates"]])
                    dpg.set_value("s_wr_cmp", [[], []])
                    dpg.set_value("s_ph1", [xp, md["ph1_wrs"]])
                    dpg.set_value("s_ph2", [xp, md["ph2_wrs"]])
                    dpg.set_value("s_ph3", [xp, md["ph3_wrs"]])
                    dpg.set_value("s_inv", [xlp, md["inv_losses"]])
                    dpg.set_value("s_inv_ema", [xlp, md["inv_ema"]])
                    dpg.set_value("s_inv_cmp", [[], []])
                    xpe = md["ph_metric_eps"]
                    dpg.set_value("s_crt", [xlp, md["critic_losses"]])
                    dpg.set_value("s_crt_ema", [xlp, md["crt_ema"]])
                    dpg.set_value("s_crt_ph1", [xpe, md["crt_ph1"]])
                    dpg.set_value("s_crt_ph2", [xpe, md["crt_ph2"]])
                    dpg.set_value("s_crt_ph3", [xpe, md["crt_ph3"]])
                    dpg.set_value("s_crt_cmp", [[], []])
                    dpg.set_value("s_act_ema", [xlp, md["act_ema"]])
                    dpg.set_value("s_act_cmp", [[], []])
                    dpg.set_value("s_ent_ema", [xlp, md["ent_ema"]])
                    dpg.set_value("s_ent_ph1", [xpe, md["ent_ph1"]])
                    dpg.set_value("s_ent_ph2", [xpe, md["ent_ph2"]])
                    dpg.set_value("s_ent_ph3", [xpe, md["ent_ph3"]])
                    dpg.set_value("s_ent_cmp", [[], []])
                    dpg.set_value("s_a1", [xap, md["alpha_1"]])
                    dpg.set_value("s_a2", [xap, md["alpha_2"]])
                    dpg.set_value("s_a3", [xap, md["alpha_3"]])
                    dpg.set_value("s_a1_cmp", [[], []])
                    dpg.set_value("s_a2_cmp", [[], []])
                    dpg.set_value("s_a3_cmp", [[], []])
                    dpg.set_value("s_sig", [xap, md["popart_sigma"]])
                    dpg.set_value("s_sig2", [xap, md["popart_sigma_2"]])
                    dpg.set_value("s_sig3", [xap, md["popart_sigma_3"]])
                    dpg.set_value("s_sig_cmp", [[], []])
                    dpg.set_value("top_status_msg", "")
                    dpg.set_value("s_b_right", [xbp, m_b["right"]])
                    dpg.set_value("s_b_left", [xbp, m_b["left"]])
                    dpg.set_value("s_b_jump", [xbp, m_b["jump"]])
                    dpg.set_value("s_b_up", [xbp, m_b["up"]])
                    dpg.set_value("s_b_dash", [xbp, m_b["dash"]])
                    dpg.set_value("s_b_ex", [xbp, m_b["ex"]])
                    dpg.set_value("s_b_r_cmp", [[], []])
                    dpg.set_value("s_b_j_cmp", [[], []])

                if not state["pause_autoscroll"]:
                    for ax_t, arr in (("x_dmg", xp), ("x_wr", xp), ("x_inv", xlp), ("x_crt", xlp), ("x_act", xlp), ("x_alp", xap), ("x_btns", xbp)):
                        if len(arr) >= 2:
                            dpg.set_axis_limits(ax_t, arr[0], arr[-1])
                    for y_t in ("y_wr", "y_inv", "y_crt", "y_act", "y_alp_sig"):
                        dpg.fit_axis_data(y_t)
                    max_a_val = max(
                        max(md["alpha_1"], default=0.0),
                        max(md["alpha_2"], default=0.0),
                        max(md["alpha_3"], default=0.0),
                    )
                    dpg.set_axis_limits("y_alp", 0.0, max(0.012, max_a_val * 1.15))
            if md is not None:
                state["cmp_cache"] = cd

            # Интерактивные динамические подсказки при наведении курсора на все графики
            hc = state.get("hover_cache") or {}
            cc = state.get("cmp_cache")
            if state["active_view"] == "1. Прогресс и Фазы" and hc.get("episodes") and (dpg.is_item_hovered("plot_dmg") or dpg.is_item_hovered("plot_wr")):
                mx, _ = dpg.get_plot_mouse_pos()
                eps = hc["episodes"]
                idx = min(range(len(eps)), key=lambda i: abs(eps[i] - mx))
                if cc and idx < len(cc.get("dmg_ma", [])):
                    dpg.set_value(
                        "hover_progress",
                        f"Поп. #{idx + 1} | Урон EMA: [A] {hc['dmg_ma'][idx]:.1f}% vs [B] {cc['dmg_ma'][idx]:.1f}% | Время EMA: [A] {hc['surv_ema'][idx]:.1f}с vs [B] {cc['surv_ema'][idx]:.1f}с",
                    )
                else:
                    dpg.set_value(
                        "hover_progress",
                        f"Попытка #{int(eps[idx])} | Урон: {hc['damages'][idx]:.1f}% (EMA: {hc['dmg_ma'][idx]:.1f}%) | Время: {hc['survivals'][idx]:.1f}с | WR: {hc['winrates'][idx]:.1f}%",
                    )
            elif state["active_view"] == "3. Зрение и Критик" and hc.get("loss_episodes") and (dpg.is_item_hovered("plot_inv") or dpg.is_item_hovered("plot_crt")):
                mx, _ = dpg.get_plot_mouse_pos()
                leps = hc["loss_episodes"]
                idx = min(range(len(leps)), key=lambda i: abs(leps[i] - mx))
                if cc and idx < len(cc.get("inv_ema", [])):
                    dpg.set_value(
                        "hover_vc",
                        f"Поп. #{idx + 1} | InvDyn EMA: [A] {hc['inv_ema'][idx]:.3f} vs [B] {cc['inv_ema'][idx]:.3f} | Critic EMA: [A] {hc['crt_ema'][idx]:.3f} vs [B] {cc['crt_ema'][idx]:.3f}",
                    )
                else:
                    dpg.set_value(
                        "hover_vc",
                        f"Попытка #{int(leps[idx])} | InvDyn EMA: {hc['inv_ema'][idx]:.3f} | Critic EMA: {hc['crt_ema'][idx]:.3f}",
                    )
            elif state["active_view"] == "4. Политика и Alpha" and hc.get("alpha_eps") and (dpg.is_item_hovered("plot_act") or dpg.is_item_hovered("plot_alp")):
                mx, _ = dpg.get_plot_mouse_pos()
                if dpg.is_item_hovered("plot_act") and hc.get("loss_episodes"):
                    leps = hc["loss_episodes"]
                    l_idx = min(range(len(leps)), key=lambda i: abs(leps[i] - mx))
                    if cc and l_idx < len(cc.get("ent_ema", [])):
                        dpg.set_value(
                            "hover_pa",
                            f"Поп. #{l_idx + 1} | Entropy EMA: [A] {hc['ent_ema'][l_idx]:.3f} vs [B] {cc['ent_ema'][l_idx]:.3f} | Actor EMA: [A] {hc['act_ema'][l_idx]:.3f} vs [B] {cc['act_ema'][l_idx]:.3f}",
                        )
                    else:
                        dpg.set_value(
                            "hover_pa",
                            f"Попытка #{int(leps[l_idx])} | Entropy EMA: {hc['ent_ema'][l_idx]:.3f} (сырой: {hc['entropies'][l_idx]:.3f}) | Actor EMA: {hc['act_ema'][l_idx]:.3f}",
                        )
                else:
                    aeps = hc["alpha_eps"]
                    idx = min(range(len(aeps)), key=lambda i: abs(aeps[i] - mx))
                    if cc and idx < len(cc.get("alpha_1", [])):
                        dpg.set_value(
                            "hover_pa",
                            f"Срез #{idx + 1} | Alpha Ph1/2/3: [A] {hc['alpha_1'][idx]:.4f}/{hc['alpha_2'][idx]:.4f}/{hc['alpha_3'][idx]:.4f} vs [B] {cc['alpha_1'][idx]:.4f}/{cc['alpha_2'][idx]:.4f}/{cc['alpha_3'][idx]:.4f}",
                        )
                    else:
                        dpg.set_value(
                            "hover_pa",
                            f"Попытка #{int(aeps[idx])} | Alpha Ph1/2/3: {hc['alpha_1'][idx]:.4f} / {hc['alpha_2'][idx]:.4f} / {hc['alpha_3'][idx]:.4f} | Sigma: {hc['popart_sigma'][idx]:.2f}",
                        )
            elif state["active_view"] == "2. Смерти по фазам" and dpg.is_item_hovered("plot_phases"):
                mx, _ = dpg.get_plot_mouse_pos()
                pd = state["phase_deaths"]
                tot_d = pd[1] + pd[2] + pd[3]
                hp_idx = next((p for p in (1, 2, 3) if abs(mx - float(p)) <= 0.35), None)
                if hp_idx is not None:
                    cnt = pd[hp_idx]
                    dpg.set_value("phase_hover_info", f"Фаза {hp_idx}: {cnt} смертей ({(cnt / max(1, tot_d)) * 100.0:.1f}% от {tot_d})")

            now = time.perf_counter()
            eyes_open = (state["active_view"] == "6. Глаза нейросети (1x/F8)")
            if not eyes_open and attn_mm is not None:
                try:
                    attn_mm[1] = 0
                except Exception:
                    pass
            if eyes_open and (now - last_eye_t >= 0.048):
                last_eye_t = now
                try:
                    if attn_mm is None:
                        attn_mm = mmap.mmap(-1, 2 + 18 * 32 * 4, "CupheadRL_AttnMem")
                    attn_mm[1] = 1
                    if attn_mm[0] != 1:
                        dpg.set_value("eyes_status", "Пауза потока: нажмите F8 в окне Cuphead (включить 1.0x).")
                    else:
                        if frame_mm is None:
                            frame_mm = mmap.mmap(-1, 8 + w * h * 3, shm_name)
                        fid = struct.unpack("<i", frame_mm[:4])[0]
                        raw = np.frombuffer(frame_mm[8 : 8 + w * h * 3], dtype=np.uint8).copy().reshape((h, w, 3))
                        attn_arr = np.frombuffer(attn_mm[2 : 2 + 18 * 32 * 4], dtype=np.float32).copy().reshape((18, 32))
                        hd_on = bool(state["eye_hd"])
                        dpg.set_value("xray_tex", _render_xray_rgba(np.flipud(raw), attn_arr, state["eye_layer"], hd_mode=hd_on).ravel())
                        mode_lbl = "HD 768x432" if hd_on else "Честный 256x144"
                        dpg.set_value("eyes_status", f"LIVE 1.0x (20 Hz) | Кадр #{fid} | {mode_lbl} | {state['eye_layer']}")
                except Exception:
                    for m in (frame_mm, attn_mm):
                        if m is not None:
                            try:
                                m.close()
                            except Exception:
                                pass
                    frame_mm, attn_mm = None, None
                    dpg.set_value("eyes_status", "Ожидание подключения запущенной игры и main.py...")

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

    def __init__(self, db_path: str | Path = "metrics.db", config_path: str | Path = "config.yaml", shm_name: str = "CupheadRL_FrameMem"):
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
        print(f"[Dashboard] Окно DearPyGui v2.1 запущено (PID={self._proc.pid}).")

    def stop(self) -> None:
        if self._proc is not None and self._proc.is_alive():
            self._stop_event.set()
            self._proc.join(timeout=1.5)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=1.0)


if __name__ == "__main__":
    assert DPG_AVAILABLE, "DearPyGui не установлен!"
    parser = argparse.ArgumentParser(description="Cuphead RL — Unified Dashboard & Analyzer v2.1")
    parser.add_argument("target", nargs="?", default="metrics.db", help="Путь к папке runs/run_XXX или metrics.db")
    parser.add_argument("--config", default="config.yaml", help="Путь к config.yaml")
    args = parser.parse_args()
    tp = Path(args.target)
    _dashboard_process_entry(str(tp / "metrics.db" if tp.is_dir() else tp), args.config, "CupheadRL_FrameMem")
