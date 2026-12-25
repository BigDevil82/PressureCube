"""Session-scoped optimization run history and comparison helpers."""

from datetime import datetime

import streamlit as st

HISTORY_KEY = "optimization_history"
SELECTED_KEY = "selected_optimization_run"
RESULT_STATE_KEYS = {
    "ga": ("last_optimization_result", "last_ga_optimization_log"),
    "recommend": ("last_rl_optimization_result", "last_rl_optimization_log"),
}
EVAL_LABELS = {"fea": "有限元", "surrogate": "代理模型"}


def _metrics(kind, result):
    if kind == "ga":
        return (
            float(result["optimal_mass"]),
            float(result["u_sigma"]),
            float(result["u_delta"]),
            bool(result["is_feasible"]),
        )
    if kind == "recommend":
        return (
            float(result["fea_mass"]),
            float(result["fea_u_sigma"]),
            float(result["fea_u_delta"]),
            bool(result["fea_feasible"]),
        )
    fea = result.fea_result
    return float(fea.mass), float(fea.u_sigma), float(fea.u_delta), bool(fea.feasible)


def _history_store():
    return st.session_state.setdefault(HISTORY_KEY, {})


def _selected_store():
    return st.session_state.setdefault(SELECTED_KEY, {})


def get_runs(kind):
    return _history_store().get(kind, [])


def record_run(kind, result, log="", settings=None, max_items=20):
    runs = _history_store().setdefault(kind, [])
    run_id = (max((r["id"] for r in runs), default=0)) + 1
    mass, u_sigma, u_delta, feasible = _metrics(kind, result)
    timestamp = datetime.now().strftime("%H:%M:%S")
    status = "通过" if feasible else "未通过"
    entry = {
        "id": run_id,
        "timestamp": timestamp,
        "label": f"方案 #{run_id} · {timestamp} · {mass:.0f} kg · {status}",
        "kind": kind,
        "settings": dict(settings or {}),
        "result": result,
        "log": (log or "")[-12000:],
        "mass": mass,
        "u_sigma": u_sigma,
        "u_delta": u_delta,
        "feasible": feasible,
    }
    runs.append(entry)
    if len(runs) > max_items:
        del runs[:-max_items]
    _selected_store()[kind] = run_id
    st.session_state[f"history_select_{kind}"] = run_id
    _sync_active_result(kind, entry)
    return entry


def _sync_active_result(kind, entry, grouping=None):
    if kind in RESULT_STATE_KEYS:
        res_key, log_key = RESULT_STATE_KEYS[kind]
        st.session_state[res_key] = entry["result"]
        st.session_state[log_key] = entry["log"]
    elif kind == "grouped" and grouping is not None:
        grouping.optimization_result = entry["result"]
        grouping.optimization_log = entry["log"]


def comparison_rows(kind):
    rows = []
    for r in reversed(get_runs(kind)):
        settings = r["settings"]
        eval_mode = settings.get("eval_mode")
        detail = ""
        if "generations" in settings:
            detail = f"{settings['generations']} 轮"
        elif "max_steps" in settings:
            detail = f"{settings['max_steps']} 步"
        rows.append(
            {
                "方案": f"#{r['id']}",
                "时间": r["timestamp"],
                "评估方式": EVAL_LABELS.get(eval_mode, eval_mode or "-"),
                "规模/步数": detail or "-",
                "内压 (kPa)": f"{settings['pressure_kpa']:g}"
                if "pressure_kpa" in settings
                else "-",
                "质量 (kg)": f"{r['mass']:.1f}",
                "应力比": f"{r['u_sigma']:.3f}",
                "位移比": f"{r['u_delta']:.3f}",
                "FEA 校核": "通过" if r["feasible"] else "未通过",
            }
        )
    return rows


def render_history_bar(kind, grouping=None, on_adopt=None):
    """Render run switcher and comparison table for repeated optimization runs."""
    runs = get_runs(kind)
    if not runs:
        return None
    if len(runs) == 1:
        st.caption(f"已记录 1 次运行：{runs[0]['label']}")
        _sync_active_result(kind, runs[0], grouping)
        return runs[0]

    by_id = {r["id"]: r for r in runs}
    ids = [r["id"] for r in reversed(runs)]
    widget_key = f"history_select_{kind}"
    if st.session_state.get(widget_key) not in by_id:
        st.session_state[widget_key] = ids[0]

    if on_adopt is not None:
        sel_col, btn_col = st.columns([4, 1], vertical_alignment="bottom")
    else:
        sel_col, btn_col = st.container(), None

    selected_id = sel_col.selectbox(
        f"历史方案比选（共 {len(runs)} 次）",
        options=ids,
        format_func=lambda rid: by_id[rid]["label"],
        key=widget_key,
    )
    entry = by_id[selected_id]
    _selected_store()[kind] = selected_id
    _sync_active_result(kind, entry, grouping)

    if btn_col is not None and btn_col.button(
        "采用此方案",
        key=f"adopt_history_{kind}",
        disabled=not entry["feasible"],
        width="stretch",
    ):
        on_adopt(entry)

    with st.expander(f"方案比选表（共 {len(runs)} 次）", expanded=False):
        st.dataframe(comparison_rows(kind), width="stretch", hide_index=True)

    return entry
