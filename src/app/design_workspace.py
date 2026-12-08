"""Shared model and result summaries for conversational queries."""

import streamlit as st

from src.app.workspace_state import ANALYSIS_TAB, GROUPING_TAB, MODEL_TAB, show_tab

CHARTS = {
    "deformation": (
        "变形图",
        {"magnitude": "总位移", "ux": "Ux", "uy": "Uy", "uz": "Uz"},
    ),
    "plate_stress": (
        "板应力云图",
        {"von_mises": "Von Mises", "sigma_x": "σx", "sigma_y": "σy", "tau_xy": "τxy"},
    ),
    "beam_force": ("梁内力云图", {k: k for k in ("N", "Vy", "Vz", "My", "Mz", "T")}),
}


def select_view(intent, analysis):
    from jsonschema import validate

    validate(
        intent,
        {
            "type": "object",
            "required": ["target"],
            "properties": {
                "target": {"enum": ["模型", "分析", "优化", "分组"]},
                "plates": {"type": "boolean"},
                "nodes": {"type": "boolean"},
                "mode": {"type": "integer", "minimum": 1},
                "scale": {"type": "number", "minimum": 0.1, "maximum": 100},
                "chart": {"enum": list(CHARTS)},
                "component": {"type": "string"},
            },
        },
    )
    chart = intent.get("chart", st.session_state.get("workspace_chart", "deformation"))
    if {"chart", "component"} & intent.keys() and (
        not analysis.analysis_done or analysis.analysis_stats is None
    ):
        raise ValueError("当前没有静力分析结果，请先运行静力分析。")
    if "component" in intent and intent["component"] not in CHARTS[chart][1]:
        raise ValueError("该图不支持所请求的分量。")
    if "mode" in intent:
        modal = analysis.modal_results if analysis.analysis_done else None
        if modal is None or intent["mode"] > len(modal.frequencies_hz):
            raise ValueError("当前没有该阶振型。")
    keys = {
        "plates": "show_plates",
        "nodes": "show_nodes",
        "mode": "workspace_mode",
        "chart": "workspace_chart",
        "component": f"analysis_component_{chart}",
        "scale": "analysis_modal_scale"
        if analysis.modal_results is not None
        else "analysis_static_scale",
    }
    for key, widget in keys.items():
        if key in intent:
            st.session_state[widget] = (
                int(intent[key]) if key == "mode" else intent[key]
            )
    tabs = {
        "模型": MODEL_TAB,
        "分析": ANALYSIS_TAB,
        "优化": MODEL_TAB,
        "分组": GROUPING_TAB,
    }
    show_tab(tabs[intent["target"]], "ga" if intent["target"] == "优化" else None)


def model_summary(session):
    if not session.has_model():
        return None
    model = session.model
    return {
        "mass_kg": round(model.calculate_mass_kg(), 2),
        "nodes": len(model.points),
        "beams": sum(not b.is_virtual for b in model.beams.values()),
        "panels": len(model.plates),
        "opening_panels": sum(p.panel_type == "opening" for p in model.plates.values()),
        "sections": {
            name: session.section_library.get_section(
                group.section_type, group.section_index
            ).name
            for name, group in model.section_assignment.groups.items()
        },
    }


def analysis_summary(state):
    if not state.analysis_done:
        return None
    settings = state.result_settings or {}
    if state.modal_results is not None:
        modal = state.modal_results
        return {
            "type": "模态",
            **settings,
            "modes": [
                {
                    "阶次": i,
                    "频率 (Hz)": round(float(freq), 5),
                    "周期 (s)": round(float(period), 6),
                }
                for i, (freq, period) in enumerate(
                    zip(modal.frequencies_hz, modal.periods_s), 1
                )
            ],
        }
    if state.analysis_stats is None:
        return None
    stats = state.analysis_stats
    point = state.meshed_model.points[stats.max_deflection_pos]
    return {
        "type": "静力",
        **settings,
        "case": state.case_name,
        "max_stress_mpa": float(stats.max_stress),
        "stress_element": [stats.max_stress_pos[0], int(stats.max_stress_pos[1])],
        "max_disp_mm": float(stats.max_deflection),
        "disp_node": int(stats.max_deflection_pos),
        "disp_xyz_m": [float(point.x), float(point.y), float(point.z)],
        "stress_ratio": float(stats.max_stress_ratio),
        "deflection_ratio": float(stats.max_deflection_ratio),
    }


def optimization_summary(session):
    rows = []
    grouped = session.grouping.optimization_result
    if grouped is not None:
        fea = grouped.fea_result
        rows.append(
            {
                "方法": "截面分组优化",
                "质量 (kg)": float(fea.mass),
                "应力比": float(fea.u_sigma),
                "位移比": float(fea.u_delta),
                "FEA 通过": bool(fea.feasible),
                "内压 (Pa)": session.grouping.discovery_pressure_pa,
            }
        )
    signature = session.model_bundle.get("signature")
    ga = st.session_state.get("last_optimization_result")
    if ga and signature and ga.get("model_signature") == signature:
        rows.append(
            {
                "方法": "迭代优化",
                "质量 (kg)": float(ga["optimal_mass"]),
                "基准质量 (kg)": float(ga["initial_mass"]),
                "减重率 (%)": float(ga["mass_reduction_pct"]),
                "应力比": float(ga["u_sigma"]),
                "位移比": float(ga["u_delta"]),
                "FEA 通过": bool(ga["is_feasible"]),
                "内压 (Pa)": ga["pressure_pa"],
            }
        )
    rl = st.session_state.get("last_rl_optimization_result")
    if rl and signature and rl.get("model_signature") == signature:
        rows.append(
            {
                "方法": "策略推荐",
                "质量 (kg)": float(rl["fea_mass"]),
                "应力比": float(rl["fea_u_sigma"]),
                "位移比": float(rl["fea_u_delta"]),
                "FEA 通过": bool(rl["fea_feasible"]),
                "内压 (Pa)": rl["pressure_pa"],
            }
        )
    return rows
