"""Summaries and result views for the conversational workspace."""

import streamlit as st

from src.app.model_visualization import build_structure_figure
from src.app.result_visualization import (
    build_modal_result_figure,
    build_static_result_figure,
)
from src.structure.section_assignment import BEAM_SECTION_TYPES

PARAMETRIC = "pages/01_参数化模型.py"
ANALYSIS = "pages/02_有限元模型.py"
GROUPING = "pages/03_截面分组设计.py"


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
                BEAM_SECTION_TYPES[group.beam_type], group.section_index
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


def model_view(session, info):
    if not info:
        st.info("尚未创建模型。")
    else:
        params = session.params
        st.subheader(f"{params.length:g} × {params.width:g} × {params.height:g} m")
        cols = st.columns(3)
        cols[0].metric("估算质量", f"{info['mass_kg']:,.1f} kg")
        cols[1].metric("节点 / 梁", f"{info['nodes']} / {info['beams']}")
        cols[2].metric("板单元", str(info["panels"]))
        show_plates = st.toggle("蒙皮", value=True, key="workspace_plates")
        figure = build_structure_figure(session.model, show_plates=show_plates)
        figure.update_layout(height=460)
        st.plotly_chart(figure, width="stretch", key="workspace_model")
    st.page_link(PARAMETRIC, label="参数化模型与优化", icon=":material/tune:")


def analysis_view(state, info):
    if not info:
        st.info("当前模型尚无分析结果。")
    elif info["type"] == "模态":
        st.dataframe(info["modes"], hide_index=True, width="stretch")
        if info["modes"]:
            order = st.selectbox("振型阶次", [row["阶次"] for row in info["modes"]])
            st.plotly_chart(
                build_modal_result_figure(
                    model=state.meshed_model,
                    modal_results=state.modal_results,
                    mode=order,
                    deformation_scale=20.0,
                ),
                width="stretch",
                key="workspace_modes",
            )
    else:
        st.subheader(info["case"])
        if "pressure_pa" in info:
            st.caption(
                f"内压参数 {info['pressure_pa'] / 1000:g} kPa · 网格 {info['mesh_size_m']:g} m"
            )
        a, b = st.columns(2)
        a.metric("最大应力", f"{info['max_stress_mpa']:.2f} MPa")
        b.metric("最大位移", f"{info['max_disp_mm']:.2f} mm")
        st.caption(f"最大位移节点：{info['disp_node']}（分析网格）")
        st.plotly_chart(
            build_static_result_figure(
                model=state.meshed_model,
                results=state.analysis_results,
                view="deformation",
                component="magnitude",
                deformation_scale=10.0,
            ),
            width="stretch",
            key="workspace_static",
        )
    st.page_link(ANALYSIS, label="有限元分析与完整结果", icon=":material/analytics:")


def optimization_view(rows):
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")
    else:
        st.info("当前模型尚无优化结果。")
    st.page_link(PARAMETRIC, label="迭代优化与策略推荐", icon=":material/tune:")
    st.page_link(GROUPING, label="截面分组设计与优化", icon=":material/account_tree:")
