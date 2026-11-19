"""Summaries and result views for the conversational workspace."""

import streamlit as st

from src.app.design_jobs import KINDS, optimized_parameters
from src.app.model_visualization import build_structure_figure
from src.app.result_visualization import (
    build_modal_result_figure,
    build_static_result_figure,
)
from src.structure.section_assignment import BEAM_SECTION_TYPES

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
                "target": {"enum": ["模型", "分析", "优化"]},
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
    for key in ("plates", "nodes", "mode", "scale", "chart", "component"):
        if key in intent:
            st.session_state[f"workspace_{key}"] = (
                int(intent[key]) if key == "mode" else intent[key]
            )
            if key in ("plates", "nodes"):
                st.session_state[f"ui_{key}"] = intent[key]
    st.session_state["workspace_view"] = intent["target"]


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
        a, b = st.columns(2)
        show_plates = a.toggle(
            "蒙皮",
            value=st.session_state.get("workspace_plates", True),
            key="ui_plates",
        )
        show_nodes = b.toggle(
            "节点", value=st.session_state.get("workspace_nodes", False), key="ui_nodes"
        )
        figure = build_structure_figure(
            session.model, show_plates=show_plates, show_nodes=show_nodes
        )
        figure.update_layout(height=460)
        st.plotly_chart(figure, width="stretch", key="workspace_model")


def analysis_view(state, info):
    if not info:
        st.info("当前模型尚无分析结果。")
    elif info["type"] == "模态":
        st.dataframe(info["modes"], hide_index=True, width="stretch")
        if info["modes"]:
            orders = [row["阶次"] for row in info["modes"]]
            order = st.selectbox(
                "振型阶次",
                orders,
                index=min(st.session_state.get("workspace_mode", 1), len(orders)) - 1,
            )
            st.plotly_chart(
                build_modal_result_figure(
                    model=state.meshed_model,
                    modal_results=state.modal_results,
                    mode=order,
                    deformation_scale=float(
                        st.session_state.get("workspace_scale", 20.0)
                    ),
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
        chart = st.selectbox(
            "结果图",
            list(CHARTS),
            index=list(CHARTS).index(
                st.session_state.get("workspace_chart", "deformation")
            ),
            format_func=lambda key: CHARTS[key][0],
        )
        components = CHARTS[chart][1]
        selected = st.session_state.get("workspace_component")
        component = st.selectbox(
            "结果分量",
            list(components),
            index=list(components).index(selected) if selected in components else 0,
            format_func=components.get,
        )
        scale = st.slider(
            "变形放大系数",
            0.1,
            100.0,
            float(st.session_state.get("workspace_scale", 10.0)),
            0.1,
        )
        st.plotly_chart(
            build_static_result_figure(
                model=state.meshed_model,
                results=state.analysis_results,
                view=chart,
                component=component,
                deformation_scale=scale,
            ),
            width="stretch",
            key="workspace_static",
        )


def topology_badges(topology):
    labels = {
        "main_beam_spacing": ("主梁间距", " m"),
        "support_beam_max_spacing": ("支撑梁最大间距", " m"),
        "add_support_beam": ("支撑梁", ""),
        "num_secondary_width": ("宽向次梁分段", ""),
        "num_secondary_height": ("高向次梁分段", ""),
    }
    with st.container(horizontal=True, gap="small"):
        for key, (label, unit) in labels.items():
            if key not in topology:
                continue
            value = topology[key]
            if key == "add_support_beam":
                st.badge(
                    f"{label}：{'添加' if value else '不添加'}",
                    color="green" if value else "gray",
                )
            else:
                st.badge(f"{label}：{value:g}{unit}", color="blue")


def optimization_view(session, rows):
    if rows:
        table = [{**row, "FEA 通过": "✓" if row["FEA 通过"] else "✗"} for row in rows]
        st.dataframe(table, hide_index=True, width="stretch")
    else:
        st.info("当前模型尚无优化结果。")
    for key, label in (
        ("last_optimization_result", "迭代优化方案"),
        ("last_rl_optimization_result", "策略推荐方案"),
    ):
        result = st.session_state.get(key)
        if result and result.get("model_signature") == session.model_bundle.get(
            "signature"
        ):
            with st.expander(label, expanded=True):
                topology_badges(result["topology"])
                values = optimized_parameters(result)
                keys = ("frame_idx", "main_idx", "sec_idx", "brace_idx")
                names = ("框架梁", "主梁", "次梁", "支撑梁")
                with st.container(horizontal=True, gap="small"):
                    for name, kind, field in zip(names, KINDS, keys):
                        section = session.section_library.get_section(
                            BEAM_SECTION_TYPES[kind], values[field]
                        )
                        st.badge(f"{name}：{section.name}", color="gray")
    grouping = session.grouping
    if grouping.ruleset is not None:
        from src.app.section_grouping_visualization import build_section_grouping_figure

        with st.expander("离线分组与截面", expanded=not rows):
            st.plotly_chart(
                build_section_grouping_figure(session.model, grouping.ruleset),
                width="stretch",
            )
            if grouping.optimization_result is not None:
                from src.optimization.grouped_workflow import section_result_rows

                topology_badges(grouping.optimization_result.topology)
                st.dataframe(
                    section_result_rows(grouping.optimization_result), hide_index=True
                )
    if log := st.session_state.get("workspace_job_log"):
        with st.expander("最近一次计算日志"):
            st.code(log)
