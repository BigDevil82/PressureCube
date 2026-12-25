import streamlit as st

from src.analysis.post_processor import DesignCheckResult
from src.analysis.workflows import STATIC_LOAD_CASES
from src.app.design_jobs import solve_analysis
from src.app.design_workspace import CHARTS
from src.app.result_visualization import (
    build_modal_result_figure,
    build_static_result_figure,
)
from src.structure.layout.params import (
    EngineeringLayoutParameters,
    ResearchLayoutParameters,
)
from src.structure.section_assignment import BEAM_SECTION_TYPES
from src.structure.structural_model import StructuralModel


def render_analysis(session):
    st.subheader("OpenSees 有限元模型分析")
    if not session.has_model():
        st.info("请先生成参数化模型。")
        return

    model = session.model
    analysis = session.analysis
    types = ["静力分析", "模态分析"]
    cases = list(STATIC_LOAD_CASES)
    st.session_state.setdefault("mesh_size", float(analysis.mesh_size))
    st.session_state.setdefault("pressure_pa", int(analysis.pressure_pa))
    st.session_state.setdefault("analysis_type_select", analysis.analysis_type)
    st.session_state.setdefault("num_modes", int(analysis.num_modes))
    st.session_state.setdefault("load_case", analysis.load_case)
    with st.container(border=True, key="embedded_analysis_controls"):
        c_mesh, c_press, c_type, c_case, c_run = st.columns(
            [1.2, 1.0, 0.9, 1.6, 0.9], gap="medium", vertical_alignment="bottom"
        )
        mesh_size = c_mesh.slider("网格大小 (m)", 0.1, 1.0, step=0.05, key="mesh_size")
        pressure_pa = c_press.number_input(
            "内压荷载 (Pa)",
            min_value=0,
            max_value=50000,
            step=1000,
            key="pressure_pa",
        )
        analysis_type = c_type.selectbox(
            "分析类型",
            types,
            key="analysis_type_select",
        )
        modal = analysis_type == "模态分析"
        if modal:
            num_modes = c_case.slider("模态数量", 1, 10, step=1, key="num_modes")
            load_case = analysis.load_case
        else:
            load_case = c_case.selectbox("荷载工况", cases, key="load_case")
            num_modes = analysis.num_modes
        run_analysis = c_run.button("运行分析", type="primary", width="stretch")

    summary_slot = st.empty()
    status_slot = st.empty()
    if run_analysis:
        try:
            with st.spinner("正在生成网格并运行分析..."):
                solve_analysis(
                    analysis,
                    model,
                    mesh_size=mesh_size,
                    pressure_pa=pressure_pa,
                    load_case=load_case,
                    num_modes=num_modes,
                    modal=modal,
                )
            status_slot.success(f"{analysis_type}完成。")
        except Exception as exc:
            status_slot.error(f"分析失败: {exc}")
    with summary_slot.container():
        render_analysis_summary(session, model, expanded=not analysis.analysis_done)
    render_analysis_results(analysis)


def render_analysis_summary(session, model, expanded=True):
    params = session.params
    lib = session.section_library
    assignment = session.model.section_assignment

    stat_cols = st.columns(4)
    stat_cols[0].metric(
        "梁单元",
        len([beam for beam in model.beams.values() if not beam.is_virtual]),
    )
    stat_cols[1].metric("板单元", len(model.plates))
    stat_cols[2].metric(
        "封板数量",
        len([plate for plate in model.plates.values() if plate.panel_type == "opening"]),
    )
    stat_cols[3].metric("总质量", f"{model.calculate_mass_kg():.1f} kg")

    is_engineering = type(params).__name__ == "EngineeringLayoutParameters"
    is_research = type(params).__name__ == "ResearchLayoutParameters"

    with st.expander("当前模型参数摘要", expanded=expanded):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.write(f"布局模式: {'工程版' if is_engineering else '研究版'}")
            st.write(
                f"尺寸: {params.length:.2f} × {params.width:.2f} × {params.height:.2f} m"
            )
            st.write(f"主梁间距: {params.main_beam_spacing:.2f} m")
            st.write(f"支撑梁: {'添加' if params.add_support_beam else '不添加'}")
            if is_engineering:
                st.write(f"支撑梁最大间距: {params.support_beam_max_spacing:.2f} m")
        with c2:
            st.write(
                f"截面库: {'研究版' if 'large' in getattr(lib, 'file_path', '') else '工程版'}"
            )
            for beam_type in sorted(
                BEAM_SECTION_TYPES, key=lambda item: int(item.value)
            ):
                group_ids = [
                    group_id
                    for group_id, group in assignment.groups.items()
                    if group.beam_type.name == beam_type.name
                ]
                names = [
                    lib.get_section(
                        BEAM_SECTION_TYPES[beam_type],
                        assignment.groups[group_id].section_index,
                    ).name
                    for group_id in group_ids
                ]
                st.write(f"{beam_type.name}: {', '.join(names)}")
        with c3:
            if is_research:
                st.write(f"宽向次梁分段: {params.num_secondary_width}")
                st.write(f"高向次梁分段: {params.num_secondary_height}")
            elif is_engineering:
                st.write(f"前窗 spans: {params.window.front_spans}")
                st.write(f"后窗 spans: {params.window.back_spans}")
                st.write(f"右窗 spans: {params.window.right_spans}")
                st.write(f"门洞: {params.door.width:.2f}m × {params.door.height:.2f}m")


def render_analysis_results(analysis):
    if (
        analysis.analysis_done
        and analysis.analysis_type == "静力分析"
        and analysis.analysis_results is not None
    ):
        meshed_model: StructuralModel = analysis.meshed_model
        stats: DesignCheckResult = analysis.analysis_stats
        st.divider()
        st.subheader(f"📈 分析结果: {analysis.case_name}")
        if stats.max_stress_pos[0] == "Beam":
            beam = meshed_model.beams[stats.max_stress_pos[1]]
            stress_pos = (
                meshed_model.points[beam.start_node].coordinates()
                + meshed_model.points[beam.end_node].coordinates()
            ) / 2.0
        else:
            plate = meshed_model.plates[stats.max_stress_pos[1]]
            stress_pos = (
                sum(
                    (
                        meshed_model.points[node_id].coordinates()
                        for node_id in plate.nodes
                    )
                )
                / 4.0
            )

        metrics_col1, metrics_col2, metrics_col3 = st.columns(3)
        with metrics_col1:
            st.metric(
                "最大应力",
                f"{stats.max_stress:.2f} MPa",
                delta=f"应力比: {stats.max_stress_ratio:.3f}",
            )
            st.caption(f"位置: {stats.max_stress_pos[0]} {stats.max_stress_pos[1]}")
        with metrics_col2:
            st.metric(
                "最大位移",
                f"{stats.max_deflection:.2f} mm",
                delta=f"挠度比: {stats.max_deflection_ratio:.3f}",
            )
            st.caption(f"位置: 节点 {stats.max_deflection_pos}")
        with metrics_col3:
            max_disp_node = meshed_model.points[stats.max_deflection_pos]
            st.metric("最大位移位置", f"节点 {stats.max_deflection_pos}")
            st.caption(
                f"坐标: ({max_disp_node.x:.2f}, {max_disp_node.y:.2f}, {max_disp_node.z:.2f})"
            )
            st.caption(
                f"最大应力坐标: ({stress_pos[0]:.2f}, {stress_pos[1]:.2f}, {stress_pos[2]:.2f})"
            )

        st.divider()
        st.subheader("🎨 结果可视化")
        settings = analysis.result_settings
        st.caption(
            f"已计算：内压 {settings['pressure_pa'] / 1000:g} kPa · 网格 {settings['mesh_size_m']:g} m"
        )
        a, b, c = st.columns([2, 1.2, 1])
        charts = list(CHARTS)
        chart = a.radio(
            "选择可视化内容",
            charts,
            format_func=lambda key: CHARTS[key][0],
            horizontal=True,
            key="workspace_chart",
        )
        components = CHARTS[chart][1]
        component_key = f"analysis_component_{chart}"
        component = b.selectbox(
            "结果分量", list(components), format_func=components.get, key=component_key
        )
        scale = c.slider(
            "变形放大系数", 0.1, 100.0, 10.0, 0.1, key="analysis_static_scale"
        )
        figure = build_static_result_figure(
            model=meshed_model,
            results=analysis.analysis_results,
            view=chart,
            component=component,
            deformation_scale=scale,
        )
        st.plotly_chart(figure, width="stretch")

    elif (
        analysis.analysis_done
        and analysis.analysis_type == "模态分析"
        and analysis.modal_results is not None
    ):
        modal_results = analysis.modal_results
        st.divider()
        st.subheader("📈 模态分析结果")
        st.dataframe(
            [
                {
                    "模态阶数": index + 1,
                    "频率 (Hz)": f"{freq:.3f}",
                    "周期 (s)": f"{period:.4f}",
                }
                for index, (freq, period) in enumerate(
                    zip(modal_results.frequencies_hz, modal_results.periods_s)
                )
            ],
            width="stretch",
        )

        control_col1, control_col2 = st.columns([1, 1])
        with control_col1:
            orders = list(range(1, len(modal_results.frequencies_hz) + 1))
            if st.session_state.get("workspace_mode") not in orders:
                st.session_state["workspace_mode"] = orders[0]
            mode_index = st.selectbox("振型阶次", orders, key="workspace_mode")
        with control_col2:
            deformation_scale = st.slider(
                "振型放大系数", 0.1, 100.0, 20.0, 0.1, key="analysis_modal_scale"
            )

        figure = build_modal_result_figure(
            model=analysis.meshed_model,
            modal_results=modal_results,
            mode=mode_index,
            deformation_scale=deformation_scale,
        )
        st.plotly_chart(figure, width="stretch")

    else:
        st.info("尚无分析结果。")
