import re
from contextlib import redirect_stdout
from io import StringIO

import streamlit as st
from jsonschema import ValidationError

from src.app.design_chat import build_draft_model, prepare_draft
from src.app.design_jobs import (
    optimized_parameters,
    run_recommendation,
    run_ungrouped_ga,
)
from src.app.model_visualization import build_structure_figure
from src.app.optimization_history import record_run, render_history_bar
from src.app.parametric_helpers import build_engineering_preview, hydrate_defaults
from src.app.workspace_state import sync_model
from src.structure.enums import BeamType
from src.structure.section_assignment import BEAM_SECTION_TYPES
from src.structure.section_library import SectionLibrary, SectionType


def _render_model_controls(defaults, section_library):
    for k, value in (
        ("L", float(defaults["L"])),
        ("W", float(defaults["W"])),
        ("H", float(defaults["H"])),
        ("beam_spacing", min(max(float(defaults["beam_spacing"]), 0.5), 1.5)),
        ("support_beam_max_spacing", float(defaults["support_beam_max_spacing"])),
        ("add_brace", bool(defaults["add_brace"])),
        ("frame_idx", int(defaults["frame_idx"])),
        ("main_idx", int(defaults["main_idx"])),
        ("sec_idx", int(defaults["sec_idx"])),
        ("brace_idx", int(defaults["brace_idx"])),
        ("show_plates", True),
        ("show_nodes", False),
    ):
        st.session_state.setdefault(k, value)
    st.session_state["beam_spacing"] = min(
        max(float(st.session_state["beam_spacing"]), 0.5), 1.5
    )

    with st.container(border=True, key="embedded_model_controls"):
        geom_col, topo_col, win_col, sec_col = st.columns(4, gap="medium")

        with geom_col:
            st.markdown("**几何尺寸**")
            length = st.slider("舱体长度 (m)", 7.2, 12.0, step=0.1, key="L")
            width = st.number_input("舱体宽度 (m)", step=0.1, key="W")
            height = st.number_input("舱体高度 (m)", step=0.1, key="H")

        with topo_col:
            st.markdown("**拓扑布置**")
            beam_spacing = st.slider("主梁间距 (m)", 0.5, 1.5, step=0.05, key="beam_spacing")
            support_beam_max_spacing = st.slider(
                "支撑梁最大间距 (m)", 0.3, 1.5, step=0.05, key="support_beam_max_spacing"
            )
            add_brace = st.checkbox("添加支撑梁 (Brace)", key="add_brace")

        preview_engine = build_engineering_preview(
            length, width, height, beam_spacing, add_brace, support_beam_max_spacing
        )
        main_span_options = list(range(len(preview_engine._main_face_spans())))
        right_span_options = list(
            range(len(sorted(preview_engine.secondary_x_locs)) + 1)
        )
        for key, valid in (
            ("front_spans", main_span_options),
            ("back_spans", main_span_options),
            ("right_spans", right_span_options),
        ):
            st.session_state[key] = [
                idx
                for idx in st.session_state.get(key, defaults[key])
                if idx in valid
            ]

        with win_col:
            st.markdown("**立面开窗**")
            front_spans = st.multiselect(
                "前立面窗户 spans", options=main_span_options, key="front_spans"
            )
            back_spans = st.multiselect(
                "后立面窗户 spans", options=main_span_options, key="back_spans"
            )
            right_spans = st.multiselect(
                "右立面窗户 spans", options=right_span_options, key="right_spans"
            )

        with sec_col:
            st.markdown("**构件截面**")
            box_sections = section_library.get_sections(SectionType.BOX)
            h_main_sections = section_library.get_sections(SectionType.H_MAIN)
            h_sec_sections = section_library.get_sections(SectionType.H_SEC)
            channel_sections = section_library.get_sections(SectionType.CHANNEL)

            frame_idx = st.selectbox(
                "边框梁 (Frame)",
                range(len(box_sections)),
                format_func=lambda i: f"{i}: {box_sections[i].name}",
                key="frame_idx",
            )
            main_idx = st.selectbox(
                "主梁 (Main)",
                range(len(h_main_sections)),
                format_func=lambda i: f"{i}: {h_main_sections[i].name}",
                key="main_idx",
            )
            sec_idx = st.selectbox(
                "次梁 (Secondary)",
                range(len(h_sec_sections)),
                format_func=lambda i: f"{i}: {h_sec_sections[i].name}",
                key="sec_idx",
            )
            brace_idx = st.selectbox(
                "支撑梁 (Brace)",
                range(len(channel_sections)),
                format_func=lambda i: f"{i}: {channel_sections[i].name}",
                key="brace_idx",
            )

        st.divider()
        plate_col, node_col, _, btn_col = st.columns(
            [1, 1, 2, 1.2], vertical_alignment="center"
        )
        show_plates = plate_col.checkbox("显示蒙皮 (Plates)", key="show_plates")
        show_nodes = node_col.checkbox("显示节点 (Nodes)", key="show_nodes")
        generate = btn_col.button(
            "生成 / 更新模型",
            key="manual_generate_model",
            type="primary",
            width="stretch",
        )

    inputs = dict(
        L=length,
        W=width,
        H=height,
        beam_spacing=beam_spacing,
        add_brace=add_brace,
        support_beam_max_spacing=support_beam_max_spacing,
        front_spans=sorted(front_spans),
        back_spans=sorted(back_spans),
        right_spans=sorted(right_spans),
        frame_idx=frame_idx,
        main_idx=main_idx,
        sec_idx=sec_idx,
        brace_idx=brace_idx,
    )
    return inputs, show_plates, show_nodes, generate


def render_parametric(session, optimizer=None):
    st.subheader("模块化舱体结构参数化生成")
    st.caption("当前使用工程版布局 · 调整参数后点击「生成 / 更新模型」，或直接在上方对话中提出需求。")

    pending_sync = st.session_state.pop("pending_model_sync", None)
    if pending_sync:
        sync_model(pending_sync)
    pending_update = st.session_state.pop("pending_optimization_update", None)
    if pending_update:
        for key, value in pending_update.items():
            st.session_state[key] = value

    defaults = hydrate_defaults()
    defaults["layout_mode"] = "engineering"
    section_library = session.section_library or SectionLibrary(
        "src/data/steel_sections.json"
    )

    inputs, show_plates, show_nodes, generate = _render_model_controls(
        defaults, section_library
    )
    if generate or (
        session.has_model() and any(defaults[k] != value for k, value in inputs.items())
    ):
        try:
            draft = prepare_draft({}, inputs, section_library)
            model = build_draft_model(draft, section_library)
            session.set_model_bundle(model.params, model, section_library)
        except (ValueError, ValidationError) as exc:
            st.error(str(exc))
    if not session.has_model():
        st.info("尚未创建模型。请确认上方参数后点击「生成 / 更新模型」。")
        return
    params, model = session.params, session.model
    result_key = st.session_state.pop("pending_result_binding", None)
    if result_key:
        st.session_state[result_key]["model_signature"] = session.model_bundle[
            "signature"
        ]
    figure = build_structure_figure(
        model, show_plates=show_plates, show_nodes=show_nodes
    )

    render_model_and_optimization(
        session, params, model, section_library, figure, optimizer
    )


def render_model_and_optimization(
    session, params, model, section_library, figure, optimizer
):
    display_model, display_label = model, "原始模型"
    col1, col2 = st.columns([3.0, 1.3], gap="medium")
    with col1, st.container(border=True):
        st.caption(f"当前显示: {display_label}")
        st.plotly_chart(figure, width="stretch")

    with col2, st.container(border=True):
        st.markdown("**结构统计**")
        stat_a, stat_b = st.columns(2)
        stat_a.metric("布局模式", "工程版")
        stat_b.metric("当前视图", display_label)
        stat_a.metric("总质量 (估算)", f"{display_model.calculate_mass_kg():.1f} kg")
        stat_b.metric("节点数量", len(display_model.points))
        stat_a.metric(
            "梁单元数量",
            len([beam for beam in display_model.beams.values() if not beam.is_virtual]),
        )
        stat_b.metric("钢板数量", len(display_model.plates))
        st.caption(f"截面库: {section_library.file_path}")

    class StreamlitLogBuffer(StringIO):
        def __init__(self, placeholder):
            super().__init__()
            self.placeholder = placeholder

        def write(self, text):
            result = super().write(text)
            self.placeholder.code(format_optimization_log(self.getvalue()[-12000:]))
            return result

        def render_text(self) -> str:
            return self.getvalue()

    def format_optimization_log(text: str) -> str:
        text = text.replace("Initial mass (max sections)", "基准方案质量")
        text = re.sub(
            r"Gen\s+(\d+)/(\d+):\s+best mass=([0-9.]+)kg,\s+feasible=(\d+)/(\d+)",
            r"优化轮次 \1/\2：当前推荐质量=\3 kg，约束满足候选=\4/\5",
            text,
        )
        text = text.replace("Model loaded", "智能评估模型已加载")
        text = text.replace("Loaded surrogate model from", "评估模型来源")
        return text

    def store_optimization(key, result, log, settings=None):
        kind = "ga" if key == "last_optimization_result" else "recommend"
        record_run(kind, result, log, settings=settings)
        st.session_state["pending_optimization_update"] = optimized_parameters(result)
        st.session_state["pending_result_binding"] = key

    def adopt_history_entry(entry):
        draft = prepare_draft(
            optimized_parameters(entry["result"]), hydrate_defaults(), section_library
        )
        new_model = build_draft_model(draft, section_library)
        session.set_model_bundle(new_model.params, new_model, section_library)
        st.session_state["pending_model_sync"] = draft
        entry["result"]["model_signature"] = session.model_bundle["signature"]
        st.rerun()

    def topology_result_rows(topology):
        labels = {
            "main_beam_spacing": "主梁间距",
            "support_beam_max_spacing": "支撑梁最大间距",
            "add_support_beam": "设置支撑梁",
        }
        rows = []
        for key, value in topology.items():
            if isinstance(value, bool):
                value = "是" if value else "否"
            elif isinstance(value, float):
                value = f"{value:.2f} m"
            rows.append({"拓扑参数": labels.get(key, key), "优化结果": value})
        return rows

    def section_result_rows(sections):
        beam_types = [BeamType.FRAME, BeamType.MAIN, BeamType.SECONDARY, BeamType.BRACE]
        type_names = {
            BeamType.FRAME: "框架梁",
            BeamType.MAIN: "主梁",
            BeamType.SECONDARY: "次梁",
            BeamType.BRACE: "支撑梁",
        }
        if isinstance(sections, dict):
            indices = [sections[f"{beam_type.name}-SG1"] for beam_type in beam_types]
        else:
            indices = sections
        return [
            {
                "构件类型": type_names[beam_type],
                "截面索引": str(index),
                "截面名称": section_library.get_section(
                    BEAM_SECTION_TYPES[beam_type], index
                ).name,
            }
            for beam_type, index in zip(beam_types, indices)
        ]

    st.divider()
    st.subheader("结构智能优化")
    ga_tab, rl_tab = st.tabs(
        ["迭代优化", "策略推荐"],
        default="策略推荐" if optimizer == "recommend" else "迭代优化",
    )

    with ga_tab:
        for k, value in (
            ("opt_pressure_kpa", float(session.analysis.pressure_pa) / 1000.0),
            ("opt_eval_mode", "fea"),
            ("opt_mesh_size", 0.5),
            ("opt_pop_size", 32),
            ("opt_generations", 10),
            ("opt_n_jobs", 4),
            ("opt_seed", 42),
        ):
            st.session_state.setdefault(k, value)
        with st.expander("优化参数", expanded=True):
            opt_col1, opt_col2, opt_col3 = st.columns(3)
            with opt_col1:
                opt_pressure_kpa = st.number_input(
                    "内压大小 (kPa)", step=1.0, key="opt_pressure_kpa"
                )
                opt_eval_mode = st.selectbox(
                    "评估方式",
                    options=["fea", "surrogate"],
                    format_func=lambda value: (
                        "有限元" if value == "fea" else "代理模型"
                    ),
                    key="opt_eval_mode",
                )
                opt_mesh_size = st.slider(
                    "有限元网格大小 (m)", 0.1, 1.0, step=0.05, key="opt_mesh_size"
                )
            with opt_col2:
                opt_pop_size = st.number_input(
                    "候选方案规模",
                    min_value=8,
                    max_value=256,
                    step=8,
                    key="opt_pop_size",
                )
                opt_generations = st.number_input(
                    "优化轮次", min_value=1, max_value=100, step=1, key="opt_generations"
                )
            with opt_col3:
                opt_n_jobs = st.number_input(
                    "并行进程数", min_value=1, max_value=32, step=1, key="opt_n_jobs"
                )
                opt_seed = st.number_input(
                    "随机种子", min_value=0, max_value=999999, step=1, key="opt_seed"
                )

        run_optimization = st.button(
            "开始迭代优化", type="primary", width="stretch", key="run_ga_optimization"
        )
        summary_box = st.empty()
        with st.expander("运行日志", expanded=False):
            log_box = st.empty()

        if run_optimization:
            pressure_pa = float(opt_pressure_kpa) * 1000.0
            log_buffer = StreamlitLogBuffer(log_box)
            with st.spinner("正在执行迭代优化并进行有限元校核..."):
                with redirect_stdout(log_buffer):
                    result = run_ungrouped_ga(
                        params,
                        pressure_pa=pressure_pa,
                        mesh_size=float(opt_mesh_size),
                        eval_mode=opt_eval_mode,
                        pop_size=int(opt_pop_size),
                        generations=int(opt_generations),
                        n_jobs=int(opt_n_jobs),
                        seed=int(opt_seed),
                    )
            store_optimization(
                "last_optimization_result",
                result,
                log_buffer.render_text(),
                settings={
                    "pressure_kpa": float(opt_pressure_kpa),
                    "eval_mode": opt_eval_mode,
                    "generations": int(opt_generations),
                    "pop_size": int(opt_pop_size),
                    "seed": int(opt_seed),
                },
            )
            summary_box.success("优化完成，页面参数已更新为最优方案。")
            st.rerun()

        selected_ga = render_history_bar("ga", on_adopt=adopt_history_entry)
        if ga_log := (
            selected_ga["log"]
            if selected_ga
            else st.session_state.get("last_ga_optimization_log")
        ):
            log_box.code(format_optimization_log(ga_log[-12000:]))
        else:
            log_box.caption("暂无运行日志。")
        last_result = (
            selected_ga["result"]
            if selected_ga
            else st.session_state.get("last_optimization_result")
        )
        if last_result:
            st.markdown("#### 最近一次迭代优化结果")
            r_col1, r_col2, r_col3, r_col4 = st.columns(4)
            r_col1.metric("基准质量", f"{last_result['initial_mass']:.0f} kg")
            r_col2.metric("优化后质量", f"{last_result['optimal_mass']:.0f} kg")
            r_col3.metric("材料节省率", f"{last_result['mass_reduction_pct']:.1f}%")
            r_col4.metric(
                "FEA 校核", "通过" if last_result["is_feasible"] else "未通过"
            )

            detail_col1, detail_col2, detail_col3, detail_col4 = st.columns(4)
            detail_col1.metric("应力比", f"{last_result['u_sigma']:.3f}")
            detail_col2.metric("位移比", f"{last_result['u_delta']:.3f}")
            detail_col3.metric("方案评估次数", f"{last_result['n_evaluations']} 次")
            detail_col4.metric("优化耗时", f"{last_result['time_seconds']:.1f} s")

            topology_col, section_col = st.columns([1, 1.5])
            with topology_col:
                st.markdown("##### 最终拓扑布置")
                st.dataframe(
                    topology_result_rows(last_result["topology"]),
                    width="stretch",
                    hide_index=True,
                )
            with section_col:
                st.markdown("##### 最终构件截面")
                st.dataframe(
                    section_result_rows(last_result["sections"]),
                    width="stretch",
                    hide_index=True,
                )

    with rl_tab:
        for k, value in (
            ("rl_pressure_kpa", float(session.analysis.pressure_pa) / 1000.0),
            ("rl_eval_mode", "fea"),
            ("rl_max_steps", 30),
            ("rl_seed", 42),
            ("rl_fea_mesh_size", 0.5),
        ):
            st.session_state.setdefault(k, value)
        with st.expander("推荐参数", expanded=True):
            rl_col1, rl_col2 = st.columns(2)
            with rl_col1:
                rl_pressure_kpa = st.number_input(
                    "内压大小 (kPa)", step=1.0, key="rl_pressure_kpa"
                )
                rl_eval_mode = st.selectbox(
                    "评估方式",
                    options=["fea", "surrogate"],
                    format_func=lambda value: (
                        "有限元" if value == "fea" else "代理模型"
                    ),
                    key="rl_eval_mode",
                )
                rl_max_steps = st.number_input(
                    "推荐步数", min_value=1, max_value=100, step=1, key="rl_max_steps"
                )
            with rl_col2:
                rl_seed = st.number_input(
                    "随机种子", min_value=0, max_value=999999, step=1, key="rl_seed"
                )
                rl_fea_mesh_size = st.slider(
                    "校核网格大小 (m)", 0.1, 1.0, step=0.05, key="rl_fea_mesh_size"
                )

        run_rl = st.button(
            "开始策略推荐", type="primary", width="stretch", key="run_rl_optimization"
        )
        rl_summary_box = st.empty()
        with st.expander("运行日志", expanded=False):
            rl_log_box = st.empty()

        if run_rl:
            pressure_pa = float(rl_pressure_kpa) * 1000.0
            session.analysis.pressure_pa = int(pressure_pa)
            log_buffer = StreamlitLogBuffer(rl_log_box)
            with st.spinner("正在执行策略推荐并进行有限元校核..."):
                with redirect_stdout(log_buffer):
                    result = run_recommendation(
                        model,
                        pressure_pa=pressure_pa,
                        mesh_size=float(rl_fea_mesh_size),
                        eval_mode=rl_eval_mode,
                        max_steps=int(rl_max_steps),
                        seed=int(rl_seed),
                    )
            store_optimization(
                "last_rl_optimization_result",
                result,
                log_buffer.render_text(),
                settings={
                    "pressure_kpa": float(rl_pressure_kpa),
                    "eval_mode": rl_eval_mode,
                    "max_steps": int(rl_max_steps),
                    "seed": int(rl_seed),
                },
            )
            rl_summary_box.success("推荐完成，页面参数已更新为校核后的推荐方案。")
            st.rerun()

        selected_rl = render_history_bar("recommend", on_adopt=adopt_history_entry)
        if rl_log := (
            selected_rl["log"]
            if selected_rl
            else st.session_state.get("last_rl_optimization_log")
        ):
            rl_log_box.code(format_optimization_log(rl_log[-12000:]))
        else:
            rl_log_box.caption("暂无运行日志。")
        last_rl_result = (
            selected_rl["result"]
            if selected_rl
            else st.session_state.get("last_rl_optimization_result")
        )
        if last_rl_result:
            st.markdown("#### 策略推荐最优结果")
            r_col1, r_col2, r_col3, r_col4, r_col5 = st.columns(5)
            r_col1.metric("推荐质量", f"{last_rl_result['fea_mass']:.0f} kg")
            r_col2.metric("应力比", f"{last_rl_result['fea_u_sigma']:.3f}")
            r_col3.metric("位移比", f"{last_rl_result['fea_u_delta']:.3f}")
            r_col4.metric(
                "FEA 校核", "通过" if last_rl_result["fea_feasible"] else "未通过"
            )
            r_col5.metric("最优步骤", f"第 {last_rl_result['selected_step']} 步")

            topology_col, section_col = st.columns([1, 1.5])
            with topology_col:
                st.markdown("##### 最终拓扑布置")
                st.dataframe(
                    topology_result_rows(last_rl_result["topology"]),
                    width="stretch",
                    hide_index=True,
                )
            with section_col:
                st.markdown("##### 最终构件截面")
                st.dataframe(
                    section_result_rows(last_rl_result["sections"]),
                    width="stretch",
                    hide_index=True,
                )
