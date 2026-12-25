import re
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from io import StringIO

import streamlit as st

from src.app.design_jobs import discover_groups, run_grouped
from src.app.optimization_history import record_run, render_history_bar
from src.app.section_grouping_visualization import build_section_grouping_figure
from src.app.workspace_state import GROUP_COUNTS
from src.optimization.grouped_workflow import section_result_rows
from src.structure.enums import BeamType


def render_grouping(session):
    st.subheader("截面分组设计与优化")

    if not session.has_model():
        st.info("请先生成参数化模型。")
        return

    params, model = session.params, session.model
    st.session_state.setdefault(
        "group_pressure_kpa", float(session.analysis.pressure_pa) / 1000.0
    )
    with st.container(border=True, key="embedded_grouping_controls"):
        c_dim, c_mass, c_spacing, c_brace, c_press = st.columns(
            [1.4, 1.0, 0.9, 0.8, 1.1], gap="medium", vertical_alignment="bottom"
        )
        c_dim.metric(
            "舱体尺寸", f"{params.length:.1f} × {params.width:.1f} × {params.height:.1f} m"
        )
        c_mass.metric("当前质量", f"{model.calculate_mass_kg():.1f} kg")
        c_spacing.metric("主梁间距", f"{params.main_beam_spacing:.2f} m")
        c_brace.metric("支撑梁", "添加" if params.add_support_beam else "不添加")
        pressure_kpa = c_press.number_input(
            "设计内压 (kPa)",
            min_value=0.0,
            step=1.0,
            key="group_pressure_kpa",
        )
    render_grouping_workflow(session, pressure_kpa)


def render_grouping_workflow(session, pressure_kpa):
    params, model = session.params, session.model
    grouping = session.grouping

    class StreamlitLogBuffer(StringIO):
        def __init__(self, placeholder):
            super().__init__()
            self.placeholder = placeholder

        def write(self, text):
            result = super().write(text)
            self.placeholder.code(_format_log(self.getvalue()[-12000:]))
            return result

    def _format_log(text: str) -> str:
        text = text.replace("Initial mass (max sections)", "最大截面基准质量")
        return re.sub(
            r"Gen\s+(\d+)/(\d+):\s+best mass=([0-9.]+)kg,\s+feasible=(\d+)/(\d+)",
            r"优化轮次 \1/\2：当前推荐质量=\3 kg，约束满足候选=\4/\5",
            text,
        )

    def _prototype_rows(ruleset):
        type_names = {
            BeamType.FRAME: "框架梁",
            BeamType.MAIN: "主梁",
            BeamType.SECONDARY: "次梁",
            BeamType.BRACE: "支撑梁",
        }
        return [
            {
                "分组": item.group_id,
                "类型": type_names[item.beam_type],
                "样本梁数": item.member_count,
                "应力比P90": round(item.stress_ratio_p90, 3),
                "位移P90(mm)": round(item.displacement_p90_mm, 3),
                "控制因素": "应力" if item.control_factor == "stress" else "位移",
            }
            for item in ruleset.prototypes
        ]

    def _topology_rows(topology: dict) -> list[dict]:
        labels = {
            "main_beam_spacing": "主梁间距",
            "support_beam_max_spacing": "支撑梁最大间距",
            "num_secondary_width": "宽向次梁分段数",
            "num_secondary_height": "高向次梁分段数",
            "add_support_beam": "设置支撑梁",
        }
        rows = []
        for key, value in topology.items():
            if isinstance(value, bool):
                value = "是" if value else "否"
            elif isinstance(value, float):
                value = f"{value:.2f} m"
            rows.append({"拓扑参数": labels.get(key, key), "最终取值": value})
        return rows

    with st.container(border=True):
        st.markdown("#### 1. 离线分组规则发现")
        st.caption(
            "随机生成若干代表性拓扑，分别完成强度和位移分析，再根据受力响应、空间位置及对称关系发现稳定分组规则。"
        )

        with st.expander("规则发现参数", expanded=grouping.ruleset is None):
            for key, default in zip(GROUP_COUNTS, (1, 2, 2, 2)):
                st.session_state.setdefault(key, default)
            for key, default in (
                ("group_samples", 24),
                ("group_discovery_jobs", 8),
                ("group_discovery_seed", 42),
            ):
                st.session_state.setdefault(key, default)
            group_cols = st.columns(4)
            group_counts = [
                col.slider(label, 1, 3, key=key)
                for col, label, key in zip(
                    group_cols,
                    ("框架梁组数", "主梁组数", "次梁组数", "支撑梁组数"),
                    GROUP_COUNTS,
                )
            ]

            sample_cols = st.columns(3)
            n_samples = sample_cols[0].number_input(
                "代表模型数量", 2, 50, step=1, key="group_samples"
            )
            discovery_jobs = sample_cols[1].number_input(
                "并行进程数", 1, 16, step=1, key="group_discovery_jobs"
            )
            discovery_seed = sample_cols[2].number_input(
                "随机种子", 0, 999999, step=1, key="group_discovery_seed"
            )

        run_discovery = st.button("运行离线分组", type="primary", width="stretch")
        if run_discovery:
            progress = st.progress(0, text="正在准备代表模型...")
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(
                    discover_groups,
                    model,
                    pressure_pa=pressure_kpa * 1000.0,
                    n_samples=int(n_samples),
                    seed=int(discovery_seed),
                    n_jobs=int(discovery_jobs),
                    group_counts=group_counts,
                )
                progress_value = 5
                while not future.done():
                    progress.progress(
                        progress_value, text="正在分析代表模型并发现分组规则..."
                    )
                    progress_value = min(progress_value + 3, 90)
                    time.sleep(0.4)
                grouping.ruleset = future.result()
            progress.progress(100, text="离线分组完成")
            time.sleep(0.3)
            progress.empty()
            grouping.optimization_result = None
            grouping.optimization_log = ""
            grouping.discovery_signature = session.model_bundle["signature"]
            grouping.discovery_pressure_pa = pressure_kpa * 1000.0
            st.success("离线分组规则发现完成。")

        ruleset = grouping.ruleset
        if ruleset is None:
            st.info("请先运行离线分组，生成当前结构的稳定分组规则。")
            return

        pressure_matches_rules = (
            abs(grouping.discovery_pressure_pa - pressure_kpa * 1000.0) < 1e-6
        )
        if not pressure_matches_rules:
            st.warning("设计内压已改变。请重新运行离线分组后再进行优化。")

        view_col, data_col = st.columns([1.7, 1.7])
        with view_col:
            grouping_figure = build_section_grouping_figure(model, ruleset)
            grouping_figure.update_layout(height=420, margin=dict(l=0, r=0, t=45, b=0))
            st.plotly_chart(grouping_figure, width="stretch")
        with data_col:
            st.dataframe(
                _prototype_rows(ruleset), width="stretch", hide_index=True
            )

    with st.container(border=True):
        st.markdown("#### 2. 分组截面与拓扑迭代优化")
        with st.expander("优化参数", expanded=grouping.optimization_result is None):
            for key, default in (
                ("group_eval_mode", "fea"),
                ("group_pop_size", 32),
                ("group_generations", 10),
                ("group_ga_jobs", 4),
                ("group_ga_seed", 42),
            ):
                st.session_state.setdefault(key, default)
            ga_cols = st.columns(5)
            eval_mode = ga_cols[0].selectbox(
                "评估方式",
                ["fea", "surrogate"],
                format_func=lambda value: "有限元" if value == "fea" else "代理模型",
                key="group_eval_mode",
            )
            pop_size = ga_cols[1].number_input(
                "候选方案规模", 8, 256, step=8, key="group_pop_size"
            )
            generations = ga_cols[2].number_input(
                "优化轮次", 1, 100, step=1, key="group_generations"
            )
            ga_jobs = ga_cols[3].number_input(
                "并行进程数", 1, 16, step=1, key="group_ga_jobs"
            )
            ga_seed = ga_cols[4].number_input(
                "随机种子", 0, 999999, step=1, key="group_ga_seed"
            )

        run_optimization = st.button(
            "开始迭代优化",
            type="primary",
            width="stretch",
            disabled=not pressure_matches_rules,
        )
        with st.expander("运行日志", expanded=False):
            log_box = st.empty()
        if run_optimization:
            log_buffer = StreamlitLogBuffer(log_box)
            with st.spinner("正在执行分组迭代优化与有限元校核..."):
                with redirect_stdout(log_buffer):
                    grouping.optimization_result = run_grouped(
                        params,
                        ruleset,
                        pressure_pa=pressure_kpa * 1000.0,
                        eval_mode=eval_mode,
                        pop_size=int(pop_size),
                        generations=int(generations),
                        n_jobs=int(ga_jobs),
                        seed=int(ga_seed),
                    )
            grouping.optimization_log = log_buffer.getvalue()
            record_run(
                "grouped",
                grouping.optimization_result,
                grouping.optimization_log,
                settings={
                    "pressure_kpa": float(pressure_kpa),
                    "eval_mode": eval_mode,
                    "generations": int(generations),
                    "pop_size": int(pop_size),
                    "seed": int(ga_seed),
                },
            )
            st.success("分组优化与有限元校核完成。")

    selected_grouped = render_history_bar("grouped", grouping=grouping)
    if log := (
        selected_grouped["log"] if selected_grouped else grouping.optimization_log
    ):
        log_box.code(_format_log(log[-12000:]))
    else:
        log_box.caption("暂无运行日志。")
    result = (
        selected_grouped["result"] if selected_grouped else grouping.optimization_result
    )
    if result is None:
        return

    with st.container(border=True):
        st.markdown("#### 3. 最终设计与 FEA 校核")
        metric_cols = st.columns(4)
        metric_cols[0].metric("最终质量", f"{result.fea_result.mass:.1f} kg")
        metric_cols[1].metric("应力比", f"{result.fea_result.u_sigma:.3f}")
        metric_cols[2].metric("位移比", f"{result.fea_result.u_delta:.3f}")
        metric_cols[3].metric(
            "FEA 校核", "通过" if result.fea_result.feasible else "未通过"
        )

        detail_cols = st.columns(2)
        detail_cols[0].metric("最大应力", f"{result.fea_result.max_stress_mpa:.2f} MPa")
        detail_cols[0].write(f"位置：{result.fea_result.max_stress_pos}")
        detail_cols[1].metric("最大位移", f"{result.fea_result.max_deflection_mm:.2f} mm")
        detail_cols[1].write(f"位置：节点 {result.fea_result.max_deflection_pos}")

        if not result.fea_result.feasible:
            st.error(
                "最终方案未通过 FEA 校核，请扩大候选方案规模或增加优化轮次后重新优化。"
            )

        result_cols = st.columns(2)
        with result_cols[0]:
            st.markdown("#### 最终拓扑参数")
            st.dataframe(
                _topology_rows(result.topology), width="stretch", hide_index=True
            )
        with result_cols[1]:
            st.markdown("#### 各分组最终截面")
            st.dataframe(
                section_result_rows(result), width="stretch", hide_index=True
            )
