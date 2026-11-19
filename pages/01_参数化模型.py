import importlib
import re
import sys
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ENGINEERING_SURROGATE_PATH = "src/data/engineering_model.pkl"
PPO_ENGINEER_PATH = "src/data/ppo_engineer.zip"

import src
from src.app.model_visualization import build_structure_figure
from src.app.parametric_helpers import build_engineering_preview, hydrate_defaults
from src.app.session import AppSession
from src.structure.enums import BeamType
from src.structure.layout.params import EngineeringLayoutParameters, WindowParameters
from src.structure.mesh_generator import MeshGenerator
from src.structure.section_assignment import BEAM_SECTION_TYPES, SectionAssignment
from src.structure.section_library import SectionLibrary, SectionType
from src.structure.structural_model import StructuralModel

st.set_page_config(layout="wide", page_title="参数化模型")

st.markdown(
    """
    <style>
        .stApp { background-color: #ffffff; }
        .block-container { padding-top: 2rem; padding-bottom: 1rem; }
        h1 { padding-top: 0rem; margin-top: 0rem; }
        [data-testid="stSidebarNav"] li a span{
            font-size: 18px !important;
            font-weight: 600 !important;
            padding: 4px 8px !important;
            margin: 4px 0 !important;
        }
        [data-testid="stSidebarNav"] li a:hover {
            background-color: #f0f2f6 !important;
            border-radius: 8px !important;
        }
        [data-testid="stSidebarNav"] li a[aria-current="page"] {
            background-color: #e8eaf6 !important;
            border-left: 4px solid #1976d2 !important;
            border-radius: 4px !important;
        }
    </style>
""",
    unsafe_allow_html=True,
)

st.title("🏗️ 模块化舱体结构参数化生成")

session = AppSession()

pending_update = st.session_state.pop("pending_optimization_update", None)
if pending_update:
    for key, value in pending_update.items():
        st.session_state[key] = value

defaults = hydrate_defaults()
defaults["layout_mode"] = "engineering"


with st.sidebar:
    layout_mode = "engineering"

    st.header("⚙️ 几何参数控制")
    st.caption("当前使用工程版布局")
    length = st.slider("舱体长度 (Length)", 7.2, 12.0, float(defaults["L"]), 0.1, key="L")
    width = st.number_input("舱体宽度 (Width)", value=float(defaults["W"]), step=0.1, key="W")
    height = st.number_input("舱体高度 (Height)", value=float(defaults["H"]), step=0.1, key="H")
    section_library = SectionLibrary("src/data/steel_sections.json")

    st.divider()
    st.header("📐 拓扑与截面")
    beam_spacing = st.slider(
        "主梁间距",
        0.5,
        1.5 if layout_mode == "engineering" else 3.0,
        min(max(float(defaults["beam_spacing"]), 0.5), 1.5 if layout_mode == "engineering" else 3.0),
        0.05,
        key="beam_spacing",
    )
    add_brace = st.checkbox("添加支撑梁 (Brace)", value=defaults["add_brace"], key="add_brace")

    support_beam_max_spacing = st.slider(
        "支撑梁最大间距 (m)",
        0.3,
        1.5,
        float(defaults["support_beam_max_spacing"]),
        0.05,
        key="support_beam_max_spacing",
    )
    preview_engine = build_engineering_preview(
        length, width, height, beam_spacing, add_brace, support_beam_max_spacing
    )
    main_span_options = list(range(len(preview_engine._main_face_spans())))
    right_span_options = list(range(len(sorted(preview_engine.secondary_x_locs)) + 1))
    st.subheader("🪟 窗户参数")
    front_spans = st.multiselect(
        "前立面窗户 spans",
        options=main_span_options,
        default=[idx for idx in defaults["front_spans"] if idx in main_span_options],
        key="front_spans",
    )
    back_spans = st.multiselect(
        "后立面窗户 spans",
        options=main_span_options,
        default=[idx for idx in defaults["back_spans"] if idx in main_span_options],
        key="back_spans",
    )
    right_spans = st.multiselect(
        "右立面窗户 spans",
        options=right_span_options,
        default=[idx for idx in defaults["right_spans"] if idx in right_span_options],
        key="right_spans",
    )

    st.subheader("🔩 截面选择")
    box_sections = section_library._sections[SectionType.BOX]
    h_main_sections = section_library._sections[SectionType.H_MAIN]
    h_sec_sections = section_library._sections[SectionType.H_SEC]
    channel_sections = section_library._sections[SectionType.CHANNEL]

    frame_idx = st.selectbox(
        "边框梁 (Frame)",
        range(len(box_sections)),
        format_func=lambda i: f"{i}: {box_sections[i].name}",
        index=defaults["frame_idx"],
        key="frame_idx",
    )
    main_idx = st.selectbox(
        "主梁 (Main)",
        range(len(h_main_sections)),
        format_func=lambda i: f"{i}: {h_main_sections[i].name}",
        index=defaults["main_idx"],
        key="main_idx",
    )
    sec_idx = st.selectbox(
        "次梁 (Secondary)",
        range(len(h_sec_sections)),
        format_func=lambda i: f"{i}: {h_sec_sections[i].name}",
        index=defaults["sec_idx"],
        key="sec_idx",
    )
    brace_idx = st.selectbox(
        "支撑梁 (Brace)",
        range(len(channel_sections)),
        format_func=lambda i: f"{i}: {channel_sections[i].name}",
        index=defaults["brace_idx"],
        key="brace_idx",
    )

    st.divider()
    st.header("👁️ 视图设置")
    show_plates = st.checkbox("显示蒙皮 (Plates)", value=True, key="show_plates")
    show_nodes = st.checkbox("显示节点 (Nodes)", value=False, key="show_nodes")
    # st.subheader("🧪 调试")
    # show_meshed_debug = st.checkbox("显示网格划分结果", value=False, key="show_meshed_debug")
    # mesh_size_debug = st.slider("调试网格尺寸 (m)", 0.1, 1.0, 0.5, 0.05, key="mesh_size_debug")

params = EngineeringLayoutParameters(
    length=length,
    width=width,
    height=height,
    main_beam_spacing=beam_spacing,
    add_support_beam=add_brace,
    support_beam_max_spacing=support_beam_max_spacing,
    window=WindowParameters(
        front_spans=sorted(front_spans), back_spans=sorted(back_spans), right_spans=sorted(right_spans)
    ),
)

section_assignment = SectionAssignment.by_beam_type(
    {
        BeamType.FRAME: frame_idx,
        BeamType.MAIN: main_idx,
        BeamType.SECONDARY: sec_idx,
        BeamType.BRACE: brace_idx,
    }
)
model = StructuralModel(params, section_library, section_assignment=section_assignment)
model.generate()

display_model = model
display_label = "原始模型"
meshed_model = None
# if show_meshed_debug:
#     with st.spinner("正在生成调试网格..."):
#         meshed_model = MeshGenerator(model, mesh_size_debug).generate()
#     display_model = meshed_model
#     display_label = "网格模型"

session.set_model_bundle(params, model, section_library)
result_key = st.session_state.pop("pending_result_binding", None)
if result_key:
    st.session_state[result_key]["model_signature"] = session.model_bundle["signature"]
figure = build_structure_figure(
    display_model,
    show_plates=show_plates,
    show_nodes=show_nodes,
    mesh_debug_view=meshed_model is not None,
    original_model=model if meshed_model is not None else None,
)

col1, col2 = st.columns([3, 1])
with col1:
    st.caption(f"当前显示: {display_label}")
    st.plotly_chart(figure, width="stretch")

with col2:
    st.subheader("📊 结构统计")
    st.metric("布局模式", "工程版" if layout_mode == "engineering" else "研究版")
    st.caption(f"截面库: {section_library.file_path}")
    st.metric("当前视图", display_label)
    st.metric("总质量 (估算)", f"{display_model.calculate_mass_kg():.2f} kg")
    st.metric("节点数量", len(display_model.points))
    st.metric("梁单元数量", len([beam for beam in display_model.beams.values() if not beam.is_virtual]))
    st.metric("钢板数量", len(display_model.plates))
    if meshed_model is not None:
        st.caption(
            f"原始/网格: 节点 {len(model.points)}/{len(meshed_model.points)}，"
            f"梁 {len([b for b in model.beams.values() if not b.is_virtual])}/{len([b for b in meshed_model.beams.values() if not b.is_virtual])}，"
            f"板 {len(model.plates)}/{len(meshed_model.plates)}"
        )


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


def section_idx(result, beam_type: BeamType) -> int:
    return result.optimal_section_indices_by_group[f"{beam_type.name}-SG1"]


def apply_optimization_result(result):
    st.session_state["pending_optimization_update"] = {
        "beam_spacing": float(result.optimal_topology["main_beam_spacing"]),
        "support_beam_max_spacing": float(result.optimal_topology["support_beam_max_spacing"]),
        "add_brace": bool(result.optimal_topology["add_support_beam"]),
        "frame_idx": section_idx(result, BeamType.FRAME),
        "main_idx": section_idx(result, BeamType.MAIN),
        "sec_idx": section_idx(result, BeamType.SECONDARY),
        "brace_idx": section_idx(result, BeamType.BRACE),
    }


def apply_rl_result(sections, topology):
    st.session_state["pending_optimization_update"] = {
        "beam_spacing": float(topology["main_beam_spacing"]),
        "support_beam_max_spacing": float(topology["support_beam_max_spacing"]),
        "add_brace": bool(topology["add_support_beam"]),
        "frame_idx": int(sections[0]),
        "main_idx": int(sections[1]),
        "sec_idx": int(sections[2]),
        "brace_idx": int(sections[3]),
    }


def finalize_ungrouped_result(params, pressure, topology, sections, mesh_size):
    finalization = importlib.import_module("src.optimization.finalization")
    return finalization.finalize_ungrouped_design(
        params=params,
        pressure=pressure,
        topology=topology,
        sections=sections,
        mesh_size=mesh_size,
    )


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
            "截面名称": section_library.get_section(BEAM_SECTION_TYPES[beam_type], index).name,
        }
        for beam_type, index in zip(beam_types, indices)
    ]


def load_ga_optimizer():
    module_names = [
        "src.optimization.parallel_ga",
        "src.analysis.evaluator",
        "src.analysis.surrogate_model",
        "src.optimization.design_space",
    ]
    for module_name in module_names:
        sys.modules.pop(module_name, None)
    parallel_ga_mod = importlib.import_module("src.optimization.parallel_ga")
    return parallel_ga_mod.ParallelGAOptimizer


def load_rl_optimizer():
    module_names = [
        "src.reinforcement.sb3.optimize",
        "src.reinforcement.sb3.env",
        "src.analysis.evaluator",
        "src.analysis.surrogate_model",
        "src.optimization.design_space",
    ]
    for module_name in module_names:
        sys.modules.pop(module_name, None)
    return importlib.import_module("src.reinforcement.sb3.optimize")


st.divider()
st.subheader("结构智能优化")
ga_tab, rl_tab = st.tabs(["迭代优化", "策略推荐"])

with ga_tab:
    with st.expander("优化参数", expanded=True):
        opt_col1, opt_col2, opt_col3 = st.columns(3)
        with opt_col1:
            opt_pressure_kpa = st.number_input(
                "内压大小 (kPa)",
                value=float(session.analysis.pressure_pa) / 1000.0,
                step=1.0,
                key="opt_pressure_kpa",
            )
            opt_eval_mode = st.selectbox(
                "评估方式",
                options=["surrogate", "fea"],
                format_func=lambda value: "代理模型" if value == "surrogate" else "有限元",
                key="opt_eval_mode",
            )
            opt_mesh_size = st.slider("有限元网格大小 (m)", 0.1, 1.0, 0.5, 0.05, key="opt_mesh_size")
        with opt_col2:
            opt_pop_size = st.number_input(
                "候选方案规模", min_value=8, max_value=256, value=32, step=8, key="opt_pop_size"
            )
            opt_generations = st.number_input(
                "优化轮次", min_value=1, max_value=100, value=10, step=1, key="opt_generations"
            )
        with opt_col3:
            opt_n_jobs = st.number_input(
                "并行进程数", min_value=1, max_value=32, value=4, step=1, key="opt_n_jobs"
            )
            opt_seed = st.number_input(
                "随机种子", min_value=0, max_value=999999, value=42, step=1, key="opt_seed"
            )

    run_optimization = st.button("开始迭代优化", type="primary", width="stretch", key="run_ga_optimization")
    log_box = st.empty()
    summary_box = st.empty()
    if st.session_state.get("last_ga_optimization_log"):
        log_box.code(format_optimization_log(st.session_state["last_ga_optimization_log"][-12000:]))

    if run_optimization:
        pressure_pa = float(opt_pressure_kpa) * 1000.0
        geometry = {"L": float(length), "W": float(width), "H": float(height), "pressure": pressure_pa}
        session.analysis.pressure_pa = int(pressure_pa)
        ParallelGAOptimizer = load_ga_optimizer()
        optimizer = ParallelGAOptimizer(
            pop_size=int(opt_pop_size),
            n_generations=int(opt_generations),
            n_jobs=int(opt_n_jobs),
            seed=int(opt_seed),
            eval_mode=opt_eval_mode,
            surrogate_path=(ENGINEERING_SURROGATE_PATH if opt_eval_mode == "surrogate" else None),
            layout_strategy="engineering",
            base_params=params,
            mesh_size=float(opt_mesh_size),
        )

        log_buffer = StreamlitLogBuffer(log_box)
        with st.spinner("正在执行迭代优化..."):
            with redirect_stdout(log_buffer):
                result = optimizer.optimize(geometry, verbose=True)

        beam_types = [BeamType.FRAME, BeamType.MAIN, BeamType.SECONDARY, BeamType.BRACE]
        final = finalize_ungrouped_result(
            params,
            pressure_pa,
            result.optimal_topology,
            [section_idx(result, beam_type) for beam_type in beam_types],
            float(opt_mesh_size),
        )
        result.optimal_section_indices_by_group = {
            f"{beam_type.name}-SG1": section_index
            for beam_type, section_index in zip(beam_types, final["sections"])
        }
        result.optimal_mass = final["mass"]
        result.mass_reduction_pct = (result.initial_mass - final["mass"]) / result.initial_mass * 100
        result.u_sigma = final["u_sigma"]
        result.u_delta = final["u_delta"]
        result.is_feasible = final["feasible"]

        apply_optimization_result(result)
        st.session_state["last_ga_optimization_log"] = log_buffer.render_text()
        st.session_state["last_optimization_result"] = {
            "pressure_pa": pressure_pa,
            "initial_mass": result.initial_mass,
            "optimal_mass": result.optimal_mass,
            "mass_reduction_pct": result.mass_reduction_pct,
            "u_sigma": result.u_sigma,
            "u_delta": result.u_delta,
            "is_feasible": result.is_feasible,
            "topology": result.optimal_topology,
            "sections": result.optimal_section_indices_by_group,
            "n_evaluations": result.n_evaluations,
            "time_seconds": result.time_seconds,
        }
        st.session_state["pending_result_binding"] = "last_optimization_result"
        summary_box.success("优化完成，页面参数已更新为最优方案。")
        st.rerun()

    last_result = st.session_state.get("last_optimization_result")
    if last_result:
        st.markdown("#### 最近一次迭代优化结果")
        r_col1, r_col2, r_col3, r_col4 = st.columns(4)
        r_col1.metric("基准质量", f"{last_result['initial_mass']:.0f} kg")
        r_col2.metric("优化后质量", f"{last_result['optimal_mass']:.0f} kg")
        r_col3.metric("材料节省率", f"{last_result['mass_reduction_pct']:.1f}%")
        r_col4.metric("FEA 校核", "通过" if last_result["is_feasible"] else "未通过")

        detail_col1, detail_col2, detail_col3, detail_col4 = st.columns(4)
        detail_col1.metric("应力比", f"{last_result['u_sigma']:.3f}")
        detail_col2.metric("位移比", f"{last_result['u_delta']:.3f}")
        detail_col3.metric("方案评估次数", f"{last_result['n_evaluations']} 次")
        detail_col4.metric("优化耗时", f"{last_result['time_seconds']:.1f} s")

        topology_col, section_col = st.columns([1, 1.5])
        with topology_col:
            st.markdown("##### 最终拓扑布置")
            st.dataframe(topology_result_rows(last_result["topology"]), width="stretch", hide_index=True)
        with section_col:
            st.markdown("##### 最终构件截面")
            st.dataframe(section_result_rows(last_result["sections"]), width="stretch", hide_index=True)

with rl_tab:
    with st.expander("推荐参数", expanded=True):
        rl_col1, rl_col2 = st.columns(2)
        with rl_col1:
            rl_pressure_kpa = st.number_input(
                "内压大小 (kPa)",
                value=float(session.analysis.pressure_pa) / 1000.0,
                step=1.0,
                key="rl_pressure_kpa",
            )
            rl_eval_mode = st.selectbox(
                "评估方式",
                options=["surrogate", "fea"],
                format_func=lambda value: "代理模型" if value == "surrogate" else "有限元",
                key="rl_eval_mode",
            )
            rl_max_steps = st.number_input(
                "推荐步数", min_value=1, max_value=100, value=30, step=1, key="rl_max_steps"
            )
        with rl_col2:
            rl_seed = st.number_input(
                "随机种子", min_value=0, max_value=999999, value=42, step=1, key="rl_seed"
            )
            rl_fea_mesh_size = st.slider("校核网格大小 (m)", 0.1, 1.0, 0.5, 0.05, key="rl_fea_mesh_size")

    run_rl = st.button("开始策略推荐", type="primary", width="stretch", key="run_rl_optimization")
    rl_log_box = st.empty()
    rl_summary_box = st.empty()
    if st.session_state.get("last_rl_optimization_log"):
        rl_log_box.code(format_optimization_log(st.session_state["last_rl_optimization_log"][-12000:]))

    if run_rl:
        pressure_pa = float(rl_pressure_kpa) * 1000.0
        session.analysis.pressure_pa = int(pressure_pa)
        rl_mod = load_rl_optimizer()
        init_topology = {
            "main_beam_spacing": float(beam_spacing),
            "support_beam_max_spacing": float(support_beam_max_spacing),
            "add_support_beam": bool(add_brace),
        }
        init_sections = [int(frame_idx), int(main_idx), int(sec_idx), int(brace_idx)]
        eval_name = "代理模型" if rl_eval_mode == "surrogate" else "有限元"

        log_buffer = StreamlitLogBuffer(rl_log_box)
        with st.spinner(f"正在基于{eval_name}执行策略推荐并进行有限元校核..."):
            with redirect_stdout(log_buffer):
                rl_result = rl_mod.optimize_structure(
                    model_path=PPO_ENGINEER_PATH,
                    L=float(length),
                    W=float(width),
                    H=float(height),
                    pressure=pressure_pa,
                    init_sections=init_sections,
                    init_topology=init_topology,
                    eval_mode=rl_eval_mode,
                    surrogate_path=(ENGINEERING_SURROGATE_PATH if rl_eval_mode == "surrogate" else None),
                    layout_strategy="engineering",
                    max_steps=int(rl_max_steps),
                    mesh_size=float(rl_fea_mesh_size),
                    seed=int(rl_seed),
                    deterministic=True,
                    base_params=params,
                    verbose=True,
                )
                fea_result = finalize_ungrouped_result(
                    params,
                    pressure_pa,
                    rl_result.topology,
                    rl_result.sections,
                    float(rl_fea_mesh_size),
                )

        apply_rl_result(fea_result["sections"], fea_result["topology"])
        st.session_state["last_rl_optimization_log"] = log_buffer.render_text()
        st.session_state["last_rl_optimization_result"] = {
            "pressure_pa": pressure_pa,
            "eval_mass": rl_result.mass,
            "eval_u_sigma": rl_result.u_sigma,
            "eval_u_delta": rl_result.u_delta,
            "eval_feasible": rl_result.feasible,
            "eval_mode": rl_eval_mode,
            "fea_mass": fea_result["mass"],
            "fea_u_sigma": fea_result["u_sigma"],
            "fea_u_delta": fea_result["u_delta"],
            "fea_feasible": fea_result["feasible"],
            "sections": fea_result["sections"],
            "topology": fea_result["topology"],
            "steps": rl_result.steps,
            "selected_step": getattr(rl_result, "selected_step", rl_result.steps),
        }
        st.session_state["pending_result_binding"] = "last_rl_optimization_result"
        rl_summary_box.success("推荐完成，页面参数已更新为校核后的推荐方案。")
        st.rerun()

    last_rl_result = st.session_state.get("last_rl_optimization_result")
    if last_rl_result:
        st.markdown("#### 策略推荐最优结果")
        r_col1, r_col2, r_col3, r_col4, r_col5 = st.columns(5)
        r_col1.metric("推荐质量", f"{last_rl_result['fea_mass']:.0f} kg")
        r_col2.metric("应力比", f"{last_rl_result['fea_u_sigma']:.3f}")
        r_col3.metric("位移比", f"{last_rl_result['fea_u_delta']:.3f}")
        r_col4.metric("FEA 校核", "通过" if last_rl_result["fea_feasible"] else "未通过")
        r_col5.metric("最优步骤", f"第 {last_rl_result['selected_step']} 步")

        topology_col, section_col = st.columns([1, 1.5])
        with topology_col:
            st.markdown("##### 最终拓扑布置")
            st.dataframe(topology_result_rows(last_rl_result["topology"]), width="stretch", hide_index=True)
        with section_col:
            st.markdown("##### 最终构件截面")
            st.dataframe(section_result_rows(last_rl_result["sections"]), width="stretch", hide_index=True)
