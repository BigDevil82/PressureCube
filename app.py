import streamlit as st
from jsonschema import ValidationError

from src.app.design_chat import (
    RANGES,
    ROOT,
    SECTION_KEYS,
    WINDOW_KEYS,
    api_key,
    build_draft_model,
    chat_parameters,
    lookup_entity,
    prepare_draft,
    request_intent,
    section_catalog,
)
from src.app.design_workspace import (
    analysis_summary,
    analysis_view,
    model_summary,
    model_view,
    optimization_summary,
    optimization_view,
)
from src.app.parametric_helpers import hydrate_defaults
from src.app.session import AppSession
from src.structure.section_library import SectionLibrary

st.set_page_config(layout="wide", page_title="增压舱设计工作台")
st.markdown(
    """
<style>
.block-container { padding-top: 2rem; padding-bottom: 2rem; }
[data-testid="stMetricValue"] { font-size: 1.35rem; }
[data-testid="stChatMessage"] { overflow-wrap: anywhere; }
</style>
""",
    unsafe_allow_html=True,
)

LABELS = {
    "L": "舱长 (m)",
    "W": "舱宽 (m)",
    "H": "舱高 (m)",
    "beam_spacing": "主梁间距 (m)",
    "support_beam_max_spacing": "支撑梁最大间距 (m)",
    "add_brace": "支撑梁",
    "front_spans": "前窗跨",
    "back_spans": "后窗跨",
    "right_spans": "右端窗跨",
    "frame_idx": "框架梁",
    "main_idx": "主梁",
    "sec_idx": "次梁",
    "brace_idx": "支撑梁截面",
}


def describe_fields(values, catalog):
    fields = {}
    for key, label in LABELS.items():
        value = values[key]
        if key in WINDOW_KEYS:
            value = "、".join(str(i + 1) for i in value) or "无"
        elif key in SECTION_KEYS:
            value = catalog[key][value]
        elif key == "add_brace":
            value = "开启" if value else "关闭"
        fields[label] = str(value)
    return fields


def process_message(question, history, context, base, library, session, key):
    history.append({"role": "user", "content": question})
    try:
        intent = request_intent(history, context, key)
        match intent.get("action"):
            case "draft":
                draft = prepare_draft(intent.get("patch"), base, library)
                st.session_state["design_draft"] = draft
                answer = "参数草案已更新，确认后生成模型。"
            case "lookup":
                answer = lookup_entity(intent, session)
            case "answer" if (
                isinstance(intent.get("text"), str) and intent["text"].strip()
            ):
                answer = intent["text"]
            case _:
                raise ValueError("未识别到有效请求，请换一种表述。")
    except ValidationError as exc:
        field = LABELS.get(next(iter(exc.path), ""), "建模参数")
        answer = f"{field}不符合允许的范围或格式，未改动模型。请调整后重试。"
    except ValueError as exc:
        answer = str(exc)
    history.append({"role": "assistant", "content": answer})


session = AppSession()
library = session.section_library or SectionLibrary(
    str(ROOT / "src/data/steel_sections.json")
)
catalog = section_catalog(library)
history = st.session_state.setdefault("design_history", [])
draft = st.session_state.get("design_draft")
defaults = hydrate_defaults()
base = draft or defaults
model_info = model_summary(session)
analysis_info = analysis_summary(session.analysis)
optimization_info = optimization_summary(session)
key = api_key()

st.title("增压舱设计工作台")
chat_col, work_col = st.columns([5, 7], gap="large")
with chat_col:
    heading, actions = st.columns([4, 1], vertical_alignment="center")
    heading.subheader("设计对话")
    if actions.button(":material/add:", help="新对话", disabled=not (history or draft)):
        st.session_state.pop("design_draft", None)
        history.clear()
        st.rerun()

    with st.container(height=405, border=True):
        if not history:
            st.markdown("**今天要设计什么样的舱体？**")
            st.caption(
                "建一个长 9.6 米、宽 3.7 米、高 3.3 米的舱体，前面第 2、4 跨开窗。"
            )
            st.caption("当前模型有多少根梁？最大位移在哪个节点？")
        for message in history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
    if not key:
        st.warning("未配置 DeepSeek 密钥；参数化建模、分析和优化仍可使用。")
    question = st.chat_input(
        "描述模型，或查询当前设计", disabled=not key, max_chars=2000
    )
    if question and question.strip():
        context = {
            "active_parameters": chat_parameters(defaults) if model_info else None,
            "draft_or_defaults": chat_parameters(base),
            "allowed_numeric_ranges": RANGES,
            "section_catalog": catalog,
            "model": model_info,
            "analysis": analysis_info,
            "optimization": optimization_info,
        }
        with st.spinner("正在理解请求…"):
            process_message(
                question.strip(), history, context, base, library, session, key
            )
        st.rerun()
    st.caption("DeepSeek · 对话与当前设计摘要")

with work_col:
    if draft:
        with st.expander("待确认 · 模型参数", expanded=True):
            st.dataframe(
                [
                    {"参数": k, "值": v}
                    for k, v in describe_fields(draft, catalog).items()
                ],
                hide_index=True,
                width="stretch",
                height=245,
            )
            confirm, cancel = st.columns(2)
            if confirm.button(
                "生成模型", type="primary", icon=":material/check:", width="stretch"
            ):
                try:
                    with st.spinner("正在生成模型…"):
                        model = build_draft_model(draft, library)
                        session.set_model_bundle(model.params, model, library)
                except (ValueError, RuntimeError, KeyError, IndexError) as exc:
                    st.error(f"建模失败，当前模型未替换：{exc}")
                else:
                    st.session_state.pop("design_draft")
                    st.session_state["workspace_view"] = "模型"
                    history.append(
                        {
                            "role": "assistant",
                            "content": "模型已生成。可以查看三维模型，或进入分析与优化页面。",
                        }
                    )
                    st.rerun()
            if cancel.button("取消草案", width="stretch"):
                st.session_state.pop("design_draft")
                st.rerun()

    view = st.radio(
        "工作区",
        ["模型", "分析", "优化"],
        key="workspace_view",
        horizontal=True,
        label_visibility="collapsed",
    )
    if view == "模型":
        model_view(session, model_info)
    elif view == "分析":
        analysis_view(session.analysis, analysis_info)
    else:
        optimization_view(optimization_info)
