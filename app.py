from contextlib import redirect_stdout
from io import StringIO

import streamlit as st
from jsonschema import ValidationError

from src.app.chat_jobs import (
    FIELDS,
    RESULT_KEYS,
    execute_job,
    job_rows,
    optimization_model,
    prepare_job,
)
from src.app.chat_jobs import LABELS as JOB_LABELS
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
    select_view,
)
from src.app.parametric_helpers import default_ui_state, hydrate_defaults
from src.app.session import AppSession
from src.structure.section_library import SectionLibrary

st.set_page_config(layout="wide", page_title="增压舱设计工作台")
st.markdown(
    """
<style>
.block-container { padding-top: 2rem; padding-bottom: 2rem; }
[data-testid="stMetricValue"] { font-size: 1.35rem; }
[data-testid="stChatMessage"] { overflow-wrap: anywhere; }
[data-testid="stChatInput"] > div:has([data-testid="stChatInputTextArea"]) {
    max-height: none !important;
    align-items: stretch;
}
[data-testid="stChatInputTextArea"] { min-height: 84px !important; }
[data-testid="stBottomBlockContainer"] { padding-top: 0.45rem; padding-bottom: 0.8rem; }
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
            value = "添加" if value else "不添加"
        fields[label] = str(value)
    return fields


def adopt_result(session, kind):
    if not isinstance(kind, str) or kind not in RESULT_KEYS:
        raise ValueError("请指定采用迭代优化方案还是策略推荐方案。")
    key = RESULT_KEYS[kind]
    result = st.session_state.get(key)
    if not result or result["model_signature"] != session.model_bundle["signature"]:
        raise ValueError("当前模型没有该优化方案。")
    if not result.get("is_feasible", result.get("fea_feasible")):
        raise ValueError("该方案未通过有限元校核，未替换当前模型。")
    model = optimization_model(session, result)
    session.set_model_bundle(model.params, model, session.section_library)
    st.session_state[key] = {
        **result,
        "model_signature": session.model_bundle["signature"],
    }
    st.session_state["workspace_view"] = "模型"
    st.session_state.pop("design_draft", None)
    st.session_state.pop("design_job", None)
    return "已采用通过校核的优化方案。当前模型的分析结果需要重新计算。"


def run_pending(session):
    job = st.session_state.pop("design_job")
    kind = job["kind"]
    log = StringIO()
    with st.status(f"正在运行{JOB_LABELS[kind]}…", expanded=False) as status:
        try:
            if initial := job.get("initial_model"):
                if session.has_model():
                    raise ValueError("当前模型已变化，请重新提出计算任务。")
                library = SectionLibrary(str(ROOT / "src/data/steel_sections.json"))
                model = build_draft_model(initial, library)
                session.set_model_bundle(model.params, model, library)
                job["signature"] = session.model_bundle["signature"]
            with redirect_stdout(log):
                result = execute_job(job, session)
            if kind in RESULT_KEYS:
                result["model_signature"] = session.model_bundle["signature"]
                st.session_state[RESULT_KEYS[kind]] = result
            st.session_state["workspace_view"] = (
                "分析" if kind in ("static", "modal") else "优化"
            )
            status.update(label=f"{JOB_LABELS[kind]}完成", state="complete")
            return f"{JOB_LABELS[kind]}完成，结果已显示在工作区。"
        except Exception as exc:  # noqa: BLE001 - solver and optimizer failures are shown in the session
            status.update(label=f"{JOB_LABELS[kind]}未完成", state="error")
            return f"{JOB_LABELS[kind]}未完成：{exc}"
        finally:
            st.session_state["workspace_job_log"] = log.getvalue()[-12000:]


def build_pending(session, library):
    draft = st.session_state["design_draft"]
    with st.spinner("正在生成模型…"):
        model = build_draft_model(draft, library)
        session.set_model_bundle(model.params, model, library)
    st.session_state.pop("design_draft")
    st.session_state["workspace_view"] = "模型"
    return "模型已生成。可以继续用对话运行分析与优化。"


def queue_message():
    if question := st.session_state.get("design_input", "").strip():
        st.session_state["queued_design_message"] = question


def queue_action(action):
    st.session_state["queued_design_action"] = action


def process_message(question, history, context, base, library, session, key):
    try:
        command = question.strip().rstrip("。！!.")
        confirms = (
            {"确认", "确认运行", "开始执行"}
            if "design_job" in st.session_state
            else {"确认", "确认生成"}
        )
        confirmed = command in confirms and (
            "design_job" in st.session_state or "design_draft" in st.session_state
        )
        if confirmed:
            intent = {"action": "confirm"}
        elif command in {"取消", "取消任务", "取消草案"}:
            intent = {"action": "cancel"}
        else:
            intent = request_intent(history, context, key)
        match intent.get("action"):
            case "draft":
                source = (
                    default_ui_state() if intent.get("base") == "defaults" else base
                )
                draft = prepare_draft(intent.get("patch", {}), source, library)
                st.session_state["design_draft"] = draft
                st.session_state.pop("design_job", None)
                answer = "请核对右侧模型参数，确认后生成模型。"
            case "job":
                kind = intent.get("kind")
                options = intent.get("options", {})
                pending = st.session_state.get("design_job")
                if pending and pending["kind"] == kind and isinstance(options, dict):
                    options = {**pending["requested"], **options}
                job = prepare_job(kind, options, session)
                if not session.has_model():
                    source = pending.get("initial_model", base) if pending else base
                    job["initial_model"] = prepare_draft({}, source, library)
                st.session_state["design_job"] = {**job, "requested": options}
                st.session_state.pop("design_draft", None)
                answer = f"请在右侧确认{JOB_LABELS[kind]}参数。"
                if "initial_model" in job:
                    answer = "请在右侧确认模型和计算参数。确认后将先建模，再运行计算。"
            case "confirm" if confirmed:
                answer = (
                    run_pending(session)
                    if "design_job" in st.session_state
                    else build_pending(session, library)
                )
            case "cancel":
                st.session_state.pop("design_draft", None)
                st.session_state.pop("design_job", None)
                answer = "已清除待确认的任务，当前模型未改动。"
            case "view":
                select_view(intent, session.analysis)
                answer = f"已切换到{intent['target']}视图。"
            case "adopt":
                answer = adopt_result(session, intent.get("kind"))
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
    except (ValueError, RuntimeError, KeyError, IndexError) as exc:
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
question = st.session_state.pop("queued_design_message", None)
action = st.session_state.pop("queued_design_action", None)
if action == "reset":
    history.clear()
if action in ("reset", "cancel_job"):
    st.session_state.pop("design_job", None)
if action in ("reset", "cancel_draft"):
    st.session_state.pop("design_draft", None)

chat_col, work_col = st.columns([5, 7], gap="large")
with chat_col:
    with st.container(
        horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"
    ):
        st.subheader("设计对话", width="content")
        st.button(
            ":material/add:",
            key="new_conversation",
            help="新对话",
            on_click=queue_action,
            args=("reset",),
            disabled=not (
                history
                or question
                or st.session_state.get("design_draft")
                or st.session_state.get("design_job")
            ),
        )

    with st.container(height=480, border=True, key="conversation"):
        if not history and not question:
            st.markdown("**今天要设计什么样的舱体？**")
            st.caption(
                "建一个长 9.6 米、宽 3.7 米、高 3.3 米的舱体，前面第 2、4 跨开窗。"
            )
            st.caption("按使用组合做静力分析，内压 30 kPa，网格 0.5 m。")
            st.caption("用代理模型做截面分组优化，跑 5 轮。")
        for message in history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        if question:
            history.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            context = {
                "active_parameters": chat_parameters(defaults) if model_info else None,
                "draft_or_defaults": chat_parameters(base),
                "system_defaults": chat_parameters(default_ui_state()),
                "allowed_numeric_ranges": RANGES,
                "section_catalog": catalog,
                "model": model_info,
                "analysis": analysis_info,
                "optimization": optimization_info,
                "job_fields": FIELDS,
                "pending_job": st.session_state.get("design_job", {}).get("kind"),
            }
            with st.chat_message("assistant"):
                with st.spinner("正在处理请求…"):
                    process_message(
                        question, history, context, base, library, session, key
                    )
                st.markdown(history[-1]["content"])
        elif action in ("run_job", "build_model"):
            with st.chat_message("assistant"):
                try:
                    answer = (
                        run_pending(session)
                        if action == "run_job"
                        else build_pending(session, library)
                    )
                except (ValueError, RuntimeError, KeyError, IndexError) as exc:
                    answer = f"未能完成操作：{exc}"
                history.append({"role": "assistant", "content": answer})
                st.markdown(answer)
    if not key:
        st.warning("未配置 DeepSeek 密钥；参数化建模、分析和优化仍可使用。")

if question or action in ("run_job", "build_model"):
    model_info = model_summary(session)
    analysis_info = analysis_summary(session.analysis)
    optimization_info = optimization_summary(session)
draft = st.session_state.get("design_draft")
pending_job = st.session_state.get("design_job")

with work_col:
    if pending_job:
        with st.expander(f"待确认 · {JOB_LABELS[pending_job['kind']]}", expanded=True):
            if initial := pending_job.get("initial_model"):
                st.markdown("**先生成模型，再运行计算**")
                st.dataframe(
                    [
                        {"参数": k, "值": v}
                        for k, v in describe_fields(initial, catalog).items()
                    ],
                    hide_index=True,
                    width="stretch",
                    height=175,
                )
            st.dataframe(
                job_rows(pending_job), hide_index=True, width="stretch", height=245
            )
            if pending_job["kind"] == "grouped":
                st.caption(
                    "沿用当前分组规则"
                    if pending_job["reuse_rules"]
                    else "先发现分组规则，再运行优化"
                )
            a, b = st.columns(2)
            a.button(
                "确认运行",
                type="primary",
                width="stretch",
                on_click=queue_action,
                args=("run_job",),
            )
            b.button(
                "取消任务", width="stretch", on_click=queue_action, args=("cancel_job",)
            )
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
            confirm.button(
                "生成模型",
                type="primary",
                icon=":material/check:",
                width="stretch",
                on_click=queue_action,
                args=("build_model",),
            )
            cancel.button(
                "取消草案",
                width="stretch",
                on_click=queue_action,
                args=("cancel_draft",),
            )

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
        optimization_view(session, optimization_info)

st.chat_input(
    "描述模型、运行分析或优化、查询结果",
    key="design_input",
    disabled=not key,
    max_chars=2000,
    on_submit=queue_message,
)
