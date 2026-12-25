from concurrent.futures import ThreadPoolExecutor
import time

import streamlit as st
import streamlit.components.v1 as components
from jsonschema import ValidationError

from src.app.analysis_page import render_analysis
from src.app.chat_jobs import (
    ASYNC_KINDS,
    FIELDS,
    RESULT_KEYS,
    describe_job_settings,
    execute_job,
    optimization_model,
    preload_optimization_job,
    prepare_job,
    run_optimization_job,
)
from src.app.chat_jobs import LABELS as JOB_LABELS
from src.app.design_chat import (
    RANGES,
    ROOT,
    UNRECOGNIZED_REQUEST,
    api_key,
    build_draft_model,
    chat_parameters,
    common_intent,
    lookup_entity,
    prepare_draft,
    request_intent,
    section_catalog,
)
from src.app.design_workspace import (
    analysis_summary,
    model_summary,
    optimization_summary,
    select_view,
)
from src.app.grouping_page import render_grouping
from src.app.optimization_history import record_run
from src.app.parameter_editor import (
    calculation_patch,
    calculation_rows,
    model_patch,
    model_rows,
    validation_message,
)
from src.app.parametric_helpers import default_ui_state, hydrate_defaults
from src.app.parametric_page import render_parametric
from src.app.session import AppSession
from src.app.user_guide import show_user_guide
from src.app.workspace_state import (
    ANALYSIS_TAB,
    GROUPING_TAB,
    MODEL_TAB,
    show_tab,
    sync_job,
    sync_model,
)
from src.structure.section_library import SectionLibrary

st.set_page_config(layout="wide", page_title="增压舱设计工作台")
st.markdown(
    """
<style>
.block-container { padding-top: 3.75rem; padding-bottom: 1.5rem; }
[data-testid="stMetricValue"] { font-size: 1.25rem; }
[data-testid="stMetricLabel"] p { font-size: 0.85rem; }
[data-testid="stChatMessage"] { overflow-wrap: anywhere; }
[data-testid="stChatInput"] > div:has([data-testid="stChatInputTextArea"]) {
    max-height: none !important;
    align-items: stretch;
}
[data-testid="stChatInputTextArea"] { min-height: 76px !important; }
[data-testid="stBottomBlockContainer"] { padding-top: 0.45rem; padding-bottom: 0.75rem; }
.st-key-chat_header, .st-key-parameter_header { min-height: 44px; overflow: visible; }
.st-key-chat_header h3, .st-key-parameter_header h3 { padding-block: 0; }
.st-key-parameter_fields [data-testid="stHorizontalBlock"] { flex-wrap: nowrap; }
.st-key-parameter_fields [data-testid="stColumn"] { min-width: 0 !important; }
.st-key-results_workspace h3 { padding-top: 0.25rem; padding-bottom: 0.25rem; }
.st-key-embedded_model_controls hr,
.st-key-embedded_analysis_controls hr,
.st-key-embedded_grouping_controls hr { margin: 0.5rem 0; }
.st-key-embedded_model_controls p strong,
.st-key-embedded_analysis_controls p strong,
.st-key-embedded_grouping_controls p strong { font-size: 0.9rem; }
[data-baseweb="popover"] [data-testid="InputInstructions"] { display: none; }
.st-key-conversation [data-testid="stCaptionContainer"] p { margin-bottom: 0.15rem; }
</style>
""",
    unsafe_allow_html=True,
)


def editor_key(kind):
    return f"edit_{kind}_{st.session_state.get('parameter_revision', 0)}"


def read_edits(kind):
    prefix = f"{editor_key(kind)}_"
    return {
        int(key.removeprefix(prefix)): st.session_state[key]
        for key in st.session_state
        if key.startswith(prefix)
    }


PANEL_HEIGHT = 475
WINDOW_HELP = "窗跨从 1 开始，多个跨号用顿号分隔，例如 2、4。"


def parameter_table(rows, kind, help_text):
    with st.container(gap="small"):
        head_a, head_b = st.columns(2)
        head_a.caption("参数")
        head_b.caption("值", help=help_text)
        for index, row in enumerate(rows):
            label, field = st.columns(2, vertical_alignment="center")
            label.write(row["参数"])
            key = f"{editor_key(kind)}_{index}"
            if options := row["选项"]:
                field.selectbox(
                    row["参数"],
                    options,
                    index=options.index(row["值"]),
                    key=key,
                    label_visibility="collapsed",
                )
            else:
                field.text_input(
                    row["参数"], value=row["值"], key=key, label_visibility="collapsed"
                )


def pending_parameters(draft, job, catalog):
    title = "参数确认"
    if job:
        title = f"待确认 · {JOB_LABELS[job['kind']]}"
    elif draft:
        title = "待确认 · 模型参数"
    with st.container(
        key="parameter_header",
        border=False,
        horizontal=True,
        vertical_alignment="center",
    ):
        st.subheader(title, width="content")
    with st.container(key="parameter_panel", height=PANEL_HEIGHT, border=True):
        if not (draft or job):
            st.markdown("**暂无待确认参数**")
            st.caption(
                "在左侧对话中提出建模、分析或优化需求后，待确认的参数会显示在这里供核对与修改。"
            )
            st.caption("也可以直接在下方三个页签中手动调整参数并运行。")
            return
        with st.form("pending_parameters", border=False, enter_to_submit=False):
            with st.container(
                key="parameter_fields", height=PANEL_HEIGHT - 88, border=False
            ):
                if job:
                    if initial := job.get("initial_model"):
                        st.markdown("**模型参数**")
                        parameter_table(
                            model_rows(initial, catalog), "initial", WINDOW_HELP
                        )
                        st.markdown("**计算参数**")
                    parameter_table(calculation_rows(job), "job", "计算参数")
                    if job["kind"] in ("discover", "grouped"):
                        st.caption("离线分组与分组校核网格固定为 0.5 m。")
                    if job["kind"] == "grouped":
                        st.caption(
                            "未修改设计内压或分组参数时，沿用当前分组规则。"
                            if job["reuse_rules"]
                            else "先发现分组规则，再运行优化。"
                        )
                else:
                    parameter_table(model_rows(draft, catalog), "model", WINDOW_HELP)
            with st.container(
                key="parameter_actions",
                horizontal=True,
                horizontal_alignment="distribute",
            ):
                st.form_submit_button(
                    "确认运行" if job else "生成模型",
                    type="primary",
                    on_click=queue_action,
                    args=("run_job" if job else "build_model",),
                )
                st.form_submit_button(
                    "取消任务" if job else "取消草案",
                    on_click=queue_action,
                    args=("cancel_job" if job else "cancel_draft",),
                )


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
    sync_model(hydrate_defaults())
    st.session_state[key] = {
        **result,
        "model_signature": session.model_bundle["signature"],
    }
    show_tab(MODEL_TAB, kind)
    st.session_state.pop("design_draft", None)
    st.session_state.pop("design_job", None)
    return "已采用通过校核的优化方案。当前模型的分析结果需要重新计算。"


def apply_optimization_result(job, session, result, rules, log_text):
    kind = job["kind"]
    if kind in RESULT_KEYS:
        result["model_signature"] = session.model_bundle["signature"]
        record_run(kind, result, log_text, settings=job["settings"])
    elif kind in ("discover", "grouped"):
        session.grouping.ruleset = rules
        session.grouping.discovery_signature = session.model_bundle["signature"]
        session.grouping.discovery_pressure_pa = job["settings"]["pressure_kpa"] * 1000
        if kind == "grouped":
            record_run(kind, result, log_text, settings=job["settings"])
            session.grouping.optimization_result = result
            session.grouping.optimization_log = log_text
        else:
            session.grouping.optimization_result = result
            session.grouping.optimization_log = ""
    sync_job(job, session.analysis)


def start_optimization_job(job, session):
    if st.session_state.get("running_design_job"):
        return "当前已有优化任务正在运行，请等待完成后再发起新任务。"
    # Capture inputs and preload lazy modules on main thread before worker launch.
    preload_optimization_job(job["kind"])
    params, model = session.params, session.model
    existing_rules = session.grouping.ruleset
    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(run_optimization_job, job, params, model, existing_rules)
    st.session_state["running_design_job"] = {
        "job": job,
        "executor": executor,
        "future": future,
        "started_at": time.monotonic(),
    }
    return (
        f"已开始{JOB_LABELS[job['kind']]}（{describe_job_settings(job)}）。"
        "运行期间页面不会变灰，你可以继续查看或切换下方页签。"
    )


def run_job_now(job, session):
    kind = job["kind"]
    if kind in ASYNC_KINDS:
        return start_optimization_job(job, session)
    with st.spinner(f"正在运行{JOB_LABELS[kind]}…"):
        execute_job(job, session)
    sync_job(job, session.analysis)
    return (
        f"已完成{JOB_LABELS[kind]}（{describe_job_settings(job)}），"
        "结果已显示在「有限元模型」页签。"
    )


@st.fragment(run_every="1s")
def render_running_job(session, history):
    running = st.session_state.get("running_design_job")
    if not running:
        return
    job, future = running["job"], running["future"]
    kind = job["kind"]
    if not future.done():
        elapsed = int(time.monotonic() - running["started_at"])
        st.status(
            f"正在运行{JOB_LABELS[kind]}（已用时 {elapsed}s）…可继续操作下方页签",
            state="running",
            expanded=False,
        )
        return
    running["executor"].shutdown(wait=False)
    st.session_state.pop("running_design_job", None)
    try:
        if job["signature"] != session.model_bundle.get("signature"):
            raise ValueError("运行期间当前模型已变化，未应用旧任务结果。")
        result, rules, log_text = future.result()
        apply_optimization_result(job, session, result, rules, log_text)
        history.append(
            {
                "role": "assistant",
                "content": f"{JOB_LABELS[kind]}完成，结果已显示在工作区。",
            }
        )
    except Exception as exc:  # noqa: BLE001 - optimizer failures are shown in chat
        history.append(
            {"role": "assistant", "content": f"{JOB_LABELS[kind]}未完成：{exc}"}
        )
    st.rerun()


def run_pending(session, library):
    pending = st.session_state["design_job"]
    if pending["signature"] != session.model_bundle.get("signature"):
        raise ValueError("当前模型已变化，请重新提出计算任务。")
    options = {**pending["requested"], **calculation_patch(pending, read_edits("job"))}
    job = prepare_job(
        pending["kind"], options, session, prior_settings=pending["settings"]
    )
    if initial := pending.get("initial_model"):
        patch = model_patch(initial, read_edits("initial"), section_catalog(library))
        job["initial_model"] = prepare_draft(patch, initial, library)
    st.session_state.pop("design_job")
    try:
        if initial := job.get("initial_model"):
            if session.has_model():
                raise ValueError("当前模型已变化，请重新提出计算任务。")
            model = build_draft_model(initial, library)
            session.set_model_bundle(model.params, model, library)
            sync_model(initial)
            job["signature"] = session.model_bundle["signature"]
        return run_job_now(job, session)
    except Exception as exc:  # noqa: BLE001 - solver and optimizer failures are shown in the session
        return f"{JOB_LABELS[job['kind']]}未完成：{exc}"


def build_pending(session, library):
    draft = st.session_state["design_draft"]
    patch = model_patch(draft, read_edits("model"), section_catalog(library))
    draft = prepare_draft(patch, draft, library)
    with st.spinner("正在生成模型…"):
        model = build_draft_model(draft, library)
        session.set_model_bundle(model.params, model, library)
    sync_model(draft)
    st.session_state.pop("design_draft")
    show_tab(MODEL_TAB)
    return "模型已生成。可以继续用对话运行分析与优化。"


def save_api_key():
    st.session_state["user_deepseek_api_key"] = (
        st.session_state.get("api_key_input", "").strip().strip("\"'")
    )


def clear_api_key():
    st.session_state.pop("user_deepseek_api_key", None)
    st.session_state["api_key_input"] = ""


def render_api_key_config(user_key, server_key):
    with st.popover(":material/key:", help="配置 DeepSeek API Key"):
        st.markdown("**DeepSeek API Key**")
        if user_key:
            st.caption("当前使用您填写的密钥。")
        elif server_key:
            st.caption("当前使用服务端密钥，也可填入自己的密钥覆盖。")
        else:
            st.caption("未配置服务端密钥，请填入您的密钥以启用对话。")
        st.caption("仅保存在当前浏览器会话中，不会写入服务器或代码仓库。")
        st.session_state.setdefault("api_key_input", user_key)
        with st.form("api_key_form", border=False):
            st.text_input(
                "API Key",
                type="password",
                placeholder="sk-...",
                key="api_key_input",
                label_visibility="collapsed",
            )
            with st.container(horizontal=True, horizontal_alignment="distribute"):
                st.form_submit_button("保存", type="primary", on_click=save_api_key)
                st.form_submit_button(
                    "清除", on_click=clear_api_key, disabled=not user_key
                )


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
            intent = common_intent(question) or request_intent(history, context, key)
        match intent.get("action"):
            case "draft":
                source = (
                    default_ui_state() if intent.get("base") == "defaults" else base
                )
                patch = intent.get("patch", {})
                if (
                    source is base
                    and "design_draft" in st.session_state
                    and isinstance(patch, dict)
                ):
                    patch = {
                        **model_patch(
                            base, read_edits("model"), section_catalog(library)
                        ),
                        **patch,
                    }
                draft = prepare_draft(patch, source, library)
                st.session_state["design_draft"] = draft
                st.session_state.pop("design_job", None)
                st.session_state["parameter_revision"] = (
                    st.session_state.get("parameter_revision", 0) + 1
                )
                answer = "请核对右侧模型参数，确认后生成模型。"
                st.session_state["scroll_top_pending"] = True
                show_tab(MODEL_TAB)
            case "job":
                kind = intent.get("kind")
                options = intent.get("options", {})
                pending = st.session_state.get("design_job")
                if pending and pending["kind"] == kind and isinstance(options, dict):
                    options = {
                        **pending["requested"],
                        **calculation_patch(pending, read_edits("job")),
                        **options,
                    }
                job = prepare_job(kind, options, session)
                if not session.has_model():
                    source = pending.get("initial_model", base) if pending else base
                    edits = read_edits("initial") if pending else read_edits("model")
                    patch = model_patch(source, edits, section_catalog(library))
                    job["initial_model"] = prepare_draft(patch, source, library)
                    st.session_state["design_job"] = {**job, "requested": options}
                    st.session_state.pop("design_draft", None)
                    st.session_state["parameter_revision"] = (
                        st.session_state.get("parameter_revision", 0) + 1
                    )
                    st.session_state["scroll_top_pending"] = True
                    answer = "当前还没有模型，请在右侧确认模型参数后点击「确认运行」。"
                    show_tab(
                        ANALYSIS_TAB
                        if kind in ("static", "modal")
                        else GROUPING_TAB
                        if kind in ("discover", "grouped")
                        else MODEL_TAB,
                        kind if kind in RESULT_KEYS else None,
                    )
                else:
                    st.session_state.pop("design_draft", None)
                    st.session_state.pop("design_job", None)
                    show_tab(
                        ANALYSIS_TAB
                        if kind in ("static", "modal")
                        else GROUPING_TAB
                        if kind in ("discover", "grouped")
                        else MODEL_TAB,
                        kind if kind in RESULT_KEYS else None,
                    )
                    answer = run_job_now(job, session)
            case "confirm" if confirmed:
                answer = (
                    run_pending(session, library)
                    if "design_job" in st.session_state
                    else build_pending(session, library)
                )
            case "confirm":
                if "design_job" in st.session_state:
                    answer = "请在右侧「参数确认」栏核对参数后，点击「确认运行」按钮开始计算。"
                elif "design_draft" in st.session_state:
                    answer = "请在右侧「参数确认」栏核对参数后，点击「生成模型」按钮创建模型。"
                else:
                    answer = "当前没有待确认的模型或计算任务，请先描述你想做什么。"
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
                raise ValueError(UNRECOGNIZED_REQUEST)
    except ValidationError as exc:
        answer = f"{validation_message(exc)} 未改动模型，请调整后重试。"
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
server_key = api_key()
user_key = st.session_state.get("user_deepseek_api_key", "").strip()
key = user_key or server_key

with st.container(
    horizontal=True,
    horizontal_alignment="distribute",
    vertical_alignment="center",
):
    st.title("增压舱设计工作台", width="content")
    if st.button(":material/menu_book: 使用指南", key="open_guide_top", help="查看使用步骤与参数说明"):
        show_user_guide()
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
        key="chat_header",
        border=False,
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
    ):
        st.subheader("设计对话", width="content")
        with st.container(
            horizontal=True,
            vertical_alignment="center",
            width="content",
            gap="small",
        ):
            render_api_key_config(user_key, server_key)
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

    with st.container(height=PANEL_HEIGHT, border=True, key="conversation"):
        if not history and not question:
            st.markdown("**增压舱智能设计快速上手**")
            st.caption("1. 建模：描述舱体尺寸、开窗或截面，在右侧确认后生成模型。")
            st.caption("2. 分析：运行静力分析看位移/应力，或做模态分析看振型。")
            st.caption(
                "3. 优化：支持遗传算法（GA）迭代优化、强化学习（PPO）策略推荐和截面分组优化（默认有限元评估）。"
            )
            st.caption("4. 查看：在下方三个页签查看 3D 模型与云图，也可直接手动调参。")
            st.caption(
                "试试说：“建一个长 9.6 米、宽 3.7 米、高 3.3 米的舱体，前面第 2、4 跨开窗。” / "
                "“运行静力分析看一下位移，内压 30 kPa。” / “帮我优化一下结构。”"
            )
            if st.button(
                ":material/menu_book: 查看使用指南（步骤与关键参数）",
                key="open_guide_welcome",
            ):
                show_user_guide()
        for message in history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        if question:
            history.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            pending_job = st.session_state.get("design_job")
            stage = (
                "job_pending"
                if pending_job
                else "draft_pending"
                if draft
                else "analysis_done"
                if analysis_info
                else "model_ready"
                if model_info
                else "no_model"
            )
            context = {
                "workflow_stage": stage,
                "active_parameters": chat_parameters(defaults) if model_info else None,
                "draft_or_defaults": chat_parameters(base),
                "pending_draft": chat_parameters(draft) if draft else None,
                "pending_job": {
                    "kind": pending_job["kind"],
                    "settings": pending_job["settings"],
                }
                if pending_job
                else None,
                "system_defaults": chat_parameters(default_ui_state()),
                "default_eval_mode": "fea",
                "load_case_meanings": {
                    "service": "位移校核 / 使用组合（看位移、变形时选）",
                    "strength": "应力校核 / 强度组合（看应力、强度时选）",
                    "pressure": "仅内压 (PL)",
                    "dead": "仅恒载 / 自重 (DL)",
                    "live": "仅活载 (LL)",
                },
                "allowed_numeric_ranges": RANGES,
                "section_catalog": catalog,
                "model": model_info,
                "analysis": analysis_info,
                "optimization": optimization_info,
                "job_fields": FIELDS,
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
                        run_pending(session, library)
                        if action == "run_job"
                        else build_pending(session, library)
                    )
                except ValidationError as exc:
                    answer = validation_message(exc)
                except (ValueError, RuntimeError, KeyError, IndexError) as exc:
                    answer = f"未能完成操作：{exc}"
                history.append({"role": "assistant", "content": answer})
                st.markdown(answer)
        render_running_job(session, history)
    if not key:
        st.warning(
            "未配置 DeepSeek 密钥：请点击上方「设计对话」右侧的密钥图标填入 API Key 后使用对话；"
            "参数化建模、分析和优化仍可直接使用。"
        )

draft = st.session_state.get("design_draft")
pending_job = st.session_state.get("design_job")

with work_col:
    pending_parameters(draft, pending_job, catalog)

with st.container(key="results_workspace"):
    tab, optimizer = st.session_state.get("workspace_tab_selection", (MODEL_TAB, None))
    revision = st.session_state.get("workspace_tab_revision", 0)
    # Alternate slots so the frontend mounts a new tab list on a chat-directed switch.
    tab_slots = (st.empty(), st.empty())
    with tab_slots[revision % 2].container():
        model_tab, analysis_tab, grouping_tab = st.tabs(
            [MODEL_TAB, ANALYSIS_TAB, GROUPING_TAB], default=tab
        )
        with model_tab:
            render_parametric(session, optimizer)
        with analysis_tab:
            render_analysis(session)
        with grouping_tab:
            render_grouping(session)

st.chat_input(
    "描述模型、运行分析或优化、查询结果"
    if key
    else "请先点击「设计对话」右上角密钥图标配置 DeepSeek API Key",
    key="design_input",
    disabled=not key,
    max_chars=2000,
    on_submit=queue_message,
)

if st.session_state.pop("scroll_top_pending", False):
    components.html(
        """<script>
setTimeout(() => {
  const doc = window.parent.document;
  if (doc.activeElement && doc.activeElement.blur) doc.activeElement.blur();
  const scroller =
    doc.querySelector('[data-testid="stAppScrollToBottomContainer"]') ||
    doc.querySelector('[data-testid="stMain"]');
  if (scroller) scroller.scrollTo({top: 0, behavior: 'smooth'});
  else window.parent.scrollTo({top: 0, behavior: 'smooth'});
}, 150);
</script>""",
        height=0,
    )
