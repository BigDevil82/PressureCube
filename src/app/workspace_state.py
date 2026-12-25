"""Mirror shared workflow settings into the embedded page widgets."""

import streamlit as st

MODEL_TAB = "参数化模型"
ANALYSIS_TAB = "有限元模型"
GROUPING_TAB = "截面分组设计"

JOB_WIDGETS = {
    "ga": dict(
        zip(
            (
                "pressure_kpa",
                "mesh_size",
                "eval_mode",
                "pop_size",
                "generations",
                "n_jobs",
                "seed",
            ),
            (
                "opt_pressure_kpa",
                "opt_mesh_size",
                "opt_eval_mode",
                "opt_pop_size",
                "opt_generations",
                "opt_n_jobs",
                "opt_seed",
            ),
        )
    ),
    "recommend": dict(
        zip(
            ("pressure_kpa", "mesh_size", "eval_mode", "max_steps", "seed"),
            (
                "rl_pressure_kpa",
                "rl_fea_mesh_size",
                "rl_eval_mode",
                "rl_max_steps",
                "rl_seed",
            ),
        )
    ),
    "discover": {
        "pressure_kpa": "group_pressure_kpa",
        "n_samples": "group_samples",
        "discovery_jobs": "group_discovery_jobs",
        "discovery_seed": "group_discovery_seed",
    },
    "grouped": {
        "eval_mode": "group_eval_mode",
        "pop_size": "group_pop_size",
        "generations": "group_generations",
        "n_jobs": "group_ga_jobs",
        "seed": "group_ga_seed",
    },
}
GROUP_COUNTS = (
    "group_frame_count",
    "group_main_count",
    "group_secondary_count",
    "group_brace_count",
)


def show_tab(tab, optimizer=None):
    target = (tab, optimizer)
    if st.session_state.get("workspace_tab_selection") == target:
        return
    st.session_state["workspace_tab_selection"] = target
    # Streamlit 1.52 applies the default tab only when the tab list mounts.
    st.session_state["workspace_tab_revision"] = (
        st.session_state.get("workspace_tab_revision", 0) + 1
    )


def sync_model(draft):
    st.session_state.update(draft)
    for key in (
        "mesh_size",
        "pressure_pa",
        "analysis_type_select",
        "load_case",
        "num_modes",
        "group_pressure_kpa",
        "opt_pressure_kpa",
        "rl_pressure_kpa",
    ):
        st.session_state.pop(key, None)


def sync_job(job, analysis):
    kind, settings = job["kind"], job["settings"]
    if kind in ("static", "modal"):
        st.session_state.update(
            mesh_size=analysis.mesh_size,
            pressure_pa=analysis.pressure_pa,
            analysis_type_select=analysis.analysis_type,
            load_case=analysis.load_case,
            num_modes=analysis.num_modes,
        )
        show_tab(ANALYSIS_TAB)
        return
    if kind in ("discover", "grouped"):
        if not job["reuse_rules"]:
            st.session_state.update(zip(GROUP_COUNTS, settings["group_counts"]))
            st.session_state.update(
                {
                    widget: settings[key]
                    for key, widget in JOB_WIDGETS["discover"].items()
                }
            )
        if kind == "grouped":
            st.session_state["group_pressure_kpa"] = settings["pressure_kpa"]
        show_tab(GROUPING_TAB)
    else:
        show_tab(MODEL_TAB, kind)
    st.session_state.update(
        {widget: settings[key] for key, widget in JOB_WIDGETS[kind].items()}
    )
