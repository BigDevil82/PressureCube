"""Allowlisted conversational calculation commands and their parameters."""

from contextlib import redirect_stdout
from io import StringIO
import math

from jsonschema import validate

from src.analysis.workflows import STATIC_LOAD_CASES
from src.app import design_jobs as jobs
from src.app.design_chat import build_draft_model, prepare_draft
from src.app.parametric_helpers import hydrate_defaults

LOAD_CASES = dict(
    zip(("dead", "live", "pressure", "strength", "service"), STATIC_LOAD_CASES)
)
LABELS = {
    "static": "静力分析",
    "modal": "模态分析",
    "ga": "迭代优化",
    "recommend": "策略推荐",
    "discover": "离线分组",
    "grouped": "截面分组优化",
}
RESULT_KEYS = {
    "ga": "last_optimization_result",
    "recommend": "last_rl_optimization_result",
}
SETTING_LABELS = {
    "pressure_kpa": "内压 (kPa)",
    "mesh_size": "网格 (m)",
    "load_case": "荷载工况",
    "num_modes": "模态阶数",
    "eval_mode": "评估方式",
    "seed": "随机种子",
    "pop_size": "候选方案数",
    "generations": "优化轮次",
    "n_jobs": "优化进程数",
    "max_steps": "推荐步数",
    "n_samples": "代表模型数",
    "discovery_jobs": "分组进程数",
    "discovery_seed": "分组随机种子",
    "group_counts": "分组数（框架 / 主梁 / 次梁 / 支撑）",
}


def number(lo, hi, integer=False):
    return {"type": "integer" if integer else "number", "minimum": lo, "maximum": hi}


PRESSURE = {"pressure_kpa": number(0, 50)}
MESH = {"mesh_size": number(0.1, 1)}
SEED = {"seed": number(0, 999999, True)}
EVAL = {"eval_mode": {"enum": ["surrogate", "fea"]}}
GA = {
    "pop_size": number(8, 256, True),
    "generations": number(1, 100, True),
    "n_jobs": number(1, 32, True),
}
DISCOVERY = {
    "n_samples": number(2, 50, True),
    "discovery_jobs": number(1, 16, True),
    "discovery_seed": number(0, 999999, True),
    "group_counts": {
        "type": "array",
        "minItems": 4,
        "maxItems": 4,
        "items": number(1, 3, True),
    },
}
FIELDS = {
    "static": PRESSURE | MESH | {"load_case": {"enum": list(LOAD_CASES)}},
    "modal": MESH | {"num_modes": number(1, 10, True)},
    "ga": PRESSURE | MESH | EVAL | GA | SEED,
    "recommend": PRESSURE | MESH | EVAL | SEED | {"max_steps": number(1, 100, True)},
    "discover": PRESSURE | DISCOVERY,
    "grouped": PRESSURE | EVAL | GA | SEED | DISCOVERY,
}


def prepare_job(kind, options, session, *, prior_settings=None):
    if not isinstance(kind, str) or kind not in FIELDS:
        raise ValueError("未识别到支持的计算任务。")
    fields = FIELDS[kind]
    validate(
        options, {"type": "object", "additionalProperties": False, "properties": fields}
    )
    state = session.analysis
    defaults = {
        "pressure_kpa": state.pressure_pa / 1000,
        "mesh_size": state.mesh_size,
        "load_case": next(
            (k for k, v in LOAD_CASES.items() if v == state.load_case), "strength"
        ),
        "num_modes": state.num_modes,
        "eval_mode": "fea",
        "seed": 42,
        "pop_size": 32,
        "generations": 10,
        "n_jobs": 4,
        "max_steps": 30,
        "n_samples": 24,
        "discovery_jobs": 8,
        "discovery_seed": 42,
        "group_counts": [1, 2, 2, 2],
    }
    defaults.update(prior_settings or {})
    settings = {k: options.get(k, defaults[k]) for k in fields}
    for k, value in settings.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("运行参数必须为有限数值。")
        if fields[k].get("type") == "integer":
            settings[k] = int(value)
    if kind == "grouped" and settings["n_jobs"] > 16:
        raise ValueError("分组优化并行进程数不能超过 16。")
    validate(settings, {"type": "object", "properties": fields})
    grouping = session.grouping
    reuse = (
        kind == "grouped"
        and not (options.keys() & DISCOVERY.keys())
        and grouping.ruleset is not None
        and grouping.discovery_signature == session.model_bundle["signature"]
        and abs(grouping.discovery_pressure_pa - settings["pressure_kpa"] * 1000) < 1e-6
    )
    return {
        "kind": kind,
        "settings": settings,
        "reuse_rules": reuse,
        "signature": session.model_bundle.get("signature"),
    }


def execute_job(job, session):
    kind, options = job["kind"], dict(job["settings"])
    signature = session.model_bundle["signature"]
    if job["signature"] != signature:
        raise ValueError("当前模型已变化，请重新提出计算任务。")
    state = session.analysis
    pressure = options.pop("pressure_kpa", state.pressure_pa / 1000) * 1000
    if kind in ("static", "modal"):
        jobs.solve_analysis(
            state,
            session.model,
            modal=kind == "modal",
            mesh_size=options["mesh_size"],
            pressure_pa=round(pressure),
            load_case=LOAD_CASES.get(options.get("load_case"), state.load_case),
            num_modes=options.get("num_modes", state.num_modes),
        )
        return
    if kind == "ga":
        return jobs.run_ungrouped_ga(session.params, pressure_pa=pressure, **options)
    if kind == "recommend":
        return jobs.run_recommendation(session.model, pressure_pa=pressure, **options)
    grouping = session.grouping
    if job["reuse_rules"] and (
        grouping.ruleset is None
        or grouping.discovery_signature != signature
        or abs(grouping.discovery_pressure_pa - pressure) >= 1e-6
    ):
        raise ValueError("分组规则已变化，请重新提出计算任务。")
    rules = (
        grouping.ruleset
        if job["reuse_rules"]
        else jobs.discover_groups(
            session.model,
            pressure_pa=pressure,
            n_samples=options["n_samples"],
            n_jobs=options["discovery_jobs"],
            seed=options["discovery_seed"],
            group_counts=list(map(int, options["group_counts"])),
        )
    )
    result = (
        None
        if kind == "discover"
        else jobs.run_grouped(
            session.params,
            rules,
            pressure_pa=pressure,
            **{k: options[k] for k in (*GA, "eval_mode", "seed")},
        )
    )
    grouping.ruleset = rules
    grouping.discovery_signature = signature
    grouping.discovery_pressure_pa = pressure
    grouping.optimization_result = result


ASYNC_KINDS = ("ga", "recommend", "discover", "grouped")


def preload_optimization_job(kind):
    """Import lazy optimizer modules on the main thread before worker launch."""
    if kind == "ga":
        from src.optimization.finalization import finalize_ungrouped_design  # noqa: F401
        from src.optimization.parallel_ga import ParallelGAOptimizer  # noqa: F401
    elif kind == "recommend":
        from src.optimization.finalization import finalize_ungrouped_design  # noqa: F401
        from src.reinforcement.sb3.optimize import optimize_structure  # noqa: F401
    elif kind in ("discover", "grouped"):
        from src.structure.section_grouping.discovery import (  # noqa: F401
            SectionGroupingDiscoveryConfig,
            build_rules_from_random_topology_samples,
        )

        if kind == "grouped":
            from src.optimization.grouped_workflow import (  # noqa: F401
                validate_and_repair,
            )
            from src.optimization.parallel_ga import ParallelGAOptimizer  # noqa: F401


def run_optimization_job(job, params, model, existing_rules=None):
    """Run an optimization/grouping job purely from immutable inputs (thread-safe)."""
    kind, options = job["kind"], dict(job["settings"])
    pressure = options.pop("pressure_kpa") * 1000
    log = StringIO()
    with redirect_stdout(log):
        if kind == "ga":
            result = jobs.run_ungrouped_ga(params, pressure_pa=pressure, **options)
            return result, None, log.getvalue()[-12000:]
        if kind == "recommend":
            result = jobs.run_recommendation(model, pressure_pa=pressure, **options)
            return result, None, log.getvalue()[-12000:]
        rules = (
            existing_rules
            if job["reuse_rules"]
            else jobs.discover_groups(
                model,
                pressure_pa=pressure,
                n_samples=options["n_samples"],
                n_jobs=options["discovery_jobs"],
                seed=options["discovery_seed"],
                group_counts=list(map(int, options["group_counts"])),
            )
        )
        result = (
            None
            if kind == "discover"
            else jobs.run_grouped(
                params,
                rules,
                pressure_pa=pressure,
                **{k: options[k] for k in (*GA, "eval_mode", "seed")},
            )
        )
    return result, rules, log.getvalue()[-12000:]


def describe_job_settings(job):
    settings = job["settings"]
    parts = []
    if "pressure_kpa" in settings:
        parts.append(f"内压 {settings['pressure_kpa']:g} kPa")
    if "mesh_size" in settings:
        parts.append(f"网格 {settings['mesh_size']:g} m")
    if "load_case" in settings:
        parts.append(
            {
                "dead": "恒载",
                "live": "活载",
                "pressure": "仅内压",
                "strength": "应力校核",
                "service": "位移校核",
            }[settings["load_case"]]
        )
    if "num_modes" in settings:
        parts.append(f"前 {settings['num_modes']} 阶")
    if "eval_mode" in settings:
        parts.append("有限元评估" if settings["eval_mode"] == "fea" else "代理模型评估")
    if "generations" in settings:
        parts.append(f"{settings['generations']} 轮")
    if "max_steps" in settings:
        parts.append(f"{settings['max_steps']} 步")
    return "、".join(parts)


def optimization_model(session, result):
    draft = prepare_draft(
        jobs.optimized_parameters(result), hydrate_defaults(), session.section_library
    )
    return build_draft_model(draft, session.section_library)
