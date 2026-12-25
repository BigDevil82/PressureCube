"""Shared calculation entry points for the manual and conversational UI."""

from pathlib import Path

from src.structure.enums import BeamType

DATA = Path(__file__).resolve().parents[1] / "data"
GROUP_MESH = 0.5
KINDS = (BeamType.FRAME, BeamType.MAIN, BeamType.SECONDARY, BeamType.BRACE)


def optimized_parameters(result):
    topology = result["topology"]
    sections = result["sections"]
    if isinstance(sections, dict):
        sections = [sections[f"{kind.name}-SG1"] for kind in KINDS]
    return {
        "beam_spacing": float(topology["main_beam_spacing"]),
        "support_beam_max_spacing": float(topology["support_beam_max_spacing"]),
        "add_brace": bool(topology["add_support_beam"]),
        **dict(
            zip(("frame_idx", "main_idx", "sec_idx", "brace_idx"), map(int, sections))
        ),
    }


def solve_analysis(
    state, model, *, mesh_size, pressure_pa, load_case, num_modes, modal
):
    from src.analysis.workflows import run_modal_workflow, run_static_workflow

    if modal:
        mesh, modes = run_modal_workflow(model, mesh_size, num_modes)
        results, stats, case = None, None, ""
        settings = {"mesh_size_m": mesh_size, "num_modes": num_modes}
    else:
        mesh, results, stats, case = run_static_workflow(
            model, mesh_size, load_case, pressure_pa
        )
        modes = None
        settings = {
            "mesh_size_m": mesh_size,
            "pressure_pa": pressure_pa,
            "load_case": load_case,
        }
    state.mesh_size, state.pressure_pa = mesh_size, pressure_pa
    state.load_case, state.num_modes = load_case, num_modes
    state.analysis_type = "模态分析" if modal else "静力分析"
    state.meshed_model, state.modal_results = mesh, modes
    state.analysis_results, state.analysis_stats, state.case_name = results, stats, case
    state.result_settings, state.analysis_done = settings, True


def geometry(params):
    return {"L": params.length, "W": params.width, "H": params.height}


def current_sections(model):
    groups = model.section_assignment.groups.values()
    return [
        next(g.section_index for g in groups if g.beam_type.name == kind.name)
        for kind in KINDS
    ]


def run_ga(
    params,
    pressure_pa,
    mesh_size,
    eval_mode,
    pop_size,
    generations,
    n_jobs,
    seed,
    rules=None,
):
    from src.optimization.parallel_ga import ParallelGAOptimizer

    asset = DATA / (
        "engineering_group_model.pkl" if rules is not None else "engineering_model.pkl"
    )
    if eval_mode == "surrogate" and not asset.exists():
        raise FileNotFoundError(f"未找到代理模型：{asset.name}")
    optimizer = ParallelGAOptimizer(
        pop_size=pop_size,
        n_generations=generations,
        n_jobs=n_jobs,
        seed=seed,
        eval_mode=eval_mode,
        surrogate_path=str(asset) if eval_mode == "surrogate" else None,
        layout_strategy=params.layout_strategy,
        section_group_rules=rules,
        base_params=params,
        mesh_size=mesh_size,
    )
    return optimizer.optimize(
        {**geometry(params), "pressure": pressure_pa}, verbose=True
    )


def run_ungrouped_ga(params, *, pressure_pa, mesh_size, **options):
    from src.optimization.finalization import finalize_ungrouped_design

    result = run_ga(params, pressure_pa, mesh_size, **options)
    final = finalize_ungrouped_design(
        params=params,
        pressure=pressure_pa,
        mesh_size=mesh_size,
        topology=result.optimal_topology,
        sections=[
            result.optimal_section_indices_by_group[f"{kind.name}-SG1"]
            for kind in KINDS
        ],
    )
    return {
        "pressure_pa": pressure_pa,
        "initial_mass": result.initial_mass,
        "optimal_mass": final["mass"],
        "mass_reduction_pct": (result.initial_mass - final["mass"])
        / result.initial_mass
        * 100,
        "u_sigma": final["u_sigma"],
        "u_delta": final["u_delta"],
        "is_feasible": final["feasible"],
        "topology": final["topology"],
        "sections": dict(zip((f"{k.name}-SG1" for k in KINDS), final["sections"])),
        "n_evaluations": result.n_evaluations,
        "time_seconds": result.time_seconds,
    }


def run_recommendation(model, *, pressure_pa, mesh_size, eval_mode, max_steps, seed):
    from src.optimization.finalization import finalize_ungrouped_design
    from src.reinforcement.sb3.optimize import optimize_structure

    params = model.params
    ppo, surrogate = DATA / "ppo_engineer.zip", DATA / "engineering_model.pkl"
    for asset in [ppo, *([surrogate] if eval_mode == "surrogate" else [])]:
        if not asset.exists():
            raise FileNotFoundError(f"未找到模型：{asset.name}")
    result = optimize_structure(
        **geometry(params),
        model_path=str(ppo),
        pressure=pressure_pa,
        init_sections=current_sections(model),
        init_topology={
            k: getattr(params, k)
            for k in (
                "main_beam_spacing",
                "support_beam_max_spacing",
                "add_support_beam",
            )
        },
        eval_mode=eval_mode,
        surrogate_path=str(surrogate) if eval_mode == "surrogate" else None,
        layout_strategy=params.layout_strategy,
        max_steps=max_steps,
        mesh_size=mesh_size,
        seed=seed,
        deterministic=True,
        base_params=params,
        verbose=True,
    )
    final = finalize_ungrouped_design(
        params=params,
        pressure=pressure_pa,
        mesh_size=mesh_size,
        topology=result.topology,
        sections=result.sections,
    )
    return {
        "pressure_pa": pressure_pa,
        "eval_mass": result.mass,
        "eval_u_sigma": result.u_sigma,
        "eval_u_delta": result.u_delta,
        "eval_feasible": result.feasible,
        "eval_mode": eval_mode,
        "fea_mass": final["mass"],
        "fea_u_sigma": final["u_sigma"],
        "fea_u_delta": final["u_delta"],
        "fea_feasible": final["feasible"],
        "sections": final["sections"],
        "topology": final["topology"],
        "steps": result.steps,
        "selected_step": getattr(result, "selected_step", result.steps),
    }


def discover_groups(model, *, pressure_pa, n_samples, n_jobs, seed, group_counts):
    from src.structure.section_grouping.discovery import (
        SectionGroupingDiscoveryConfig,
        build_rules_from_random_topology_samples,
    )

    params = model.params
    return build_rules_from_random_topology_samples(
        geometry=geometry(params),
        pressure=pressure_pa,
        sections=current_sections(model),
        layout_strategy=params.layout_strategy,
        discovery_config=SectionGroupingDiscoveryConfig(
            n_groups_by_type=dict(zip(KINDS, group_counts))
        ),
        n_samples=n_samples,
        seed=seed,
        mesh_size=GROUP_MESH,
        n_jobs=n_jobs,
        base_params=params,
    )


def run_grouped(params, rules, *, pressure_pa, **options):
    from src.optimization.grouped_workflow import validate_and_repair

    result = run_ga(params, pressure_pa, GROUP_MESH, rules=rules, **options)
    return validate_and_repair(result, rules, params, pressure_pa, GROUP_MESH)
