"""Build a local manufacturing-geometry plan and explicitly import it into WebCAD."""

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.export_geometry import build_default_engineering_model
from scripts.webcad import load_env
from scripts.webcad_cases import CASES, build_case
from src.integrations.webcad import WebCADClient, WebCADConfig
from src.integrations.webcad.production import (
    ProductionConfig,
    build_production_plan,
    namespace_plan,
)
from src.integrations.webcad.production_export import (
    audit_saved_export,
    clear_known_tests,
    export_production_plan,
    write_production_files,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-create", action="store_true")
    parser.add_argument(
        "--skip-geometry-audit",
        action="store_true",
        help="Explicitly skip detailed BREP verification; mark created model unverified",
    )
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Verify an existing export without creating or deleting nodes",
    )
    parser.add_argument("--case", choices=["A", "B", "C"])
    parser.add_argument(
        "--plan",
        type=Path,
        help="Use a reviewed production plan from the actual optimized model",
    )
    parser.add_argument("--gap-mm", type=float, default=0)
    parser.add_argument("--end-ring-threshold-mm", type=float, default=500)
    parser.add_argument("--boolean-cuts", action="store_true")
    parser.add_argument("--joint-policy", choices=["web", "envelope"], default="web")
    parser.add_argument("--omit-edge-supports", action="store_true")
    parser.add_argument(
        "--edge-clearance-mm",
        type=float,
        default=150,
        help="Minimum section-edge clearance to parallel outer frames on every face; 0 disables omission",
    )
    parser.add_argument(
        "--replace-model",
        action="store_true",
        help="Remove physical nodes in the explicit target editor before creation",
    )
    parser.add_argument(
        "--local-audit",
        action="store_true",
        help="Verify exact prism/cutter BREP offline before any remote edits",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "results/webcad/production"
    )
    parser.add_argument("--document-id")
    parser.add_argument("--ca-bundle", type=Path)
    parser.add_argument(
        "--clear-test-record", "--clear-record", type=Path, action="append", default=[]
    )
    args = parser.parse_args()
    if args.audit_only and (
        not args.plan
        or args.case
        or args.confirm_create
        or args.replace_model
        or args.clear_test_record
        or args.local_audit
        or args.skip_geometry_audit
    ):
        parser.error(
            "--audit-only requires --plan and cannot be combined with creation/deletion flags"
        )
    if args.case and args.plan:
        parser.error("Use --case or --plan, not both")
    model = (
        None
        if args.plan
        else (build_case(args.case) if args.case else build_default_engineering_model())
    )
    plan = (
        json.loads(args.plan.read_text(encoding="utf-8"))
        if args.plan
        else build_production_plan(
            model,
            ProductionConfig(
                gap_mm=args.gap_mm,
                end_ring_threshold_mm=args.end_ring_threshold_mm,
                boolean_cuts=args.boolean_cuts,
                joint_policy=args.joint_policy,
                edge_clearance_mm=args.edge_clearance_mm,
                omit_edge_supports=bool(
                    args.omit_edge_supports
                    or (args.case and CASES[args.case].get("omit_edge_supports", False))
                ),
            ),
        )
    )
    if args.case:
        plan["case"] = args.case
        plan["layout_parameters"] = asdict(model.params)
        prefix = f"case-{args.case.lower()}-{uuid4().hex[:12]}-"
        namespace_plan(plan, prefix)
    if not args.audit_only:
        write_production_files(plan, args.output_dir)
    print(json.dumps(plan["summary"], ensure_ascii=False, indent=2), flush=True)
    if args.local_audit:
        from src.integrations.webcad.assembly_geometry import audit_local_assembly
        from src.integrations.webcad.exporter import write_json

        if plan["config"].get("joint_policy") != "web":
            parser.error("--local-audit currently requires the web joint policy")
        audit = audit_local_assembly(plan, on_progress=lambda s: print(s, flush=True))
        write_json(args.output_dir / "local_audit.json", audit)
        print(json.dumps(audit, ensure_ascii=False), flush=True)
    if not args.confirm_create and not args.audit_only:
        print("Offline plan only; no platform changes")
        return
    if not args.document_id or not args.ca_bundle:
        parser.error("Creation requires --document-id and --ca-bundle")
    if args.replace_model and (args.output_dir / "replacement.json").exists():
        parser.error("Replacement already attempted; inspect the existing journal")
    load_env(ROOT / ".env.local")
    os.environ.setdefault("WEBCAD_BASE_URL", "https://124.223.165.124:4006")
    config = WebCADConfig.from_env()
    config.verify_tls = str(args.ca_bundle.resolve())
    config.timeout = 600
    client = WebCADClient(config)
    try:
        if args.replace_model:
            replace_model(
                client, args.document_id, args.output_dir / "replacement.json"
            )
        if args.clear_test_record:
            clear_known_tests(
                client,
                args.document_id,
                args.clear_test_record,
                args.output_dir / "test_cleanup.json",
            )
            print("Recorded nodes removed; actual saved document is empty", flush=True)
        manifest = args.output_dir / "export_manifest.json"
        if args.audit_only:
            result = audit_saved_export(plan, client, manifest, args.document_id)
        else:
            result = export_production_plan(
                plan,
                client,
                manifest,
                args.document_id,
                on_progress=lambda n, total: print(
                    f"Created {n}/{total}; "
                    + (
                        "saving model..."
                        if args.skip_geometry_audit
                        else "auditing saved BREP..."
                    ),
                    flush=True,
                ),
                audit_geometry=not args.skip_geometry_audit,
            )
        print(
            json.dumps(
                {
                    k: result[k]
                    for k in [
                        "status",
                        "batch_seconds",
                        "total_seconds",
                        "has_backend_save",
                        "verification_seconds",
                    ]
                    if k in result
                }
            ),
            flush=True,
        )
        if result.get("geometry_audit_skipped"):
            print(
                f"Created {len(plan['parts'])} members; detailed geometry audit skipped",
                flush=True,
            )
        else:
            print(
                f"Verified {result['audit']['verified_parts']} single-solid parts; no steel overlaps",
                flush=True,
            )
    finally:
        client.close()


def replace_model(client, document_id, path):
    """Replace only physical nodes of the explicitly selected disposable model."""
    from src.integrations.webcad.exporter import write_json
    from src.integrations.webcad.production_export import saved_nodes

    if path.exists():
        raise ValueError("Replacement already attempted; inspect the existing journal")
    client.authenticate()
    sessions = [s for s in client.sessions() if s.get("documentId") == document_id]
    if len(sessions) != 1:
        raise ValueError("Open exactly one editor for the requested target document")
    client.config.session_id = sessions[0]["id"]
    before = client.call_tool("cad.document.save")
    nodes = saved_nodes(before)
    auxiliary = {
        k
        for k, n in nodes.items()
        if n["classKey"] in ("FacadeBoxNode", "ClippingBoxNode")
    }
    targets = set(nodes) - auxiliary
    write_json(path.parent / "before_replacement.json", before)
    record = dict(
        target=sessions[0],
        target_ids=sorted(targets),
        preserved_auxiliary_ids=sorted(auxiliary),
        deleted=[],
        status="deleting",
    )
    write_json(path, record)
    for node_id in sorted(targets):
        client.call_tool("cad.node.delete", {"nodeId": node_id})
        record["deleted"].append(node_id)
        write_json(path, record)
    after = client.call_tool("cad.document.save")
    remaining = set(saved_nodes(after))
    if remaining != auxiliary:
        raise ValueError("Replacement deletion verification failed; do not create")
    record.update(status="cleared", after_document=after)
    write_json(path, record)
    print(
        f"Removed {len(targets)} old physical nodes; kept {len(auxiliary)} auxiliaries",
        flush=True,
    )


if __name__ == "__main__":
    main()
