"""Export locally trimmed prisms and audit the saved BREP geometry."""

import csv
import json
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
from jsonschema.validators import validator_for

from src.integrations.webcad.client import WebCADClient, WebCADError
from src.integrations.webcad.exporter import write_json
from src.integrations.webcad.production import overlap_pairs, production_request


AUXILIARY_CLASSES = {"FacadeBoxNode", "ClippingBoxNode"}
IDENTITY = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]


def saved_nodes(document):
    return {
        n["properties"]["id"]: n
        for n in document["properties"]["nodes"]
        if n["classKey"] != "FolderNode"
    }


def _auxiliary_nodes(document):
    return {
        key: node
        for key, node in saved_nodes(document).items()
        if node["classKey"] in AUXILIARY_CLASSES
    }


def _audit_auxiliary_preservation(before, after):
    """Compare auxiliary geometry, not regenerated serialization cache IDs."""

    def content(document):
        registry = {
            r["key"]: r["brep"] for r in document["properties"].get("shapeRegistry", [])
        }

        def resolve(value):
            if isinstance(value, list):
                return [resolve(v) for v in value]
            if not isinstance(value, dict):
                return value
            if set(value) == {"$shapeRef"}:
                return {"brep": registry[value["$shapeRef"]]}
            return {k: resolve(v) for k, v in value.items() if k != "shapeReuseKey"}

        return resolve(_auxiliary_nodes(document))

    if content(before) != content(after):
        raise WebCADError("Existing facade/clipping auxiliary nodes were not preserved")
    return dict(preserved_auxiliaries=len(_auxiliary_nodes(before)))


def _verify_saved_document(plan, record, document):
    record["auxiliary_audit"] = _audit_auxiliary_preservation(
        record["before_document"], document
    )
    record["audit"] = audit_production_document(plan, document)
    record["contacts"] = audit_contacts(plan, document)
    record["has_backend_save"] = document["properties"].get("hasBackendSave")
    record["connection_review_required"] = bool(
        plan["summary"].get("corner_flange_contacts", 0)
    )
    record["geometry_accepted"] = True
    record["manufacturing_accepted"] = not record["connection_review_required"]
    record["status"] = "verified"


def audit_saved_export(plan, client, manifest_path, document_id):
    """Resume read-only verification; never recreate an already submitted batch."""
    path = Path(manifest_path)
    record = json.loads(path.read_text(encoding="utf-8"))
    if record["target"]["documentId"] != document_id or record[
        "request"
    ] != production_request(plan):
        raise WebCADError("Saved export target or request differs from the plan")
    client.authenticate()
    if client.select_session().get("documentId") != document_id:
        raise WebCADError("Saved export editor mismatch")
    record.setdefault("verification_history", []).append(
        {k: record[k] for k in ("status", "error", "last_stage") if k in record}
    )
    start = perf_counter()
    try:
        record.update(
            status="auditing", geometry_accepted=False, manufacturing_accepted=False
        )
        record["document"] = client.call_tool("cad.document.save")
        write_json(path, record)
        _verify_saved_document(plan, record, record["document"])
        record.pop("error", None)
        record.pop("last_stage", None)
        record["verification_seconds"] = perf_counter() - start
        record["verified_without_recreation"] = True
    except Exception as exc:
        record.update(
            status="interrupted", error=str(exc), manufacturing_accepted=False
        )
        raise
    finally:
        write_json(path, record)
    return record


def _audit_targets(plan, document):
    """Retained cutters are export targets, but never physical steel members."""
    nodes = saved_nodes(document)
    targets = [*plan["parts"], *plan.get("cutting_tools", [])]
    expected = {p["id"] for p in targets}
    actual = set(nodes) - set(_auxiliary_nodes(document))
    if len(expected) != len(targets) or actual != expected:
        raise WebCADError("Saved document IDs differ from the production plan")
    tool_ids = {p["id"] for p in plan.get("cutting_tools", [])}
    for key in expected:
        node = nodes[key]
        if node["classKey"] != "PrismNode":
            raise WebCADError(f"{key}: unexpected production node class")
        props = node["properties"]
        if props["transform"]["properties"]["array"] != IDENTITY:
            raise WebCADError("Production prisms must use identity transforms")
        if key in tool_ids and props.get("visible") is not False:
            raise WebCADError(f"{key}: cutting tools must remain hidden")
    return nodes


def write_production_files(plan, directory):
    directory = Path(directory)
    if (directory / "export_manifest.json").exists():
        raise WebCADError(
            "Export record exists: preserve its plan and BOM; use a new output directory"
        )
    write_json(directory / "plan.json", plan)
    write_json(directory / "request.json", production_request(plan))
    fields = [
        "id",
        "stock_id",
        "source_ids",
        "group_id",
        "section_name",
        "face",
        "length_mm",
        "start_mm",
        "end_mm",
        "offset_mm",
        "volume_mm3",
    ]
    with (directory / "cut_list.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        for part in plan["parts"]:
            writer.writerow(
                {
                    k: json.dumps(part[k]) if isinstance(part[k], list) else part[k]
                    for k in fields
                }
            )


def audit_production_document(plan, document):
    nodes = _audit_targets(plan, document)
    import gmsh

    registry = {r["key"]: r for r in document["properties"].get("shapeRegistry", [])}
    web = plan.get("config", {}).get("joint_policy") == "web"
    boolean_cuts = plan.get("config", {}).get("boolean_cuts", False) or web
    metrics = []
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        with tempfile.TemporaryDirectory(prefix="webcad-production-") as temporary:
            path = Path(temporary) / "part.brep"
            for part in plan["parts"]:
                node = nodes[part["id"]]
                props = node["properties"]
                path.write_text(
                    registry[props["shapeVis"]["$shapeRef"]]["brep"], encoding="utf-8"
                )
                gmsh.clear()
                entities = gmsh.model.occ.importShapes(str(path))
                solids = [e for e in entities if e[0] == 3]
                if len(solids) != 1:
                    raise WebCADError(
                        f"{part['id']}: expected one connected solid, got {len(solids)}"
                    )
                volume = gmsh.model.occ.getMass(*solids[0])
                bounds = list(gmsh.model.occ.getBoundingBox(*solids[0]))
                if boolean_cuts:
                    if volume > part["volume_mm3"] + 0.01:
                        raise WebCADError(
                            f"{part['id']}: boolean BREP volume exceeds the uncut solid"
                        )
                elif not np.isclose(volume, part["volume_mm3"], rtol=1e-6, atol=0.01):
                    raise WebCADError(
                        f"{part['id']}: BREP volume differs from the analytic profile"
                    )
                if boolean_cuts:
                    if np.any(
                        np.array(bounds[:3]) < np.array(part["bounds_mm"][:3]) - 0.002
                    ) or np.any(
                        np.array(bounds[3:]) > np.array(part["bounds_mm"][3:]) + 0.002
                    ):
                        raise WebCADError(
                            f"{part['id']}: boolean BREP exceeds its stock envelope"
                        )
                elif not np.allclose(bounds, part["bounds_mm"], rtol=0, atol=0.002):
                    raise WebCADError(
                        f"{part['id']}: BREP placement differs from the production plan"
                    )
                metrics.append(
                    {"id": part["id"], "volume_mm3": volume, "bounds_mm": bounds}
                )
    finally:
        gmsh.finalize()
    overlaps = overlap_pairs(metrics, tolerance=0 if web else 0.004)
    if boolean_cuts:
        overlaps = _boolean_intersections(overlaps, nodes, registry)
    if overlaps:
        raise WebCADError(f"Saved BREP envelopes overlap: {overlaps[:3]}")
    result = {
        "verified_parts": len(metrics),
        "verified_cutting_tools": len(plan.get("cutting_tools", [])),
        "overlap_pairs": 0,
        "all_single_solids": True,
        "max_bounds_error_mm": max(
            abs(a - b)
            for p, m in zip(plan["parts"], metrics)
            for a, b in zip(p["bounds_mm"], m["bounds_mm"])
        )
        if metrics
        else 0,
        "volume_mm3": sum(m["volume_mm3"] for m in metrics),
        "parts": metrics,
    }
    if web and plan.get("door_clearance"):
        result["door_clearance"] = _audit_door_clearance(plan, metrics)
    return result


def _audit_door_clearance(plan, metrics):
    door = plan["door_clearance"]
    actual = {p["id"]: p["bounds_mm"] for p in metrics}
    # Assembly door metadata refers to the extension's front (minimum-y) face.
    columns = [p for p in plan["parts"] if p["axis"] == 2]
    front = min(p["bounds_mm"][1] for p in columns)
    faces = []
    for name, index in (("left", 3), ("right", 0)):
        planned = door[f"{name}_clear_face_mm"]
        jambs = [
            p
            for p in columns
            if abs(p["bounds_mm"][1] - front) <= 0.002
            and abs(p["bounds_mm"][index] - planned) <= 0.002
        ]
        if not jambs:
            raise WebCADError(f"Door {name} jamb is missing from the production plan")
        values = [actual[p["id"]][index] for p in jambs]
        if any(abs(v - planned) > 0.002 for v in values):
            raise WebCADError(
                f"Actual door {name} jamb differs from its planned clear face"
            )
        faces.append(max(values) if name == "left" else min(values))
    width = faces[1] - faces[0]
    if width < door["clear_width_mm"] - 0.002:
        raise WebCADError("Actual door clearance is narrower than planned")
    return dict(
        left_clear_face_mm=faces[0], right_clear_face_mm=faces[1], clear_width_mm=width
    )


def _boolean_intersections(pairs, nodes, registry):
    """Overlapping envelopes are normal for coped joints; test actual steel."""
    import gmsh

    overlaps = []
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        with tempfile.TemporaryDirectory(prefix="webcad-boolean-") as td:
            path = Path(td) / "part.brep"
            for a, b in pairs:
                gmsh.clear()
                shapes = []
                for key in (a, b):
                    ref = nodes[key]["properties"]["shapeVis"]["$shapeRef"]
                    path.write_text(registry[ref]["brep"], encoding="utf-8")
                    shapes.append(
                        [e for e in gmsh.model.occ.importShapes(str(path)) if e[0] == 3]
                    )
                common, _ = gmsh.model.occ.intersect(*shapes)
                volume = sum(gmsh.model.occ.getMass(*e) for e in common if e[0] == 3)
                if volume > 0.01:
                    overlaps.append((a, b))
    finally:
        gmsh.finalize()
    return overlaps


def _audit_web_samples(plan, solids, occ):
    """Every web or folded-face patch must lie on both actual bodies."""
    checks, maximum = 0, 0.0
    for joint in plan.get("connections", []):
        if joint.get("mode", "web") not in ("web", "corner"):
            continue
        points = joint["sample_points_mm"]
        if len(points) != 5:
            raise WebCADError("Web joints require five planned face samples")
        for point in points:
            tag = occ.addPoint(*point)
            try:
                for key in (joint["member_id"], joint["host_id"]):
                    distance, *_ = occ.getDistance(0, tag, *solids[key])
                    if not np.isfinite(distance) or not 0 <= distance <= 0.002:
                        raise WebCADError(
                            f"{key}: planned web sample is not on the actual body ({distance} mm)"
                        )
                    maximum = max(maximum, distance)
                    checks += 1
            finally:
                occ.remove([(0, tag)])
    return dict(checked_body_samples=checks, max_distance_mm=maximum)


def _audit_frame_contacts(plan, solids, occ):
    """Graph connectivity alone does not prove a member reaches its frame."""
    checks = []
    for change in plan.get("frame_contact_adjustments", []):
        distance, *_ = occ.getDistance(
            *solids[change["part_id"]], *solids[change["frame_id"]]
        )
        if not np.isfinite(distance) or not 0 <= distance <= 0.002:
            raise WebCADError(
                f"{change['part_id']}: end does not contact its frame ({distance} mm)"
            )
        checks.append(dict(**change, distance_mm=distance))
    return checks


def audit_contacts(plan, document):
    """Verify actual solid-to-solid contact, not merely touching bounding boxes."""
    import gmsh

    nodes = saved_nodes(document)
    registry = {r["key"]: r for r in document["properties"]["shapeRegistry"]}
    parts = plan["parts"]
    low = np.array([p["bounds_mm"][:3] for p in parts])
    high = np.array([p["bounds_mm"][3:] for p in parts])
    neighbors = {p["id"]: set() for p in parts}
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    checks = 0
    samples = None
    frame_contacts = []
    try:
        with tempfile.TemporaryDirectory(prefix="webcad-contacts-") as temporary:
            path = Path(temporary) / "part.brep"
            solids = {}
            for part in parts:
                ref = nodes[part["id"]]["properties"]["shapeVis"]["$shapeRef"]
                path.write_text(registry[ref]["brep"], encoding="utf-8")
                bodies = [
                    e for e in gmsh.model.occ.importShapes(str(path)) if e[0] == 3
                ]
                if len(bodies) != 1:
                    raise WebCADError(
                        f"{part['id']}: expected one connected solid, got {len(bodies)}"
                    )
                solids[part["id"]] = bodies[0]
            if plan.get("config", {}).get("joint_policy") == "web":
                samples = _audit_web_samples(plan, solids, gmsh.model.occ)
            frame_contacts = _audit_frame_contacts(plan, solids, gmsh.model.occ)
            for i, part in enumerate(parts):
                depth = np.minimum(high[i], high[i + 1 :]) - np.maximum(
                    low[i], low[i + 1 :]
                )
                for relative in np.flatnonzero(np.all(depth >= -0.002, axis=1)):
                    other = parts[i + 1 + relative]
                    distance, *_ = gmsh.model.occ.getDistance(
                        *solids[part["id"]], *solids[other["id"]]
                    )
                    checks += 1
                    if distance < 0:
                        raise WebCADError(
                            "OpenCASCADE contact distance evaluation failed"
                        )
                    if distance <= 0.002:
                        neighbors[part["id"]].add(other["id"])
                        neighbors[other["id"]].add(part["id"])
    finally:
        gmsh.finalize()
    remaining = set(neighbors)
    components = []
    while remaining:
        pending = [remaining.pop()]
        size = 0
        while pending:
            node = pending.pop()
            size += 1
            new = neighbors[node] & remaining
            remaining -= new
            pending.extend(new)
        components.append(size)
    result = {
        "checked_pairs": checks,
        "contact_pairs": sum(map(len, neighbors.values())) // 2,
        "connected_components": sorted(components, reverse=True),
        "isolated_parts": [key for key, value in neighbors.items() if not value],
    }
    if samples is not None:
        result["web_samples"] = samples
    result["frame_contacts"] = frame_contacts
    if plan["config"]["gap_mm"] == 0 and len(components) != 1:
        raise WebCADError(f"Production assembly is disconnected: {result}")
    return result


def clear_known_tests(client, document_id, record_paths, output):
    """Delete only IDs in explicit test/export records, never a prefix wildcard."""
    output = Path(output)
    if output.exists():
        raise WebCADError("Cleanup record exists; inspect it before retrying")
    client.authenticate()
    if client.select_session().get("documentId") != document_id:
        raise WebCADError("Cleanup target document mismatch")
    known = set()
    for path in record_paths:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
        known.update(n["params"]["id"] for n in record["request"]["nodeList"])
    before = client.call_tool("cad.document.save")
    nodes = saved_nodes(before)
    if not set(nodes) <= known:
        raise WebCADError(
            "Document contains nodes outside the supplied records: no deletion performed"
        )
    record = {
        "document_id": document_id,
        "status": "deleting",
        "approved_ids": sorted(nodes),
        "deleted": [],
    }
    write_json(output, record)
    for node_id in sorted(nodes):
        client.call_tool("cad.node.delete", {"nodeId": node_id})
        record["deleted"].append(node_id)
        write_json(output, record)
    after = client.call_tool("cad.document.save")
    if saved_nodes(after):
        raise WebCADError("Saved document still contains nodes after test cleanup")
    record["status"] = "cleared"
    write_json(output, record)


def export_production_plan(
    plan,
    client: WebCADClient,
    manifest_path,
    document_id,
    on_progress=None,
    audit_geometry=True,
):
    path = Path(manifest_path)
    if path.exists():
        raise WebCADError(
            "Production manifest exists; never blindly retry a creation request"
        )
    request = production_request(plan)
    client.authenticate()
    target = client.select_session()
    if target.get("documentId") != document_id:
        raise WebCADError("Production target document mismatch")
    schema = client.describe_type("engine.prism")
    validator = validator_for(schema["createSchema"])(schema["createSchema"])
    for node in request["nodeList"]:
        # The batch pipeline handles params.id; prism's live createSchema omits it.
        validator.validate({k: v for k, v in node["params"].items() if k != "id"})
    before = client.call_tool("cad.document.save")
    auxiliaries = _auxiliary_nodes(before)
    if set(saved_nodes(before)) != set(auxiliaries):
        raise WebCADError(
            "Production import allows only existing facade/clipping auxiliaries"
        )
    expected = {p["id"] for p in [*plan["parts"], *plan.get("cutting_tools", [])]}
    if expected & set(auxiliaries):
        raise WebCADError("Production IDs conflict with existing auxiliary nodes")
    record = {
        "status": "in_flight",
        "manufacturing_accepted": False,
        "target": target,
        "request": request,
        "schema": schema,
        "summary": plan["summary"],
        "before_document": before,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, ensure_ascii=False, indent=2)
    start = perf_counter()
    try:
        record["response"] = client.call_tool("cad.node.create_batch", request)
        record["batch_seconds"] = perf_counter() - start
        record["status"] = "returned"
        write_json(path, record)
        result = record["response"]
        if (
            result.get("successCount") != len(expected)
            or result.get("failureCount") != 0
            or len(result.get("nodeIds", [])) != len(expected)
            or set(result["nodeIds"]) != expected
        ):
            raise WebCADError(
                "Production batch was not completely successful; inspect its response"
            )
        if on_progress:
            on_progress(len(expected), len(expected))
        record["document"] = client.call_tool("cad.document.save")
        record["status"] = "saved"
        write_json(path, record)
        if audit_geometry:
            _verify_saved_document(plan, record, record["document"])
        else:
            record["auxiliary_audit"] = _audit_auxiliary_preservation(
                before, record["document"]
            )
            _audit_targets(plan, record["document"])
            record.update(
                status="created_unverified",
                geometry_accepted=False,
                manufacturing_accepted=False,
                geometry_audit_skipped=True,
                has_backend_save=record["document"]["properties"].get("hasBackendSave"),
                connection_review_required=bool(
                    plan["summary"].get("corner_flange_contacts", 0)
                ),
            )
        record["total_seconds"] = perf_counter() - start
        write_json(path, record)
    except Exception as exc:
        record["manufacturing_accepted"] = False
        record["last_stage"] = record["status"]
        record["status"] = "interrupted"
        record["error"] = str(exc)
        write_json(path, record)
        raise
    return record
