from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from jsonschema import ValidationError

from src.integrations.webcad.client import UncertainCallError, WebCADError
from src.integrations.webcad.production_export import (
    IDENTITY,
    _audit_door_clearance,
    _audit_auxiliary_preservation,
    _audit_frame_contacts,
    _audit_targets,
    _audit_web_samples,
    audit_contacts,
    audit_saved_export,
    audit_production_document,
    export_production_plan,
    saved_nodes,
)
from src.integrations.webcad.production import production_request


MODULE = "src.integrations.webcad.production_export"


def part(key="member", x=0):
    corners = [[0, 0], [1, 0], [1, 1], [0, 1]]
    return dict(
        id=key,
        axis=0,
        start_mm=[x, 0, 0],
        length_mm=1,
        width_axis=[0, 1, 0],
        height_axis=[0, 0, 1],
        axis_vector=[1, 0, 0],
        profile={
            "loops": [
                [
                    dict(type="line", start=a, end=b)
                    for a, b in zip(corners, corners[1:] + corners[:1])
                ]
            ]
        },
        volume_mm3=1,
        bounds_mm=[x, 0, 0, x + 1, 1, 1],
    )


def plan():
    return dict(
        config=dict(joint_policy="web", gap_mm=0),
        summary={},
        parts=[part()],
        cutting_tools=[part("cutter", 10)],
        connections=[],
    )


def prism(key, **props):
    return dict(
        classKey="PrismNode",
        properties={
            "id": key,
            "transform": {"properties": {"array": IDENTITY.copy()}},
            "shapeVis": {"$shapeRef": key},
            **props,
        },
    )


def auxiliaries():
    return [
        dict(classKey=kind, properties=dict(id=key, visible=True))
        for kind, key in (
            ("FacadeBoxNode", "facade"),
            ("ClippingBoxNode", "clipping"),
            ("FolderNode", "folder"),
        )
    ]


def document():
    return {
        "properties": {
            "nodes": [
                prism("member"),
                prism("cutter", visible=False, isLock=True),
                *auxiliaries(),
            ]
        }
    }


class AuditTargetTests(unittest.TestCase):
    def test_auxiliary_cache_ids_can_change_only_when_geometry_and_properties_match(
        self,
    ):
        before = {
            "properties": {
                "nodes": [
                    dict(
                        classKey="ClippingBoxNode",
                        properties=dict(
                            id="clip",
                            visible=True,
                            shapeReuseKey="cache-old",
                            shapeVis={"$shapeRef": "old"},
                        ),
                    )
                ],
                "shapeRegistry": [
                    dict(key="old", brep="same geometry", shapeId="old-id", refCount=1)
                ],
            }
        }
        after = deepcopy(before)
        after["properties"]["nodes"][0]["properties"].update(
            shapeReuseKey="cache-new", shapeVis={"$shapeRef": "new"}
        )
        after["properties"]["shapeRegistry"][0].update(
            key="new", shapeId="new-id", refCount=2
        )
        self.assertEqual(
            _audit_auxiliary_preservation(before, after)["preserved_auxiliaries"], 1
        )
        changed = deepcopy(after)
        changed["properties"]["shapeRegistry"][0]["brep"] = "different geometry"
        with self.assertRaises(WebCADError):
            _audit_auxiliary_preservation(before, changed)
        after["properties"]["nodes"][0]["properties"]["visible"] = False
        with self.assertRaises(WebCADError):
            _audit_auxiliary_preservation(before, after)

    def test_auxiliaries_and_hidden_tools_are_retained_without_becoming_members(self):
        doc = document()
        original = deepcopy(doc)
        nodes = _audit_targets(plan(), doc)
        self.assertEqual(set(nodes), {"member", "cutter", "facade", "clipping"})
        self.assertEqual(doc, original)
        self.assertEqual(saved_nodes(doc), nodes)

    def test_missing_extra_duplicate_or_wrong_class_targets_fail(self):
        for change in ("missing", "extra", "class", "duplicate", "auxiliary_id"):
            with self.subTest(change=change):
                p, doc = plan(), document()
                nodes = doc["properties"]["nodes"]
                if change == "missing":
                    nodes.pop(1)
                elif change == "extra":
                    nodes.append(prism("unplanned"))
                elif change == "class":
                    nodes[0]["classKey"] = "BeamNode"
                elif change == "duplicate":
                    p["cutting_tools"][0]["id"] = "member"
                else:
                    nodes[1]["classKey"] = "ClippingBoxNode"
                with self.assertRaises(WebCADError):
                    _audit_targets(p, doc)

    def test_cutters_must_be_explicitly_hidden(self):
        for visible in (True, None, 0):
            with self.subTest(visible=visible):
                doc = document()
                doc["properties"]["nodes"][1]["properties"]["visible"] = visible
                with self.assertRaisesRegex(WebCADError, "hidden"):
                    _audit_targets(plan(), doc)

    def test_physical_and_tool_transforms_must_be_identity(self):
        for index in (0, 1):
            doc = document()
            doc["properties"]["nodes"][index]["properties"]["transform"]["properties"][
                "array"
            ][12] = 1
            with self.assertRaisesRegex(WebCADError, "identity"):
                _audit_targets(plan(), doc)

    def test_five_web_points_test_both_bodies_and_remove_temporary_points(self):
        p = plan()
        p["connections"] = [
            dict(
                member_id="member", host_id="host", sample_points_mm=[[1, 0.5, 0.5]] * 5
            )
        ]
        occ = Mock()
        occ.addPoint.side_effect = range(10, 15)
        occ.getDistance.return_value = (0.002,)
        result = _audit_web_samples(p, {"member": (3, 1), "host": (3, 2)}, occ)
        self.assertEqual(result["checked_body_samples"], 10)
        self.assertEqual(result["max_distance_mm"], 0.002)
        self.assertEqual(occ.remove.call_count, 5)
        self.assertEqual(occ.getDistance.call_args_list[0].args, (0, 10, 3, 1))
        self.assertEqual(occ.getDistance.call_args_list[1].args, (0, 10, 3, 2))
        for distance in (0.0021, -1, float("nan")):
            occ.reset_mock()
            occ.addPoint.side_effect = None
            occ.addPoint.return_value = 20
            occ.getDistance.return_value = (distance,)
            with self.assertRaisesRegex(WebCADError, "web sample"):
                _audit_web_samples(p, {"member": (3, 1)}, occ)
            occ.remove.assert_called_once_with([(0, 20)])
        p["connections"][0]["sample_points_mm"].pop()
        with self.assertRaisesRegex(WebCADError, "five"):
            _audit_web_samples(p, {}, occ)

    def test_door_faces_use_actual_jamb_bounds(self):
        p = dict(
            parts=[
                dict(id="left", axis=2, bounds_mm=[0, -5, 0, 1, -4, 3]),
                dict(id="right", axis=2, bounds_mm=[3, -5, 0, 4, -4, 3]),
            ],
            door_clearance=dict(
                left_clear_face_mm=1, right_clear_face_mm=3, clear_width_mm=2
            ),
        )
        metrics = deepcopy(p["parts"])
        self.assertEqual(_audit_door_clearance(p, metrics)["clear_width_mm"], 2)
        metrics[0]["bounds_mm"][3] += 0.01
        with self.assertRaisesRegex(WebCADError, "Actual door left jamb"):
            _audit_door_clearance(p, metrics)
        metrics = deepcopy(p["parts"])
        metrics[0]["bounds_mm"][3] += 0.0015
        metrics[1]["bounds_mm"][0] -= 0.0015
        with self.assertRaisesRegex(WebCADError, "narrower"):
            _audit_door_clearance(p, metrics)


class AssemblyExportTests(unittest.TestCase):
    def test_explicit_skip_does_not_run_geometry_checks_or_claim_acceptance(self):
        client = self.client()
        with (
            tempfile.TemporaryDirectory() as td,
            patch(f"{MODULE}.audit_production_document") as audit,
            patch(f"{MODULE}.audit_contacts") as contacts,
        ):
            result = export_production_plan(
                plan(), client, Path(td) / "manifest.json", "doc1", audit_geometry=False
            )
            audit.assert_not_called()
            contacts.assert_not_called()
            self.assertEqual(result["status"], "created_unverified")
            self.assertFalse(result["geometry_accepted"])
            self.assertFalse(result["manufacturing_accepted"])
            self.assertTrue(result["geometry_audit_skipped"])

    def test_audit_resume_does_not_create_or_delete_nodes_and_flags_flange_review(self):
        p = plan()
        p["summary"]["corner_flange_contacts"] = 29
        client = Mock()
        client.select_session.return_value = dict(documentId="doc1")
        client.call_tool.return_value = document()
        record = dict(
            status="interrupted",
            error="cache IDs changed",
            target=dict(documentId="doc1"),
            request=production_request(p),
            before_document={"properties": {"nodes": auxiliaries()}},
        )
        with (
            tempfile.TemporaryDirectory() as td,
            patch(
                f"{MODULE}.audit_production_document",
                return_value={"verified_parts": 1},
            ),
            patch(f"{MODULE}.audit_contacts", return_value={}),
        ):
            path = Path(td) / "manifest.json"
            path.write_text(json.dumps(record), encoding="utf-8")
            result = audit_saved_export(p, client, path, "doc1")
            self.assertEqual(result["status"], "verified")
            self.assertTrue(result["geometry_accepted"])
            self.assertFalse(result["manufacturing_accepted"])
            self.assertTrue(result["connection_review_required"])
            self.assertTrue(result["verified_without_recreation"])
            self.assertEqual(
                result["verification_history"][0]["error"], "cache IDs changed"
            )
            client.call_tool.assert_called_once_with("cad.document.save")

    def test_direct_frame_contact_cannot_be_replaced_by_graph_connectivity(self):
        p = dict(frame_contact_adjustments=[dict(part_id="member", frame_id="frame")])
        occ = Mock()
        solids = {"member": (3, 1), "frame": (3, 2)}
        occ.getDistance.return_value = (0.0,)
        self.assertEqual(len(_audit_frame_contacts(p, solids, occ)), 1)
        occ.getDistance.return_value = (50.0,)
        with self.assertRaisesRegex(WebCADError, "does not contact its frame"):
            _audit_frame_contacts(p, solids, occ)

    def client(self, after=None, response=None):
        client = Mock()
        client.select_session.return_value = dict(documentId="doc1")
        client.describe_type.return_value = {
            "createSchema": {
                "type": "object",
                "additionalProperties": True,
                "required": ["sketch", "lengthEnd"],
                "properties": {"id": False, "lengthEnd": {"type": "number"}},
            }
        }
        client.call_tool.side_effect = [
            {"properties": {"nodes": auxiliaries()}},
            response
            if response is not None
            else dict(successCount=2, failureCount=0, nodeIds=["cutter", "member"]),
            after if after is not None else document(),
        ]
        return client

    def test_export_counts_tools_in_response_but_not_physical_audit(self):
        client, progress = self.client(), Mock()
        with (
            tempfile.TemporaryDirectory() as td,
            patch(
                f"{MODULE}.audit_production_document",
                return_value={"verified_parts": 1},
            ) as audit,
            patch(
                f"{MODULE}.audit_contacts", return_value={"connected_components": [1]}
            ),
        ):
            path = Path(td) / "manifest.json"
            result = export_production_plan(plan(), client, path, "doc1", progress)
            self.assertTrue(result["manufacturing_accepted"])
            self.assertEqual(result["status"], "verified")
            self.assertTrue(json.loads(path.read_text())["manufacturing_accepted"])
            audit.assert_called_once_with(plan(), result["document"])
        request = client.call_tool.call_args_list[1].args[1]
        self.assertFalse(request["skipCutRelations"])
        self.assertEqual(request["nodeList"][1]["params"]["visible"], False)
        self.assertEqual(request["nodeList"][1]["params"]["isLock"], True)
        progress.assert_called_once_with(2, 2)
        self.assertEqual(
            [c.args[0] for c in client.call_tool.call_args_list],
            ["cad.document.save", "cad.node.create_batch", "cad.document.save"],
        )

    def test_envelope_export_also_preserves_auxiliary_nodes(self):
        p = plan()
        p["config"]["joint_policy"] = "envelope"
        p["cutting_tools"] = []
        after = document()
        after["properties"]["nodes"].pop(1)
        client = self.client(
            after, dict(successCount=1, failureCount=0, nodeIds=["member"])
        )
        with (
            tempfile.TemporaryDirectory() as td,
            patch(f"{MODULE}.audit_production_document", return_value={}),
            patch(f"{MODULE}.audit_contacts", return_value={}),
        ):
            result = export_production_plan(
                p, client, Path(td) / "manifest.json", "doc1"
            )
        self.assertTrue(result["manufacturing_accepted"])

    def test_live_schema_validates_common_fields_instead_of_stripping_them(self):
        client = self.client()
        schema = client.describe_type.return_value["createSchema"]
        schema["properties"]["visible"] = {"const": True}
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValidationError):
                export_production_plan(
                    plan(), client, Path(td) / "manifest.json", "doc1"
                )
        client.call_tool.assert_not_called()

    def test_unrelated_saved_geometry_is_rejected_before_creation(self):
        for kind in ("PrismNode", "BeamNode", "UnknownNode"):
            client = self.client()
            client.call_tool.side_effect = [
                {
                    "properties": {
                        "nodes": [dict(classKey=kind, properties=dict(id="existing"))]
                    }
                }
            ]
            with tempfile.TemporaryDirectory() as td:
                with self.assertRaisesRegex(WebCADError, "only existing"):
                    export_production_plan(
                        plan(), client, Path(td) / "manifest.json", "doc1"
                    )
                self.assertFalse((Path(td) / "manifest.json").exists())
            client.call_tool.assert_called_once_with("cad.document.save")

    def test_changed_or_removed_auxiliaries_fail_after_save(self):
        for change in ("changed", "removed", "added"):
            after = document()
            nodes = after["properties"]["nodes"]
            if change == "changed":
                nodes[2]["properties"]["visible"] = False
            elif change == "removed":
                nodes.pop(2)
            else:
                nodes.append(dict(classKey="FacadeBoxNode", properties=dict(id="new")))
            client = self.client(after)
            with tempfile.TemporaryDirectory() as td:
                path = Path(td) / "manifest.json"
                with self.assertRaisesRegex(WebCADError, "preserved"):
                    export_production_plan(plan(), client, path, "doc1")
                record = json.loads(path.read_text())
                self.assertFalse(record["manufacturing_accepted"])
                self.assertEqual(record["last_stage"], "saved")

    def test_incomplete_batch_or_audit_failure_never_accepts_manufacturing(self):
        for stage in ("response", "geometry", "contacts"):
            response = dict(successCount=1, failureCount=0, nodeIds=["member"])
            client = self.client(response=response if stage == "response" else None)
            with (
                tempfile.TemporaryDirectory() as td,
                patch(f"{MODULE}.audit_production_document", return_value={}) as audit,
                patch(f"{MODULE}.audit_contacts", return_value={}) as contacts,
            ):
                if stage == "geometry":
                    audit.side_effect = WebCADError("split solid")
                if stage == "contacts":
                    contacts.side_effect = WebCADError("missing web contact")
                path = Path(td) / "manifest.json"
                with self.assertRaises(WebCADError):
                    export_production_plan(plan(), client, path, "doc1")
                record = json.loads(path.read_text())
                self.assertFalse(record["manufacturing_accepted"])
                self.assertEqual(record["status"], "interrupted")

    def test_uncertain_creation_is_journalled_and_never_retried(self):
        client = self.client()
        client.call_tool.side_effect = [
            {"properties": {"nodes": auxiliaries()}},
            UncertainCallError("timeout"),
        ]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "manifest.json"
            with self.assertRaises(UncertainCallError):
                export_production_plan(plan(), client, path, "doc1")
            record = json.loads(path.read_text())
            self.assertFalse(record["manufacturing_accepted"])
            self.assertEqual(len(record["request"]["nodeList"]), 2)
            with self.assertRaisesRegex(WebCADError, "never blindly retry"):
                export_production_plan(plan(), client, path, "doc1")
        self.assertEqual(client.call_tool.call_count, 2)

    def test_exclusive_journal_creation_blocks_a_racing_export(self):
        client = self.client()
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "manifest.json"
            with patch(f"{MODULE}.Path.open", side_effect=FileExistsError) as opened:
                with self.assertRaises(FileExistsError):
                    export_production_plan(plan(), client, path, "doc1")
                opened.assert_called_once_with("x", encoding="utf-8")
        client.call_tool.assert_called_once_with("cad.document.save")


@unittest.skipUnless(importlib.util.find_spec("gmsh"), "Gmsh required for BREP audits")
class SavedGeometryTests(unittest.TestCase):
    def make_document(self, boxes, fuse=False):
        import gmsh

        doc = document()
        doc["properties"]["shapeRegistry"] = registry = []
        gmsh.initialize()
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            with tempfile.TemporaryDirectory() as td:
                path = Path(td) / "body.brep"
                for key, shapes in boxes.items():
                    gmsh.clear()
                    bodies = [(3, gmsh.model.occ.addBox(*box)) for box in shapes]
                    if fuse and len(bodies) > 1:
                        gmsh.model.occ.fuse(bodies[:1], bodies[1:])
                    gmsh.model.occ.synchronize()
                    gmsh.write(str(path))
                    registry.append(dict(key=key, brep=path.read_text()))
        finally:
            gmsh.finalize()
        return doc

    def test_tool_has_no_physical_brep_requirement_or_volume(self):
        p = plan()
        doc = self.make_document({"member": [(0, 0, 0, 1, 1, 1)]})
        result = audit_production_document(p, doc)
        self.assertEqual(result["verified_parts"], 1)
        self.assertEqual(result["verified_cutting_tools"], 1)
        self.assertAlmostEqual(result["volume_mm3"], 1)
        contacts = audit_contacts(p, doc)
        self.assertEqual(contacts["connected_components"], [1])

    def test_web_body_can_shrink_within_uncut_envelope(self):
        doc = self.make_document({"member": [(0, 0, 0, 0.5, 1, 1)]})
        result = audit_production_document(plan(), doc)
        self.assertAlmostEqual(result["volume_mm3"], 0.5)
        p = plan()
        p["config"]["joint_policy"] = "envelope"
        with self.assertRaisesRegex(WebCADError, "analytic profile"):
            audit_production_document(p, doc)

    def test_split_body_fails_before_intersection_or_samples(self):
        doc = self.make_document(
            {"member": [(0, 0, 0, 0.25, 1, 1), (0.75, 0, 0, 0.25, 1, 1)]}
        )
        with patch(f"{MODULE}._boolean_intersections") as intersect:
            with self.assertRaisesRegex(WebCADError, "one connected solid, got 2"):
                audit_production_document(plan(), doc)
            intersect.assert_not_called()
        with self.assertRaisesRegex(WebCADError, "one connected solid, got 2"):
            audit_contacts(plan(), doc)

    def test_oversized_or_outside_stock_body_fails(self):
        for box, message in (
            ((0, 0, 0, 2, 1, 1), "volume exceeds"),
            ((0.6, 0, 0, 0.5, 1, 1), "stock envelope"),
        ):
            with self.subTest(box=box):
                doc = self.make_document({"member": [box]})
                with self.assertRaisesRegex(WebCADError, message):
                    audit_production_document(plan(), doc)

    def joint_document(self, second_x=1):
        p = plan()
        p["parts"].append(part("host", 1))
        p["connections"] = [
            dict(
                member_id="member",
                host_id="host",
                mode="web",
                sample_points_mm=[
                    [1, y, z]
                    for y, z in (
                        (0.5, 0.5),
                        (0.25, 0.25),
                        (0.25, 0.75),
                        (0.75, 0.25),
                        (0.75, 0.75),
                    )
                ],
            )
        ]
        doc = self.make_document(
            {"member": [(0, 0, 0, 1, 1, 1)], "host": [(second_x, 0, 0, 1, 1, 1)]}
        )
        doc["properties"]["nodes"].append(prism("host"))
        return p, doc

    def test_samples_verify_actual_web_bodies_not_planned_bounds(self):
        p, doc = self.joint_document()
        audit_production_document(p, doc)
        result = audit_contacts(p, doc)
        self.assertEqual(result["web_samples"]["checked_body_samples"], 10)
        self.assertEqual(result["connected_components"], [2])
        p, doc = self.joint_document(1.01)
        with self.assertRaisesRegex(WebCADError, "planned web sample"):
            audit_contacts(p, doc)

    def test_touching_elsewhere_does_not_satisfy_web_patch(self):
        p, doc = self.joint_document()
        replacement = self.make_document({"host": [(1, 0, 0, 1, 0.1, 1)]})
        doc["properties"]["shapeRegistry"][1] = replacement["properties"][
            "shapeRegistry"
        ][0]
        with self.assertRaisesRegex(WebCADError, "planned web sample"):
            audit_contacts(p, doc)

    def test_actual_steel_intersections_are_rejected(self):
        p, doc = self.joint_document(0.5)
        p["parts"][1]["bounds_mm"] = [0.5, 0, 0, 1.5, 1, 1]
        with self.assertRaisesRegex(WebCADError, "overlap"):
            audit_production_document(p, doc)

    def test_coped_envelopes_may_overlap_without_steel_intersection(self):
        p = plan()
        p["parts"][0].update(bounds_mm=[0, 0, 0, 2, 2, 1], volume_mm3=4)
        host = part("host", 1)
        host["bounds_mm"] = [1, 1, 0, 2, 2, 1]
        p["parts"].append(host)
        doc = self.make_document(
            {
                "member": [(0, 0, 0, 2, 1, 1), (0, 0, 0, 1, 2, 1)],
                "host": [(1, 1, 0, 1, 1, 1)],
            },
            fuse=True,
        )
        doc["properties"]["nodes"].append(prism("host"))
        result = audit_production_document(p, doc)
        self.assertEqual(result["overlap_pairs"], 0)
        self.assertAlmostEqual(result["volume_mm3"], 4)


if __name__ == "__main__":
    unittest.main()
