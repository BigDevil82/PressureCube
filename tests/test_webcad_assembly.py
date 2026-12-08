import copy
import importlib.util
import unittest

from scripts.webcad_cases import build_case
from src.integrations.webcad.assembly import web_geometry
from src.integrations.webcad.production import (
    ProductionConfig,
    build_production_plan,
    namespace_plan,
    production_request,
)


class AssemblyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plans = {
            name: build_production_plan(
                build_case(name),
                ProductionConfig(joint_policy="web", omit_edge_supports=name == "C"),
            )
            for name in "ABC"
        }

    def test_all_cases_have_continuous_columns_and_recessed_corner_horizontals(self):
        for plan in self.plans.values():
            lookup = {p["id"]: p for p in plan["parts"]}
            for stock in plan["stocks"]:
                if stock["original_start_mm"][2] != stock["original_end_mm"][2]:
                    self.assertEqual(len(stock["part_ids"]), 1)
            corners = [
                p for p in plan["parts"] if p["beam_type"] == "FRAME" and p["axis"] == 2
            ]
            self.assertTrue(corners)
            for part in corners:
                self.assertEqual(part["bounds_mm"][2], 0)
                self.assertEqual(part["bounds_mm"][5], 3300)
            for stock in plan["stocks"]:
                for joint in stock["joints"]:
                    member = lookup[stock["part_ids"][0]]
                    host = lookup[joint["host_id"]]
                    self.assertFalse(
                        member["axis"] == 2
                        and host["axis"] != 2
                        and member["beam_type"] != "FRAME"
                        and host["beam_type"] != "FRAME"
                    )

    def test_web_end_planes_and_positive_contact_patches_cover_all_faces(self):
        for plan in self.plans.values():
            lookup = {p["id"]: p for p in plan["parts"]}
            faces = set()
            for joint in plan["connections"]:
                if joint["mode"] != "web":
                    continue
                member, host = lookup[joint["member_id"]], lookup[joint["host_id"]]
                web = web_geometry(host)
                expected = (
                    web["web_high"] if joint["end"] == "start" else web["web_low"]
                )
                self.assertAlmostEqual(joint["contact_plane_mm"], expected)
                self.assertGreater(joint["flat_web_patch_mm2"], 0)
                self.assertEqual(len(joint["sample_points_mm"]), 5)
                faces.add(member["face"])
            self.assertEqual(faces, {"top", "bottom", "front", "back", "left", "right"})

    def test_copes_are_one_way_hidden_tools_not_other_structural_members(self):
        for plan in self.plans.values():
            tools = {p["id"] for p in plan["cutting_tools"]}
            for part in plan["parts"]:
                self.assertTrue(set(part.get("cut_ids_a", [])) <= tools)
            request = production_request(plan)
            self.assertFalse(request["skipCutRelations"])
            for node in request["nodeList"]:
                if node["params"]["id"] in tools:
                    self.assertIs(node["params"]["visible"], False)
                    self.assertIs(node["params"]["isLock"], True)

    def test_clear_door_is_fixed_without_moving_roof_lines(self):
        for plan in self.plans.values():
            door = plan["door_clearance"]
            self.assertEqual(door["clear_width_mm"], 910)
            self.assertEqual(
                door["right_clear_face_mm"] - door["left_clear_face_mm"], 910
            )
            self.assertTrue(door["roof_grid_unchanged"])
            self.assertEqual(door["placed_jamb_x_mm"], 2565)

    def test_c_remembers_the_requested_edge_row_omission(self):
        plan = self.plans["C"]
        for part in plan["parts"]:
            if part["axis"] == 1 and part["face"] in ("top", "bottom"):
                x = round((part["bounds_mm"][0] + part["bounds_mm"][3]) / 2, 3)
                self.assertNotIn(x, (325, 3375))
        self.assertEqual(len(plan["omitted_stocks"]), 7)

    def test_namespace_updates_all_joint_and_tool_references(self):
        plan = copy.deepcopy(self.plans["A"])
        namespace_plan(plan, "run-")
        ids = {p["id"] for p in plan["parts"] + plan["cutting_tools"]}
        for part in plan["parts"]:
            self.assertTrue(set(part.get("cut_ids_a", [])) <= ids)
        for joint in plan["connections"]:
            self.assertIn(joint["host_id"], ids)
            self.assertIn(joint["member_id"], ids)
        self.assertTrue(all(key.startswith("run-") for key in ids))
        for change in plan["frame_contact_adjustments"]:
            self.assertIn(change["part_id"], ids)
            self.assertIn(change["frame_id"], ids)

    def test_a_roof_and_floor_end_braces_reach_the_frame_not_the_wall_brace(self):
        plan = self.plans["A"]
        end = [
            p
            for p in plan["parts"]
            if p["beam_type"] == "BRACE"
            and p["face"] in ("top", "bottom")
            and p["axis"] == 1
            and p["end_mm"][1] > 8000
        ]
        self.assertEqual(len(end), 12)
        for part in end:
            self.assertEqual(part["end_mm"][1], 8350)
            self.assertTrue(
                any(
                    j["member_id"] == part["id"] and j["mode"] == "corner"
                    for j in plan["connections"]
                )
            )
        self.assertEqual(plan["summary"]["restored_frame_ends"], 35)
        self.assertEqual(plan["summary"]["corner_flange_contacts"], 0)

    @unittest.skipUnless(importlib.util.find_spec("gmsh"), "gmsh is optional")
    def test_folded_face_copes_have_no_overlap_or_detached_flanges(self):
        from src.integrations.webcad.assembly_geometry import audit_local_assembly

        for name, plan in self.plans.items():
            lookup = {p["id"]: p for p in plan["parts"]}
            # Exercise both ends of every face, including the extension corners.
            for joint in (j for j in plan["connections"] if j["mode"] == "corner"):
                sample = dict(plan)
                sample["parts"] = [lookup[joint[k]] for k in ("member_id", "host_id")]
                sample["connections"] = [joint]
                needed = {k for p in sample["parts"] for k in p.get("cut_ids_a", [])}
                sample["cutting_tools"] = [
                    p for p in plan["cutting_tools"] if p["id"] in needed
                ]
                with self.subTest(
                    case=name, member=joint["member_id"], end=joint["end"]
                ):
                    result = audit_local_assembly(sample)
                    self.assertTrue(result["single_solids"])
                    self.assertEqual(result["overlap_pairs"], 0)

    @unittest.skipUnless(importlib.util.find_spec("gmsh"), "gmsh is optional")
    def test_exact_hollow_section_and_open_end_cope_geometry(self):
        from src.integrations.webcad.assembly_geometry import audit_local_assembly

        plan = self.plans["A"]
        lookup = {p["id"]: p for p in plan["parts"]}
        for family in ("h", "channel", "box"):
            sample = copy.deepcopy(plan)
            if family == "box":
                sample["parts"] = [
                    next(p for p in plan["parts"] if p["family"] == "box")
                ]
                sample["connections"] = []
            else:
                joint = next(
                    j
                    for j in plan["connections"]
                    if lookup[j["member_id"]]["family"] == family
                )
                sample["parts"] = [lookup[joint[k]] for k in ("member_id", "host_id")]
                sample["connections"] = [joint]
            tools = {k for p in sample["parts"] for k in p.get("cut_ids_a", [])}
            sample["cutting_tools"] = [
                p for p in plan["cutting_tools"] if p["id"] in tools
            ]
            result = audit_local_assembly(sample)
            self.assertTrue(result["single_solids"])
            self.assertEqual(result["overlap_pairs"], 0)
            self.assertLessEqual(
                result["steel_mass_kg"],
                sum(p["volume_mm3"] for p in sample["parts"]) * 7850e-9 + 0.001,
            )


if __name__ == "__main__":
    unittest.main()
