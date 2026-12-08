import unittest

from scripts.webcad_cases import build_case
from src.integrations.webcad.assembly import near_edge_members
from src.integrations.webcad.production import ProductionConfig, build_production_plan


def member(key, lo, hi, kind="SECONDARY", axis=1, face="top"):
    return dict(
        id=key,
        beam_type=kind,
        axis=axis,
        face=face,
        bounds_mm=[lo, 0, 3150, hi, 1000, 3300],
    )


class EdgeClearanceTests(unittest.TestCase):
    def test_section_edges_not_centerlines_define_the_clearance(self):
        frame = member("edge", 0, 150, "FRAME")
        narrow = member("narrow", 225, 275)
        wide = member("wide", 200, 300)
        # Same centreline: the narrower section exactly meets the threshold.
        close = near_edge_members([frame, narrow, wide], 3700, 75)
        self.assertEqual([p["id"] for p in close], ["wide"])
        self.assertEqual(close[0]["clear_gap_mm"], 50)

    def test_frame_interior_rows_transversals_and_wall_members_are_not_removed(self):
        parts = [
            member("edge", 0, 150, "FRAME"),
            member("inner-frame", 1850, 2000, "FRAME"),
            member("center", 1825, 1875),
            member("wall", 155, 205, face="front"),
            member("cross", 155, 205, axis=0),
        ]
        self.assertEqual(near_edge_members(parts, 3700, 100), [])

    def test_zero_disables_and_negative_is_rejected(self):
        parts = [member("edge", 0, 150, "FRAME"), member("overlap", 125, 175)]
        self.assertEqual(near_edge_members(parts, 3700, 0), [])
        self.assertEqual(near_edge_members(parts, 3700, 1)[0]["clear_gap_mm"], -25)
        with self.assertRaises(ValueError):
            near_edge_members(parts, 3700, -1)

    def test_b_default_omits_four_rows_and_zero_restores_them(self):
        model = build_case("B")
        plan = build_production_plan(model, ProductionConfig(joint_policy="web"))
        close = [
            p
            for p in plan["omitted_stocks"]
            if p["reason"] == "section_edge_clearance_below_threshold"
        ]
        self.assertEqual(len(close), 4)
        self.assertEqual(sorted(p["clear_gap_mm"] for p in close), [10, 10, 22.5, 22.5])
        self.assertEqual(plan["summary"]["parts"], 337)
        self.assertEqual(
            plan["summary"]["source_segments"],
            plan["summary"]["included_source_segments"]
            + plan["summary"]["omitted_source_segments"],
        )
        original = build_production_plan(
            model, ProductionConfig(joint_policy="web", edge_clearance_mm=0)
        )
        self.assertEqual(original["summary"]["parts"], 367)


if __name__ == "__main__":
    unittest.main()
