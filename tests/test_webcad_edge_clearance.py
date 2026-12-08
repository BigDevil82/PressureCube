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

    def test_internal_nonparallel_and_non_coplanar_frames_do_not_trigger_omission(self):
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

    def test_end_columns_use_geometry_not_the_corner_frame_face_tag(self):
        parts = [
            dict(
                id="left",
                beam_type="FRAME",
                axis=2,
                face="back",
                bounds_mm=[0, 11850, 0, 150, 12000, 3300],
            ),
            dict(
                id="right",
                beam_type="FRAME",
                axis=2,
                face="front",
                bounds_mm=[3550, 11850, 0, 3700, 12000, 3300],
            ),
            dict(
                id="left-brace",
                beam_type="BRACE",
                axis=2,
                face="right",
                bounds_mm=[285.5, 11780, 150, 364.5, 12000, 3150],
            ),
            dict(
                id="right-brace",
                beam_type="BRACE",
                axis=2,
                face="right",
                bounds_mm=[3335.5, 11780, 150, 3414.5, 12000, 3150],
            ),
        ]
        self.assertEqual(near_edge_members(parts, 3700, 100), [])
        close = near_edge_members(parts, 3700, 150)
        self.assertEqual({p["id"] for p in close}, {"left-brace", "right-brace"})
        self.assertTrue(all(p["clear_gap_mm"] == 135.5 for p in close))

    def test_b_default_omits_five_close_rows_and_zero_restores_them(self):
        model = build_case("B")
        plan = build_production_plan(model, ProductionConfig(joint_policy="web"))
        close = [
            p
            for p in plan["omitted_stocks"]
            if p["reason"] == "section_edge_clearance_below_threshold"
        ]
        self.assertEqual(len(close), 5)
        self.assertEqual(
            sorted(p["clear_gap_mm"] for p in close), [10, 10, 10, 22.5, 22.5]
        )
        self.assertEqual(plan["summary"]["parts"], 330)
        self.assertEqual(
            plan["summary"]["source_segments"],
            plan["summary"]["included_source_segments"]
            + plan["summary"]["omitted_source_segments"],
        )
        original = build_production_plan(
            model, ProductionConfig(joint_policy="web", edge_clearance_mm=0)
        )
        self.assertEqual(original["summary"]["parts"], 367)

    def test_c_removes_end_edge_braces_but_keeps_window_posts(self):
        plan = build_production_plan(
            build_case("C"), ProductionConfig(joint_policy="web")
        )
        self.assertEqual(plan["summary"]["parts"], 440)
        self.assertEqual(len(plan["omitted_stocks"]), 7)
        end = [p for p in plan["parts"] if p["axis"] == 2 and p["start_mm"][1] > 11500]
        self.assertFalse(
            any(
                p["beam_type"] != "FRAME" and round(p["start_mm"][0]) in (325, 3375)
                for p in end
            )
        )
        self.assertEqual(
            sorted(round(p["start_mm"][0]) for p in end if p["beam_type"] == "FRAME"),
            [75, 650, 1850, 3050, 3625],
        )


if __name__ == "__main__":
    unittest.main()
