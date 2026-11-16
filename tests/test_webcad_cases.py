import unittest
import math

from scripts.webcad_cases import build_case
from src.integrations.webcad.production import ProductionConfig, build_production_plan
from src.structure.enums import BeamType
from src.structure.layout import create_layout_engine
from src.structure.structural_model import StructuralModel


class CaseTests(unittest.TestCase):
    def test_c_parameters_sections_and_production_layout(self):
        model = build_case("C")
        p = model.params
        self.assertEqual((p.length, p.width, p.height), (12.0, 3.7, 3.3))
        self.assertEqual((p.extension.length, p.extension.width), (1.1, 1.85))
        self.assertEqual((p.window.sill_height, p.window.height), (0.9, 1.5))
        self.assertEqual((p.main_beam_spacing, p.support_beam_max_spacing), (1.2, 0.6))
        self.assertEqual(
            (p.window.front_spans, p.window.back_spans, p.window.right_spans),
            ([1, 4, 7], [2, 5, 8], [1, 2]),
        )
        expected = {
            BeamType.FRAME: "BOX-150x8",
            BeamType.MAIN: "H-150x150.0",
            BeamType.SECONDARY: "H-125x125.0",
            BeamType.BRACE: "C-220x79x9.0",
        }
        for beam in model.beams.values():
            if not beam.is_virtual:
                self.assertEqual(beam.section.name, expected[beam.beam_type])
        plan = build_production_plan(model, ProductionConfig(boolean_cuts=True))
        self.assertEqual(plan["summary"]["parts"], 463)
        self.assertEqual(plan["summary"]["boolean_cut_pairs"], 29)
        self.assertEqual(plan["summary"]["bounds_mm"], [0, -1100, 0, 3700, 12000, 3300])
        self.assertFalse(plan["omitted_stocks"])
        # Every top MAIN member must remain on a regular 1.2 m grid.
        main_y = {
            round(part["start_mm"][1], 3)
            for part in plan["parts"]
            if part["beam_type"] == "MAIN" and part["face"] == "top"
        }
        self.assertEqual(main_y, {1200 * i for i in range(1, 10)})
        engine = create_layout_engine(p)
        openings = [o for o in engine.openings if o.sealed]
        self.assertEqual(sum(o.face == "front" for o in openings), 3)
        self.assertEqual(sum(o.face == "back" for o in openings), 3)
        self.assertEqual(sum(o.face == "right" for o in openings), 2)

    def test_b_parameters_and_production_layout(self):
        model = build_case("B")
        p = model.params
        self.assertEqual((p.length, p.width, p.height), (6.4, 3.7, 3.3))
        self.assertEqual((p.extension.length, p.extension.width), (1.1, 1.85))
        self.assertEqual((p.window.sill_height, p.window.height), (0.9, 1.5))
        self.assertEqual(
            (p.window.front_spans, p.window.back_spans, p.window.right_spans),
            ([1, 3], [2], []),
        )
        expected = {
            BeamType.FRAME: "BOX-150x5",
            BeamType.MAIN: "H-150x75.0",
            BeamType.SECONDARY: "H-100x50.0",
            BeamType.BRACE: "C-160x63x6.5",
        }
        for beam in model.beams.values():
            if not beam.is_virtual:
                self.assertEqual(beam.section.name, expected[beam.beam_type])
        plan = build_production_plan(model, ProductionConfig(boolean_cuts=True))
        self.assertEqual(plan["summary"]["parts"], 349)
        self.assertEqual(plan["summary"]["boolean_cut_pairs"], 29)
        self.assertEqual(plan["summary"]["bounds_mm"], [0, -1100, 0, 3700, 6400, 3300])
        self.assertEqual(plan["summary"]["omitted_stocks"], 4)

    def test_b_window_support_grid_does_not_generate_a_main_ring(self):
        model = build_case("B")
        model.params.add_window_gap_supports = True
        model = StructuralModel(
            model.params, model.section_lib, model.section_assignment
        )
        model.generate()
        supports = []
        for beam in model.beams.values():
            a = model.points[beam.start_node].coordinates()
            b = model.points[beam.end_node].coordinates()
            if math.isclose(a[1], 2.125) and math.isclose(b[1], 2.125):
                supports.append(beam)
                self.assertAlmostEqual(a[0], 3.7)
                self.assertAlmostEqual(b[0], 3.7)
                self.assertEqual(beam.beam_type, BeamType.BRACE)
        self.assertTrue(supports)
        engine = create_layout_engine(model.params)
        self.assertEqual(engine.window_support_y["front"], {2.125})
        self.assertFalse(engine.window_support_y["back"])

    def test_auxiliary_grid_does_not_change_opposite_window_span_indices(self):
        model = build_case("B")
        model.params.add_window_gap_supports = True
        model.params.window.back_spans = [2, 4]
        engine = create_layout_engine(model.params)
        self.assertEqual(engine.window_support_y["front"], {2.125})
        self.assertEqual(len(engine.window_support_y["back"]), 1)
        self.assertAlmostEqual(next(iter(engine.window_support_y["back"])), 2.975)
        spans = [o.y_range for o in engine.openings if o.face == "back"]
        self.assertEqual(spans, [(1.7, 2.55), (3.4, 4.25)])

    def test_b_omits_optional_window_gap_support_but_keeps_main_and_window_frames(self):
        model = build_case("B")
        engine = create_layout_engine(model.params)
        self.assertFalse(model.params.add_window_gap_supports)
        self.assertFalse(any(math.isclose(y, 2.125) for y in engine.sorted_y))
        self.assertTrue(model.params.add_support_beam)
        main_y = set()
        for beam in model.beams.values():
            a = model.points[beam.start_node].coordinates()
            b = model.points[beam.end_node].coordinates()
            self.assertFalse(math.isclose(a[1], 2.125) and math.isclose(b[1], 2.125))
            if beam.beam_type == BeamType.MAIN and beam.on_face == "top":
                main_y.add(round(a[1], 3))
        self.assertEqual(main_y, {0.85, 1.7, 2.55, 3.4, 4.25, 5.1, 5.95})
        self.assertEqual(
            engine.front_back_window_spans, {(0.85, 1.7), (1.7, 2.55), (2.55, 3.4)}
        )

    def test_cases_do_not_share_mutable_window_lists(self):
        first = build_case("B")
        first.params.window.front_spans.append(0)
        self.assertEqual(build_case("B").params.window.front_spans, [1, 3])


if __name__ == "__main__":
    unittest.main()
