import unittest

from scripts.webcad_cases import build_case
from src.integrations.webcad.production import ProductionConfig, build_production_plan
from src.structure.enums import BeamType


class CaseTests(unittest.TestCase):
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
        self.assertEqual(plan["summary"]["parts"], 382)
        self.assertEqual(plan["summary"]["boolean_cut_pairs"], 29)
        self.assertEqual(plan["summary"]["bounds_mm"], [0, -1100, 0, 3700, 6400, 3300])
        self.assertEqual(plan["summary"]["omitted_stocks"], 4)

    def test_cases_do_not_share_mutable_window_lists(self):
        first = build_case("B")
        first.params.window.front_spans.append(0)
        self.assertEqual(build_case("B").params.window.front_spans, [1, 3])


if __name__ == "__main__":
    unittest.main()
