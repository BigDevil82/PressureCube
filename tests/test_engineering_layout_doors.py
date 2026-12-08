import unittest

import numpy as np

from src.structure.enums import BeamType
from src.structure.layout.engineering_layout import EngineeringLayoutEngine
from src.structure.layout.params import (
    DoorParameters,
    EngineeringLayoutParameters,
    ExtensionParameters,
    WindowParameters,
)
from src.structure.section_assignment import zero_assignment
from src.structure.section_library import SectionLibrary, SectionType
from src.structure.structural_model import StructuralModel


CASES = [("A", 0.85, 0.55), ("B", 0.95, 0.65), ("C", 1.05, 0.75)]


def _params(**kwargs):
    values = dict(length=4.0, width=3.7, height=3.3, main_beam_spacing=0.95)
    values.update(kwargs)
    return EngineeringLayoutParameters(**values)


def _beam(engine, start, end, axis):
    return engine.determine_beam(np.array(start), np.array(end), axis)


def _column(engine, x, y):
    return [
        _beam(engine, (x, y, z0), (x, y, z1), "z")
        for z0, z1 in zip(engine.sorted_z, engine.sorted_z[1:])
    ]


class EngineeringDoorTest(unittest.TestCase):
    def test_abc_nominal_width_is_independent_of_spacing(self):
        for name, spacing, support in CASES:
            with self.subTest(case=name):
                params = _params(
                    main_beam_spacing=spacing, support_beam_max_spacing=support
                )
                engine = EngineeringLayoutEngine(params)
                door = next(op for op in engine.openings if op.face == "left")

                self.assertEqual(params.door.width, 0.91)
                self.assertAlmostEqual(door.x_range[1] - door.x_range[0], 0.91)
                self.assertAlmostEqual(door.x_range[0], 2.79)
                self.assertEqual(door.x_range[1], params.width)
                self.assertEqual(door.y_range, (-params.extension.length,) * 2)
                self.assertEqual(door.z_range, (0.0, 2.4))
                self.assertEqual(params.door.height, 2.21)

    def test_explicit_nominal_width_is_preserved(self):
        for width in (3.6, 4.2):
            with self.subTest(building_width=width):
                params = _params(width=width, door=DoorParameters(width=1.1))
                engine = EngineeringLayoutEngine(params)
                door = next(op for op in engine.openings if op.face == "left")
                self.assertEqual(params.door.width, 1.1)
                self.assertAlmostEqual(door.x_range[1] - door.x_range[0], 1.1)

    def test_existing_height_rule_is_unchanged(self):
        for height, expected in ((3.3, 2.4), (2.2, 2.2)):
            with self.subTest(height=height):
                engine = EngineeringLayoutEngine(_params(height=height))
                door = next(op for op in engine.openings if op.face == "left")
                self.assertEqual(door.z_range, (0.0, expected))

    def test_inactive_or_unsupported_door_adds_no_jamb_grid(self):
        for kwargs in (
            {"door": DoorParameters(active=False)},
            {"extension": ExtensionParameters(active=False)},
            {"door": DoorParameters(face="right")},
        ):
            with self.subTest(kwargs=kwargs):
                engine = EngineeringLayoutEngine(_params(**kwargs))
                self.assertFalse(engine.ext_left_door_side_x)
                self.assertFalse(any(op.face == "left" for op in engine.openings))

    def test_jamb_grid_does_not_add_roof_floor_or_other_endwall_beams(self):
        for name, spacing, support in [*CASES, ("near", 0.94005, 0.65)]:
            for enabled in (False, True):
                with self.subTest(case=name, supports=enabled):
                    params = _params(
                        main_beam_spacing=spacing,
                        support_beam_max_spacing=support,
                        add_support_beam=enabled,
                    )
                    engine = EngineeringLayoutEngine(params)
                    baseline = EngineeringLayoutEngine(
                        _params(
                            main_beam_spacing=spacing,
                            support_beam_max_spacing=support,
                            add_support_beam=enabled,
                            door=DoorParameters(active=False),
                        )
                    )
                    jamb = params.width - params.door.width
                    self.assertIn(jamb, engine.sorted_x)
                    for x in engine.sorted_x:
                        for z in (0.0, params.height):
                            for y0, y1 in zip(engine.sorted_y, engine.sorted_y[1:]):
                                beam = _beam(engine, (x, y0, z), (x, y1, z), "y")
                                expected = (
                                    _beam(baseline, (x, y0, z), (x, y1, z), "y")
                                    if x in baseline.grids_x
                                    else (None, "", False)
                                )
                                self.assertEqual(beam, expected)
                    for y in engine.sorted_y:
                        for z in (0.0, params.height):
                            for x0, x1 in zip(engine.sorted_x, engine.sorted_x[1:]):
                                start, end = (x0, y, z), (x1, y, z)
                                self.assertEqual(
                                    _beam(engine, start, end, "x"),
                                    _beam(baseline, start, end, "x"),
                                )
                    for y in (0.0, params.length):
                        self.assertTrue(
                            all(beam[0] is None for beam in _column(engine, jamb, y))
                        )
                    self.assertTrue(
                        all(
                            beam[0] == BeamType.FRAME and not beam[2]
                            for beam in _column(engine, jamb, -params.extension.length)
                        )
                    )

    def test_nearby_roof_grid_is_not_a_second_extension_jamb(self):
        for spacing in (0.95, 0.94005, 0.94):
            with self.subTest(spacing=spacing):
                params = _params(main_beam_spacing=spacing)
                engine = EngineeringLayoutEngine(params)
                jamb = params.width - params.door.width
                for x in engine.sorted_x:
                    if not params.extension.offset_x < x < params.width:
                        continue
                    types = {
                        beam[0] for beam in _column(engine, x, -params.extension.length)
                    }
                    self.assertEqual(types, {BeamType.FRAME} if x == jamb else {None})

    def test_exact_roof_grid_coincidence_keeps_existing_beam(self):
        params = _params(door=DoorParameters(width=0.9))
        engine = EngineeringLayoutEngine(params)
        door = next(op for op in engine.openings if op.face == "left")
        x = door.x_range[0]
        self.assertAlmostEqual(params.width - x, params.door.width)
        self.assertIn(x, engine.secondary_x_locs)
        for z in (0.0, params.height):
            self.assertEqual(
                _beam(engine, (x, 0.0, z), (x, 0.95, z), "y")[0], BeamType.SECONDARY
            )

    def test_columns_keep_type_across_horizontal_levels(self):
        engine = EngineeringLayoutEngine(_params(window=WindowParameters(active=False)))
        for x in (0.0, engine.p.width):
            for y in sorted(engine.main_y_locs - {0.0, engine.p.length}):
                with self.subTest(x=x, y=y):
                    self.assertEqual(
                        {beam[0] for beam in _column(engine, x, y)}, {BeamType.MAIN}
                    )
        for y in (0.0, engine.p.length):
            for x in sorted(engine.secondary_x_locs | engine.brace_x_locs):
                if y == 0.0 and x >= engine.p.extension.offset_x:
                    continue
                with self.subTest(endwall=y, x=x):
                    expected = (
                        BeamType.BRACE if x in engine.brace_x_locs else BeamType.MAIN
                    )
                    self.assertEqual(
                        {beam[0] for beam in _column(engine, x, y)}, {expected}
                    )

    def test_side_column_type_does_not_depend_on_segment_midpoint(self):
        engine = EngineeringLayoutEngine(_params())
        levels = engine.secondary_z_locs | engine.brace_z_locs
        self.assertTrue(levels)
        for x in (0.0, engine.p.width):
            for z in sorted(levels | {0.1, 3.0}):
                with self.subTest(x=x, midpoint=z):
                    beam = _beam(engine, (x, 0.95, z - 0.05), (x, 0.95, z + 0.05), "z")
                    self.assertEqual(beam[0], BeamType.MAIN)
                    self.assertFalse(beam[2])

    def test_window_jambs_and_face_local_gap_braces_stay_uniform(self):
        params = _params(
            main_beam_spacing=1.0,
            support_beam_max_spacing=0.4,
            window=WindowParameters(front_spans=[0, 2], back_spans=[1], right_spans=[]),
        )
        engine = EngineeringLayoutEngine(params)
        for x, ys in ((params.width, (0.0, 1.0, 2.0, 3.0)), (0.0, (1.0, 2.0))):
            for y in ys:
                self.assertEqual(
                    {beam[0] for beam in _column(engine, x, y)}, {BeamType.FRAME}
                )
        for y in engine.window_support_y["front"]:
            self.assertEqual(
                {beam[0] for beam in _column(engine, params.width, y)}, {BeamType.BRACE}
            )
            self.assertEqual({beam[0] for beam in _column(engine, 0.0, y)}, {None})

    def test_no_vertical_members_through_door_or_window_interiors(self):
        engine = EngineeringLayoutEngine(
            _params(
                window=WindowParameters(
                    front_spans=[1], back_spans=[2], right_spans=[1, 2]
                ),
            )
        )
        for op in engine.openings:
            x = sum(op.x_range) / 2
            y = sum(op.y_range) / 2
            for z0, z1 in zip(engine.sorted_z, engine.sorted_z[1:]):
                if op.contains(x, y, (z0 + z1) / 2):
                    self.assertIsNone(_beam(engine, (x, y, z0), (x, y, z1), "z")[0])

    def test_generated_side_column_has_one_section_and_no_vertical_gaps(self):
        params = _params()
        lib = SectionLibrary()
        model = StructuralModel(params, lib, zero_assignment())
        model.generate_beams()
        segments = []
        for beam in model.beams.values():
            a, b = model.points[beam.start_node], model.points[beam.end_node]
            if a.x == b.x == params.width and a.y == b.y == params.main_beam_spacing:
                self.assertEqual(beam.beam_type, BeamType.MAIN)
                self.assertIs(beam.section, lib.get_section(SectionType.H_MAIN, 0))
                self.assertFalse(beam.is_virtual)
                segments.append((min(a.z, b.z), max(a.z, b.z)))
        segments.sort()
        self.assertGreater(len(segments), 1)
        self.assertEqual(segments[0][0], 0.0)
        self.assertEqual(segments[-1][1], params.height)
        self.assertTrue(all(a[1] == b[0] for a, b in zip(segments, segments[1:])))


if __name__ == "__main__":
    unittest.main()
