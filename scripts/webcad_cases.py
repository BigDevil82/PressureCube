"""Fixed-size WebCAD regression cabins with varying length, windows and sections."""

from src.structure.enums import BeamType
from src.structure.layout.params import EngineeringLayoutParameters, WindowParameters
from src.structure.section_assignment import SectionAssignment
from src.structure.section_library import SectionLibrary
from src.structure.structural_model import StructuralModel


CASES = {
    "A": dict(
        length=8.5,
        spacing=1.05,
        support=0.5,
        front=[],
        back=[],
        right=[1, 2],
        sections=[2, 8, 7, 14],
    ),
    "B": dict(
        length=6.4,
        spacing=0.85,
        support=0.5,
        front=[1, 3],
        back=[2],
        right=[],
        sections=[1, 5, 2, 9],
        window_gap_supports=False,
    ),
    "C": dict(
        length=12.0,
        spacing=1.2,
        support=0.6,
        front=[1, 4, 7],
        back=[2, 5, 8],
        right=[1, 2],
        sections=[3, 10, 9, 16],
        omit_edge_supports=True,
    ),
}


def build_case(name):
    spec = CASES[name]
    params = EngineeringLayoutParameters(
        length=spec["length"],
        width=3.7,
        height=3.3,
        main_beam_spacing=spec["spacing"],
        support_beam_max_spacing=spec["support"],
        add_window_gap_supports=spec.get("window_gap_supports", True),
        window=WindowParameters(
            front_spans=list(spec["front"]),
            back_spans=list(spec["back"]),
            right_spans=list(spec["right"]),
        ),
    )
    kinds = [BeamType.FRAME, BeamType.MAIN, BeamType.SECONDARY, BeamType.BRACE]
    assignment = SectionAssignment.by_beam_type(dict(zip(kinds, spec["sections"])))
    model = StructuralModel(params, SectionLibrary(), assignment)
    model.generate()
    return model
