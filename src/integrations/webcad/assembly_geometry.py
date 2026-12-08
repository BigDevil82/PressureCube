"""OpenCASCADE dry-run of the exact prism-and-cutter assembly request."""

from collections import Counter

import numpy as np


def add_prism(occ, part):
    origin = np.asarray(part["start_mm"])
    width, height = np.asarray(part["width_axis"]), np.asarray(part["height_axis"])
    points = {}

    def point(uv):
        xyz = origin + width * uv[0] + height * uv[1]
        key = tuple(np.round(xyz, 8))
        if key not in points:
            points[key] = occ.addPoint(*xyz)
        return points[key]

    wires = []
    for loop in part["profile"]["loops"]:
        curves = []
        for segment in loop:
            a, b = point(segment["start"]), point(segment["end"])
            if segment["type"] == "line":
                curves.append(occ.addLine(a, b))
            else:
                curves.append(occ.addCircleArc(a, point(segment["center"]), b))
        wires.append(occ.addWire(curves, checkClosed=True))
    delta = np.asarray(part["axis_vector"]) * part["length_mm"]
    volumes = []
    for wire in wires:
        surface = occ.addPlaneSurface([wire])
        volumes.append([e for e in occ.extrude([(2, surface)], *delta) if e[0] == 3])
    if len(volumes) == 1:
        return volumes[0]
    solids, _ = occ.cut(volumes[0], [e for hole in volumes[1:] for e in hole])
    return [e for e in solids if e[0] == 3]


def audit_local_assembly(plan, on_progress=None):
    """Fail offline on split parts, collisions or flange-only web connections."""
    import gmsh

    from src.integrations.webcad.production import overlap_pairs

    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    try:
        occ = gmsh.model.occ
        tools = {p["id"]: add_prism(occ, p) for p in plan["cutting_tools"]}
        bodies, metrics = {}, []
        for part in plan["parts"]:
            solids = add_prism(occ, part)
            uncut = sum(occ.getMass(*s) for s in solids)
            if not np.isclose(uncut, part["volume_mm3"], rtol=1e-6, atol=0.01):
                raise ValueError(f"Local prism volume mismatch: {part['id']}")
            cutters = [e for key in part.get("cut_ids_a", []) for e in tools[key]]
            if cutters:
                solids, _ = occ.cut(solids, occ.copy(cutters))
                solids = [e for e in solids if e[0] == 3]
            if len(solids) != 1:
                raise ValueError(
                    f"{part['id']}: local cope produced {len(solids)} solids"
                )
            bodies[part["id"]] = solids[0]
            metrics.append(dict(id=part["id"], volume_mm3=occ.getMass(*solids[0])))
            if on_progress and len(metrics) % 100 == 0:
                on_progress(f"Built and coped {len(metrics)}/{len(plan['parts'])}")
        samples = 0
        for joint in plan["connections"]:
            for xyz in joint["sample_points_mm"]:
                point = occ.addPoint(*xyz)
                for key in ("member_id", "host_id"):
                    distance, *_ = occ.getDistance(0, point, *bodies[joint[key]])
                    if not 0 <= distance <= 0.002:
                        raise ValueError(
                            f"Local flat-web contact failed: {joint} at {xyz}: {distance}"
                        )
                occ.remove([(0, point)])
                samples += 1
        if on_progress:
            on_progress(f"Verified {samples} flat-web contact samples")
        for a, b in overlap_pairs(plan["parts"]):
            common, _ = occ.intersect(occ.copy([bodies[a]]), occ.copy([bodies[b]]))
            volume = sum(occ.getMass(*e) for e in common if e[0] == 3)
            occ.remove(common, recursive=True)
            if volume > 0.01:
                raise ValueError(f"Local steel overlap: {a}, {b}: {volume} mm3")
        return dict(
            physical_parts=len(metrics),
            cutting_tools=len(tools),
            single_solids=True,
            web_connections=len(plan["connections"]),
            contact_samples=samples,
            overlap_pairs=0,
            steel_mass_kg=sum(p["volume_mm3"] for p in metrics) * 7850e-9,
            connection_modes=dict(Counter(j["mode"] for j in plan["connections"])),
        )
    finally:
        gmsh.finalize()
