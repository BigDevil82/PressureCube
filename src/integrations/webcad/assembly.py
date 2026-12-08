"""Face-aware web connections with continuous columns and open-ended copes.

These are deterministic geometry conventions, not a weld or lifting design.
Hidden prisms represent machining volumes; only incoming members are cut.
"""

from dataclasses import asdict

import numpy as np

from src.integrations.webcad.production import (
    FACE_NORMALS,
    RANK,
    TOL,
    _make_part,
    _omit_end_ring,
    _place,
    _reconcile_grids,
    _restore_frame_contacts,
    _stock_members,
    _subtract,
    _verify_layout,
    overlap_pairs,
)
from src.structure.layout import create_layout_engine


def _priority(stock):
    frame = stock["beam_type"] == "FRAME"
    axis = stock["axis"]
    # All columns precede face horizontals; corner tubes precede other columns.
    category = (0 if axis == 2 else 1) if frame else (2 if axis == 2 else 3)
    return category, RANK[stock["beam_type"]], axis, tuple(stock["start"])


def web_geometry(part):
    """World bounds of the flat web, excluding the root-fillet bands."""
    params = part["section_params"]
    width = np.asarray(part["width_axis"])
    height = np.asarray(part["height_axis"])
    w = int(np.flatnonzero(width)[0])
    h = int(np.flatnonzero(height)[0])
    center = (np.asarray(part["start_mm"]) + part["end_mm"]) / 2
    if part["family"] == "h":
        thickness = params["thicknessT1"]
        inset = params["thicknessT2"] + params["radius"]
        web_center = center[w]
    elif part["family"] == "channel":
        thickness = params["thicknessD"]
        b = params["legWidthB"]
        web_center = center[w] + width[w] * (-b / 2 + thickness / 2)
        inset = params["thicknessT"] + 0.05 * (b - thickness) + params["radiusR"]
    else:
        return None
    half_height = part["profile"]["height_mm"] / 2
    return dict(
        width_axis=w,
        height_axis=h,
        web_low=web_center - thickness / 2,
        web_high=web_center + thickness / 2,
        clear_low=center[h] - half_height + inset,
        clear_high=center[h] + half_height - inset,
    )


def _bounds(stock):
    low = stock["center"] - stock["size"] / 2
    high = stock["center"] + stock["size"] / 2
    low[stock["axis"]], high[stock["axis"]] = stock["interval"]
    return [*low.tolist(), *high.tolist()]


def _omit_edge_supports(stocks, width):
    secondary = sorted(
        {
            float(s["start"][0])
            for s in stocks
            if s["face"] in ("top", "bottom")
            and s["axis"] == 1
            and s["beam_type"] == "SECONDARY"
        }
    )
    kept, omitted = [], []
    for stock in stocks:
        x = float(stock["start"][0])
        if (
            secondary
            and stock["axis"] == 1
            and stock["face"] in ("top", "bottom")
            and stock["beam_type"] == "BRACE"
            and (0 < x < secondary[0] or secondary[-1] < x < width)
        ):
            omitted.append(
                dict(
                    source_ids=stock["source_ids"],
                    nominal_x_mm=x,
                    reason="case_requested_near_edge_support_omission",
                )
            )
        else:
            kept.append(stock)
    return kept, omitted


def near_edge_members(parts, width_mm, minimum_mm):
    """Find close parallel members on every face, including shared corner frames."""
    if minimum_mm < 0:
        raise ValueError("Edge clearance must be nonnegative")
    if minimum_mm == 0:
        return []
    frames = [p for p in parts if p["beam_type"] == "FRAME"]
    low = [min(p["bounds_mm"][j] for p in parts) for j in range(3)]
    high = [max(p["bounds_mm"][j + 3] for p in parts) for j in range(3)]
    low[0], high[0] = 0, width_mm
    omitted = []
    for part in parts:
        if part["beam_type"] == "FRAME":
            continue
        axis = part["axis"]
        normal = FACE_NORMALS[part["face"]]
        n = next(j for j in range(3) if normal[j])
        lateral = next(j for j in range(3) if j not in (axis, n))
        face_edge = n + (3 if normal[n] > 0 else 0)
        b = part["bounds_mm"]
        candidates = []
        for frame in frames:
            f = frame["bounds_mm"]
            # A corner column belongs to two faces even though its tag names one.
            if (
                frame["axis"] == axis
                and abs(f[face_edge] - b[face_edge]) < TOL
                and (
                    abs(f[lateral] - low[lateral]) < TOL
                    or abs(f[lateral + 3] - high[lateral]) < TOL
                )
                and min(b[axis + 3], f[axis + 3]) - max(b[axis], f[axis]) > TOL
            ):
                gap = max(b[lateral] - f[lateral + 3], f[lateral] - b[lateral + 3])
                candidates.append((gap, frame["id"]))
        if candidates:
            gap, frame_id = min(candidates)
            if gap < minimum_mm - TOL:
                omitted.append(
                    dict(
                        id=part["id"],
                        frame_id=frame_id,
                        clear_gap_mm=float(gap),
                        threshold_mm=minimum_mm,
                    )
                )
    return omitted


def _omit_close_edge_stocks(stocks, width, minimum):
    proxies = [
        dict(
            id=i,
            axis=s["axis"],
            face=s["face"],
            beam_type=s["beam_type"],
            bounds_mm=_bounds(s),
        )
        for i, s in enumerate(stocks)
    ]
    close = {p["id"]: p for p in near_edge_members(proxies, width, minimum)}
    omitted = [
        dict(
            source_ids=s["source_ids"],
            section_name=s["section_name"],
            nominal_x_mm=float(s["start"][0]),
            face=s["face"],
            axis="xyz"[s["axis"]],
            clear_gap_mm=close[i]["clear_gap_mm"],
            threshold_mm=minimum,
            reason="section_edge_clearance_below_threshold",
        )
        for i, s in enumerate(stocks)
        if i in close
    ]
    return [s for i, s in enumerate(stocks) if i not in close], omitted


def _place_door(stocks, model):
    """Move the jamb on the door face only; width denotes finished clear width."""
    door, ext = model.params.door, model.params.extension
    if not (door.active and ext.active and door.face == "left"):
        return None
    y = -ext.length * 1000
    right = model.params.width * 1000
    nominal = right - door.width * 1000
    columns = [s for s in stocks if s["axis"] == 2 and abs(s["start"][1] - y) < TOL]
    jamb = next(s for s in columns if abs(s["start"][0] - nominal) < TOL)
    corner = next(s for s in columns if abs(s["start"][0] - right) < TOL)
    right_face = corner["center"][0] - corner["size"][0] / 2
    target = right_face - door.width * 1000 - jamb["size"][0] / 2
    if target - jamb["size"][0] / 2 < ext.offset_x * 1000 - TOL:
        raise ValueError("Fixed clear door width does not fit the extension frame")
    delta = target - nominal
    for stock in stocks:
        if abs(stock["start"][1] - y) > TOL or abs(stock["end"][1] - y) > TOL:
            continue
        if stock["axis"] == 2 and abs(stock["start"][0] - nominal) < TOL:
            stock["center"][0] += delta
            stock["offset"] = stock["center"] - (stock["start"] + stock["end"]) / 2
        elif stock["axis"] == 0:
            for i, point in enumerate((stock["start"], stock["end"])):
                if abs(point[0] - nominal) < TOL:
                    stock["interval"][i] += delta
    return dict(
        clear_width_mm=door.width * 1000,
        nominal_jamb_x_mm=nominal,
        placed_jamb_x_mm=target,
        left_clear_face_mm=target + jamb["size"][0] / 2,
        right_clear_face_mm=right_face,
        roof_grid_unchanged=True,
    )


def _host_spans(stock, hosts):
    axis = stock["axis"]
    bounds = _bounds(stock)
    start, end = stock["interval"]
    intervals, joints = [], []
    for host in hosts:
        b = host["bounds_mm"]
        if not all(
            min(bounds[j + 3], b[j + 3]) - max(bounds[j], b[j]) > TOL
            for j in range(3)
            if j != axis
        ):
            continue
        if min(end, b[axis + 3]) - max(start, b[axis]) <= TOL:
            continue
        web = web_geometry(host)
        web_joint = (
            host["axis"] != axis
            and web is not None
            and web["width_axis"] == axis
            and stock["beam_type"] != "FRAME"
        )
        a, z = (
            (web["web_low"], web["web_high"]) if web_joint else (b[axis], b[axis + 3])
        )
        # A stock ending at an outer grid must never overshoot its host.
        if min(end, z) - max(start, a) <= TOL:
            continue
        intervals.append((a, z))
        joints.append(
            dict(
                host_id=host["id"],
                removed_interval_mm=[max(start, a), min(end, z)],
                mode="web" if web_joint else "face",
                web=web,
            )
        )
    return _subtract(start, end, intervals), joints


def _box_tool(bounds, index):
    low, high = np.array(bounds[:3]), np.array(bounds[3:])
    size = high - low
    return dict(
        id=f"cope-{index:05d}",
        bounds_mm=bounds,
        start_mm=[(low[0] + high[0]) / 2, (low[1] + high[1]) / 2, low[2]],
        length_mm=float(size[2]),
        width_axis=[1, 0, 0],
        height_axis=[0, 1, 0],
        axis_vector=[0, 0, 1],
        profile=dict(
            loops=[
                [
                    dict(type="line", start=a, end=b)
                    for a, b in zip(
                        [
                            [-size[0] / 2, -size[1] / 2],
                            [size[0] / 2, -size[1] / 2],
                            [size[0] / 2, size[1] / 2],
                            [-size[0] / 2, size[1] / 2],
                        ],
                        [
                            [size[0] / 2, -size[1] / 2],
                            [size[0] / 2, size[1] / 2],
                            [-size[0] / 2, size[1] / 2],
                            [-size[0] / 2, -size[1] / 2],
                        ],
                    )
                ]
            ]
        ),
    )


def _end_copes(part, host, joint, end, tools, tool_cache, envelope):
    axis = part["axis"]
    web = joint["web"]
    h = web["height_axis"]
    b, hb = part["bounds_mm"], host["bounds_mm"]
    contact = b[axis] if end == "start" else b[axis + 3]
    own_web = web_geometry(part)
    if own_web is None or own_web["height_axis"] != h:
        raise ValueError("Unsupported web orientation at connection")
    low = max(web["clear_low"], own_web["clear_low"])
    high = min(web["clear_high"], own_web["clear_high"])
    if high - low <= TOL:
        raise ValueError(f"No flat-web overlap at {part['id']} -> {host['id']}")
    for a, z in ((b[h] - 1, web["clear_low"]), (web["clear_high"], b[h + 3] + 1)):
        if min(z, b[h + 3]) - max(a, b[h]) <= TOL:
            continue
        box = [*b]
        box[h], box[h + 3] = (
            (envelope[h] - 1, web["clear_low"])
            if a < web["clear_low"]
            else (web["clear_high"], envelope[h + 3] + 1)
        )
        # Open the cope all the way to the end: no isolated flange fingers.
        box[axis] = contact - 1 if end == "start" else hb[axis] - 1
        box[axis + 3] = hb[axis + 3] + 1 if end == "start" else contact + 1
        for j in range(3):
            if j not in (axis, h):
                box[j] = hb[j] - 1
                box[j + 3] = hb[j + 3] + 1
        key = tuple(round(v, 6) for v in box)
        if key not in tool_cache:
            tool = _box_tool(box, len(tools) + 1)
            tools.append(tool)
            tool_cache[key] = tool["id"]
        part.setdefault("cut_ids_a", []).append(tool_cache[key])
    transverse = host["axis"]
    patch_low = max(own_web["web_low"], hb[transverse])
    patch_high = min(own_web["web_high"], hb[transverse + 3])
    if patch_high - patch_low <= TOL:
        raise ValueError("A web connection has no finite contact width")
    samples = []
    for f, g in ((0.5, 0.5), (0.25, 0.25), (0.25, 0.75), (0.75, 0.25), (0.75, 0.75)):
        point = list(part["start_mm"])
        point[axis] = contact
        point[h] = low + (high - low) * f
        point[transverse] = patch_low + (patch_high - patch_low) * g
        samples.append(point)
    return dict(
        member_id=part["id"],
        host_id=host["id"],
        end=end,
        mode="web",
        contact_plane_mm=contact,
        flat_web_patch_mm2=(high - low) * (patch_high - patch_low),
        sample_points_mm=samples,
    )


def _corner_copes(parts, tools, tool_cache):
    """Keep both folded-face members at their frame; notch the incoming end."""
    lookup = {p["id"]: p for p in parts}
    connections = []
    for host_id, member_id in overlap_pairs(parts):
        host, part = lookup[host_id], lookup[member_id]
        if (
            host["beam_type"] == "FRAME"
            or part["beam_type"] == "FRAME"
            or host["axis"] == part["axis"]
            or np.dot(FACE_NORMALS[host["face"]], FACE_NORMALS[part["face"]]) != 0
        ):
            continue
        axis, h = part["axis"], host["axis"]
        b, hb = part["bounds_mm"], host["bounds_mm"]
        at_start = hb[axis] - TOL <= b[axis] <= hb[axis + 3] + TOL
        at_end = hb[axis] - TOL <= b[axis + 3] <= hb[axis + 3] + TOL
        if at_start == at_end:
            raise ValueError("A folded-face cope must be at one member end")
        box = list(b)
        if b[h] + TOL < hb[h + 3] < b[h + 3] - TOL:
            plane = hb[h + 3]
            box[h], box[h + 3] = b[h] - 1, plane
        elif b[h] + TOL < hb[h] < b[h + 3] - TOL:
            plane = hb[h]
            box[h], box[h + 3] = plane, b[h + 3] + 1
        else:
            raise ValueError(
                "Folded-face end has no remaining section above/below its cope"
            )
        box[axis] = b[axis] - 1 if at_start else hb[axis] - 1
        box[axis + 3] = hb[axis + 3] + 1 if at_start else b[axis + 3] + 1
        transverse = next(j for j in range(3) if j not in (axis, h))
        box[transverse] -= 1
        box[transverse + 3] += 1
        key = tuple(round(v, 6) for v in box)
        if key not in tool_cache:
            tool = _box_tool(box, len(tools) + 1)
            tools.append(tool)
            tool_cache[key] = tool["id"]
        part.setdefault("cut_ids_a", []).append(tool_cache[key])

        own, other = web_geometry(part), web_geometry(host)
        if (
            own is None
            or other is None
            or own["width_axis"] != transverse
            or other["width_axis"] != transverse
        ):
            raise ValueError("Unsupported folded-face web orientation")
        lo = max(own["web_low"], other["web_low"])
        hi = min(own["web_high"], other["web_high"])
        a = max(b[axis], hb[axis], other["clear_low"])
        z = min(b[axis + 3], hb[axis + 3], other["clear_high"])
        host_flat = z - a > TOL
        if not host_flat:
            a, z = max(b[axis], hb[axis]), min(b[axis + 3], hb[axis + 3])
        if hi - lo <= TOL or z - a <= TOL:
            raise ValueError("Folded-face connection has no common material strip")
        samples = []
        for f, g in (
            (0.5, 0.5),
            (0.25, 0.25),
            (0.25, 0.75),
            (0.75, 0.25),
            (0.75, 0.75),
        ):
            point = list(part["start_mm"])
            point[h], point[axis] = plane, a + (z - a) * f
            point[transverse] = lo + (hi - lo) * g
            samples.append(point)
        flat_web = host_flat and own["clear_low"] < plane < own["clear_high"]
        connections.append(
            dict(
                member_id=member_id,
                host_id=host_id,
                mode="corner",
                end="start" if at_start else "end",
                contact_plane_mm=plane,
                sample_points_mm=samples,
                flat_web_patch_mm2=(hi - lo) * (z - a) if flat_web else 0,
                contact_kind="web_to_web" if flat_web else "web_to_flange",
            )
        )
    return connections


def build_assembly_plan(model, config):
    if config.gap_mm:
        raise ValueError("Web assembly currently requires zero nominal gap")
    zones = create_layout_engine(model.params).zones
    stocks, omitted = _omit_end_ring(
        _stock_members(model, config),
        model.params.length * 1000,
        config.end_ring_threshold_mm,
    )
    if config.omit_edge_supports:
        stocks, extra = _omit_edge_supports(stocks, model.params.width * 1000)
        omitted += extra
    stocks = sorted((_place(s, zones) for s in stocks), key=_priority)
    grid_changes = _reconcile_grids(stocks, zones, 0)
    stocks, close_edges = _omit_close_edge_stocks(
        stocks, model.params.width * 1000, config.edge_clearance_mm
    )
    omitted += close_edges
    door = _place_door(stocks, model)
    parts, records, tools, connections = [], [], [], []
    tool_cache = {}
    boxes = np.array([_bounds(s) for s in stocks])
    envelope = [*boxes[:, :3].min(axis=0), *boxes[:, 3:].max(axis=0)]
    for i, stock in enumerate(stocks, 1):
        spans, joints = _host_spans(stock, parts)
        record = dict(
            stock_id=i,
            source_ids=stock["source_ids"],
            group_id=stock["group_id"],
            original_start_mm=stock["start"].tolist(),
            original_end_mm=stock["end"].tolist(),
            offset_mm=stock["offset"].tolist(),
            joints=[{k: v for k, v in j.items() if k != "web"} for j in joints],
            part_ids=[],
        )
        lookup = {p["id"]: p for p in parts}
        for a, b in spans:
            part = _make_part(stock, i, len(parts) + 1, a, b)
            for end, value in (("start", a), ("end", b)):
                for joint in joints:
                    j = joint["removed_interval_mm"]
                    boundary = j[1] if end == "start" else j[0]
                    if abs(value - boundary) < TOL and joint["mode"] == "web":
                        connections.append(
                            _end_copes(
                                part,
                                lookup[joint["host_id"]],
                                joint,
                                end,
                                tools,
                                tool_cache,
                                envelope,
                            )
                        )
            parts.append(part)
            record["part_ids"].append(part["id"])
        records.append(record)
    frame_changes = _restore_frame_contacts(parts, records)
    # A same-face web end must not be silently moved away from its planned joint.
    if any(
        j["member_id"] == c["part_id"] and j["end"] == c["end"]
        for c in frame_changes
        for j in connections
    ):
        raise ValueError("Restoring a frame end conflicts with a same-face web joint")
    corners = _corner_copes(parts, tools, tool_cache)
    connections += corners
    summary = _verify_layout(model, stocks, records, parts, omitted, True)
    summary["uncut_steel_mass_kg"] = summary.pop("steel_mass_kg")
    summary.update(
        cutting_tools=len(tools),
        web_connections=len(connections) - len(corners),
        corner_connections=len(corners),
        restored_frame_ends=len(frame_changes),
        corner_flange_contacts=sum(c["contact_kind"] != "web_to_web" for c in corners),
    )
    return dict(
        units="mm",
        reference="steel_outer_faces_excluding_cladding",
        config=asdict(config),
        model_parameters={
            k: getattr(model.params, k)
            for k in (
                "length",
                "width",
                "height",
                "main_beam_spacing",
                "support_beam_max_spacing",
            )
        },
        parts=parts,
        stocks=records,
        omitted_stocks=omitted,
        grid_adjustments=grid_changes,
        frame_contact_adjustments=frame_changes,
        connections=connections,
        cutting_tools=tools,
        door_clearance=door,
        summary=summary,
        limitations=[
            "Geometric assembly only; welds and lifting capacity require design checks.",
            "Open rectangular end copes include root-fillet relief; machining radii are unspecified.",
            "Production offsets and clear door width differ from nominal FEA axes.",
        ],
    )
