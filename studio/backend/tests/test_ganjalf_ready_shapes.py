# SPDX-License-Identifier: AGPL-3.0-only

"""The shapes already drawn: a shelf asked in one sentence took ten minutes of geometry worked out by the model."""

import re
import json

import pytest
from core.creative.apps.contract import CapabilityError
from core.creative.cad import ready, service


class Solid:
    """Stands for any build123d shape: the arithmetic of the scripts is theirs, and that is what is checked."""

    def _same(self, *_a, **_k):
        return self

    __add__ = __sub__ = __mul__ = __rmul__ = __iadd__ = __isub__ = _same


def run(given):
    """The script with its shapes replaced: the outline it draws, where it puts the holes, and its names."""
    drawn = {"outline": None, "holes": []}
    code, about = ready.script(given)

    def outline(*points):
        drawn["outline"] = points
        return Solid()

    def place(origin, **_k):
        drawn["holes"].append(origin)
        return Solid()

    def pos(x, y, z):
        drawn["holes"].append((x, y, z))
        return Solid()

    any_shape = lambda *_a, **_k: Solid()  # noqa: E731
    space = {
        "Polyline": outline,
        "Plane": place,
        "Pos": pos,
        **{
            n: any_shape
            for n in ("extrude", "make_face", "CounterSinkHole", "Box", "Cylinder", "Rot")
        },
    }
    exec(compile(code, given["shape"], "exec"), space)
    return drawn, space, about


def area(points):
    return sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:])) / 2


@pytest.mark.parametrize("shape", sorted(ready.SHAPES))
def test_every_shape_works_with_its_usual_sizes(shape):
    _, space, about = run({"shape": shape})
    assert shape in space["parts"] and "print" in about


@pytest.mark.parametrize(
    "given",
    [
        {"shape": "shelf"},
        {"shape": "shelf", "below": 0},
        {"shape": "shelf", "below": 300, "depth": 60},
        {"shape": "shelf", "lip": 8, "below": 200, "depth": 90},
        {"shape": "hook"},
        {"shape": "hook", "tip": 0},
        {"shape": "hook", "reach": 8, "tip": 100},
    ],
)
def test_the_side_view_is_one_closed_outline(given):
    drawn, _, _ = run(given)
    points = drawn["outline"]
    assert points[0] == points[-1]
    # The same point twice makes a side of no length, which the CAD refuses.
    assert all(a != b for a, b in zip(points, points[1:]))
    assert len(set(points)) == len(points) - 1
    assert abs(area(points)) > 1


def test_a_shelf_has_its_top_flat_its_wall_side_straight_and_its_screws_above():
    drawn, space, _ = run(
        {"shape": "shelf", "depth": 90, "width": 70, "thickness": 8, "back": 6, "above": 30}
    )
    points = drawn["outline"]
    assert max(x for x, _ in points) == 90 and min(x for x, _ in points) == 0
    assert (6, 0) in points and (90, 0) in points and (90, -8) in points
    assert space["fill"] == 40 and (46, -8) in points
    assert len(drawn["holes"]) == 2
    for x, y, z in drawn["holes"]:
        assert x == 6 and 0 < y < 30 and 0 < z < 70


def test_the_screws_of_a_hook_can_be_reached_over_its_tip():
    for tip in (0, 20, 60):
        drawn, _, _ = run({"shape": "hook", "tip": tip, "thickness": 10, "screw": 5})
        head = 2 * 5 + 0.8
        for _x, y, _z in drawn["holes"]:
            assert y - head / 2 > 10 + tip


def test_the_screws_of_a_long_hook_are_as_far_apart_as_it_reaches():
    """Seen live: 110 mm of arm on two screws 21 mm apart. The model saw it, and drew the hook again by hand."""
    for reach in (40, 110, 200):
        drawn, space, about = run({"shape": "hook", "reach": reach, "screw": 6})
        low, high = sorted(y for _x, y, _z in drawn["holes"])
        assert high - low >= 0.6 * reach
        pull = (space["back"] + reach) / high
        assert f"{pull:.1f} times" in about
    # A size that is given stays as given.
    _, space, about = run({"shape": "hook", "reach": 110, "above": 25, "tip": 35, "screw": 6})
    assert space["above"] == 25


def test_a_screw_is_asked_by_its_name():
    for said in ("M6", "m6", "6", "6 mm", 6):
        _, space, _ = run({"shape": "hook", "screw": said})
        assert space["screw"] == 6
    with pytest.raises(CapabilityError, match = "screw must be a number: its diameter"):
        ready.script({"shape": "hook", "screw": "big"})


def test_a_size_that_is_refused_says_what_it_is():
    """Seen live: "back can be from 3 to 40" was read as a height, and a plate 40 mm thick came of it."""
    with pytest.raises(
        CapabilityError, match = "back, the thickness of the part on the wall, can be"
    ):
        ready.script({"shape": "hook", "back": 100})
    described = json.dumps(service.TOOL)
    assert "back (the thickness of the part on the wall)" in described
    assert "Y is up" in ready.script({"shape": "hook"})[0]


def test_the_holes_of_a_plate_stay_inside_and_apart():
    drawn, _, _ = run(
        {
            "shape": "plate",
            "length": 100,
            "width": 60,
            "holes_along": 3,
            "holes_across": 2,
            "edge": 10,
        }
    )
    spots = [h[:2] for h in drawn["holes"][1:]]
    assert sorted(spots) == [(-40, -20), (-40, 20), (0, -20), (0, 20), (40, -20), (40, 20)]
    drawn, _, _ = run({"shape": "plate", "holes_along": 0})
    assert len(drawn["holes"]) == 1


def test_a_size_can_be_changed_by_hand_in_the_script():
    code, _ = ready.script({"shape": "shelf", "depth": 120})
    assert "depth = 120\n" in code
    assert "120" not in code.split("\n\n", 1)[1]


@pytest.mark.parametrize(
    ("given", "why"),
    [
        ({"shape": "chair"}, "needs a shape"),
        ("shelf", "needs a shape"),
        ({"shape": "shelf", "lenght": 90}, "has no lenght"),
        ({"shape": "shelf", "depth": "90"}, "must be a number"),
        ({"shape": "shelf", "depth": True}, "must be a number"),
        ({"shape": "shelf", "depth": 5000}, "from 20 to 400"),
        ({"shape": "shelf", "depth": 30, "back": 20}, "less than half"),
        ({"shape": "shelf", "screw": 10, "above": 14}, "heads of the screws"),
        ({"shape": "shelf", "width": 15}, "side by side"),
        ({"shape": "hook", "width": 10, "screw": 6}, "head of the screw"),
        ({"shape": "ring", "inside": 19.5}, "under 0.8"),
        ({"shape": "plate", "holes_along": 12, "hole": 6}, "too small for so many"),
        ({"shape": "plate", "edge": 2}, "at least"),
        ({"shape": "box", "length": 5, "gap": 1, "width": 5}, None),
    ],
)
def test_what_cannot_be_made_is_said(given, why):
    if why is None:
        run(given)
        return
    with pytest.raises(CapabilityError, match = why):
        ready.script(given)


def test_the_tool_offers_them_and_takes_no_code_with_them(tmp_path, monkeypatch):
    described = json.dumps(service.TOOL)
    for shape, sizes in ready.SHAPES.items():
        assert shape in described
        assert all(size in described for size in sizes)
    monkeypatch.setattr(service.install, "installed", lambda: {"ok": True})
    said = service.tool(
        {"action": "build", "name": "x", "code": "parts = {}", "ready": {"shape": "ring"}},
        str(tmp_path),
    )
    assert "either code or ready" in said
    assert not list(tmp_path.iterdir())


def test_the_guide_sends_there_first_with_a_call_that_works(tmp_path):
    """Seen live: the guide was read, the hook was drawn by hand, and its layers were argued about for minutes."""
    first = service.tool({"action": "guide"}, str(tmp_path))
    call = next(line for line in first.splitlines() if line.strip().startswith("{"))
    asked = json.loads(call)
    assert asked["action"] == "build"
    _, space, _ = run(asked["ready"])
    assert "hook" in space["parts"]
    # How to draw one by hand is told only to who asks for it.
    assert "Polyline" not in first
    assert "Polyline" in service.tool({"action": "guide", "query": "own drawing"}, str(tmp_path))


def test_a_bracket_has_holes_for_the_board_that_lies_on_it():
    """Two brackets for a board were drawn by hand, because the ready shelf could not be screwed to one."""
    given = {"shape": "shelf", "depth": 145, "width": 30, "thickness": 10, "back": 8, "holes": 2}
    drawn, space, about = run(given)
    on_the_wall = [h for h in drawn["holes"] if h[0] == 8]
    board = [h for h in drawn["holes"] if h[0] != 8]
    assert len(on_the_wall) == len(board) == 2 and "printed twice" in about
    corner_ends = 8 + space["fill"]
    head = 2 * 4 + 0.8
    for x, y, z in board:
        assert corner_ends + head / 2 < x < 145 - head / 2 and (y, z) == (-10, 15)
    assert abs(board[1][0] - board[0][0]) > 40
    assert len(run({"shape": "shelf"})[0]["holes"]) == 2
    with pytest.raises(CapabilityError, match = "no room for the holes"):
        ready.script({"shape": "shelf", "depth": 70, "holes": 2, "below": 60})


def test_where_the_screws_are_is_said_as_it_is_drawn():
    """Seen live: both screws over the arm, and the user was told one over and one under it."""
    given = {"shape": "shelf", "depth": 150, "width": 60, "thickness": 12, "back": 10, "above": 40, "below": 60, "screw": 5}  # fmt: skip
    drawn, _, about = run(given)
    (_, y, one), (_, same, other) = [h for h in drawn["holes"] if h[0] == 10]
    assert y == same == 24 and "none below it" in about
    assert f"side by side, {other - one:.0f} mm apart and 24 mm over the top of the arm" in about
    # Around the foot of the bracket, 72 mm under the top of the arm: 75 / (24 + 72).
    assert "about 0.8 times its force" in about and "{" not in about


def _runner():
    import importlib.util

    spec = importlib.util.spec_from_file_location("cad_runner", service.RUNNER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_an_outline_that_crosses_itself_says_where():
    """Three builds and five minutes went on "NoneType has no NbNodes": two sides of a bracket crossed."""
    crossing = _runner().crossing
    bracket = [(0, 80), (12, 80), (12, 60), (60, -15), (150, -15), (150, 0), (0, 0), (0, 80)]
    said = crossing(bracket)
    assert "the side from (12, 60) to (60, -15) and the side from (150, 0) to (0, 0)" in said
    right = [(0, 80), (12, 80), (12, 60), (60, 0), (150, 0), (150, -15), (0, -15), (0, 80)]
    assert crossing(right) == "" and crossing(right[::-1]) == ""
    assert crossing(bracket[:-1]) == ""  # left open: a path, not an outline
    for given in ({"shape": "shelf", "lip": 8}, {"shape": "hook"}, {"shape": "shelf", "below": 0}):
        assert crossing(list(run(given)[0]["outline"])) == ""


def test_the_librarys_polyline_is_called_as_before():
    made = []
    line = _runner()._checked_polyline(lambda *a, **k: made.append((a, k)) or "line")
    square = [(0, 0), (4, 0), (4, 4), (0, 4)]
    assert (
        line(*square, close = True)
        == line(square, close = True)
        == line((0, 0, 0), (1, 1, 5))
        == "line"
    )
    assert line("anything", 3) == "line" and len(made) == 4
    with pytest.raises(ValueError, match = "crosses itself"):
        line((0, 0), (4, 4), (4, 0), (0, 4), close = True)


def test_a_hook_says_how_thick_what_hangs_can_be_and_where_its_screws_are():
    # Seen live: a coil 150 mm thick for an arm of 120, with the 150 taken for its size along the wall.
    sizes = {"shape": "hook", "reach": 120, "thickness": 14, "width": 60, "tip": 55, "screw": 6}
    code, about = ready.script(sizes)
    assert "Between the wall plate and the tip there are 120 mm" in about
    assert "there are 155 mm" in ready.script({**sizes, "reach": 155})[1]
    assert "tip there are" not in ready.script({**sizes, "tip": 0})[1]
    values = dict(re.findall(r"^(\w+) = ([\d.]+)$", code, re.MULTILINE))
    head = 2 * float(values["screw"]) + 0.8
    top = 14 + 55 + max(float(values["above"]), 2 * head + 14)
    lower, upper = (
        14 + 55 + head / 2 + 3,
        top - head / 2 - 4,
    )  # the two of the script, from the foot of the arm
    assert f"{lower - 14:.0f} mm over the top of the arm, the upper one {upper - 14:.0f}." in about


@pytest.mark.parametrize(
    "given",
    [
        {"shape": "shelf"},
        {"shape": "shelf", "lip": 8, "below": 200, "depth": 90},
        {"shape": "shelf", "depth": 250, "width": 30, "holes": 2},
        {"shape": "hook"},
        {"shape": "hook", "tip": 0},
        {"shape": "hook", "reach": 70, "tip": 20, "screw": "M6"},
        {"reach": 110, "above": 25, "tip": 35},
    ],
)
def test_the_drawing_of_the_measures_is_the_piece_itself(given):
    """The heights drawn for the wall are those of the holes in the script, not a second geometry beside it."""
    drawn, space, about = run({"shape": ready._shape_of(given), **given})
    piece = ready.mounting(given)
    # The shelf has more holes in its arm: those of the wall come first.
    on_wall = [(z, y) for _x, y, z in drawn["holes"]][:2]
    assert sorted(piece["screws"]) == [pytest.approx(one) for one in sorted(on_wall)]
    assert piece["width"] == space["width"] and piece["screw"] == space["screw"]
    xs, ys = zip(*drawn["outline"])
    sx, sy = zip(*piece["side"])
    assert (min(xs), max(xs), min(ys), max(ys)) == pytest.approx(
        (min(sx), max(sx), min(sy), max(sy))
    )
    for height in {round(y - piece["arm"]) for _, y in piece["screws"]}:
        assert re.search(rf"\b{height}\b", about)


def test_only_what_goes_on_a_wall_has_measures_to_mount_it(tmp_path):
    from core.creative.cad import mounting
    from PIL import Image

    for shape in ("box", "plate", "ring"):
        assert ready.mounting({"shape": shape}) is None
    for given in ({"shape": "hook", "reach": 8, "tip": 100}, {"shape": "shelf", "width": 300}):
        target = tmp_path / "m.png"
        mounting.draw(ready.mounting(given), str(target))
        page = Image.open(target).convert("RGB")
        # Nothing runs off the page: its edge is white all round.
        w, h = page.size
        edge = [page.getpixel((x, y)) for x in range(w) for y in (0, h - 1)]
        edge += [page.getpixel((x, y)) for y in range(h) for x in (0, w - 1)]
        assert set(edge) == {(255, 255, 255)}


def test_a_build_leaves_the_measures_beside_the_piece_and_only_for_that_piece(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(service.install, "installed", lambda: "0")
    monkeypatch.setattr(service, "_run", lambda _job, _workdir: {"ok": True, "files": []})
    call = {"name": "gancio", "ready": {"shape": "hook", "reach": 70, "tip": 20}}
    done = service.run("build", str(tmp_path), call)
    drawn = tmp_path / "cad-gancio" / "gancio-mm.png"
    assert drawn.is_file() and "cad-gancio/gancio-mm.png" in done["measures"]
    # The script was changed by hand since: the old measures would send the screws to the wrong place.
    done = service.run("build", str(tmp_path), {"name": "gancio"})
    assert not drawn.exists() and "measures" not in done
    outside = tmp_path / "other.png"
    outside.write_bytes(b"mine")
    drawn.symlink_to(outside)
    with pytest.raises(CapabilityError, match = "linked"):
        service.run("build", str(tmp_path), call)
    assert outside.read_bytes() == b"mine"
