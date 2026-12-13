"""Validate operation timing and export the generator's single chain as a standalone HTML file."""
import argparse
import ast
import inspect
import json
from pathlib import Path
from textwrap import dedent

from . import MUTATORS, load
from .chain import check_chain, ordered_keys
from .scene import HOOKS

DOC = Path(__file__).with_name("DEPENDENCIES.md")
TEMPLATE = Path(__file__).with_name("transitions.html")

# One successful placement attempt, one parent followed by one branch. axes_ready is local to a single firing.
PHASES = ("plot", "events", "event_drawn", "place", "recording.plan", "events_placed", "curve_prepared", "curve", "truth",
          "curve_built", "branch_prepared", "layout", "layout_done", "draw", "draw_axes", "draw_curves",
          "draw_labels", "draw_layout", "draw_final", "image")


def _body(node):
    """Calls at this level. A callback runs only when its hook fires."""
    if isinstance(node, (ast.Lambda, ast.FunctionDef)):
        return
    if isinstance(node, ast.Call):
        yield node
    for child in ast.iter_child_nodes(node):
        yield from _body(child)


def _paths(fn, path=(), scope=None):
    """Literal registrations, following the local callbacks passed to on, including nested registrations."""
    body = fn.body if isinstance(fn.body, list) else [fn.body]
    for statement in body:
        for node in _body(statement):
            if isinstance(node.func, ast.Name) and node.func.id == "fit_labels":
                from .event_texts import fit_labels
                yield from _paths(_source(fit_labels), path)
            if not isinstance(node.func, ast.Attribute):
                continue
            if (ast.unparse(node.func) == "scene.rules.set" and len(node.args) >= 2
                    and isinstance(node.args[1], ast.Constant) and node.args[1].value == "place"):
                yield (*path, "place")
            elif node.func.attr == "on_axes_ready":
                yield (*path, "draw_labels")
                yield (*path, "axes_ready")
            elif node.func.attr == "on":
                point, callback = node.args[:2]
                route = (*path, ast.literal_eval(point))
                yield route
                if isinstance(callback, ast.Lambda):
                    yield from _paths(callback, route, scope or fn)
                elif isinstance(callback, ast.Name):
                    for child in ast.walk(scope or fn):
                        if isinstance(child, ast.FunctionDef) and child.name == callback.id:
                            yield from _paths(child, route, scope or fn)


def _source(fn):
    return ast.parse(dedent(inspect.getsource(fn))).body[0]


def registrations(m):
    """Possible registrations, including branches that register nothing for some parameter values."""
    if m.apply is None:
        return set()
    return set(_paths(_source(m.apply)))


def operation_order(registry):
    """Within a firing, callbacks run in order of registration, recursively back to the apply call."""
    # A core call between placement and events_placed, before item 021 consumes its own stream.
    ranks = {"recording.plan": (PHASES.index("recording.plan"),)}
    for position, key in enumerate(ordered_keys(registry)):
        m = registry[key]
        ranks[key] = (PHASES.index(m.stage), position)
        for route in sorted(registrations(m)):
            name = ".".join((key, *route))
            parent, point = name.rsplit(".", 1)
            if point not in HOOKS and point != "place":
                raise ValueError(f"unknown hook in {name}")
            phase = PHASES.index("draw_labels" if point == "axes_ready" else point)
            if ranks[parent][0] >= phase:
                raise ValueError(f"{parent} cannot register in time for {point}")
            ranks[name] = (phase, *ranks[parent])
            if point == "curve_prepared":
                ranks[f"{parent}.branch_prepared"] = (PHASES.index("branch_prepared"), *ranks[parent])
    return ranks


def dependencies(doc, ranks, *, settings=False):
    """Validate either execution timing or early reads of options from later steps."""
    rows = []
    reading_settings = False
    for line in doc.splitlines():
        if line.startswith(("| Reader |", "| Before |")):
            reading_settings = line.startswith("| Reader |")
            continue
        if not line.startswith("| ") or reading_settings != settings:
            continue
        row = tuple(s.strip() for s in line.strip("|").split("|"))
        if len(row) != 3 or not all(row):
            raise ValueError(f"bad dependency: {line}")
        before, after, resource = row
        for op in (before, after):
            if op not in ranks:
                raise ValueError(f"unknown operation {op}")
        if settings and "." in after:
            raise ValueError(f"expected a mutator key for settings, got {after}")
        if before.endswith(".axes_ready") != after.endswith(".axes_ready"):
            raise ValueError("compare axes_ready only within the same firing")
        if ranks[before] >= ranks[after]:
            raise ValueError(f"{before} must precede {after} for {resource}")
        if row in rows:
            raise ValueError(f"duplicate dependency: {line}")
        rows.append(row)
    if not rows:
        raise ValueError("missing settings table" if settings else "missing operation table")
    return rows


def chain_data(registry):
    ranks = operation_order(registry)
    doc = DOC.read_text(encoding="utf-8")
    rules = dependencies(doc, ranks)
    settings = dependencies(doc, ranks, settings=True)
    items = []
    operations = sorted(ranks, key=ranks.get)
    for key in ordered_keys(registry):
        m = registry[key]
        hooks = [name[len(key) + 1:] for name in operations if name.startswith(key + ".")]
        items.append(dict(key=key, number=m.number, title=m.title, stage=m.stage, step=m.image_step, hooks=hooks))
    return dict(items=items, rules=rules, settings=settings)


def page(registry):
    payload = json.dumps(chain_data(registry), allow_nan=False).replace("<", r"\u003c")
    return TEMPLATE.read_text(encoding="utf-8").replace("/*CHAIN*/", payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("output", nargs="?", type=Path, help="new standalone HTML file")
    action.add_argument("--check", action="store_true", help="check the protocol and timing without writing files")
    args = parser.parse_args()
    if args.check:
        data = chain_data(MUTATORS)
        keys = [item["key"] for item in data["items"]]
        check_chain(MUTATORS, keys, expected=load().mutators)
        print(f"{len(keys)} steps, {len(data['rules'])} timing checks, {len(data['settings'])} early settings reads")
        return
    html = page(MUTATORS)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(html)


if __name__ == "__main__":
    main()
