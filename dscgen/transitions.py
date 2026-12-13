"""Explore possible mutator paths and compare them with the generator's apply order."""
import argparse
import ast
import inspect
import json
import re
from itertools import permutations, product
from pathlib import Path

from . import MUTATORS
from .mutator import STAGES

DOC = Path(__file__).with_name("DEPENDENCIES.md")
TEMPLATE = Path(__file__).with_name("transitions.html")


def layers(registry):
    """The keys in each stage, in pipeline order. Empty stages still have a skip vertex."""
    groups = {stage: [] for stage in STAGES}
    for m in sorted(registry.values(), key=lambda m: m.run_order):
        groups[m.stage].append(m.key)
    return groups


def edges(groups):
    """Local choices. A complete path also needs the history check in check_path."""
    previous = ["START"]
    for stage, keys in groups.items():
        current = [f"{stage}:Ø", *keys]
        yield from product(previous, current)
        yield from permutations(keys, 2)
        previous = current
    yield from product(previous, ["END"])


def check_path(path, arrows):
    """Check a complete path of vertex names including START, each empty stage and END."""
    if not path or path[0] != "START" or path[-1] != "END":
        raise ValueError("expected START and END")
    arrows = frozenset(arrows)
    seen = {"START"}
    for a, b in zip(path, path[1:]):
        if b in seen:
            raise ValueError(f"repeated vertex {b}")
        if (a, b) not in arrows:
            raise ValueError(f"no transition {a} -> {b}")
        seen.add(b)


def check_coverage(groups, registry):
    """Every key on its own must be reachable and lead to END via the other skips."""
    positions = {key: stage for stage, keys in groups.items() for key in keys}
    if tuple(groups) != STAGES or len(positions) != sum(map(len, groups.values())):
        raise ValueError("missing or reordered stages, or duplicate keys")
    expected = {key: m.stage for key, m in registry.items()}
    if positions != expected:
        raise ValueError(f"key/stage mismatch: {positions.items() ^ expected.items()}")
    arrows = frozenset(edges(groups))
    empty = ["START", *(f"{stage}:Ø" for stage in STAGES), "END"]
    check_path(empty, arrows)
    for i, keys in enumerate(groups.values(), 1):
        for key in keys:
            path = empty.copy()
            path[i] = key
            check_path(path, arrows)
    return len(arrows)


def registrations(apply):
    """Literal hook registrations in apply, marking those inside nested callbacks for separate review."""
    root = ast.parse(inspect.getsource(apply)).body[0]
    nested = {node for fn in ast.walk(root) if fn is not root and isinstance(fn, (ast.FunctionDef, ast.Lambda))
              for node in ast.walk(fn)}
    points, deferred = set(), set()
    for call in ast.walk(root):
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Attribute):
            continue
        if call.func.attr == "on_axes_ready":
            hooks = {"draw_labels", "axes_ready"}
        elif call.func.attr == "on":
            hooks = {ast.literal_eval(call.args[0])}
        else:
            continue
        points.update(hooks)
        if call in nested:
            deferred.update(hooks)
    return points, deferred


def orders_apply(source, target, registry):
    """Can reversing two same-stage keys reverse this dependency?"""
    a, _, hook = source.partition(".")
    b, _, other = target.partition(".")
    if a == b or registry[a].stage != registry[b].stage or hook != other:
        return False
    if not hook:
        return True
    for key in (a, b):
        points, deferred = registrations(registry[key].apply)
        if hook not in points or hook in deferred:
            return False
    return True


def dependencies(doc, registry):
    """Read the labelled operation arrows checked by tests/test_mutator_graph.py."""
    diagrams = re.findall(r"^```mermaid\n(.*?)^```$", doc, re.M | re.S)
    rows = []
    for diagram in diagrams:
        header, *lines = diagram.splitlines()
        if header not in ("flowchart LR", "flowchart TD") or not lines:
            raise ValueError("expected a flowchart with edges")
        for line in lines:
            match = re.fullmatch(r"\s*([\w.-]+) -->\|([a-zA-Z][a-zA-Z ]*)\| ([\w.-]+)", line)
            if not match:
                raise ValueError(f"bad dependency: {line}")
            source, resource, target = match.groups()
            for node in (source, target):
                if node.partition(".")[0] not in registry:
                    raise ValueError(f"unknown mutator in {node}")
            rows.append((source, resource, target))
    if not rows or len(diagrams) != doc.count("```mermaid"):
        raise ValueError("missing dependency diagram or closing fence")
    return rows


# Conditions observed with the generator's fixed order. Selection alone cannot predict a failure.
RISKS = {
    ("line-breaks", "x-unit"): "Switching between °C and K can erase a break, extend the line and leave "
                              "a visible peak marked as inside the gap.",
    ("line-breaks", "return-loop"): "Return events lack in_break flags even for points in a gap.",
    ("curve-left-end", "return-loop"): "The shortened recording can exclude a return peak or onset "
                                      "that is still labelled inside the axes.",
    ("dpi", "two-color"): "Resampling before thresholding can erase peaks and scale markings.",
    ("curve-thickness", "dpi", "two-color"): "With a thin line, resampling and thresholding can leave "
                                             "the entire image white.",
    ("strips", "zoom-fragment"): "With multiple curves, the displayed magnification can overstate the "
                                 "vertical scale and the copy can cover the original.",
}


def page(registry):
    groups = layers(registry)
    rules = dependencies(DOC.read_text(encoding="utf-8"), registry)
    data = {
        "layers": groups,
        "edges": check_coverage(groups, registry),
        "items": {k: {"number": m.number, "title": m.title, "stage": m.stage,
                      "order": str(m.run_order[2]), "step": m.image_step, "stepIndex": m.run_order[1]}
                  for k, m in registry.items()},
        "dependencies": rules,
        "precedence": [(a, b) for a, _, b in rules if orders_apply(a, b, registry)],
        "risks": list(RISKS.items()),
    }
    # Keep the script element closed only by the template, even for HTML in a title.
    payload = json.dumps(data, allow_nan=False).replace("<", r"\u003c")
    return TEMPLATE.read_text(encoding="utf-8").replace("/*GRAPH*/", payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new standalone HTML file")
    args = parser.parse_args()
    html = page(MUTATORS)
    with args.output.open("x", encoding="utf-8") as output:
        output.write(html)


if __name__ == "__main__":
    main()
