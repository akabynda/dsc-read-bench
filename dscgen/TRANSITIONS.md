# Mutator paths

From the repository root, write a new file with
`python -X utf8 -m dscgen.transitions paths.html`. Open it locally. The HTML embeds a snapshot of
`MUTATORS`, [STAGES](mutator.py) and the [required operation order](DEPENDENCIES.md).
Select a stage to see its keys in generator order, or search across stages. Add keys in the desired
order. Select a key again to remove it, or use **Ø Skip** to clear its stage.

## Reading a path

- From `START` enter any vertex in the first stage. From any vertex go to any vertex in the
  next stage. Leave the last stage for `END`. There are no jumps or backward stage transitions.
- In one stage use either its `Ø` vertex alone or a nonempty sequence of distinct keys.
  Both directions exist between any two distinct keys. A path cannot revisit a key, even via
  a third key. This last rule needs the path history.
- `Ø` adds no mutator or random draw. The generator still runs the stage core and may call hooks
  registered earlier. An all-`Ø` path selects no mutators.
- For a stage with `n` keys there are `n(n−1)` directed internal edges. Adjacent stages with `n`
  and `m` keys have `(n+1)(m+1)` edges between them, including skips. Each endpoint links to
  the whole adjacent stage. The header counts directed edges.

Select **Try reversed noise order**, then **Reverse** in the curve stage. The two paths are distinct.
The [pipeline](pipeline.py) sorts selected `apply` calls by `run_order` in both cases. It compares
stage, image step (unspecified runs last), `order` (defaults to item number), then item number.
Thus `noise-grain` (order 18.5) precedes `noise-along` (19) so the change in strength multiplies
smoothed noise. Other orders may produce different results. A difference alone is no failure.

The page shows one panel's choices and the figure's image stage. It never runs `apply`, samples
parameters or checks outcomes. Three comparisons help interpret a structurally valid path.

- **Generator order** lists the fixed sequence for each stage where the path differs. Image step
  changes appear separately, including a return to an earlier step.
- **Required operation order** lists arrows for the active stage and selected pairs. Each arrow
  applies when both operations act on the named resource. A warning appears for a reversal within
  a stage between two `apply` calls or two direct registrations of the same hook. Different hooks
  and deferred registrations can run in a different order from `apply` and get no such warning.
- **Known risks** appear when all the named keys are selected. For instance, selecting
  `line-breaks` and `x-unit` in generator order still risks losing a break on a unit change.
  These notes describe observed conditions. They neither predict an individual plot nor forbid a path.

The documented arrows and conditions are selective. Passing the checks cannot prove compatibility.

## Checking a change

```python
from dscgen import MUTATORS
from dscgen.transitions import check_path, edges, layers

arrows = set(edges(layers(MUTATORS)))
check_path(["START", "curve-count", "events:Ø", "noise-along", "noise-grain",
            "layout:Ø", "draw:Ø", "jpeg", "END"], arrows)
```

A new registered key enters its stage automatically. Update the dependency index and any required
arrows. Record confirmed conditions in `RISKS` in [transitions.py](transitions.py).
Run `python -X utf8 -m pytest -q dscgen/tests/test_transitions.py dscgen/tests/test_mutator_graph.py`
and regenerate the page. The path tests compare every directed pair with the stage rule. The
dependency tests separately check documented operations and their ordering.
