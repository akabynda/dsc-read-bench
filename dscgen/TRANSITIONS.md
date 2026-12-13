# Mutator chain

Run `python -X utf8 -m dscgen.transitions --check` to validate the full chain against the protocol
and check both dependency tables. This command writes no files and renders no plots.

Run `python -X utf8 -m dscgen.transitions chain.html` at the repository root. Open the new
standalone HTML file locally. The command checks the [operation table](DEPENDENCIES.md) before
writing. Regenerate under a new filename after changing a mutator.

The first number is the step in the complete chain. The three-digit number identifies the item.
Search by item, key, title or stage. Search hides rows without skipping steps. Clear checkboxes to
skip individual steps, or use **Skip all** and include any subset. **Included only** hides skipped steps.
Select a name to inspect its nearest included neighbours, hooks and timing requirements.
**Known before execution** lists reads of a later item's selection and settings. For example, 001
checks the possible widths and sampling steps before choosing a count. The reader can also be a
callback such as `event-gap.place`. Item 021 shows the core preview `recording.plan` separately.
It runs after placement using a copy of the stream. Item 021 still runs once in the curve stage.
[Panel rules](RULES.md) record changes and tighter ranges.
An ordered pair of operations describes execution when both apply. The page never runs a plot.

## Check a recorded order

```python
from dscgen import MUTATORS
from dscgen.chain import check_chain, ordered_keys

full = ordered_keys(MUTATORS)
check_chain(MUTATORS, full, expected=MUTATORS)
keys = ["jump", "record-step", "curve-left-end"]
selected = ordered_keys(MUTATORS, keys)
assert selected == ("record-step", "curve-left-end", "jump")
check_chain(MUTATORS, selected, expected=keys)
check_chain(MUTATORS, ["record-step", "jump"])
```

Without `expected`, any subsequence passes, including the empty one. With `expected`, every
specified item must occur exactly once. Unknown keys, duplicates and reversals raise `ValueError`.
Use `cfg.on_keys()` for the configured selection. For a finished panel, check `scene.applied_keys`
against `[k for k, run in scene.runs.items() if run.applied]` to account for probability draws.

A registered mutator enters the chain by its [sorting key](mutator.py). Add timing requirements
to the operation table and run
`python -X utf8 -m pytest -q dscgen/tests/test_transitions.py dscgen/tests/test_mutator_graph.py dscgen/tests/test_rules.py`.
These tests build plans with each step omitted in turn and check representative calls and rule records.
