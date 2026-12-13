"""One strict order. A selection only removes steps, including across stage boundaries."""


def ordered_keys(registry, keys=None):
    """All keys, or the given selection, in the unique order of apply calls."""
    numbers = {}
    for key, m in registry.items():
        if key != m.key:
            raise ValueError(f"registry key {key!r} does not match {m.key!r}")
        if m.number in numbers:
            raise ValueError(f"duplicate item {m.number}: {numbers[m.number]} and {key}")
        numbers[m.number] = key
    chain = sorted(registry, key=lambda k: registry[k].run_order)
    if keys is None:
        return tuple(chain)
    selected = set()
    for key in keys:
        if key not in registry:
            raise ValueError(f"unknown mutator {key!r}")
        if key in selected:
            raise ValueError(f"duplicate mutator {key!r}")
        selected.add(key)
    return tuple(key for key in chain if key in selected)


def check_chain(registry, chain, *, expected=None):
    """Check a recorded subsequence. Pass expected=registry for full coverage or expected=keys for an exact set."""
    chain = tuple(chain)
    ordered = ordered_keys(registry, chain)
    if expected is not None:
        wanted = set(ordered_keys(registry, expected))
        if wanted != set(chain):
            raise ValueError(f"missing {sorted(wanted.difference(chain))}, unexpected {sorted(set(chain) - wanted)}")
    for step, (actual, required) in enumerate(zip(chain, ordered), 1):
        if actual != required:
            raise ValueError(f"step {step}: {required} must precede {actual}")
