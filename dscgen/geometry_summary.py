"""Scene counts from a stream of geometry reports in seed order."""


def _count(groups, keys, seed):
    # A contact can recur on multiple objects, panels and resolutions in one figure.
    for key in set(keys):
        row = groups.setdefault(key, dict(scenes=0, example_seed=seed))
        row["scenes"] += 1


def _count_mutators(mutators, report):
    # A key may run on one panel and miss its probability draw on another.
    for field, column in (("applied", "called"), ("skipped", "skipped"), ("pending", "pending")):
        for key in {key for panel in report["panels"] for key in panel[field]}:
            mutators[key][column] += 1
    for key in report["deferred"]:
        mutators[key]["deferred"] += 1


def summarize(reports):
    """Keep one example per finding, including failures before any geometry was available."""
    counts = dict(ok=0, warning=0, error=0, plot_failure=0, adjusted=0, retried=0, notices=0)
    examples, rules, notices, mutators = {}, {}, {}, {}
    summary = dict(requested=[], n=0, first_seed=None, last_seed=None, counts=counts, examples=examples,
                   mutators=mutators)
    for report in reports:
        seed, status = report["seed"], report["status"]
        if not summary["n"]:
            summary.update(requested=report["requested"], first_seed=seed)
            for key in report["requested"]:
                mutators[key] = dict(called=0, skipped=0, pending=0, deferred=0)
        _count_mutators(mutators, report)
        summary["n"] += 1
        summary["last_seed"] = seed
        counts[status] += 1
        if status != "ok":
            examples.setdefault(status, dict(seed=seed, reason=report["reason"]))
        if report["plot_failure"] is not None:
            counts["plot_failure"] += 1
            examples.setdefault("plot_failure", dict(seed=seed, reason=report["plot_failure"]))
        counts["adjusted"] += bool(report["adjustments"])
        counts["retried"] += bool(report["panel_failures"])
        counts["notices"] += bool(report["notices"])
        contacts = (c for check in report["checks"] for c in check["contacts"])
        _count(rules, ((c["rule"], c["severity"]) for c in contacts), seed)
        _count(notices, ((n["key"], n["reason"]) for n in report["notices"]), seed)
    summary["rules"] = [dict(rule=r, severity=s, **row) for (r, s), row in sorted(rules.items())]
    summary["notices"] = [dict(key=k, reason=r, **row) for (k, r), row in sorted(notices.items())]
    return summary
