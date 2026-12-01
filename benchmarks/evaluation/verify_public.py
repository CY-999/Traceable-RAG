"""Re-aggregate the published numeric benchmark records without model calls."""
from .common import PROTOCOL, PUBLISHED, SELECTION, P, digest, load
from .statistics import compare, summary

PAIRS = [("original", "plan"), ("original", "compact"),
         ("compact", "plan"), ("iterative", "plan")]


def main():
    records = load(PUBLISHED / "scored-items.json")
    selection = load(SELECTION)
    arms = records["main"]
    if list(arms) != P["methods"]:
        raise ValueError("Methods differ from the frozen protocol")
    for arm, rows in arms.items():
        if [r["qid"] for r in rows] != selection["qids"]:
            raise ValueError(f"Main question order differs from the selection for {arm}")
    if set(records["repeat"]) != {"original", "plan"}:
        raise ValueError("Missing or unexpected repeat method")
    repeat = {}
    for arm, rows in records["repeat"].items():
        old = {r["qid"]: r for r in arms[arm]}
        if sorted(r["qid"] for r in rows) != sorted(selection["repeat"]):
            raise ValueError(f"Repeat questions differ from the selection for {arm}")
        baseline = [old[r["qid"]] for r in rows]
        repeat[arm] = dict(main=summary(baseline), rerun=summary(rows), paired=compare(baseline, rows))
    rebuilt = dict(
        main={arm: summary(rows) for arm, rows in arms.items()},
        by_hop={str(h): {arm: summary([r for r in rows if r["hops"] == h]) for arm, rows in arms.items()}
                for h in (2, 3, 4)},
        paired={b + "-" + a: compare(arms[a], arms[b]) for a, b in PAIRS}, repeat=repeat,
    )
    if rebuilt != load(PUBLISHED / "summary.json"):
        raise ValueError("Recomputed aggregates differ from summary.json. Use the documented Python 3.12 environment.")
    final = load(PUBLISHED / "final-metrics.json")
    if any(final[key] != rebuilt[key] for key in rebuilt):
        raise ValueError("Recomputed aggregates differ from final-metrics.json")
    if final["protocol_sha256"] != digest(PROTOCOL) or final["cost_audit"] != load(PUBLISHED / "audit.json"):
        raise ValueError("Protocol fingerprint or published cost audit differs from final-metrics.json")
    print("Matched published summary: 408 main and 24 repeat predictions, hop strata and paired intervals.")


if __name__ == "__main__":
    main()
