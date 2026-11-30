"""Re-aggregate the published numeric benchmark records without model calls."""
from phase5.score import DATA, OUT, P, compare, load, summary

PAIRS = [("original", "plan"), ("original", "compact"),
         ("compact", "plan"), ("iterative", "plan")]


def main():
    records = load(OUT / "scored-items.json")
    selection = load(DATA / "selection.json")
    arms = records["main"]
    assert list(arms) == P["methods"]
    for rows in arms.values():
        assert [r["qid"] for r in rows] == selection["qids"]
    repeat = {}
    for arm, rows in records["repeat"].items():
        old = {r["qid"]: r for r in arms[arm]}
        assert set(r["qid"] for r in rows) == set(selection["repeat"])
        baseline = [old[r["qid"]] for r in rows]
        repeat[arm] = dict(main=summary(baseline), rerun=summary(rows), paired=compare(baseline, rows))
    rebuilt = dict(
        main={arm: summary(rows) for arm, rows in arms.items()},
        by_hop={str(h): {arm: summary([r for r in rows if r["hops"] == h]) for arm, rows in arms.items()}
                for h in (2, 3, 4)},
        paired={b + "-" + a: compare(arms[a], arms[b]) for a, b in PAIRS}, repeat=repeat,
    )
    assert rebuilt == load(OUT / "summary.json")
    print("Matched published summary: 408 main and 24 repeat predictions, hop strata and paired intervals.")


if __name__ == "__main__":
    main()
