"""Recompute published comparisons from tabular results. Requires Python 3.10+."""
import csv
from collections import defaultdict
from pathlib import Path
from math import isclose

from online_pilot.joint_rule import PRIMARY, matrix, confirm, check

RESULTS = Path(__file__).resolve().parent / "results"
JOINT = "joint_s42_01"
D = "diagnose_strategy_s42"


def rows(name, folder=JOINT):
    with (RESULTS / folder / (name + ".csv")).open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def key(r):
    return r["scenario"], r["day"], r["method"]


def verify():
    if not __debug__:
        raise RuntimeError("Run without -O so assertions are active.")
    check()
    scenarios = defaultdict(set)
    daily = {key(r): r for r in rows("daily")}
    assert len(daily) == len(rows("daily")) == 780
    for (s, d, m), r in daily.items():
        assert r["seed"] == "42" and s in PRIMARY and m in matrix()
        scenarios[s].add(d)
    assert [len(scenarios[s]) for s in PRIMARY] == [9, 17, 13]
    assert len(set.union(*scenarios.values())) == 36
    windows = defaultdict(list)
    for w in rows("windows"):
        windows[key(w)].append(w)
    assert len(windows) == len(daily) and sum(map(len, windows.values())) == 18420
    for k, r in daily.items():
        end = tokens = errors = 0
        for w in windows[k]:
            assert int(w["after"]) == end
            end = min(end + 10, int(r["trials"]))
            assert int(w["end"]) == end
            assert sum(int(w[f]) for f in ("insert", "delete", "replace")) == int(w["errors"])
            errors += int(w["errors"])
            tokens += int(w["tokens"])
            assert errors == int(w["cumulative_errors"])
            assert isclose(100 * errors / tokens, float(w["cumulative_per"]))
        assert (errors, tokens, end) == tuple(int(r[f]) for f in ("errors", "tokens", "trials"))
        assert isclose(100 * errors / tokens, float(r["per"]))
        assert int(daily[k[0], k[1], "B2"]["errors"]) - errors == int(r["fewer_vs_B2"])
    for r in rows("summary"):
        group = [daily[r["scenario"], d, r["method"]] for d in scenarios[r["scenario"]]]
        for f in ("errors", "tokens", "steps"):
            assert sum(int(a[f]) for a in group) == int(r[f])
        assert isclose(100 * int(r["errors"]) / int(r["tokens"]), float(r["PER"]))
    decisions = rows("decisions")
    assert len(decisions) == 882
    for r in decisions:
        assert confirm(int(r["trial_errors"]), int(r["incumbent_errors"])) == r["decision"]
    pairs = rows("ablation", D)
    assert len(pairs) == 1248
    for r in pairs:
        a, b = (int(daily[r["scenario"], r["day"], r[col]]["errors"])
                for col in ("with_method", "without_method"))
        assert (a, b, b - a) == tuple(int(r[c]) for c in ("with_errors", "without_errors", "gain"))
    for r in rows("forward", D):
        future = [w for w in windows[r["scenario"], r["day"], r["pick"]]
                  if int(w["after"]) >= int(r["observed"])]
        for f in ("errors", "tokens"):
            assert sum(int(w[f]) for w in future) == int(r[f])
    for s in PRIMARY:
        print(s, "full-day PER, %")
        for m in ("A0", "B2", "S3+B2", "A5+S3+B2", "T2+A5+S3+B2", "B2x6", "RULE"):
            a = [daily[s, d, m] for d in scenarios[s]]
            e, n = (sum(int(r[k]) for r in a) for k in ("errors", "tokens"))
            print(f"  {m:16} {e:6} / {n:6} = {100 * e / n:5.2f}")
        for pool in ("fixed3", "budget"):
            r = [x for x in rows("forward", D) if x["scenario"] == s and x["pool"] == pool
                 and x["selector"] == "direction" and x["observed"] == "10"]
            base = {x["day"]: x for x in rows("forward", D) if x["scenario"] == s
                    and x["pool"] == pool and x["selector"] == "meta" and x["observed"] == "10"}
            assert len(base) == len(r) == len(scenarios[s]) - 3
            saved = sum(int(base[x["day"]]["errors"]) - int(x["errors"]) for x in r)
            assert saved == sum(int(x["fewer_vs_meta"]) for x in r)
            print(f"  {pool} after 10, diagnostic vs metadata, errors saved {saved:+}")
    print("Verified 780 trajectories, 18,420 windows, 882 rule decisions and 1,248 contrasts.")


if __name__ == "__main__":
    verify()
