"""Build a single-file offline dashboard from the public tables."""
from pathlib import Path
import json
from verify import rows, D

root = Path(__file__).resolve().parent
data = {}
for r in rows("cases", D):
    data.setdefault(r["scenario"], {})[r["day"]] = dict(
        methods={}, features={}, pick=r["daily_pick"], rank=r["rank18"], best=r["best_all"])
for r in rows("daily"):
    data[r["scenario"]][r["day"]]["methods"][r["method"]] = [
        *[int(r[k]) for k in ("insert", "delete", "replace", "errors", "tokens", "steps")], []]
for r in rows("windows"):
    data[r["scenario"]][r["day"]]["methods"][r["method"]][-1].append(
        [int(r["end"]), int(r["cumulative_errors"]), round(float(r["cumulative_per"]), 3)])
for r in rows("diagnostics", D):
    data[r["scenario"]][r["day"]]["features"][r["feature"]] = [
        r[k] for k in ("within", "q05", "cross_ratio", "tier", "pct")]
for r in rows("forward", D):
    if r["pool"] == "fixed3" and r["observed"] == "10" and r["selector"] in ("meta", "direction"):
        data[r["scenario"]][r["day"]][r["selector"]] = [r["pick"], int(r["errors"])]
text = (root / "dashboard.html.in").read_text(encoding="utf8")
encoded = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
(root / "index.html").write_text(text.replace("__DATA__", encoded), encoding="utf8", newline="\n")
