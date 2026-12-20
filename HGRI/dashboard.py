"""Build two standalone bilingual pages from the published tables."""
from pathlib import Path
import json

from verify import D, rows

ROOT = Path(__file__).resolve().parent
PAGES = ROOT.parent
interventions = {}
diagnoses = {}


def lookup(data, row):
    return data[row["scenario"]][row["day"]]


for r in rows("cases", D):
    sc, day = r["scenario"], r["day"]
    interventions.setdefault(sc, {})[day] = dict(methods={}, decisions=[])
    diagnoses.setdefault(sc, {})[day] = dict(
        features={}, errors={}, pick=r["daily_pick"], rank=int(r["rank8"]),
        rank18=int(r["rank18"]), best18=r["best_all"],
        drop={m: int(r["drop_" + m]) for m in ("A5", "S3", "T2", "B2")},
        flags={m: int(r["flag_" + m]) for m in ("A5", "S3", "T2")},
        tokens=int(r["tokens"]), previous=r["previous"])

for r in rows("daily"):
    lookup(interventions, r)["methods"][r["method"]] = [
        *[int(r[k]) for k in ("insert", "delete", "replace", "errors", "tokens", "steps")], []]
    if r["method"] not in ("RULE", "B2x6"):
        lookup(diagnoses, r)["errors"][r["method"]] = int(r["errors"])

for r in rows("windows"):
    lookup(interventions, r)["methods"][r["method"]][-1].append(
        [int(r["end"]), int(r["cumulative_errors"]), round(float(r["cumulative_per"]), 3),
         int(r["errors"]), round(float(r["per"]), 3)])

for r in rows("decisions"):
    lookup(interventions, r)["decisions"].append(
        [r[k] for k in ("after", "end", "trial", "incumbent", "trial_errors",
                        "incumbent_errors", "decision", "next_action")])

for r in rows("diagnostics", D):
    lookup(diagnoses, r)["features"][r["feature"]] = {
        k: r[k] for k in ("within", "q05", "cross_ratio", "tier", "pct", "strong")}

for r in rows("cases", D):
    d = lookup(diagnoses, r)
    pool = [k for k in d["errors"] if "B2" in k and "A4" not in k]
    assert len(pool) == len(d["features"]) == 8
    assert d["errors"][d["pick"]] - min(d["errors"][k] for k in pool) == int(r["regret8"])
    assert len(lookup(interventions, r)["methods"]) == 20

shell = (ROOT / "dashboard.html.in").read_text(encoding="utf8")
for filename, view, data, title in (
        ("index.html", "intervention", interventions, "Calibration interventions · 校准干预"),
        ("diagnosis.html", "diagnosis", diagnoses, "Shift diagnostics · 偏移诊断")):
    fragment = (ROOT / (view + ".html.in")).read_text(encoding="utf8")
    html = shell.replace("__BODY__", fragment).replace("__TITLE__", title).replace("__VIEW__", view)
    encoded = json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    (PAGES / filename).write_text(html.replace("__DATA__", encoded), encoding="utf8", newline="\n")
