"""Offline evidence contracts. No labels, traces or benchmark results are inferred from weights."""
from pathlib import Path
from math import comb
from statistics import mean

import numpy as np

from .storage import MiB, canonical, coordinate, parse, require, sha

SKILLS = {"reasoning": ("solve", "retry"), "three-d": ("scene",)}


def read_json(path):
    path = Path(path)
    require(path.stat().st_size <= 32*MiB, "Evidence too large")
    return parse(path.read_bytes())


def read_traces(folder, source, target, source_id, baseline_id):
    folder = Path(folder)
    meta = read_json(folder/"capture.json")
    require(meta["schema"] == "weightlab.paired-forward/1" and meta["sourceId"] == source_id
            and meta["baselineId"] == baseline_id and meta["realForwardPass"] is True
            and meta["alignment"] == "utf8-prefix" and meta["routedOnly"] is True,
            "Expected matched, actually routed layer inputs for this pair")
    rows = meta["sampleIds"]
    require(isinstance(rows, list), "Expected a list of capture sample IDs")
    n, split = len(rows), meta["split"]
    require(type(split) is int and 64 <= split <= n-32 and n <= 8192 and
            all(isinstance(s, str) and s for s in rows) and len(set(rows)) == n,
            "Need 64 or more training and 32 or more disjoint holdout examples")

    def load(name, width):
        path = folder/(name+".npy")
        require(path.stat().st_size <= n*width*4+4096, "Oversized capture")
        array = np.load(path, allow_pickle=False, mmap_mode="r")
        require(array.shape == (n, width) and array.dtype == np.float32 and np.isfinite(array).all()
                and sha(array.tobytes()) == meta["sha256"][name], "Invalid activation file "+name)
        return array

    kimi = source["profile"] == "kimi"
    extra = None
    if kimi:
        mass = load("mass", 1)
        require(np.all((mass > 1e-6) & (mass <= 1)), "Invalid Kimi routing weights")
        extra = (load("other", 3584), mass)
    return load("donor", 7168 if kimi else source["hidden"]), load("receiver", target["hidden"]), split, extra


def record_traces(folder, report, sample_ids, split, **arrays):
    """For callers with matched real forward hooks, one routed position per independent prompt."""
    expected = {"donor", "receiver"}
    if report["source"]["profile"] == "kimi":
        expected.update(("mass", "other"))
    require(set(arrays) == expected, "Missing or unexpected activation plane")
    folder = Path(folder)
    folder.mkdir(mode=0o700)
    hashes = {}
    for name, values in arrays.items():
        a = np.asarray(values, dtype="<f4")
        hashes[name] = sha(a.tobytes())
        np.save(folder/(name+".npy"), a, allow_pickle=False)
    meta = dict(schema="weightlab.paired-forward/1", sourceId=report["sourceId"],
                baselineId=report["baselineId"], sampleIds=sample_ids, split=split,
                realForwardPass=True, alignment="utf8-prefix", routedOnly=True, sha256=hashes)
    (folder/"capture.json").write_bytes(canonical(meta))
    read_traces(folder, report["source"], report["target"], report["sourceId"], report["baselineId"])


def discover(data):
    if isinstance(data, dict) and data.get("schema") == "weightlab.routing-cases/1":
        from .identification import from_cases
        return from_cases(data)
    require(data["schema"] == "weightlab.routing/1" and data["realForwardPass"] is True
            and data["skill"] in SKILLS and data["revision"], "Need real, revision-bound routing counts")
    ranked = []
    seen = set()
    for row in data["slots"]:
        l, s = row["layer"], row["slot"]
        coordinate(l, s)
        require((l, s) not in seen, "Duplicate routing row")
        seen.add((l, s))
        hits, total, control, samples = (row[k] for k in ("hits", "tokens", "controlHits", "controlTokens"))
        require(all(type(x) is int for x in (hits, total, control, samples)) and 0 <= hits <= total
                and 0 <= control <= samples and min(total, samples) >= 100, "Invalid or insufficient routing counts")
        if hits >= 10:
            ranked.append(dict(layer=l, slot=s, rate=hits/total, control=control/samples,
                               excess=hits/total-control/samples))
    return dict(revision=data["revision"], skill=data["skill"], metric="routing enrichment, not skill proof",
                candidates=sorted(ranked, key=lambda row: -row["excess"]))


def evaluate(report, evidence):
    require(evidence["schema"] == "weightlab.paired-results/1" and evidence["realForwardPass"] is True
            and evidence["matchedSettings"] is True and evidence["heldOut"] is True
            and isinstance(evidence.get("cases"), list) and report.get("skill") in SKILLS
            and all(isinstance(report.get(k), str) and report[k].strip() for k in ("baselineId", "candidateId"))
            and report["baselineId"] != report["candidateId"]
            and all(evidence.get(k) == report[k] for k in ("baselineId", "candidateId", "skill")),
            "Results must compare this exact candidate to its unchanged baseline on held-out inputs")
    groups = {}
    seen = set()
    for row in evidence["cases"]:
        require(isinstance(row, dict) and isinstance(row.get("id"), str) and row["id"].strip()
                and row["id"] not in seen and isinstance(row.get("task"), str)
                and type(row.get("before")) is bool and type(row.get("after")) is bool,
                "Invalid or repeated paired trial")
        seen.add(row["id"])
        groups.setdefault(row["task"], []).append(row)
    skills = SKILLS[report["skill"]]
    require(set(groups) == {*skills, "general"}, "Missing skill or general regression controls")
    scores = {}
    for task, rows in groups.items():
        n = len(rows)
        require(100 <= n <= 4096, "Require 100–4096 real paired cases per task")
        wins = sum(r["after"] and not r["before"] for r in rows)
        losses = sum(r["before"] and not r["after"] for r in rows)
        changed = wins+losses
        p = sum(comb(changed, i) for i in range(wins, changed+1))/(1 << changed)
        scores[task] = dict(before=mean(r["before"] for r in rows), after=mean(r["after"] for r in rows),
                            count=n, wins=wins, losses=losses, gain=(wins-losses)/n, oneSidedP=p)
    better = all(scores[k]["gain"] >= .02 and scores[k]["oneSidedP"] < .05/len(skills) for k in skills)
    safe = scores["general"]["gain"] >= -.01
    return dict(scores=scores, candidateId=report["candidateId"], evidenceSha256=sha(canonical(evidence)),
                recommended=better and safe and report.get("beatsOriginal") is True,
                source="external paired outcomes, not independently authenticated")
