"""Versioned whole-model benchmark on independently supplied paired generations."""
from statistics import mean

from .evidence import SKILLS, evaluate
from .storage import canonical, require, sha


def benchmark(report, evidence):
    require(evidence["schema"] == "weightlab.model-trials/1" and
            all(evidence[k] is True for k in ("realForwardPass", "matchedSettings", "heldOut", "factChecked"))
            and all(evidence[k] == report[k] for k in ("originalId", "implantId", "skill"))
            and report["implantId"] and report["status"] == "experimental",
            "Need matched held-out generations and reviewed claims for this exact implant")
    tasks = (*SKILLS[report["skill"]], "general")
    require(isinstance(evidence["cases"], list) and 100*len(tasks) <= len(evidence["cases"]) <= 4096*len(tasks),
            "Need 100–4096 independent pairs per task")
    seen = set(report["sampleHashes"])
    groups = {k: [] for k in tasks}
    pairs = []
    for row in evidence["cases"]:
        uid, task = row["id"], row["task"]
        require(isinstance(uid, str) and 0 < len(uid) <= 256 and task in groups and sha(uid.encode()) not in seen,
                "Repeated, previously used or invalid sample")
        seen.add(sha(uid.encode()))
        for side in ("before", "after"):
            result = row[side]
            require(all(type(result[k]) is bool for k in ("passed", "hallucinated", "failed"))
                    and not (result["passed"] and (result["hallucinated"] or result["failed"])),
                    "Expected reviewed pass, hallucination and runtime failure flags")
        groups[task].append(row)
        pairs.append(dict(id=uid, task=task, before=row["before"]["passed"], after=row["after"]["passed"]))
    paired = evaluate(dict(baselineId=report["originalId"], candidateId=report["implantId"], skill=report["skill"]),
                      dict(schema="weightlab.paired-results/1", realForwardPass=True, matchedSettings=True, heldOut=True,
                           baselineId=report["originalId"], candidateId=report["implantId"], skill=report["skill"],
                           cases=pairs))["scores"]
    scores = {}
    alarms = []
    for task, cases in groups.items():
        s = paired[task]
        for side in ("before", "after"):
            rates = {flag: mean(row[side][flag] for row in cases) for flag in ("hallucinated", "failed")}
            s[side+"Rates"] = rates
            # An entirely failed run cannot earn factuality credit.
            s[side+"Score"] = 60*s[side] + 25*mean(
                not (row[side]["failed"] or row[side]["hallucinated"]) for row in cases) + 15*(1-rates["failed"])
        for flag in ("hallucinated", "failed"):
            s[flag+"Ids"] = [row["id"] for row in cases if row["after"][flag]][:20]
            if s["afterRates"][flag] > s["beforeRates"][flag] or (flag == "failed" and s["afterRates"][flag]):
                alarms.append(task+" / "+flag)
        if s["gain"] < -.01:
            alarms.append(task+" / accuracy regression")
        scores[task] = s
    strongest = max(tasks, key=lambda k: scores[k]["afterScore"])
    weakest = min(tasks, key=lambda k: scores[k]["afterScore"])
    result = dict(schema="weightlab.benchmark/1", originalId=report["originalId"], implantId=report["implantId"],
                evidenceSha256=sha(canonical(evidence)), tasks=scores, strongest=strongest, weakest=weakest,
                baselineScore=round(mean(s["beforeScore"] for s in scores.values()), 2),
                modelScore=round(mean(s["afterScore"] for s in scores.values()), 2), alarms=alarms,
                scope="External paired evaluations, not independently authenticated")
    if "riskCalibration" in evidence:
        result["reviewRisk"] = review_risk(report, evidence)
    return result


def review_risk(report, evidence):
    """Optional, independent calibration set for triaging reviewed candidate failures."""
    import numpy as np
    from .neural import risk_probe

    calibration = evidence["riskCalibration"]
    require(isinstance(calibration, list) and 88 <= len(calibration) <= 8192,
            "Provide 88–8192 independent calibration cases")
    seen = set(report["sampleHashes"])
    cases = evidence["cases"]
    for row in cases:
        seen.add(sha(row["id"].encode()))
    for row in calibration:
        key = row["id"]
        require(isinstance(key, str) and 0 < len(key.strip()) <= 256 and sha(key.encode()) not in seen,
                "Risk calibration overlaps benchmark or training")
        seen.add(sha(key.encode()))
        require(all(type(row["after"][k]) is bool for k in ("hallucinated", "failed")),
                "Expected reviewed candidate outcomes")
    width = len(calibration[0]["riskFeatures"])
    require(1 <= width <= 64, "Expected 1–64 features recorded before grading")
    def unpack(rows):
        require(all(isinstance(r["riskFeatures"], list) and len(r["riskFeatures"]) == width
                    and all(type(x) in (int, float) and abs(x)<=1e12 for x in r["riskFeatures"])
                    for r in rows), "Expected finite, aligned features")
        return (np.asarray([r["riskFeatures"] for r in rows], dtype=np.float64),
                np.asarray([r["after"]["failed"] or r["after"]["hallucinated"] for r in rows]))
    train, errors = unpack(calibration)
    test, outcomes = unpack(cases)
    return risk_probe(train, errors, test, outcomes, np.full(len(train), errors.mean()),
                      np.full(len(test), errors.mean()))
