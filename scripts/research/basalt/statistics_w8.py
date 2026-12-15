"""Pre-registered, paired comparisons. No training, simulated traces or row imputation."""

from __future__ import annotations

import json
import random
import statistics as st
from collections import defaultdict
from pathlib import Path

from adapter import ARMS, BENCH, TELEMETRY, intervention_signature, manifest
from adapter import rows as trace_rows
from gate import PROTOCOL, S, digest, need


def split_plan():
    """Select row indices strictly from published metadata before inspecting any examples."""
    groups = {}
    for f in PROTOCOL["data"]["files"]:
        task, tail = f["file"].split("/")
        part = tail.split("-")[0]
        size = S["discovery_per_task"] if part == "train" else S["holdout_per_task"]
        chosen = sorted(range(f["rows"]), key=lambda i: digest([S["seed"], f["sha256"], i]))[:size]
        groups[task + "/" + part] = chosen
    return {
        "schema": "weightlab.basalt.split.v1",
        "protocol_sha256": digest(PROTOCOL),
        "row_indices": groups,
    }


def paired(reference, intervention):
    """One binary pair per question; paired percentile bootstrap in rate units."""
    need(
        len(reference) == len(intervention) > 0
        and all(type(x) is bool for x in [*reference, *intervention]),
        "incomplete paired sample",
    )
    delta = [int(y) - int(x) for x, y in zip(reference, intervention)]
    n = len(delta)
    rng = random.Random(S["seed"])
    dist = sorted(sum(rng.choices(delta, k=n)) / n for _ in range(S["paired_bootstrap_repeats"]))
    return {
        "n": n,
        "reference_accuracy": sum(reference) / n,
        "arm_accuracy": sum(intervention) / n,
        "gain": sum(delta) / n,
        "ci95": [dist[int((len(dist) - 1) * p)] for p in (0.025, 0.975)],
        "right_to_wrong": delta.count(-1),
        "wrong_to_right": delta.count(1),
        "unchanged": delta.count(0),
    }


def _matched(items):
    first = items[0]
    for m in items[1:]:
        for key in (
            "protocol_sha256",
            "inputSha256",
            "task",
            "split",
            "group",
            "sampling",
            "prompt_tokens",
            "stage",
            "rep",
        ):
            need(first[key] == m[key], f"unmatched {key}")
        for key in ("name", "sm", "driver", "total_mib"):
            need(first["hardware"][key] == m["hardware"][key], "hardware/driver changed")
    need(len({m["binary_sha256"] for m in items if m["patched"]}) == 1, "patch build changed")


def _delta(x, y):
    return {k: None if x[k] is None or y[k] is None else y[k] - x[k] for k in TELEMETRY}


def _medians(ds):
    medians = {}
    for k in TELEMETRY:
        kept = [row[k] for row in ds if row[k] is not None]
        medians[k] = {"n": len(kept), "median": st.median(kept) if kept else None}
    return medians


def benchmark(root):
    """Exact output equivalence, implementation overhead and tiering, cold/warm separately."""
    rows = []
    grouped = defaultdict(list)
    all_match = True
    all_resident = True
    for rep in range(S["baseline_repetitions"]):
        for stage in ("cold", "warm"):
            batch = {a: manifest(Path(root) / a / f"{rep}-{stage}", require_trace=False) for a in BENCH}
            _matched(list(batch.values()))
            for _ in trace_rows(Path(root) / "traced" / f"{rep}-{stage}", batch["traced"]):
                pass
            for arm, m in batch.items():
                need(
                    m["arm"] == arm and m["rep"] == rep and m["stage"] == stage,
                    "mislabelled matched benchmark",
                )
            for left, right in (
                ("vanilla", "patched_off"),
                ("patched_off", "traced"),
                ("patched_off", "tiered"),
            ):
                a, b = batch[left], batch[right]
                exact = a["token_ids"] == b["token_ids"]
                lp = a["response_logprob_sha256"] == b["response_logprob_sha256"]
                all_match &= exact and lp
                v = [q["telemetry"]["vram_experts_bytes"] for q in (a, b)]
                changed = (None if None in v else v[1] < v[0]) if right == "tiered" else None
                if right == "tiered":
                    all_resident &= changed is True
                diff = _delta(a["telemetry"], b["telemetry"])
                rows.append(
                    {
                        "reference": left,
                        "arm": right,
                        "rep": rep,
                        "stage": stage,
                        "exact_tokens": exact,
                        "same_reported_logprobs": lp,
                        "observed_vram_expert_bytes_reduced": changed,
                        "telemetry_delta": diff,
                        "reference_metrics": a["telemetry"],
                        "arm_metrics": b["telemetry"],
                    }
                )
                grouped[(stage, right)].append(diff)
    return {
        "pairs": rows,
        "equivalence_passed": all_match,
        "tier_change_verified": all_resident,
        "median_deltas": {f"{stage}:{arm}": _medians(ds) for (stage, arm), ds in grouped.items()},
        "interpretation": "Matched comparisons only. No tier claim unless telemetry proves a change and outputs agree.",
    }


def heldout(root):
    """Abort on leakage, no-op drift, unmatched eligibility, missing arms or incomplete scoring."""
    root = Path(root)
    lock = json.loads((root / "lock.json").read_text())
    need(lock["plan"] == split_plan() and lock["study"] == S, "holdout split or protocol changed")
    marker = json.loads((root / "holdout.started").read_text())
    need(marker == {"preregistration_sha256": digest(lock)}, "missing or inconsistent holdout start")
    need(
        set(lock["derivatives"]) == {"identity_replay", "expert_placement"}, "missing sealed derivative"
    )
    groups = defaultdict(list)
    for task in (S["primary"], S["retention"]):
        for idx in lock["plan"]["row_indices"][task + "/test"]:
            gp = root / "test" / task / str(idx)
            items = {a: manifest(gp / a) for a in ARMS}
            _matched(list(items.values()))
            b, i = items["baseline"], items["identity_replay"]
            need(
                i["logit_count"] == b["logit_count"]
                and i["logits_sha256"] == b["logits_sha256"]
                and i["token_ids"] == b["token_ids"]
                and i["response_logprob_sha256"] == b["response_logprob_sha256"]
                and i["correct"] == b["correct"],
                "identity drift: not a valid experiment",
            )
            checks = {}
            for a, m in items.items():
                need(
                    m["arm"] == a
                    and m["placement"] == lock["placement"]
                    and m["binary_sha256"] == lock["binary_sha256"]
                    and m.get("derivation") == lock["derivatives"].get(a)
                    and m["task"] == task
                    and m["group"] == f"{task}/test/{idx}"
                    and m["preregistration_sha256"] == digest(lock),
                    "wrong held-out example or protocol",
                )
                need(m["inputSha256"] not in lock["discovery_prompt_hashes"], "discovery leakage")
                need(
                    m["answer_key"] == b["answer_key"]
                    and m["correct"] == (m["answer"] == m["answer_key"]),
                    "inconsistent score",
                )
                checks[a] = intervention_signature(gp / a, m)
            need(
                all(v == checks["baseline"] for v in checks.values()),
                "eligible token set/routing strength differs; retain raw files, do not pool",
            )
            groups[task].append(
                {
                    "group": b["group"],
                    "inputSha256": b["inputSha256"],
                    "intervention": checks["baseline"],
                    "scores": {a: m["correct"] for a, m in items.items()},
                    "deltas_vs_baseline": {
                        a: int(m["correct"]) - int(b["correct"]) for a, m in items.items()
                    },
                    "placement_minus_reroute": int(items["expert_placement"]["correct"])
                    - int(items["reroute_control"]["correct"]),
                    "telemetry": {a: m["telemetry"] for a, m in items.items()},
                }
            )
    hashes = [x["inputSha256"] for group in groups.values() for x in group]
    need(len(set(hashes)) == len(hashes), "duplicate held-out prompt")
    result = {}
    for task, records in groups.items():
        comparisons = {}
        for ref, arm in (
            ("baseline", "identity_replay"),
            ("baseline", "reroute_control"),
            ("baseline", "expert_placement"),
            ("reroute_control", "expert_placement"),
        ):
            report = paired([r["scores"][ref] for r in records], [r["scores"][arm] for r in records])
            report["median_paired_cost"] = _medians(
                [_delta(r["telemetry"][ref], r["telemetry"][arm]) for r in records]
            )
            comparisons[arm + "_vs_" + ref] = report
        result[task] = {
            "comparisons": comparisons,
            "exposed_questions": sum(r["intervention"]["count"] > 0 for r in records),
            "examples": records,
        }
    target = result[S["primary"]]["comparisons"]
    retention = result[S["retention"]]["comparisons"]["expert_placement_vs_baseline"]
    gained = all(
        target[k]["gain"] >= S["min_gain"] and target[k]["ci95"][0] > 0
        for k in ("expert_placement_vs_baseline", "expert_placement_vs_reroute_control")
    )
    retained = retention["ci95"][0] >= -S["max_retention_loss"]
    findings = []
    if result[S["primary"]]["exposed_questions"] == 0:
        findings.append("No held-out exposure; inconclusive.")
    if target["expert_placement_vs_reroute_control"]["gain"] <= 0:
        findings.append("Placement did not outperform rerouting.")
    if retention["gain"] < 0:
        findings.append("General check regressed; see paired counts and interval.")
    if not retained:
        findings.append("Retention non-inferiority was not established.")
    if not gained:
        findings.append("Target benefit threshold not established.")
    if not findings:
        findings.append("Preregistered criteria met for this pack, pair and task only.")
    return {
        "tasks": result,
        "findings": findings,
        "meets_thresholds": gained and retained and result[S["primary"]]["exposed_questions"] > 0,
    }
