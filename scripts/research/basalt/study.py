"""Run in stages; the CPU path cannot launch a model or access test examples."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from adapter import ARMS, BENCH, ingest, manifest
from gate import GIB, PROTOCOL, Blocked, M, S, digest, need, preflight, write_once
from placement import compatibility, derive, pair, verify_pack
from runner import run_one, server, verify_build
from statistics_w8 import benchmark, heldout, split_plan

CHOICE = "Choose the correct answer. Respond with exactly one capital letter, no punctuation or explanation.\n"
BENCH_PROMPT = "Explain the reasoning in several complete sentences, then give the correct letter.\n"


def _data_path(data, info):
    from gate import sha

    p = Path(data) / info["file"]
    need(
        p.is_file() and p.stat().st_size == info["bytes"] and sha(p) == info["sha256"],
        "missing or stale licensed ARC file: " + info["file"],
    )
    return p.resolve()


def examples(data, part, *, test_marker=None):
    """Only call with test after marking the locked, single-use final attempt."""
    need(
        part == "train" or (part == "test" and test_marker and test_marker.is_file()),
        "test split is locked",
    )
    import duckdb

    plan = split_plan()
    output = []
    seen = set()
    for info in PROTOCOL["data"]["files"]:
        task, name = info["file"].split("/")
        if not name.startswith(part + "-"):
            continue
        file = _data_path(data, info)
        # Only single, hash-checked local Parquet files, no extension loading.
        with duckdb.connect(
            ":memory:",
            config={"autoinstall_known_extensions": "false", "autoload_known_extensions": "false"},
        ) as db:
            ids = plan["row_indices"][task + "/" + part]
            indexed = db.execute(
                "SELECT file_row_number, question, choices, answerKey FROM read_parquet(?, file_row_number=true) WHERE file_row_number IN (SELECT unnest(?)) ORDER BY file_row_number",
                [str(file), ids],
            ).fetchall()
            need(len(indexed) == len(ids), "ARC split length mismatch")
            for index, q, choices, key in indexed:
                if isinstance(choices, list):
                    choices = {k: [c[k] for c in choices] for k in ("label", "text")}
                labels, texts = choices["label"], choices["text"]
                need(
                    1 < len(labels) == len(texts) <= 26
                    and key in labels
                    and len(set(labels)) == len(labels),
                    "ambiguous ARC question",
                )
                raw = (
                    q.strip()
                    + "\n"
                    + "\n".join(chr(65 + j) + ". " + text.strip() for j, text in enumerate(texts))
                )
                s = digest(raw)
                need(s not in seen, "duplicate selected ARC prompt")
                seen.add(s)
                output.append(
                    {
                        "task": task,
                        "split": part,
                        "index": index,
                        "group": f"{task}/{part}/{index}",
                        "prompt": CHOICE + raw,
                        "key": chr(65 + labels.index(key)),
                    }
                )
    return output


def _write_plan(work):
    need(not work.exists(), "new private experiment directory required")
    work.mkdir(mode=0o700, parents=True)
    write_once(work / "plan.json", split_plan())


def _gate(root, pack, work, policy, patched=True):
    binary = verify_build(root, patched)
    gate = preflight(binary, work, pack, policy)
    need(gate["mode"] == "LIVE_BASALT", "REPLAY_ONLY: " + "; ".join(gate["blockers"]))
    return gate


def discovery_profiles(work):
    """No labels, test access or inference. Rows are training questions; columns are experts."""
    import numpy as np

    hashes, rows = [], []
    for task in (S["primary"], S["retention"]):
        for idx in sorted(split_plan()["row_indices"][task + "/train"]):
            d = work / "discovery" / task / str(idx)
            m = manifest(d)
            need(
                m["arm"] == "discovery" and m["group"] == f"{task}/train/{idx}" and m["task"] == task,
                "discovery identity mismatch",
            )
            hashes.append(m["inputSha256"])
            layers = [r for r in ingest(d)["layers"] if r["phase"] == "prefill"]
            need(len(layers) == M["layers"], "incomplete discovery layers")
            rows.append([np.asarray(r["gateMassByExpert"]) / r["routePositions"] for r in layers])
    need(len(set(hashes)) == len(hashes), "duplicate discovery inputs")
    return np.stack(rows), hashes


def shortlist(work):
    """Rank candidates for review by exposure imbalance only, not expected quality."""
    import numpy as np

    profiles, _ = discovery_profiles(Path(work))
    n = S["discovery_per_task"]
    candidates = []
    for layer in range(M["layers"]):
        p = profiles[:, layer, :]
        eligible = np.flatnonzero((p > 0).sum(axis=0) >= S["minimum_selected_prompts"])
        if len(eligible) < 2:
            continue
        x = p[:, eligible]
        norm = x / np.linalg.norm(x, axis=0)
        sim = norm.T @ norm
        contrast = x[:n].mean(axis=0) - x[n:].mean(axis=0)
        # Use opposite task contrasts and similar router profiles. No labels enter this ranking.
        strength = contrast[:, None] - contrast[None, :]
        valid = (contrast[:, None] > 0) & (contrast[None, :] < 0) & (sim >= S["min_router_cosine"])
        if valid.any():
            i, j = np.unravel_index(np.argmax(np.where(valid, strength, -np.inf)), valid.shape)
            candidates.append(
                {
                    "layer": layer,
                    "target": int(eligible[i]),
                    "donor": int(eligible[j]),
                    "discovery_contrast": float(strength[i, j]),
                    "router_cosine": float(sim[i, j]),
                }
            )
    return sorted(candidates, key=lambda x: -x["discovery_contrast"])[:8]


def _benchmark(work, args, normal):
    data = examples(args.data, "train")
    ex = dict(data[0])
    ex["prompt"] = BENCH_PROMPT + ex["prompt"][len(CHOICE) :]
    base = work / "benchmark"
    base.mkdir(exist_ok=False)
    vanilla = _gate(args.vanilla, args.pack, work, "default", False)
    tight = _gate(args.patched, args.pack, work, "constrained")
    for name, gate in (("vanilla", vanilla), ("patched", normal), ("constrained", tight)):
        write_once(base / (name + ".json"), gate)
    for rep in range(S["baseline_repetitions"]):
        # Rotate position; do not always give the last method a warm filesystem.
        for arm in BENCH[rep:] + BENCH[:rep]:
            g = vanilla if arm == "vanilla" else tight if arm == "tiered" else normal
            engine = args.vanilla if arm == "vanilla" else args.patched
            with server(engine, g, args.pack, arm, base) as session:
                for stage in ("cold", "warm"):
                    run_one(session, base / arm / f"{rep}-{stage}", g, arm, ex, stage=stage, rep=rep)
    result = benchmark(base)
    write_once(base / "comparison.json", result)
    need(result["equivalence_passed"], "output drift detected; inspect comparison.json")
    if not result["tier_change_verified"]:
        print("No hardware tier claim: matched expert residency change not observed.")


def _discover(work, args, gate):
    need(
        benchmark(work / "benchmark")["equivalence_passed"], "trace-off or overhead comparison drifted"
    )
    data = examples(args.data, "train")
    out = work / "discovery"
    out.mkdir(exist_ok=False)
    write_once(out / "gate.json", gate)
    with server(args.patched, gate, args.pack, "discovery", out) as session:
        for ex in data:
            run_one(
                session,
                out / ex["task"] / str(ex["index"]),
                gate,
                "discovery",
                ex,
                stage="discovery",
                rep=0,
            )


def _seal(work, args, gate):
    need(not (work / "lock.json").exists(), "experiment already sealed")
    need(benchmark(work / "benchmark")["equivalence_passed"], "unresolved instrumentation drift")
    need(
        shutil.disk_usage(work).free >= 2 * M["bytes"] + 4 * GIB,
        "need two derivative packs and a 4 GiB margin",
    )
    where = pair(*args.pair)
    all_profiles, hashes = discovery_profiles(work)
    profiles = all_profiles[:, where["layer"], [where["target"], where["donor"]]].tolist()
    checks = compatibility(args.pack, where, profiles)
    derivatives = {}
    for arm in ("identity_replay", "expert_placement"):
        path = work / (arm + ".basalt")
        derivatives[arm] = derive(args.pack, path, where, profiles, identity=(arm == "identity_replay"))
    # A discovery-only head equality rehearsal before opening any test files.
    example = examples(args.data, "train")[0]
    checksums = []
    for arm in ("baseline", "identity_replay"):
        p = work / "identity_replay.basalt" if arm == "identity_replay" else args.pack
        with server(args.patched, gate, p, arm, work, where) as session:
            from runner import pilot_identity

            checksums.append(pilot_identity(session, example))
    need(checksums[0] == checksums[1], "discovery identity drift; holdout remains closed")
    lock = {
        "schema": "weightlab.basalt.lock.v1",
        "plan": split_plan(),
        "placement": where,
        "compatibility": checks,
        "derivatives": derivatives,
        "discovery_prompt_hashes": hashes,
        "pilot": checksums[0],
        "binary_sha256": gate["binary_sha256"],
        "template_sha256": digest(CHOICE),
        "study": S,
    }
    write_once(work / "lock.json", lock)
    print("Sealed preregistration SHA-256 (canonical JSON):", digest(lock))


def _final(work, args, gate):
    lock = json.loads((work / "lock.json").read_text())
    need(
        digest(lock) == args.lock_sha
        and lock["plan"] == split_plan()
        and lock["binary_sha256"] == gate["binary_sha256"]
        and lock["template_sha256"] == digest(CHOICE)
        and lock["study"] == S
        and set(lock["derivatives"]) == {"identity_replay", "expert_placement"},
        "lock, protocol or build mismatch",
    )
    need(benchmark(work / "benchmark")["equivalence_passed"], "unresolved implementation drift")
    need(
        not (work / "holdout.started").exists() and not (work / "test").exists(),
        "holdout already attempted, no rerun",
    )
    for arm, receipt in lock["derivatives"].items():
        need(
            receipt["derived"]["sha256"] == M["sha256"]
            if arm == "identity_replay"
            else receipt["derived"]["sha256"] != M["sha256"],
            "invalid sealed treatment",
        )
        need(
            verify_pack(work / (arm + ".basalt"), receipt["derived"]["sha256"]) == receipt["derived"],
            "derivative checksum mismatch",
        )
    # Check raw artifact integrity, not labels, prior to a one-shot final run.
    for f in PROTOCOL["data"]["files"]:
        if "/test-" in f["file"]:
            _data_path(args.data, f)
    need(shutil.disk_usage(work).free >= 4 * GIB, "at least 4 GiB free required for receipts")
    marker = work / "holdout.started"
    write_once(marker, {"preregistration_sha256": digest(lock)})
    records = examples(args.data, "test", test_marker=marker)
    out = work / "test"
    out.mkdir(exist_ok=False)
    write_once(out / "gate.json", gate)
    for arm in ARMS:
        receipt = lock["derivatives"].get(arm)
        p = work / (arm + ".basalt") if receipt else args.pack
        with server(args.patched, gate, p, arm, out, lock["placement"]) as session:
            for ex in records:
                dest = out / ex["task"] / str(ex["index"])
                m = run_one(
                    session,
                    dest / arm,
                    gate,
                    arm,
                    ex,
                    stage="test",
                    rep=0,
                    where=lock["placement"],
                    receipt=receipt,
                    lock=lock,
                )
                if arm == "identity_replay":
                    b = manifest(dest / "baseline")
                    need(
                        m["token_ids"] == b["token_ids"]
                        and m["logits_sha256"] == b["logits_sha256"]
                        and m["correct"] == b["correct"],
                        "identity drift: stop; do not repeat holdout",
                    )
    report = heldout(work)
    write_once(work / "result.json", report)
    print(*report["findings"], sep="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "step",
        choices=("plan", "benchmark", "discover", "shortlist", "seal", "final", "replay", "report"),
    )
    parser.add_argument("--work", required=True, type=Path)
    for name in ("patched", "vanilla", "pack", "data"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--pair", nargs=3, type=int, metavar=("LAYER", "A", "B"))
    parser.add_argument("--lock-sha")
    args = parser.parse_args()
    work = args.work.resolve()
    need(
        not work.is_relative_to(Path(__file__).resolve().parents[3]),
        "keep private evidence outside the WeightLab source tree",
    )
    if args.step == "plan":
        _write_plan(work)
        print("Selection committed from file metadata only:", work / "plan.json")
        return
    if args.step == "replay":
        print(json.dumps(ingest(work), indent=2))
        return
    if args.step == "shortlist":
        print(json.dumps(shortlist(work), indent=2))
        return
    if args.step == "report":
        print(json.dumps(heldout(work), indent=2))
        return
    need(json.loads((work / "plan.json").read_text()) == split_plan(), "missing or changed plan")
    need(args.patched and args.pack and args.data, "pass --patched --pack --data")
    need(args.step != "benchmark" or args.vanilla, "pass --vanilla for matched controls")
    need(args.step != "seal" or args.pair, "supply a discovery-only --pair")
    gate = _gate(args.patched, args.pack, work, "default")
    {"benchmark": _benchmark, "discover": _discover, "seal": _seal, "final": _final}[args.step](
        work, args, gate
    )


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except (Blocked, OSError, KeyError, ImportError, ValueError) as exc:
        raise SystemExit(f"BLOCKED: {exc}") from exc
