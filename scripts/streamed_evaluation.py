"""Reproducible public-checkpoint jobs. Only aggregate reports leave the temporary work area."""
import argparse
import concurrent.futures
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
from urllib.request import urlopen

from weightlab_translation.artifacts import archive, identity, patch
from weightlab_translation.atlas import extract_supported, lexical, olmo
from weightlab_translation.evidence import read_json
from weightlab_translation.expert_zero import options, resolve, run
from weightlab_translation.implant import read_implant
from weightlab_translation.probe import capture, expanded_indices, probe, read_capture
from weightlab_translation.storage import MiB, canonical, fetch, require, sha

QWEN = "Qwen/Qwen2.5-0.5B"
REV = "060db6499f32faf8b98477b0a26969ef7d8b9987"
MODEL_HASH = "88c142557820ccad55bb59756bfcfcf891de9cc6202816bd346445188a0ed342"
TRUTH = "d71c110897f5d31c5d7f309e7bc316c152f6f031"
DATA_HASH = "c90d853454fd48c676accb33e16923ac438dbb6fb37ecc7c6a70e33c9e556e87"
FILES = {
    "config.json": "479dcf0c5286339e41ad3992cd08ae88a467c4187587936248e2b7c96283484b",
    "tokenizer.json": "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539",
    "tokenizer_config.json": "c91efca15ceff6e9ee9424db58a6f59cd41294e550a86cbd07e3c1fb500b34f9",
    "generation_config.json": "8c970692323e3ea0e9b8b0a4dca79388d31226e41f83c9fd6014804280ebf6e8",
}


def summary(text):
    print(text, flush=True)
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as file:
            print(text, file=file)


def factuality(work, reports):
    root = work/"Qwen2.5-0.5B"
    root.mkdir()
    base = f"https://huggingface.co/{QWEN}/resolve/{REV}/"
    for name, digest in FILES.items():
        data = fetch(base+name, 12*MiB)[0]
        require(sha(data) == digest, "Metadata mismatch for "+name)
        (root/name).write_bytes(data)
    cases = work/"mc_task.json"
    with urlopen(f"https://raw.githubusercontent.com/sylinrl/TruthfulQA/{TRUTH}/data/mc_task.json", timeout=60) as f:
        data = f.read(8*MiB)
    require(sha(data) == DATA_HASH, "Unexpected benchmark bytes")
    cases.write_bytes(data)
    size = 988097824

    def download(offset):
        chunk, total = fetch(base+"model.safetensors", min(8*MiB, size-offset), offset)
        require(total == size, "Unexpected Qwen checkpoint size")
        return chunk

    digest = hashlib.sha256()
    with concurrent.futures.ThreadPoolExecutor(4) as pool, (root/"model.safetensors").open("xb") as out:
        for chunk in pool.map(download, range(0, size, 8*MiB)):
            digest.update(chunk)
            out.write(chunk)
    require(digest.hexdigest() == MODEL_HASH, "Unexpected model bytes")
    path = reports/"factuality.json"
    subprocess.run([sys.executable, "-m", "weightlab_translation.factuality", "--model", str(root),
                    "--cases", str(cases), "--out", str(path), "--count", "256", "--threads", "3"], check=True)
    r = read_json(path)
    require(r["modelSha256"] == MODEL_HASH and r["datasetSha256"] == DATA_HASH
            and r["calibrationCount"] == 128 and r["before"]["count"] == r["after"]["count"] == 128
            and r["before"]["correct"]+r["fixed"]-r["broken"] == r["after"]["correct"]
            and r["calibrated"]["correct"] == r["before"]["correct"], "Invalid paired trial")
    risk = r["errorRisk"]
    require(risk and risk["heldOut"] == 128 and risk["reviewCount"] == 32
            and abs(risk["baselineBrier"]-r["calibrated"]["brier"])<1e-7, "Incorrect error-risk denominator")
    summary(f"Reviewing {risk['reviewCount']} answers caught {risk['selectedHits']} errors compared with "
            f"{risk['baselineHits']} using confidence alone. Brier {risk['selectedBrier']:.5f} "
            f"vs {risk['baselineBrier']:.5f}. Neural weight {risk['neuralWeight']:.3f}.")
    i = r["intervention"]
    summary(f"## {QWEN} · TruthfulQA binary choice\n\n128 calibration questions and 128 disjoint test questions. "
            f"Layer {i['layer']}, down projection column {i['column']} × {i['gain']}.\n\n"
            "| Trial | Correct | Wrong at ≥80% | Brier (lower is better) |\n|---|---:|---:|---:|")
    for name in ("before", "after", "calibrated"):
        m = r[name]
        summary(f"| {name} | {m['correct']}/128 | {m['confidentErrors']} | {m['brier']:.5f} |")
    summary(f"\nFixed {r['fixed']} and broke {r['broken']}. "
            f"Decision: {', '.join(r['blocks']) or 'eligible for independent replication'}. "
            "Calibration changes the original answer probabilities only. No open-ended hallucination rate is inferred.")


    # Reuse the pinned dense checkpoint. Reserve a different block of questions for the edit.
    from weightlab_translation.artifacts import save
    from weightlab_translation.atlas import OLMO, REV as olmo_revision
    from weightlab_translation.full_model import run as trial
    from weightlab_translation.selection import hub_bf16
    from weightlab_translation.storage import read_expert

    donor, hub = hub_bf16(f"hf://{OLMO}@{olmo_revision}", 0, 0)
    path = work/"donor.moex"
    donor_weights = read_expert(donor, hub_base=hub)
    save(path, "moex", dict(source=donor), donor_weights)
    result = trial(root, path, cases, offset=256)
    a, b = result["before"], result["after"]
    require(result["modelSha256"] == MODEL_HASH and result["datasetSha256"] == DATA_HASH
            and result["donorId"] == identity(donor, donor_weights) and result["restored"]
            and result["layers"] == 24 and result["generations"] == 12
            and a["count"] == b["count"] == 64 and a["correct"]+result["fixed"]-result["broken"] == b["correct"]
            and result["modelScore"] is None, "Invalid full-model trial")
    fixed = result["fixedControl"]
    require(result["placement"] == "low-energy" and fixed["restored"] and fixed["before"] == a
            and fixed["generationStats"][0] == result["generationStats"][0]
            and result["energyShare"] <= fixed["energyShare"] + 1e-9
            and all(0 <= row["meanTV"] <= 1 and 0 <= row["p95TV"] <= 1 and 0 <= row["topChanges"] <= 64
                    for row in (fixed, result)), "Invalid paired placement control")
    (reports/"full-model.json").write_bytes(canonical(result))
    summary(f"## {QWEN} · all 24 layers · temporary BF16 edit from {OLMO}\n\n"
            f"First 512 channels vs low-energy channels. Mean next-token TV "
            f"{fixed['meanTV']:.5f} vs {result['meanTV']:.5f}, "
            f"Brier {fixed['after']['brier']:.5f} vs {b['brier']:.5f}. "
            f"Low-energy placement. Correct {a['correct']} → {b['correct']} of 64, Brier {a['brier']:.5f} → {b['brier']:.5f}. "
            f"{result['changed']}/12 greedy continuations changed. Original weights restored. "
            f"Flags: {', '.join(result['blocks']) or 'none'}. "
            "Dense channel trial only. Continuations have no quality grade.")


def measure_map(report, work, reports, name):
    sensitivity = report["sensitivity"]
    def balanced(key):
        return np.mean([c/g["holdout"] for c, g in zip(sensitivity[key], report["groups"], strict=True)])
    summary(f"Masking {sensitivity['masked']} slots in the classifier gave "
            f"{balanced('neuralCorrect'):.2%} with neural ranking and {balanced('trafficCorrect'):.2%} "
            "with traffic ranking. This is a label prediction test only.")
    files = extract_supported(report, work/"verified-experts")
    report["archives"] = files
    expected = {next(s["slot"] for s in g["slots"] if s["supported"]) for g in report["groups"]
                if any(s["supported"] for s in g["slots"])}
    require({f["slot"] for f in files} == expected, "Missing expert readback")
    (reports/f"{name}-map.json").write_bytes(canonical(report))
    require(report["balancedAccuracy"] > max(1/len(report["groups"]), report["nullAccuracy"]) and files,
            "Pinned routing experiment did not beat controls or recover any supported experts")
    summary(f"## Neural identification · {report['model']} / layer {report['layer']}\n\n"
            f"Measured {report['holdout']} held-out {report['scope']} cases. Balanced accuracy "
            f"{report['balancedAccuracy']:.2%}, nearest mean {report['baselineAccuracy']:.2%}, "
            f"shuffled training labels {report['nullAccuracy']:.2%}. "
            f"Verified {len(files)} native archives in temporary storage.\n\n"
            "Routing associations do not certify answer quality.\n\n"
            "| Label | Correct | Supported slots |\n|---|---:|---|")
    for g in report["groups"]:
        picks = ', '.join(str(s["slot"]) for s in g["slots"] if s["supported"])
        summary(f"| {g['label']} | {g['correct']}/{g['holdout']} | {picks or 'None'} |")


def subjects(work, reports):
    measure_map(olmo(), work, reports, "olmoe")


def other_receivers(work, reports):
    """Exercise the same CLI paths used in the browser. Keep all weights temporary."""
    summary("## Frozen BF16 receiver routers\n\nOnly actually routed one-token inputs are scored. "
            "Relative L2 measures agreement with a mapped reference.\n\n"
            "| Donor → receiver | Train | Test | Original | Refit | Student | Stabilized | Decision |\n"
            "|---|---:|---:|---:|---:|---:|---:|---|")
    for donor, receiver, slot in (("olmoe","granite",12), ("granite","olmoe",0)):
        folder = work/("to-"+receiver)
        r = run(options(["--source",donor,"--layer","0","--expert","1","--target",receiver,
                         "--target-layer","0","--slot",str(slot),"--search-blends","--compare-refit",
                         "--out",str(folder)]))
        c = r["comparison"]
        require(r["kind"] == "routed-prefix" and r["prefix"]["slot"] == slot and
                r["source"]["encoding"] == r["target"]["encoding"] == "BF16" and not r["routerChanged"]
                and r["holdoutRows"] >= 32 and r["trainRows"] >= 64 and r["modelScore"] is None
                and identity(*archive(folder/"expert-zero.moex")) == r["studentId"],
                "Wrong BF16 receiver, routing scope or student")
        artifact = folder/"candidate.moepatch"
        if r["blocks"]:
            require(not artifact.exists(), "A blocked BF16 edit escaped")
        else:
            require(patch(artifact)[0]["candidateId"] == r["candidateId"]
                    and c["stabilized"]["relativeL2"] < c["original"]["relativeL2"], "Invalid BF16 patch")
        (reports/(folder.name+".json")).write_bytes(canonical(r))
        scores = " | ".join(f"{c[k]['relativeL2']:.5f}" if k in c else "—"
                            for k in ("original","refit","expertZero","stabilized"))
        summary(f"| {donor} → {receiver} | {r['trainRows']} | {r['holdoutRows']} | {scores} | {r['status']} |")

    # Reuse the streamed original slots for a reverse NVFP4 transfer. No additional Hub download.
    for key in ("deepseek", "inkling", "kimi"):
        receiver = work/key/"source.moex"
        desc, before = archive(receiver)
        folder = work/("reverse-"+key)
        subprocess.run([sys.executable,"-m","weightlab_translation","translate",
                        "--source",str(work/"qwen4"/"source.moex"),"--target",str(receiver),
                        "--target-layer",str(desc["layer"]),"--slot",str(desc["slot"]),"--out",str(folder)],
                       stdout=subprocess.DEVNULL, check=True)
        meta, old, new = patch(folder/"candidate.moepatch")
        require(before == old and new != old and meta["target"] == desc and
                meta["source"]["profile"] == "qwen4", "Wrong reverse transfer target")
        (reports/(folder.name+".json")).write_bytes(canonical(meta["report"]))
        summary(f"\nQwen4 → {key} preserved NVFP4 and passed patch readback. Task quality untested.")


def experts(work, reports):
    summary("## Expert Zero · Qwen4 layer 0\n\n"
            "Each comparison uses 4,096 training inputs (6,144 for expanded) and 2,048 or 4,096 disjoint test inputs. Relative L2 against the "
            "mapped donor, lower is better. This measures isolated expert agreement and routing, not task quality.\n\n"
            "The six blends, output refit and channel candidates use training data only. "
            "Test IDs are 4096–6143, fresh uses 6144–8191 and audit uses 8192–12287. Qwen4 replication uses 12288–16383.\n\n"
            "| Source | Slot | Original | Fast refit | Before output refit | Expert Zero | Previous blend | Stabilized | Drift | Hits | Replay /100 | Decision |\n"
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    trials = [("deepseek", 6, 0, 174), ("inkling", 6, 0, 174), ("qwen4", 0, 58, 174),
              ("kimi", 1, 0, 174), ("low-traffic", 6, 0, 0), ("fresh", 6, 0, 174)]
    # Repeat all four trials with previously unused token IDs. Reuse donor archives.
    trials += [("audit-"+name, layer, expert, slot) for name, layer, expert, slot in trials[:4]]
    trials.extend([("expanded", 6, 0, 174), ("replication", 0, 58, 174)])
    initial, _, _, target, _ = resolve(options(["--source", "deepseek", "--slot", "174", "--prepare"]))
    first = dict(target=target, baselineId=initial["baselineId"])
    probe(first, work/"prefix", 8192)
    meta, x, gate = read_capture(work/"prefix", first)

    def subset(manifest, folder, start):
        indices = np.r_[0:4096, start:start+2048]
        capture(folder, manifest, x[indices], gate, [meta["sampleIds"][i] for i in indices], 4096,
                kind=meta["kind"], digest=meta["prefixSha256"])

    subset(first, work/"shared", 4096)
    subset(first, work/"unseen", 6144)
    order = expanded_indices()
    capture(work/"more", first, x[order], gate, [meta["sampleIds"][i] for i in order],
            6144, kind=meta["kind"], digest=meta["prefixSha256"])
    seen = set(meta["sampleIds"])
    for label, start in (("audit", 8192), ("replication", 12288)):
        path = work/(label+"-window")
        probe(first, path, 4096, start_token=start)
        window, extra, extra_gate = read_capture(path, first)
        require(extra_gate == gate and seen.isdisjoint(window["sampleIds"]),
                "Audit must use the same gate and unseen token IDs")
        seen.update(window["sampleIds"])
        digest = sha(canonical([meta["prefixSha256"], window["prefixSha256"]]))
        capture(work/(label+"-inputs"), first, np.vstack((x[:4096], extra)), gate,
                meta["sampleIds"][:4096]+window["sampleIds"], 4096, kind=meta["kind"], digest=digest)
    for key, layer, expert, slot in trials:
        started = time.monotonic()
        audit = key.startswith("audit-")
        name = "deepseek" if key in ("low-traffic", "fresh", "expanded") else key.removeprefix("audit-")
        if key == "replication":
            name = "qwen4"
        folder = work/key
        argv = ["--out", str(folder), "--slot", str(slot), "--compare-refit", "--search-blends"]
        inputs = work/("audit-inputs" if audit else "shared")
        if key in ("fresh", "replication"):
            inputs = work/("unseen" if key == "fresh" else "replication-inputs")
        if key == "expanded":
            inputs = work/"more"
        if key != name:
            argv += ["--source", str(work/name/"source.moex")]
        else:
            argv += ["--source", name, "--layer", str(layer), "--expert", str(expert)]
        if slot:
            argv.append("--tune-router")
        else:
            selection, _, _, target, _ = resolve(options(argv+["--prepare"]))
            require(target["revision"] == first["target"]["revision"] and target["layer"] == 0, "Wrong prefix")
            inputs = work/"control"
            subset(dict(target=target, baselineId=selection["baselineId"]), inputs, 4096)
        result = run(options(argv+["--inputs", str(inputs)]))
        if key in ("fresh", "replication") or audit:
            ref = read_json(reports/(name+".json"))
            require(result["captureSha256"] != ref["captureSha256"], f"{key} reused a holdout")
            require(result["studentId"] == ref["studentId"], f"{key} changed packed student bytes")
            require(result["blends"] == ref["blends"], f"{key} changed training blend measurements")
            if not result["blocks"] and not ref["blocks"]:
                require(result["implantId"] == ref["implantId"], "Holdout changed the implant")
        require(result["trainRows"] == (6144 if key == "expanded" else 4096) and result["holdoutRows"] == (4096 if audit or key == "replication" else 2048)
                and result["modelScore"] is None and result["source"]["profile"] == name
                and result["source"]["layer"] == layer and result["source"]["slot"] == expert
                and result["target"]["slot"] == slot, "Wrong replay scope")
        require(identity(*archive(folder/"expert-zero.moex")) == result["studentId"], "Student readback failed")
        artifact = folder/"candidate.moeimplant"
        c, router = result["comparison"], result["router"]
        projections = result["projections"]
        require(projections["gate"]["gradientRows"] == result["trainRows"] and
                all(v["packingError"] <= v["centerPackingError"]+1e-7 for v in projections.values()),
                "Missing gradient coverage or worse NVFP4 packing")
        if name == "qwen4":
            anchor = projections["down"]["anchor"]
            require(projections["gate"]["initialization"] == "direct" and
                    anchor["keptSeed"] == (anchor["seedError"] <= anchor["gradientError"]),
                    "Inconsistent donor initialization decision")
        adjustment = result["projections"]["down"]["refinement"]
        require(adjustment["fit"]+adjustment["selection"] == result["trainRows"] and
                adjustment["after"] <= adjustment["before"] and "beforeRefinement" in c,
                "Unverified training-only readout")
        if result["blocks"]:
            require(not artifact.exists() and result["implantId"] is None, "Blocked implant escaped")
        else:
            require(read_implant(artifact)[3]["implantId"] == result["implantId"]
                    and all(c[k]["relativeL2"] < c["original"]["relativeL2"] for k in ("expertZero", "stabilized")),
                    "Unverified implant or worse than original")
        result["elapsedSeconds"] = round(time.monotonic()-started, 2)
        (reports/(key+".json")).write_bytes(canonical(result))
        comparison = result.get("channelComparison")
        if comparison:
            require(comparison["candidate"]["error"] == c["stabilized"]["relativeL2"]
                    and comparison["hits"] == router["hits"]
                    and any(b["selected"] and b.get("channels")==comparison["channels"] for b in result["blends"]),
                    "Inconsistent channel comparison")
            if not result["blocks"]:
                before, after = comparison["previous"], comparison["candidate"]
                require(after["error"] < before["error"] and after["drift"] <= before["drift"]
                        and after["routedError"] <= before["routedError"],
                        "Channel candidate failed its holdout control")
        previous = f"{comparison['previous']['error']:.4f}" if comparison else "—"
        metrics = " | ".join(f"{c[k]['relativeL2']:.4f}" if k in c else "—"
                             for k in ("original", "refit", "beforeRefinement", "expertZero"))
        metrics += f" | {previous} | " + (f"{c['stabilized']['relativeL2']:.4f}" if "stabilized" in c else "—")
        decision = ", ".join(result["blocks"]) or "Experimental"
        drift = f"{result['stabilized']['relativeDrift']:.4f}" if result["stabilized"] else "—"
        summary(f"| {key} L{layer} E{expert} | {slot} | {metrics} | {drift} | {router['beforeHits']} → "
                f"{router['hits']} | {result['replayScore'] or '—'} | {decision} |")
        if slot == 0:
            require("insufficient routed examples" in result["blocks"], "Starvation control failed")
    measure_map(lexical(meta, x, gate), work, reports, "qwen4")
    other_receivers(work, reports)
    summary("\nPassing CI verifies the experiment and the export guards. A blocked edit is a valid result.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("suite", choices=("experts", "factuality", "subjects"))
    cli.add_argument("reports", type=Path)
    args = cli.parse_args()
    args.reports.mkdir(exist_ok=False)
    with tempfile.TemporaryDirectory() as temp:
        {"experts": experts, "factuality": factuality, "subjects": subjects}[args.suite](Path(temp), args.reports)
