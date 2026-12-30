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
from urllib.request import urlopen

from weightlab_translation.artifacts import archive, identity
from weightlab_translation.evidence import read_json
from weightlab_translation.expert_zero import options, run
from weightlab_translation.implant import read_implant
from weightlab_translation.probe import capture, read_capture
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


def experts(work, reports):
    summary("## Expert Zero · Qwen4 layer 0\n\n"
            "Each comparison uses 4,096 training and 2,048 disjoint test inputs. Relative L2 against the "
            "mapped donor, lower is better. This measures isolated expert agreement and routing, not task quality.\n\n"
            "| Source | Slot | Original | Fast refit | Expert Zero | Stabilized | Hits | Replay /100 | Decision |\n"
            "|---|---:|---:|---:|---:|---:|---:|---:|---|")
    trials = [("deepseek", 6, 0, 174), ("inkling", 6, 0, 174), ("qwen4", 0, 58, 174),
              ("kimi", 1, 0, 174), ("deepseek", 6, 0, 0)]
    inputs = work/"deepseek"/"inputs"
    for name, layer, expert, slot in trials:
        started = time.monotonic()
        key = name if slot else "low-traffic"
        folder = work/key
        argv = ["--out", str(folder), "--slot", str(slot), "--compare-refit"]
        if slot:
            argv += ["--source", name, "--layer", str(layer), "--expert", str(expert), "--tune-router"]
            if folder != inputs.parent:
                argv += ["--inputs", str(inputs)]
        else:
            # The layer input and gate precede expert selection. Bind them to the other original slot.
            from weightlab_translation.expert_zero import resolve
            argv += ["--source", str(work/name/"source.moex")]
            selection, _, _, target, _ = resolve(options(argv+["--prepare"]))
            meta, x, gate = read_capture(inputs, first)
            require(target["revision"] == first["target"]["revision"] and target["layer"] == 0, "Wrong prefix")
            capture(work/"control", dict(target=target, baselineId=selection["baselineId"]), x, gate,
                    meta["sampleIds"], meta["split"], kind=meta["kind"], digest=meta["prefixSha256"])
            argv += ["--inputs", str(work/"control")]
        result = run(options(argv))
        if folder == inputs.parent:
            first = result
        require(result["trainRows"] == 4096 and result["holdoutRows"] == 2048
                and result["modelScore"] is None and result["source"]["profile"] == name
                and result["source"]["layer"] == layer and result["source"]["slot"] == expert
                and result["target"]["slot"] == slot, "Wrong replay scope")
        require(identity(*archive(folder/"expert-zero.moex")) == result["studentId"], "Student readback failed")
        artifact = folder/"candidate.moeimplant"
        c, router = result["comparison"], result["router"]
        if result["blocks"]:
            require(not artifact.exists() and result["implantId"] is None, "Blocked implant escaped")
        else:
            require(read_implant(artifact)[3]["implantId"] == result["implantId"]
                    and all(c[k]["relativeL2"] < c["original"]["relativeL2"] for k in ("expertZero", "stabilized")),
                    "Unverified implant or worse than original")
        result["elapsedSeconds"] = round(time.monotonic()-started, 2)
        (reports/(key+".json")).write_bytes(canonical(result))
        metrics = " | ".join(f"{c[k]['relativeL2']:.4f}" if k in c else "—"
                             for k in ("original", "refit", "expertZero", "stabilized"))
        decision = ", ".join(result["blocks"]) or "Experimental"
        summary(f"| {name} L{layer} E{expert} | {slot} | {metrics} | {router['beforeHits']} → "
                f"{router['hits']} | {result['replayScore'] or '—'} | {decision} |")
        if slot == 0:
            require("insufficient routed examples" in result["blocks"], "Starvation control failed")
    summary("\nPassing CI verifies the experiment and the export guards. A blocked edit is a valid result.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("suite", choices=("experts", "factuality"))
    cli.add_argument("reports", type=Path)
    args = cli.parse_args()
    args.reports.mkdir(exist_ok=False)
    with tempfile.TemporaryDirectory() as temp:
        {"experts": experts, "factuality": factuality}[args.suite](Path(temp), args.reports)
