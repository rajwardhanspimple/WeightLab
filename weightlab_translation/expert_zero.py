"""Standalone whole-expert distillation, comparison and reversible staging."""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

from .artifacts import archive, identity, patch, save, validate
from .evidence import SKILLS, read_traces
from .fit import fit
from .implant import read_implant, write_implant
from .probe import probe, read_capture
from .quant import decode
from .routed_prefix import TABLES, routed_prefix
from .selection import hub_bf16, metadata, select
from .simulation import expert_blocks, expert_stats, forward, replay, stabilize, write_student
from .storage import canonical, read_expert, require, sha
from .zero_training import output_metrics, train


def requirements(src, t):
    require(t["profile"] in ("qwen4", "kimi", "deepseek", "inkling", "split-swiglu", "stacked-swiglu", "gguf-swiglu"), "Unsupported receiver architecture")
    require((src["container"], src["encoding"]) == (t["container"], t["encoding"]),
            "Format mismatch. Both container and encoding must match.")
    require(len(metadata(t)["shards"]) == 1, "The receiver expert must fit in one shard")
    require(max(src["hidden"], src["inner"], t["hidden"], t["inner"]) <= 8192,
            "Training supports at most 8192 hidden and intermediate coordinates")
    return dict(source=metadata(src), target=metadata(t),
                donorParameters=3*src["hidden"]*src["inner"],
                studentParameters=3*t["hidden"]*t["inner"],
                calibration=("paired --traces" if t["profile"] != "qwen4" else
                             "--inputs" if t["layer"] else "automatic Qwen4 prefix or --inputs"))


def resolve(args):
    raw = old = hub = source_file = target_file = None
    if args.source.endswith(".moex"):
        require(all(v is None for v in (args.layer, args.expert, args.source_dir)), "Archived donor coordinates are fixed")
        src, raw = archive(args.source)
    else:
        layer = args.layer if args.layer is not None else {"deepseek": 6, "kimi": 1}.get(args.source, 0)
        if args.source.startswith("hf://"):
            src, hub = hub_bf16(args.source, layer, args.expert or 0)
        else:
            src, source_file = select(args.source, layer, args.expert or 0, args.source_dir)
    if args.baseline:
        require(all(v is None for v in (args.target, args.target_layer, args.slot, args.target_dir)),
                "A saved baseline already specifies the receiver, layer and slot")
        if args.baseline.endswith(".moeimplant"):
            t, old, _, _ = read_implant(args.baseline)
            del old["router"]
        else:
            manifest, old, _ = patch(args.baseline)
            t = manifest["target"]
    elif args.target and args.target.endswith(".moex"):
        t, old = archive(args.target)
        require(args.target_layer in (None,t["layer"]) and args.slot in (None,t["slot"]) and not args.target_dir,
                "Archived target coordinates are fixed")
    else:
        target = args.target or "qwen4"
        slot = args.slot if args.slot is not None else {"qwen4":174, "granite":12}.get(target, 0)
        t, target_file = select(target, args.target_layer or 0, slot, args.target_dir)
    report = requirements(src, t)
    auto_prefix = args.target in TABLES and t["layer"] == 0 and not args.traces
    if auto_prefix:
        report["calibration"] = "automatic routed layer-zero prefixes"
    if not args.check and not args.prepare:
        require(not args.expanded or (t["profile"] == "qwen4" and t["layer"] == 0 and not args.inputs),
                "Expanded training requires the automatic Qwen4 prefix")
        require(1 <= args.steps <= 128, "Choose 1–128 training steps")
        if t["profile"] == "qwen4":
            require(not args.traces, "Use --inputs with a Qwen4 router capture")
            require(t["layer"] == 0 or args.inputs, "Provide --inputs for a deeper Qwen4 layer")
        else:
            require((args.traces or auto_prefix) and not args.inputs and not args.tune_router,
                    "Local receivers need paired --traces and a frozen router. Start with --prepare.")
    if not args.check:
        raw = raw or read_expert(src, source_file, hub_base=hub)
        old = old or read_expert(t, target_file)
        validate(src, raw)
        validate(t, old)
        report.update(sourceId=identity(src, raw), baselineId=identity(t, old))
    return report, src, raw, t, old


def compare_final(scores, accepted, y, expected, blocks):
    if accepted is not None:
        scores["stabilized"] = output_metrics(y, expected)
    for key in ("expertZero", "stabilized"):
        if key in scores and scores[key]["relativeL2"] >= scores["original"]["relativeL2"]:
            blocks.append(f"{key} did not improve held-out donor agreement")


def build(args, folder, report, src, raw, t, old):
    save(folder/"source.moex", "moex", dict(source=src), raw)
    (folder/"selection.json").write_bytes(canonical(report))
    if args.prepare:
        return report
    paired = None
    manifest = dict(target=t, baselineId=report["baselineId"], report=report)
    if t["profile"] == "qwen4":
        inputs = args.inputs or folder/"inputs"
        if not args.inputs:
            probe(manifest, inputs, 8192 if args.expanded else 6144, expanded=args.expanded)
        meta, x, gate = read_capture(inputs, manifest)
        split = meta["split"]
        report.update(kind=meta["kind"], captureSha256=sha(canonical(meta)))
    elif args.target in TABLES and t["layer"] == 0 and not args.traces:
        x, split, evidence = routed_prefix(args.target,t)
        report.update(evidence)
    else:
        a, x, split, context = read_traces(args.traces, src, t, report["sourceId"], report["baselineId"])
        paired = (a, context)
        report.update(kind="paired", captureSha256=sha((Path(args.traces)/"capture.json").read_bytes()))
    receiver, base, expected, student, actual, packed, scores, projections = train(
        src, raw, t, old, x, split, paired, args.steps)
    if args.compare_refit:
        # Compare the fast coupled-channel baseline on precisely the same teacher and rows.
        fast, _ = fit(src, raw, t, old, "auto")
        scores["refit"] = output_metrics(forward(x[split:], decode(t, fast), t["profile"]), expected[split:])
    student_id = identity(t, packed)
    require(student_id != report["baselineId"], "Training left the expert unchanged")
    report.update(schema="weightlab.expert-zero/1", skill=args.skill, steps=args.steps,
                  trainRows=split, holdoutRows=len(x)-split, studentId=student_id,
                  comparison=scores, projections=projections, routerChanged=False, artifact=None,
                  reference="paired donor" if paired else "mapped donor proxy", modelScore=None)
    save(folder/"expert-zero.moex", "moex", dict(source=t, derived="Expert Zero",
         donorId=report["sourceId"], baselineId=report["baselineId"]), packed)
    archive(folder/"expert-zero.moex")
    if t["container"] == "safetensors":
        write_student(folder/"expert-zero.safetensors", t, packed)
    if args.search_blends:
        report["strategy"] = "search"
    if t["profile"] == "qwen4":
        manifest["candidateId"] = student_id
        sim, accepted, after, y = replay(manifest, old, receiver, base, actual, student, packed,
                                         expected, meta, x, gate, args.tune_router, proposal_outputs=actual, search=args.search_blends)
        sim["mode"] = "Expert Zero"
        if "expertMap" in sim:
            report["expertMap"] = sim["expertMap"]
        if "channelComparison" in sim:
            report["channelComparison"] = sim["channelComparison"]
        del sim["originalPatch"]
        compare_final(scores, accepted, y, expected[split:], sim["blocks"])
        if sim["blocks"]:
            sim.update(status="blocked", implantId=None)
        else:
            report["artifact"] = "candidate.moeimplant"
            write_implant(folder/report["artifact"], t, old, accepted, gate, after, sim)
        del sim["sampleHashes"]
        (folder/"simulation.json").write_bytes(canonical(sim))
        report.update({k: sim[k] for k in ("router", "routerChanged", "replayScore", "implantId",
                                           "blocks", "status", "blends", "routerObjective", "stabilized")})
    else:
        # Trace contract contains only genuinely routed positions. No router inference.
        control = {}
        accepted, blends = stabilize(t, old, receiver, student, expected, x, base, split, np.ones(split, bool), search=args.search_blends, control=control)
        blocks, y = [], None
        if accepted is None:
            blocks.append("no safe training blend")
        else:
            y = forward(x[split:], decode(t, accepted), t["profile"])
            report["stabilized"] = expert_stats(base[split:], y, np.ones(len(y), bool))
            blocks.extend(expert_blocks(report["stabilized"]))
            if control:
                from .channel_fusion import channel_blocks, compare_control
                comparison = compare_control(control, x[split:], expected[split:], base[split:], y,
                                             np.ones(len(y), bool), t)
                report["channelComparison"] = comparison
                blocks.extend(channel_blocks(comparison))
        compare_final(scores, accepted, y, expected[split:], blocks)
        report.update(blends=blends, blocks=blocks, status="blocked" if blocks else "experimental")
        if not blocks:
            report.update(artifact="candidate.moepatch", candidateId=identity(t, accepted))
            chunks = {p+k: v for p, data in (("old/", old), ("new/", accepted)) for k, v in data.items()}
            save(folder/report["artifact"], "patch", dict(**manifest, source=report["source"],
                 candidateId=report["candidateId"]), chunks)
            patch(folder/report["artifact"])
    (folder/"comparison.json").write_bytes(canonical(report))
    return report


def run(args):
    if args.check:
        return resolve(args)[0]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    require(not out.exists(), "Choose a new output directory")
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        folder = Path(temp)/"result"
        folder.mkdir(mode=0o700)
        result = build(args, folder, *resolve(args))
        folder.rename(out)
    return result


def options(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="deepseek", help="deepseek, kimi, inkling, qwen4, hf://owner/repo@commit, .moex or local checkpoint")
    parser.add_argument("--layer", type=int)
    parser.add_argument("--expert", type=int)
    parser.add_argument("--source-dir", help="Local copy of pinned donor repository")
    parser.add_argument("--target", help="Receiver preset, hf://owner/repo@commit, .moex, local SafeTensors or GGUF")
    parser.add_argument("--target-layer", type=int)
    parser.add_argument("--slot", type=int, help="Receiver slot (defaults to Qwen4 174, Granite 12, otherwise 0)")
    parser.add_argument("--target-dir", help="Local copy of pinned receiver repository")
    parser.add_argument("--baseline", help="Original slot saved in a .moepatch or .moeimplant")
    parser.add_argument("--inputs", help="Reuse a Qwen4 router capture")
    parser.add_argument("--traces", help="Matched forward traces for local receivers")
    parser.add_argument("--expanded", action="store_true", help="Use 6144 Qwen4 training rows with the usual 2048 test rows")
    parser.add_argument("--steps", default=32, type=int)
    parser.add_argument("--skill", choices=SKILLS, default="reasoning", help="Label for later evaluation only")
    parser.add_argument("--search-blends", action="store_true", help="Rank six guarded blends on training rows only")
    parser.add_argument("--compare-refit", action="store_true", help="Measure the fast refit on the same holdout")
    parser.add_argument("--tune-router", action="store_true", help="Allow one bounded Qwen4 router row update")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check architecture and format before streaming tensors")
    mode.add_argument("--prepare", action="store_true", help="Save donor and receiver identities for capture")
    parser.add_argument("--out", default="expert-zero", help="New directory (default expert-zero)")
    return parser.parse_args(argv)


def main():
    try:
        argv = sys.argv[1:]
        wizard = not argv and sys.stdin.isatty()
        if wizard:
            def ask(prompt, default):
                return input(f"{prompt} [{default}] ").strip() or default
            print("Expert Zero • CPU training between compatible MoE checkpoints.")
            source = ask("Donor (deepseek, kimi, inkling, qwen4, granite, olmoe or checkpoint)", "deepseek")
            target = ask("Receiver preset or checkpoint", "qwen4")
            argv = ["--source", source, "--target", target]
            if not source.endswith(".moex"):
                argv += ["--layer", ask("Layer", {"deepseek":"6","kimi":"1"}.get(source,"0")), "--expert", ask("Expert", "0")]
            layer = "0"
            if not target.endswith(".moex"):
                layer = ask("Receiver layer", "1" if target == "kimi" else "0")
                argv += ["--target-layer", layer, "--slot", ask("Receiver slot", {"qwen4":"174","granite":"12"}.get(target,"0"))]
            argv += ["--out", ask("New output folder", "expert-zero")]
            if target == "qwen4":
                if layer != "0":
                    argv += ["--inputs", ask("Router capture directory","inputs")]
                if ask("Try a router update? y/n", "n").lower() == "y":
                    argv.append("--tune-router")
            elif target not in TABLES or layer != "0":
                argv += ["--traces", ask("Paired forward capture directory","traces")]
        args = options(argv)
        result = run(args)
        if wizard:
            for key, values in result["comparison"].items():
                print(f"{key:12}  error {values['relativeL2']:.4f}  cosine {values['cosine']:.4f}")
            print(args.out, result["artifact"] or result["blocks"])
        else:
            print(json.dumps(result, allow_nan=False))
    except (ValueError, KeyError, OSError, TypeError, IndexError, ImportError, RuntimeError, EOFError,
            np.linalg.LinAlgError) as exc:
        sys.exit(f"Translation stopped: {exc}")


if __name__ == "__main__":
    main()
