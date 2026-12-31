"""Run with python -m weightlab_translation --help."""
import argparse
import json
import sys
import tempfile
from pathlib import Path

from .artifacts import archive, identity, patch, save, stage
from .evidence import SKILLS, discover, evaluate, read_json, read_traces
from .fit import fit
from .benchmark import benchmark
from .implant import read_implant, stage_implant
from .probe import probe
from .simulation import simulate
from .selection import metadata, select
from .storage import canonical, read_expert, require, sha


def translate(args):
    donor = None
    if args.source.endswith(".moex"):
        require(args.layer is None and args.expert is None, "Archived donor coordinates are fixed")
        src, donor = archive(args.source)
    else:
        require(args.layer is not None and args.expert is not None, "Select a donor layer and expert")
        src, source_path = select(args.source, args.layer, args.expert, args.source_dir)
    summary = dict(source=metadata(src))
    if args.command != "extract":
        require(not args.target.endswith(".moex"), "A destination must be a checkpoint")
        dst, target_path = select(args.target, args.target_layer, args.slot, args.target_dir)
        require(dst["profile"] in ("qwen4", "split-swiglu", "gguf-swiglu"), "Unsupported destination")
        require((src["container"], src["encoding"]) == (dst["container"], dst["encoding"]),
                "Format mismatch. Match both container and encoding.")
        require((src["profile"] in ("kimi", "deepseek", "inkling", "qwen4")) == (dst["profile"] == "qwen4"),
                "This translation requires a matching storage profile")
        require(src["hidden"] >= dst["hidden"] and src["inner"] >= dst["inner"],
                "Widening a donor is unsupported")
        require(len(metadata(dst)["shards"]) == 1, "A destination slot must fit in one shard")
        summary.update(target=metadata(dst), skill=args.skill, method=args.method,
                       compression=src["hidden"]*src["inner"]/(dst["hidden"]*dst["inner"]))
        if args.command == "inspect":
            return summary
    out = Path(args.out)
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    try:
        if donor is None:
            donor = read_expert(src, source_path)
        save(out/"source.moex", "moex", dict(source=src), donor)
        src, donor = archive(out/"source.moex")
        summary.update(sourceId=identity(src, donor))
        if args.command == "extract":
            return summary
        receiver = read_expert(dst, target_path)
        summary.update(baselineId=identity(dst, receiver))
        traces = None
        if args.traces:
            traces = read_traces(args.traces, src, dst, summary["sourceId"], summary["baselineId"])
            summary.update(captureSha256=sha((Path(args.traces)/"capture.json").read_bytes()))
        changed, metrics = fit(src, donor, dst, receiver, args.method, traces)
        summary.update(metrics, candidateId=identity(dst, changed), recommended=False,
                       status="Experimental candidate. Skill and general quality untested.")
        require(summary["baselineId"] != summary["candidateId"], "No slot change")
        binary = out/"candidate.moepatch"
        chunks = {p+k: v for p, values in (("old/", receiver), ("new/", changed)) for k, v in values.items()}
        save(binary, "patch", dict(source=metadata(src), target=dst, report=summary,
                                   baselineId=summary["baselineId"], candidateId=summary["candidateId"]), chunks)
        patch(binary)
        (out/"report.json").write_bytes(canonical(summary))
        return summary
    except BaseException:
        for file in ("source.moex", "candidate.moepatch", "report.json"):
            (out/file).unlink(missing_ok=True)
        out.rmdir()
        raise


def main():
    parser = argparse.ArgumentParser(description="WeightLab expert translation, experimental offline worker")
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("inspect", "extract", "translate"):
        cli = sub.add_parser(command)
        cli.add_argument("--source", required=True, help="deepseek, kimi, inkling, qwen4, a v7 .moex or local split BF16 / stacked GGUF")
        cli.add_argument("--layer", type=int)
        cli.add_argument("--expert", type=int)
        cli.add_argument("--source-dir", help="Use a local copy of the pinned Hub repository")
        if command != "inspect":
            cli.add_argument("--out", required=True, help="A new directory")
        if command != "extract":
            cli.add_argument("--target", default="qwen4")
            cli.add_argument("--target-dir")
            cli.add_argument("--target-layer", type=int, required=True)
            cli.add_argument("--slot", type=int, required=True)
            cli.add_argument("--method", choices=["auto", "learn"], default="auto")
            cli.add_argument("--skill", choices=SKILLS, default="reasoning")
            if command == "translate":
                cli.add_argument("--traces", help="Matched forward capture directory")
    cli = sub.add_parser("probe", help="Stream Qwen4 prefix weights for one-token replay")
    cli.add_argument("patch")
    cli.add_argument("--out", required=True)
    cli.add_argument("--count", type=int, default=6144)
    cli = sub.add_parser("simulate", help="Replay one slot and save only candidates passing local guards")
    cli.add_argument("patch")
    inputs = cli.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--inputs", help="Existing router capture directory")
    inputs.add_argument("--stream", action="store_true", help="Stream 6144 Qwen4 one-token prefixes")
    cli.add_argument("--out", required=True)
    cli.add_argument("--student", help="Train a fresh student from the corresponding source.moex")
    cli.add_argument("--tune-router", action="store_true", help="Attempt bounded row training")
    cli = sub.add_parser("benchmark", help="Score externally reviewed paired model runs")
    cli.add_argument("implant")
    cli.add_argument("results")
    cli.add_argument("--out", required=True)
    for command in ("apply", "rollback"):
        cli = sub.add_parser(command)
        cli.add_argument("patch")
        cli.add_argument("checkpoint")
        cli.add_argument("output")
    cli = sub.add_parser("identify", help="Learn expert associations from measured routes")
    choice = cli.add_mutually_exclusive_group(required=True)
    choice.add_argument("--stream", choices=["qwen4", "olmoe"], help="Pinned layer-zero experiment")
    choice.add_argument("--inputs", help="Existing labelled Qwen4 router capture")
    choice.add_argument("--cases", help="Real per-prompt dispatch lists for any MoE")
    cli.add_argument("--patch", help="Matching .moepatch for --inputs")
    cli.add_argument("--label", help="Task name for the focus prompts in --inputs")
    cli.add_argument("--archives", help="New folder for supported streamed experts in native encoding")
    cli.add_argument("--out", required=True, help="New aggregate report JSON")
    sub.add_parser("discover").add_argument("routing")
    cli = sub.add_parser("evaluate")
    cli.add_argument("patch")
    cli.add_argument("results")
    args = parser.parse_args()
    if args.command in ("apply", "rollback"):
        writer = stage_implant if args.patch.endswith(".moeimplant") else stage
        result = writer(args.patch, args.checkpoint, args.output, args.command == "rollback")
    elif args.command == "probe":
        result = probe(patch(args.patch)[0], args.out, args.count)
    elif args.command == "simulate":
        if args.stream:
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)/"inputs"
                probe(patch(args.patch)[0], folder, 6144)
                result = simulate(args.patch, folder, args.out, args.student, args.tune_router)
        else:
            result = simulate(args.patch, args.inputs, args.out, args.student, args.tune_router)
    elif args.command == "benchmark":
        result = benchmark(read_implant(args.implant)[3], read_json(args.results))
        with Path(args.out).open("xb") as out:
            out.write(canonical(result))
    elif args.command == "identify":
        from .atlas import extract_supported, olmo, qwen
        from .identification import from_capture, from_cases
        require(not Path(args.out).exists(), "Choose a new report path")
        require(not args.archives or args.stream, "Only fresh streamed experiments support extraction")
        if args.inputs:
            require(args.patch and args.label, "Provide --patch and --label for a capture")
            result = from_capture(args.inputs, args.label, args.patch)
        elif args.cases:
            result = from_cases(read_json(args.cases))
        else:
            result = olmo() if args.stream == "olmoe" else qwen()
        if args.archives:
            result["archives"] = extract_supported(result, args.archives)
        with Path(args.out).open("xb") as out:
            out.write(canonical(result))
    elif args.command == "discover":
        result = discover(read_json(args.routing))
    elif args.command == "evaluate":
        result = evaluate(patch(args.patch)[0]["report"], read_json(args.results))
    else:
        result = translate(args)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, TypeError, IndexError, ImportError, RuntimeError) as exc:
        sys.exit(f"Translation stopped: {exc}")
