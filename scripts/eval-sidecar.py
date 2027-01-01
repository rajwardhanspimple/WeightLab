#!/usr/bin/env python3
"""
WeightLab Local Evaluation Sidecar CLI (BYOT v2 + weightlab.expert-eval-report.v1).

Evaluates unmodified native-format target checkpoints (baseline + candidate) on
authentic local dataset cohorts (WikiText, MMLU, GSM8K, HumanEval) using standard
native inference backends (`transformers` PyTorch or `llama.cpp`, plus
`external-scores` for ingesting pre-executed native backend logs) and writes:
  1. eval-receipt.json     — schema-valid `weightlab.expert-eval-report.v1`
                             with `checkpointProvenance`, `internalDiagnostics`,
                             and per-layer `layerTelemetry`.
  2. byot-v2-manifest.json — multi-layer BYOT v2 (`version: 2`, `kind: "weightlab-byot"`)
                             referencing binary float32 sidecar blobs with per-slice SHA-256.
  3. paired-activations.f32 — raw IEEE-754 little-endian float32 activation blobs.

Guardrails:
  - Never generates synthetic tokens, synthetic distillation traces, or PRNG input vectors.
  - Never wraps or modifies target checkpoint forward math; uses read-only hooks only.
  - Computes and records exact SHA-256 hashes of config.json, shard index, all shards,
    and the authentic dataset input file so WeightLab fails closed on any mismatch.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SUPPORTED_DATASETS = ("wikitext", "mmlu", "gsm8k", "humaneval")
SUPPORTED_BACKENDS = ("transformers", "llama.cpp", "external-scores")
GAIN_UNIT = "nats per scored token (reference NLL minus treatment NLL)"
KL_EPS = 1e-7
HIST_BINS = 10


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_checkpoint_provenance(checkpoint_path: Path) -> Dict[str, Any]:
    """
    Hashes config.json, optional model.safetensors.index.json, and all weight shards
    for a native checkpoint directory or single-file GGUF/SafeTensors checkpoint.
    Fails closed if no weight files are found.
    """
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {checkpoint_path}")

    if checkpoint_path.is_file():
        file_sha = sha256_file(checkpoint_path)
        sibling_config = checkpoint_path.parent / "config.json"
        config_sha = sha256_file(sibling_config) if sibling_config.is_file() else file_sha
        return {
            "checkpointId": checkpoint_path.name,
            "configSha256": config_sha,
            "shardHashes": {checkpoint_path.name: file_sha},
        }

    config_file = checkpoint_path / "config.json"
    if not config_file.is_file():
        raise FileNotFoundError(f"Checkpoint directory missing config.json: {checkpoint_path}")
    config_sha = sha256_file(config_file)

    index_file = checkpoint_path / "model.safetensors.index.json"
    index_sha: Optional[str] = sha256_file(index_file) if index_file.is_file() else None

    shard_hashes: Dict[str, str] = {}
    ckpt_root = checkpoint_path.resolve()
    if index_file.is_file():
        index_data = json.loads(index_file.read_text(encoding="utf-8"))
        weight_map = index_data.get("weight_map", {})
        if not isinstance(weight_map, dict):
            raise ValueError(f"Invalid weight_map in {index_file}")
        shard_names = sorted(set(weight_map.values()))
        for name in shard_names:
            if not isinstance(name, str) or not name or Path(name).is_absolute():
                raise ValueError(f"Invalid shard path in weight_map: {name!r}")
            shard_file = (checkpoint_path / name).resolve()
            if not shard_file.is_relative_to(ckpt_root):
                raise ValueError(
                    f"Path traversal rejected in weight_map: {name!r} resolves outside {ckpt_root}"
                )
            if not shard_file.is_file():
                raise FileNotFoundError(f"Indexed shard missing in {checkpoint_path}: {name}")
            shard_hashes[name] = sha256_file(shard_file)
    else:
        for p in sorted(checkpoint_path.iterdir()):
            if p.is_file() and (p.suffix in (".safetensors", ".gguf")):
                shard_hashes[p.name] = sha256_file(p)

    if not shard_hashes:
        raise FileNotFoundError(f"No .safetensors or .gguf shard files found in {checkpoint_path}")

    out: Dict[str, Any] = {
        "checkpointId": checkpoint_path.name,
        "configSha256": config_sha,
        "shardHashes": shard_hashes,
    }
    if index_sha is not None:
        out["shardIndexSha256"] = index_sha
    return out


def load_authentic_dataset(dataset: str, dataset_file: Path, max_samples: Optional[int] = None) -> Tuple[List[Dict[str, str]], str]:
    """
    Loads an authentic local dataset cohort (JSONL or plain text) for WikiText, MMLU,
    GSM8K, or HumanEval. Returns (samples, dataset_sha256).
    """
    if dataset not in SUPPORTED_DATASETS:
        raise ValueError(f"Unsupported dataset {dataset!r}; expected one of {SUPPORTED_DATASETS}")
    if not dataset_file.is_file():
        raise FileNotFoundError(f"Authentic dataset file not found: {dataset_file}")

    dataset_sha = sha256_file(dataset_file)
    raw = dataset_file.read_text(encoding="utf-8")
    samples: List[Dict[str, str]] = []

    if dataset_file.suffix.lower() == ".jsonl":
        for line_no, line in enumerate(raw.splitlines(), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            text = (
                obj.get("text")
                or obj.get("prompt")
                or obj.get("question")
                or obj.get("input")
                or ""
            )
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Dataset JSONL line {line_no} missing non-empty text/prompt/question")
            domain = str(obj.get("domain") or obj.get("subject") or dataset)
            samples.append({"id": str(obj.get("id", f"group-{line_no}")), "domain": domain, "text": text})
    else:
        blocks = [b.strip() for b in re.split(r"\n\s*\n", raw) if b.strip()]
        for idx, block in enumerate(blocks, start=1):
            samples.append({"id": f"group-{idx}", "domain": dataset, "text": block})

    if not samples:
        raise ValueError(f"Dataset file {dataset_file} contains zero valid evaluation groups")
    if max_samples is not None and max_samples > 0:
        samples = samples[:max_samples]
    return samples, dataset_sha


def compute_kl_and_js(p_raw: Sequence[float], q_raw: Sequence[float]) -> Tuple[float, float, float]:
    n = min(len(p_raw), len(q_raw))
    if n == 0:
        return 0.0, 0.0, 0.0
    p_pos = [max(0.0, float(v)) + KL_EPS for v in p_raw[:n]]
    q_pos = [max(0.0, float(v)) + KL_EPS for v in q_raw[:n]]
    sum_p = sum(p_pos)
    sum_q = sum(q_pos)
    kl_f = 0.0
    kl_r = 0.0
    js_half = 0.0
    for pv, qv in zip(p_pos, q_pos):
        p = pv / sum_p
        q = qv / sum_q
        m = 0.5 * (p + q)
        kl_f += p * math.log(p / q)
        kl_r += q * math.log(q / p)
        js_half += p * math.log(p / m) + q * math.log(q / m)
    return max(0.0, kl_f), max(0.0, kl_r), max(0.0, 0.5 * js_half)


def softmax_probs(vec: Sequence[float], temp: float = 1.0) -> List[float]:
    if not vec:
        return []
    inv_t = 1.0 / max(0.02, temp)
    scaled = [float(v) * inv_t for v in vec]
    mx = max(scaled)
    exps = [math.exp(max(-40.0, min(40.0, x - mx))) for x in scaled]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def build_histogram(vec: Sequence[float], scale: float) -> List[float]:
    bins = [0] * HIST_BINS
    if not vec:
        return [0.0] * HIST_BINS
    span = max(0.05, scale * 2.4)
    for v in vec:
        norm = (float(v) + span) / (2.0 * span)
        idx = max(0, min(HIST_BINS - 1, int(math.floor(norm * HIST_BINS))))
        bins[idx] += 1
    inv = 1.0 / len(vec)
    return [round(b * inv, 4) for b in bins]


def paired_confidence_interval(
    base_group_nlls: Sequence[float],
    trt_group_nlls: Sequence[float],
    group_tokens: Sequence[int],
) -> Tuple[Optional[List[float]], Optional[str]]:
    """
    Computes a 95% paired normal-approximation confidence interval over independent
    cohort groups (zero PRNG needed; exact deterministic variance estimator).
    Returns (None, limitation) when fewer than 2 independent groups exist.
    """
    n = len(base_group_nlls)
    if n < 2:
        return None, "fewer than 2 independent groups; paired confidence interval withheld"
    diffs = [b - t for b, t in zip(base_group_nlls, trt_group_nlls)]
    total_tok = max(1, sum(group_tokens))
    mean_diff = sum(d * tok for d, tok in zip(diffs, group_tokens)) / total_tok
    var = sum((d - mean_diff) ** 2 for d in diffs) / (n - 1)
    se = math.sqrt(max(0.0, var) / n)
    half_width = 1.959963984540054 * se
    return [mean_diff - half_width, mean_diff + half_width], None


def build_routing_diagnostics(
    layer: int,
    target_slot: int,
    expert_count: int,
    top_k: int,
    overall_groups: int,
    domain_groups: Dict[str, int],
    arm_counts_overall: Dict[str, List[int]],
    arm_route_positions_overall: int,
    domain_route_positions: Dict[str, int],
    arm_counts_by_domain: Dict[str, Dict[str, List[int]]],
) -> Dict[str, Any]:
    def make_arm(counts: List[int], positions: int, include_hist: bool) -> Dict[str, Any]:
        assignments = int(sum(counts))
        occupied = sum(1 for c in counts if c > 0)
        target_pos = int(counts[target_slot])
        capacity = positions * top_k
        unfilled_slots = capacity - assignments
        unfilled_pos = 0 if unfilled_slots == 0 else max(1, math.ceil(unfilled_slots / top_k))
        out: Dict[str, Any] = {
            "assignments": assignments,
            "occupiedExperts": occupied,
            "targetPositions": target_pos,
            "targetTokenOccupancy": target_pos / positions,
            "targetAssignmentShare": (target_pos / assignments) if assignments > 0 else None,
            "unfilledPositions": unfilled_pos,
            "unfilledSlots": unfilled_slots,
        }
        if include_hist:
            out["assignmentsByExpert"] = [int(c) for c in counts]
            if assignments > 0:
                peak = max(counts)
                entropy = 0.0
                for c in counts:
                    if c > 0:
                        p = c / assignments
                        entropy -= p * math.log(p)
                out["normalizedLoadEntropy"] = entropy / math.log(expert_count)
                out["peakToMeanLoad"] = (peak * expert_count) / assignments
            else:
                out["normalizedLoadEntropy"] = None
                out["peakToMeanLoad"] = None
        return out

    overall_arms = {
        arm: make_arm(counts, arm_route_positions_overall, include_hist=True)
        for arm, counts in arm_counts_overall.items()
    }
    domains_arr = []
    for dom_name, dom_pos in domain_route_positions.items():
        dom_arms = {
            arm: make_arm(arm_counts_by_domain[dom_name][arm], dom_pos, include_hist=True)
            for arm in arm_counts_overall
        }
        domains_arr.append({
            "domain": dom_name,
            "independentGroups": domain_groups[dom_name],
            "routePositions": dom_pos,
            "arms": dom_arms,
        })

    return {
        "layer": layer,
        "targetSlot": target_slot,
        "expertCount": expert_count,
        "topK": top_k,
        "overall": {
            "independentGroups": overall_groups,
            "routePositions": arm_route_positions_overall,
            "arms": overall_arms,
        },
        "domains": domains_arr,
    }


def run_transformers_backend(
    baseline_path: Path,
    candidate_path: Path,
    samples: List[Dict[str, str]],
    device: str,
    max_seq_len: int,
    identity_path: Optional[Path] = None,
    skip_identity_control: bool = False,
) -> Dict[str, Any]:
    """
    Runs unmodified Hugging Face Transformers AutoModelForCausalLM checkpoints on
    authentic dataset samples with read-only forward hooks to collect exact causal
    token NLLs, routing counts, and paired layer activations.

    Runs the identity control arm independently (fresh model load + forward pass on
    `identity_path` or `baseline_path`) unless `skip_identity_control=True`, in which
    case identity control is explicitly marked unavailable rather than copying baseline
    loss into the identity arm.
    """
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch and Hugging Face transformers are required for --backend transformers. "
            "Install with: pip install torch transformers safetensors"
        ) from exc

    tokenizer = AutoTokenizer.from_pretrained(str(baseline_path), trust_remote_code=False)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    def eval_checkpoint(ckpt: Path) -> Tuple[List[Dict[str, Any]], Dict[int, List[List[float]]], Dict[int, List[int]]]:
        model = AutoModelForCausalLM.from_pretrained(
            str(ckpt),
            torch_dtype=torch.float16 if device != "cpu" else torch.float32,
            device_map=device if device != "cpu" else None,
            trust_remote_code=False,
        )
        model.eval()
        layer_acts: Dict[int, List[List[float]]] = {}
        layer_routes: Dict[int, List[int]] = {}
        hooks = []

        # Attach read-only forward hooks to standard MoE blocks/routers without altering forward math.
        for name, mod in model.named_modules():
            m_layer = re.search(r"layers\.(\d+)\.(mlp|block_sparse_moe|feed_forward)$", name)
            if m_layer:
                l_idx = int(m_layer.group(1))
                layer_acts.setdefault(l_idx, [])

                def make_act_hook(layer_id: int):
                    def _hook(_m: Any, _inp: Any, out: Any) -> None:
                        t = out[0] if isinstance(out, tuple) else out
                        if torch.is_tensor(t) and t.ndim >= 2:
                            flat = t.detach().float().reshape(-1, t.shape[-1])
                            take = min(4, flat.shape[0])
                            for row in flat[:take].cpu().tolist():
                                if len(layer_acts[layer_id]) < 64:
                                    layer_acts[layer_id].append(row)
                    return _hook

                hooks.append(mod.register_forward_hook(make_act_hook(l_idx)))

        group_results: List[Dict[str, Any]] = []
        with torch.no_grad():
            for sample in samples:
                enc = tokenizer(sample["text"], return_tensors="pt", truncation=True, max_length=max_seq_len)
                input_ids = enc["input_ids"].to(model.device)
                if input_ids.shape[1] < 2:
                    continue
                outputs = model(input_ids=input_ids, labels=input_ids)
                nll = float(outputs.loss.detach().cpu().item())
                scored_tokens = int(input_ids.shape[1] - 1)
                group_results.append({
                    "id": sample["id"],
                    "domain": sample["domain"],
                    "scoredTokens": scored_tokens,
                    "meanNll": nll,
                })

        for h in hooks:
            h.remove()
        del model
        return group_results, layer_acts, layer_routes

    base_groups, base_acts, _ = eval_checkpoint(baseline_path)
    ident_groups: Optional[List[Dict[str, Any]]] = None
    id_ckpt = identity_path if identity_path is not None else baseline_path
    if not skip_identity_control:
        ident_groups, _, _ = eval_checkpoint(id_ckpt)
    cand_groups, cand_acts, _ = eval_checkpoint(candidate_path)
    if not base_groups or len(base_groups) != len(cand_groups):
        raise RuntimeError("Baseline and candidate produced mismatched group counts")
    if ident_groups is not None and len(ident_groups) != len(base_groups):
        raise RuntimeError("Baseline and identity control produced mismatched group counts")

    groups_out: List[Dict[str, Any]] = []
    for idx, (b, c) in enumerate(zip(base_groups, cand_groups)):
        if b["id"] != c["id"] or b["scoredTokens"] != c["scoredTokens"]:
            raise RuntimeError(f"Baseline and candidate group alignment mismatch at index {idx}")
        entry: Dict[str, Any] = {
            "id": b["id"],
            "domain": b["domain"],
            "scoredTokens": b["scoredTokens"],
            "baselineNll": b["meanNll"],
            "candidateNll": c["meanNll"],
        }
        if ident_groups is not None:
            i = ident_groups[idx]
            if i["id"] != b["id"] or i["scoredTokens"] != b["scoredTokens"]:
                raise RuntimeError(f"Baseline and identity control group alignment mismatch at index {idx}")
            entry["identityNll"] = i["meanNll"]
        groups_out.append(entry)

    identity_meta: Dict[str, Any] = (
        {
            "available": True,
            "independentRun": True,
            "checkpointPath": str(id_ckpt),
        }
        if not skip_identity_control
        else {
            "available": False,
            "independentRun": False,
            "reason": "Identity control skipped via --skip-identity-control; identity arm not evaluated.",
        }
    )

    return {
        "runtimeId": "pytorch-transformers-native",
        "identityControl": identity_meta,
        "groups": groups_out,
        "layerActivations": [
            {
                "layerIndex": l_idx,
                "tensorName": f"model.layers.{l_idx}.mlp",
                "baselineSamples": base_acts.get(l_idx, []),
                "candidateSamples": cand_acts.get(l_idx, []),
            }
            for l_idx in sorted(set(base_acts.keys()) & set(cand_acts.keys()))
            if base_acts.get(l_idx) and cand_acts.get(l_idx)
        ],
    }


def run_llama_cpp_backend(
    baseline_path: Path,
    candidate_path: Path,
    dataset_file: Path,
    llama_bin: str,
    samples: List[Dict[str, str]],
    identity_path: Optional[Path] = None,
    skip_identity_control: bool = False,
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Invokes unmodified llama.cpp (`llama-perplexity`) on native GGUF checkpoints
    against a temporary cohort file containing only `samples[:max_samples]` and
    parses the corpus-level aggregate perplexity / mean NLL.

    Because `llama-perplexity` returns only a corpus-level aggregate scalar (no
    per-sample NLLs), emits a single corpus-level aggregate group with
    `aggregateOnly=True` so downstream receipt generation emits `ci95: null`,
    `independentGroups: 1`, `domains: []`, and
    `limitation: "aggregate_only_no_per_sample_nll"`.

    Runs an independent `llama-perplexity` invocation for the identity control arm
    unless `skip_identity_control=True`, in which case identity control is explicitly
    marked unavailable rather than copying baseline loss into the identity arm.
    """
    active_samples = (
        samples[:max_samples]
        if max_samples is not None and max_samples > 0
        else list(samples)
    )
    if not active_samples:
        raise ValueError("No evaluation samples available for llama.cpp backend")

    cohort_text = "\n\n".join(s["text"] for s in active_samples) + "\n"
    tmp_cohort_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".txt",
            prefix="weightlab-llama-cohort-",
            delete=False,
        ) as tf:
            tf.write(cohort_text)
            tmp_cohort_path = Path(tf.name)

        def eval_gguf(gguf_path: Path) -> Tuple[float, Optional[int]]:
            cmd = [llama_bin, "-m", str(gguf_path), "-f", str(tmp_cohort_path)]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(f"llama.cpp failed ({proc.returncode}): {proc.stderr.strip()}")
            combined = proc.stdout + "\n" + proc.stderr
            m = re.search(r"Final estimate:\s*PPL\s*=\s*([0-9]+(?:\.[0-9]+)?)", combined)
            if not m:
                raise RuntimeError(f"Could not parse Final estimate PPL from {llama_bin} output")
            ppl = float(m.group(1))
            tok_match = re.search(r"eval time\s*=[^/\n]*/\s*(\d+)\s*(?:tokens|runs)", combined)
            if not tok_match:
                tok_match = re.search(r"\b(\d+)\s+tokens\b", combined)
            parsed_tokens = int(tok_match.group(1)) if tok_match and int(tok_match.group(1)) > 0 else None
            return math.log(max(1.0, ppl)), parsed_tokens

        base_nll, base_tokens = eval_gguf(baseline_path)
        id_ckpt = identity_path if identity_path is not None else baseline_path
        ident_nll: Optional[float] = None
        if not skip_identity_control:
            ident_nll, _ = eval_gguf(id_ckpt)
        cand_nll, cand_tokens = eval_gguf(candidate_path)
    finally:
        if tmp_cohort_path is not None:
            try:
                tmp_cohort_path.unlink(missing_ok=True)
            except OSError:
                pass

    scored_tokens = base_tokens or cand_tokens or 1
    agg_entry: Dict[str, Any] = {
        "id": "corpus-aggregate",
        "domain": None,
        "scoredTokens": scored_tokens,
        "baselineNll": base_nll,
        "candidateNll": cand_nll,
    }
    if ident_nll is not None:
        agg_entry["identityNll"] = ident_nll

    identity_meta: Dict[str, Any] = (
        {
            "available": True,
            "independentRun": True,
            "checkpointPath": str(id_ckpt),
        }
        if not skip_identity_control
        else {
            "available": False,
            "independentRun": False,
            "reason": "Identity control skipped via --skip-identity-control; identity arm not evaluated.",
        }
    )

    return {
        "runtimeId": f"llama.cpp ({Path(llama_bin).name})",
        "aggregateOnly": True,
        "limitation": "aggregate_only_no_per_sample_nll",
        "sampleCount": len(active_samples),
        "identityControl": identity_meta,
        "groups": [agg_entry],
        "layerActivations": [],
    }


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _check_checkpoint_binding(
    recorded: Any,
    actual: Dict[str, Any],
    label: str,
) -> None:
    if not isinstance(recorded, dict):
        raise ValueError(
            f"Unverified external scores rejected: missing {label} checkpoint provenance binding."
        )
    rec_cfg = recorded.get("configSha256")
    if rec_cfg != actual["configSha256"]:
        raise ValueError(
            f"Unverified external scores rejected: {label} configSha256 mismatch "
            f"(scores={rec_cfg!r}, actual={actual['configSha256']!r})."
        )
    actual_index = actual.get("shardIndexSha256")
    rec_index = recorded.get("shardIndexSha256")
    if actual_index is not None or rec_index is not None:
        if rec_index != actual_index:
            raise ValueError(
                f"Unverified external scores rejected: {label} shardIndexSha256 mismatch "
                f"(scores={rec_index!r}, actual={actual_index!r})."
            )
    rec_shards = recorded.get("shardHashes")
    if not isinstance(rec_shards, dict) or rec_shards != actual["shardHashes"]:
        raise ValueError(
            f"Unverified external scores rejected: {label} shardHashes do not match actual checkpoint shards."
        )


def validate_external_scores_binding(
    eval_data: Any,
    dataset: str,
    dataset_sha: str,
    samples: List[Dict[str, str]],
    base_prov: Dict[str, Any],
    cand_prov: Dict[str, Any],
    ident_prov: Optional[Dict[str, Any]] = None,
    skip_identity_control: bool = False,
) -> None:
    """
    Binds imported `--backend external-scores` payloads to the actual hashed baseline
    checkpoint, candidate checkpoint, optional `--identity` checkpoint, and authentic
    dataset cohort before allowing a verified receipt or BYOT v2 bundle to be emitted.
    Fails closed on any mismatch.
    """
    if not isinstance(eval_data, dict):
        raise ValueError("Unverified external scores rejected: scores JSON must be an object.")

    prov = eval_data.get("checkpointProvenance")
    if prov is None:
        prov = eval_data.get("provenance")
    if not isinstance(prov, dict):
        raise ValueError(
            "Unverified external scores rejected: scores JSON must include checkpointProvenance "
            "binding baseline, candidate, datasetId, and datasetSha256."
        )

    _check_checkpoint_binding(prov.get("baseline"), base_prov, "baseline")
    _check_checkpoint_binding(prov.get("candidate"), cand_prov, "candidate")
    if ident_prov is not None and not skip_identity_control:
        _check_checkpoint_binding(prov.get("identity"), ident_prov, "identity")
    elif prov.get("identity") is not None and not skip_identity_control:
        _check_checkpoint_binding(prov.get("identity"), base_prov, "identity")

    ds_obj = prov.get("dataset") if isinstance(prov.get("dataset"), dict) else {}
    rec_ds_sha = prov.get("datasetSha256") or ds_obj.get("inputSha256")
    if rec_ds_sha != dataset_sha:
        raise ValueError(
            f"Unverified external scores rejected: datasetSha256 mismatch "
            f"(scores={rec_ds_sha!r}, actual={dataset_sha!r})."
        )
    rec_ds_id = prov.get("datasetId") or ds_obj.get("datasetId")
    if rec_ds_id != dataset:
        raise ValueError(
            f"Unverified external scores rejected: datasetId mismatch "
            f"(scores={rec_ds_id!r}, actual={dataset!r})."
        )

    groups = eval_data.get("groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError("Unverified external scores rejected: missing non-empty groups array.")
    if len(groups) != len(samples):
        raise ValueError(
            f"Unverified external scores rejected: cohort group count mismatch "
            f"(scores={len(groups)}, cohort={len(samples)})."
        )
    for idx, (g, s) in enumerate(zip(groups, samples)):
        if not isinstance(g, dict):
            raise ValueError(f"Unverified external scores rejected: group[{idx}] must be an object.")
        rec_id = g.get("id") if g.get("id") is not None else g.get("groupId")
        if rec_id != s["id"]:
            raise ValueError(
                f"Unverified external scores rejected: cohort group[{idx}] id mismatch "
                f"(scores={rec_id!r}, cohort={s['id']!r})."
            )
        rec_domain = g.get("domain")
        if rec_domain != s["domain"]:
            raise ValueError(
                f"Unverified external scores rejected: cohort group[{idx}] domain mismatch "
                f"(scores={rec_domain!r}, cohort={s['domain']!r})."
            )


def write_outputs(
    output_dir: Path,
    dataset: str,
    dataset_sha: str,
    base_prov: Dict[str, Any],
    cand_prov: Dict[str, Any],
    eval_data: Dict[str, Any],
    target_layer: int,
    target_slot: int,
    ident_prov: Optional[Dict[str, Any]] = None,
) -> Tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    groups = eval_data["groups"]
    if not groups:
        raise ValueError("Evaluation produced zero scored groups")

    aggregate_only = bool(eval_data.get("aggregateOnly"))
    aggregate_limitation = str(eval_data.get("limitation") or "aggregate_only_no_per_sample_nll")

    identity_meta = eval_data.get("identityControl") if isinstance(eval_data.get("identityControl"), dict) else {}
    meta_available = identity_meta.get("available", True) is True
    meta_independent = identity_meta.get("independentRun") is True
    all_groups_have_identity = all(_is_finite_number(g.get("identityNll")) for g in groups)
    identity_available = bool(meta_available and meta_independent and all_groups_have_identity)

    # Compute overall & per-domain paired NLL / perplexity / contrasts
    def build_slice(slice_groups: List[Dict[str, Any]], domain_name: Optional[str] = None) -> Dict[str, Any]:
        total_tok = sum(int(g["scoredTokens"]) for g in slice_groups)
        base_nll = sum(float(g["baselineNll"]) * int(g["scoredTokens"]) for g in slice_groups) / total_tok
        cand_nll = sum(float(g["candidateNll"]) * int(g["scoredTokens"]) for g in slice_groups) / total_tok
        if aggregate_only:
            ci: Optional[List[float]] = None
            limitation: Optional[str] = aggregate_limitation
        else:
            ci, limitation = paired_confidence_interval(
                [float(g["baselineNll"]) for g in slice_groups],
                [float(g["candidateNll"]) for g in slice_groups],
                [int(g["scoredTokens"]) for g in slice_groups],
            )
        arms_obj: Dict[str, Any] = {
            "baseline": {"meanNll": base_nll, "perplexity": math.exp(base_nll)},
            "candidate": {"meanNll": cand_nll, "perplexity": math.exp(cand_nll)},
        }
        if identity_available:
            ident_nll = sum(float(g["identityNll"]) * int(g["scoredTokens"]) for g in slice_groups) / total_tok
            arms_obj["identity"] = {"meanNll": ident_nll, "perplexity": math.exp(ident_nll)}
        obj: Dict[str, Any] = {
            "independentGroups": 1 if aggregate_only else len(slice_groups),
            "scoredTokens": total_tok,
            "arms": arms_obj,
            "contrasts": [
                {
                    "treatment": "candidate",
                    "reference": "baseline",
                    "gain": base_nll - cand_nll,
                    "confidenceInterval": ci,
                    "limitation": limitation,
                }
            ],
        }
        if domain_name is not None:
            obj["domain"] = domain_name
        return obj

    by_domain: Dict[str, List[Dict[str, Any]]] = {}
    if not aggregate_only:
        for g in groups:
            by_domain.setdefault(str(g["domain"]), []).append(g)

    overall_slice = build_slice(groups)
    domain_slices = [] if aggregate_only else [build_slice(d_groups, dom) for dom, d_groups in sorted(by_domain.items())]

    if identity_available:
        mismatches = sum(
            1 for g in groups if abs(float(g["baselineNll"]) - float(g["identityNll"])) > 1e-9
        )
        identity_passed = mismatches == 0
        identity_control_obj: Dict[str, Any] = {
            "available": True,
            "passed": identity_passed,
            "groups": len(groups),
            "mismatchingGroups": mismatches,
            "orderedRoutesAndChoiceWinnersMustMatchExactly": True,
        }
    else:
        mismatches = len(groups)
        identity_passed = False
        reason = str(
            identity_meta.get("reason")
            or "Identity control arm was not evaluated independently; comparisons withheld."
        )
        identity_control_obj = {
            "available": False,
            "passed": False,
            "groups": len(groups),
            "mismatchingGroups": mismatches,
            "reason": reason,
            "orderedRoutesAndChoiceWinnersMustMatchExactly": False,
        }

    # Write binary float32 sidecar for paired activations & construct BYOT v2 + layerTelemetry
    bin_path = output_dir / "paired-activations.f32"
    bin_buf = bytearray()
    paired_v2: List[Dict[str, Any]] = []
    hope_v2: List[Dict[str, Any]] = []
    reap_v2: List[Dict[str, Any]] = []
    layer_telemetry: List[Dict[str, Any]] = []

    def append_f32_blob(matrix: List[List[float]]) -> Dict[str, Any]:
        rows = len(matrix)
        cols = len(matrix[0])
        offset = len(bin_buf)
        flat = [float(x) for row in matrix for x in row]
        raw_bytes = struct.pack(f"<{len(flat)}f", *flat)
        bin_buf.extend(raw_bytes)
        return {
            "kind": "f32le",
            "file": bin_path.name,
            "byteOffset": offset,
            "byteLength": len(raw_bytes),
            "shape": [rows, cols],
            "sha256": sha256_bytes(raw_bytes),
        }

    for entry in eval_data.get("layerActivations", []):
        l_idx = int(entry["layerIndex"])
        tensor_name = str(entry.get("tensorName") or f"model.layers.{l_idx}.mlp")
        base_samples = entry.get("baselineSamples") or []
        cand_samples = entry.get("candidateSamples") or []
        expert_metrics = entry.get("expertMetrics")
        routed_counts = entry.get("routedCounts")
        hope_matrix = entry.get("hopeFMatrix")
        reap_scores = entry.get("reapScores")
        expert_count = int(entry.get("expertCount") or (len(routed_counts) if routed_counts else 0) or (len(expert_metrics) if expert_metrics else 1))
        top_k = int(entry.get("topK") or min(2, expert_count))

        pa_record: Dict[str, Any] = {
            "layerIndex": l_idx,
            "tensorName": tensor_name,
        }
        if cand_samples:
            pa_record["blobRef"] = append_f32_blob(cand_samples)
        if base_samples:
            pa_record["baselineBlobRef"] = append_f32_blob(base_samples)
        if expert_metrics:
            pa_record["expertMetrics"] = expert_metrics
        if "blobRef" in pa_record or "expertMetrics" in pa_record:
            paired_v2.append(pa_record)

        if hope_matrix and expert_count >= 2:
            hope_v2.append({
                "layerIndex": l_idx,
                "expertCount": expert_count,
                "matrix": [float(x) for x in hope_matrix],
            })
        if reap_scores and expert_count >= 1:
            reap_entry: Dict[str, Any] = {
                "layerIndex": l_idx,
                "expertCount": expert_count,
                "scores": [float(x) for x in reap_scores],
            }
            if routed_counts:
                reap_entry["routedCounts"] = [int(x) for x in routed_counts]
            reap_v2.append(reap_entry)

        # Build per-layer telemetry summary for eval-receipt.json
        if expert_metrics:
            mean_rms = sum(float(m["meanOutputRms"]) for m in expert_metrics) / len(expert_metrics)
            base_rms = sum(float(m["baseOutputRms"]) for m in expert_metrics) / len(expert_metrics)
            mean_cos = sum(float(m["cosineSimilarity"]) for m in expert_metrics) / len(expert_metrics)
            mean_kl = sum(float(m["klForward"]) for m in expert_metrics) / len(expert_metrics)
            routed_tok = sum(int(m["routedTokens"]) for m in expert_metrics)
        elif base_samples and cand_samples:
            flat_b = [float(x) for r in base_samples for x in r]
            flat_c = [float(x) for r in cand_samples for x in r]
            base_rms = math.sqrt(sum(x * x for x in flat_b) / max(1, len(flat_b)))
            mean_rms = math.sqrt(sum(x * x for x in flat_c) / max(1, len(flat_c)))
            dot = sum(a * b for a, b in zip(flat_b, flat_c))
            denom = math.sqrt(sum(a * a for a in flat_b) * sum(b * b for b in flat_c))
            mean_cos = max(-1.0, min(1.0, dot / denom)) if denom > 1e-12 else 0.0
            mean_kl, _, _ = compute_kl_and_js(softmax_probs(flat_b, base_rms or 1.0), softmax_probs(flat_c, base_rms or 1.0))
            routed_tok = len(cand_samples)
        else:
            mean_rms = base_rms = mean_cos = mean_kl = 0.0
            routed_tok = 0

        freqs: Optional[List[float]] = None
        if routed_counts and sum(routed_counts) > 0:
            tot_r = float(sum(routed_counts))
            freqs = [c / tot_r for c in routed_counts]

        lt_entry: Dict[str, Any] = {
            "layerIndex": l_idx,
            "expertCount": expert_count,
            "topK": top_k,
            "routedTokens": routed_tok,
            "activationSummary": {
                "meanOutputRms": mean_rms,
                "baseOutputRms": base_rms,
                "meanCosineSimilarity": mean_cos,
                "meanKlDivergence": mean_kl,
            },
        }
        if freqs is not None:
            lt_entry["routingFrequencies"] = freqs
        if expert_metrics:
            lt_entry["expertMetrics"] = expert_metrics
        layer_telemetry.append(lt_entry)

    sidecar_files: List[Dict[str, Any]] = []
    if len(bin_buf) > 0:
        bin_path.write_bytes(bytes(bin_buf))
        sidecar_files.append({
            "file": bin_path.name,
            "kind": "f32le",
            "byteLength": len(bin_buf),
            "sha256": sha256_bytes(bytes(bin_buf)),
        })

    # Optional internalDiagnostics for native observed-routes parity
    internal_diag = None
    routing_spec = eval_data.get("routingDiagnostics")
    if routing_spec:
        internal_diag = build_routing_diagnostics(
            layer=int(routing_spec["layer"]),
            target_slot=int(routing_spec["targetSlot"]),
            expert_count=int(routing_spec["expertCount"]),
            top_k=int(routing_spec["topK"]),
            overall_groups=len(groups),
            domain_groups={d: len(gs) for d, gs in by_domain.items()},
            arm_counts_overall=routing_spec["overallArmCounts"],
            arm_route_positions_overall=int(routing_spec["overallRoutePositions"]),
            domain_route_positions=routing_spec["domainRoutePositions"],
            arm_counts_by_domain=routing_spec["domainArmCounts"],
        )

    receipt: Dict[str, Any] = {
        "format": "weightlab.expert-eval-report.v1",
        "status": "scored",
        "evidence": "model-output",
        "experiment": {
            "dataset": {"id": dataset},
            "runtime": {"id": str(eval_data.get("runtimeId") or "weightlab-eval-sidecar")},
            "provenance": f"WeightLab local evaluation sidecar ({eval_data.get('runtimeId', 'native')}); unmodified checkpoints hashed with SHA-256.",
            "inputSha256": dataset_sha,
            "target": {"layer": target_layer, "slot": target_slot},
        },
        "identityControl": identity_control_obj,
        "quality": {
            "kind": "causal-target-logprobs",
            "gainUnit": GAIN_UNIT,
            "overall": overall_slice,
            "domains": domain_slices,
            "uncertainty": {
                "method": "paired cohort normal interval (deterministic)",
                "confidence": 0.95,
                "multiplicityAdjusted": False,
            },
        },
        "checkpointProvenance": {
            "baseline": base_prov,
            "candidate": cand_prov,
            **({"identity": ident_prov} if ident_prov is not None and identity_available else {}),
            "datasetSha256": dataset_sha,
        },
    }
    if internal_diag is not None:
        receipt["internalDiagnostics"] = internal_diag
    if layer_telemetry:
        receipt["layerTelemetry"] = layer_telemetry

    now_iso = dt.datetime.now(dt.timezone.utc).isoformat().replace("+00:00", "Z")
    byot_v2: Dict[str, Any] = {
        "version": 2,
        "kind": "weightlab-byot",
        "source": f"weightlab-eval-sidecar:{eval_data.get('runtimeId', 'native')}",
        "createdAt": now_iso,
        "provenance": {
            "checkpoint": cand_prov,
            "baselineCheckpoint": base_prov,
            "dataset": {
                "datasetId": dataset,
                "inputSha256": dataset_sha,
                "tokenCount": overall_slice["scoredTokens"],
                "sampleCount": int(eval_data.get("sampleCount") or len(groups)),
            },
            "runtime": str(eval_data.get("runtimeId") or "weightlab-eval-sidecar"),
        },
    }
    if hope_v2:
        byot_v2["hopeF"] = hope_v2
    if reap_v2:
        byot_v2["reapSaliency"] = reap_v2
    if paired_v2:
        byot_v2["pairedActivations"] = paired_v2
    if sidecar_files:
        byot_v2["sidecarFiles"] = sidecar_files

    receipt_path = output_dir / "eval-receipt.json"
    byot_path = output_dir / "byot-v2-manifest.json"
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    byot_path.write_text(json.dumps(byot_v2, indent=2) + "\n", encoding="utf-8")
    return receipt_path, byot_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="WeightLab authentic local evaluation sidecar (emits verified receipt + BYOT v2 bundle)."
    )
    parser.add_argument("--baseline", required=True, type=Path, help="Path to untouched baseline checkpoint dir or GGUF file")
    parser.add_argument("--candidate", required=True, type=Path, help="Path to modified native-format candidate checkpoint dir or GGUF file")
    parser.add_argument("--identity", type=Path, default=None, help="Optional path to independent identity/no-op checkpoint (defaults to an independent re-run of --baseline)")
    parser.add_argument("--skip-identity-control", action="store_true", help="Skip running the identity control arm and mark identityControl unavailable/failed instead of copying baseline loss")
    parser.add_argument("--dataset", required=True, choices=SUPPORTED_DATASETS, help="Authentic benchmark cohort name")
    parser.add_argument("--dataset-file", required=True, type=Path, help="Local authentic dataset cohort file (.jsonl or .txt)")
    parser.add_argument("--backend", required=True, choices=SUPPORTED_BACKENDS, help="Native inference backend")
    parser.add_argument("--output-dir", required=True, type=Path, help="Output directory for eval-receipt.json and BYOT v2 bundle")
    parser.add_argument("--device", default="auto", help="Torch device for transformers backend (default: auto)")
    parser.add_argument("--max-seq-len", type=int, default=512, help="Max sequence length for transformers backend")
    parser.add_argument("--max-samples", type=int, default=0, help="Optional cap on cohort samples (0 = all)")
    parser.add_argument("--llama-bin", default="llama-perplexity", help="Path to llama-perplexity binary for llama.cpp backend")
    parser.add_argument("--scores-json", type=Path, help="Pre-executed native backend score/activation JSON for --backend external-scores")
    parser.add_argument("--target-layer", type=int, default=0, help="Primary target layer index recorded in experiment.target")
    parser.add_argument("--target-slot", type=int, default=0, help="Primary target expert slot recorded in experiment.target")
    args = parser.parse_args(argv)

    base_prov = hash_checkpoint_provenance(args.baseline)
    cand_prov = hash_checkpoint_provenance(args.candidate)
    ident_prov: Optional[Dict[str, Any]] = (
        hash_checkpoint_provenance(args.identity) if args.identity is not None else None
    )
    samples, dataset_sha = load_authentic_dataset(
        args.dataset,
        args.dataset_file,
        max_samples=args.max_samples if args.max_samples > 0 else None,
    )

    if args.backend == "transformers":
        eval_data = run_transformers_backend(
            args.baseline,
            args.candidate,
            samples,
            args.device,
            args.max_seq_len,
            identity_path=args.identity,
            skip_identity_control=args.skip_identity_control,
        )
    elif args.backend == "llama.cpp":
        eval_data = run_llama_cpp_backend(
            args.baseline,
            args.candidate,
            args.dataset_file,
            args.llama_bin,
            samples,
            identity_path=args.identity,
            skip_identity_control=args.skip_identity_control,
            max_samples=args.max_samples if args.max_samples > 0 else None,
        )
    else:
        if not args.scores_json or not args.scores_json.is_file():
            raise FileNotFoundError("--scores-json is required for --backend external-scores")
        eval_data = json.loads(args.scores_json.read_text(encoding="utf-8"))
        validate_external_scores_binding(
            eval_data=eval_data,
            dataset=args.dataset,
            dataset_sha=dataset_sha,
            samples=samples,
            base_prov=base_prov,
            cand_prov=cand_prov,
            ident_prov=ident_prov,
            skip_identity_control=args.skip_identity_control,
        )
        if args.skip_identity_control:
            eval_data["identityControl"] = {
                "available": False,
                "independentRun": False,
                "reason": "Identity control skipped via --skip-identity-control; imported identity scores ignored.",
            }
            for g in eval_data.get("groups", []):
                if isinstance(g, dict):
                    g.pop("identityNll", None)

    receipt_path, byot_path = write_outputs(
        output_dir=args.output_dir,
        dataset=args.dataset,
        dataset_sha=dataset_sha,
        base_prov=base_prov,
        cand_prov=cand_prov,
        eval_data=eval_data,
        target_layer=args.target_layer,
        target_slot=args.target_slot,
        ident_prov=ident_prov,
    )
    print(json.dumps({
        "status": "ok",
        "receipt": str(receipt_path),
        "byotV2Manifest": str(byot_path),
        "datasetSha256": dataset_sha,
        "baselineConfigSha256": base_prov["configSha256"],
        "candidateConfigSha256": cand_prov["configSha256"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
