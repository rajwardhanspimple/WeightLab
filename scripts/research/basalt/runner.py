"""A single local Basalt process, fixed prompts, fresh private evidence directories."""

from __future__ import annotations

import contextlib
import gzip
import http.client
import json
import os
import shutil
import subprocess as sp
import tempfile
import threading
import time
from pathlib import Path

from adapter import ARMS, SCHEMA, TELEMETRY, manifest, rows
from gate import (
    HERE,
    PROTOCOL,
    Blocked,
    E,
    M,
    S,
    config,
    digest,
    need,
    probe,
    sha,
    write_once,
)


def verify_build(root, patched):
    """Match the checkout to the pin and exact expected changes; never apply a patch implicitly."""
    root = Path(root).resolve()

    def git(*args):
        r = probe("git", "-C", root, *args)
        need(r["exit"] == 0, "expected a pinned Basalt git tree: " + r["stderr"])
        return r["stdout"]

    need(git("rev-parse", "HEAD") == E["commit"], "wrong Basalt branch/commit")
    expected = E["patched_files_sha256"] if patched else {}
    need(
        set(git("diff", "--name-only", "HEAD").splitlines()) == set(expected),
        "working tree differs from pin; use git apply --index on the patched checkout only",
    )
    for file, v in expected.items():
        need(sha(root / file) == v, "source changed: " + file)
    need(sha(HERE / "basalt-v0.8.0.patch") == E["patch_sha256"], "patch contents changed")
    tool = root / "bin/basalt"
    receipt = json.loads((root / "w8-build.json").read_text())
    need(
        receipt
        == {
            "commit": E["commit"],
            "binary_sha256": sha(tool),
            "patch_sha256": E["patch_sha256"] if patched else None,
            "configure": E["configure"],
            "build": E["build"],
        },
        "build receipt does not describe this binary",
    )
    return tool


def request(endpoint, data=None, *, text=False, timeout=180):
    c = http.client.HTTPConnection("127.0.0.1", 8080, timeout=timeout)
    try:
        c.request(
            "GET" if data is None else "POST",
            endpoint,
            None if data is None else json.dumps(data),
            headers={"Content-Type": "application/json"},
        )
        r = c.getresponse()
        body = r.read(4 * 1024**2)
        need(r.status == 200, f"{endpoint}: HTTP {r.status}; inspect local Basalt logs")
        return body.decode() if text else json.loads(body)
    finally:
        c.close()


def metric(snapshot, name, *labels):
    matches = []
    for line in snapshot.splitlines():
        if (line.startswith((name + "{", name + " "))) and all(t in line for t in labels):
            matches.append(float(line.rsplit(" ", 1)[1]))
    return matches[0] if len(matches) == 1 else None


class Monitor:
    """Request interval sample peaks, not allocation maxima; one shared monitor policy."""

    def __init__(self, pid):
        self.pid = pid
        self.done = threading.Event()
        self.host = []
        self.vram = []
        self.thread = threading.Thread(target=self.sample, daemon=True)

    def sample(self):
        import psutil

        proc = psutil.Process(self.pid)
        while True:
            try:
                self.host.append(
                    sum(p.memory_info().rss for p in [proc, *proc.children(recursive=True)])
                )
                mem = probe(
                    "nvidia-smi",
                    "-i",
                    "0",
                    "--query-gpu=memory.used",
                    "--format=csv,noheader,nounits",
                    timeout=3,
                )
                if mem["exit"] == 0:
                    self.vram.append(int(mem["stdout"]) * (1 << 20))
            except (psutil.Error, ValueError):
                pass
            if self.done.wait(0.10):
                break

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.done.set()
        self.thread.join(timeout=5)


@contextlib.contextmanager
def server(root, gate, pack, arm, work, where=None):
    """No external endpoint. Instantiate only from the passing gate for this build."""
    import psutil

    tool = verify_build(root, arm != "vanilla")
    need(
        gate["mode"] == "LIVE_BASALT" and gate["binary_sha256"] == sha(tool),
        "live gate failed or binary changed",
    )
    executable = tool.parent.parent / ".venv/bin/python"
    need(executable.is_file(), "Basalt's pinned Python environment is required")
    policy = "constrained" if arm == "tiered" else "default"
    need(gate["policy"] == policy, "requested policy lacks matching preflight")
    cfg = config(policy)
    cfg["models"][0]["model"] = str(Path(pack).resolve())
    need(
        not any(
            s.laddr and s.laddr.port == 8080 and s.status == "LISTEN"
            for s in psutil.net_connections("tcp")
        ),
        "port 8080 in use",
    )
    with tempfile.TemporaryDirectory(dir=work, prefix="live-") as temp:
        scratch = Path(temp)
        write_once(scratch / "basalt_config.json", cfg)
        env = {
            k: v for k, v in os.environ.items() if not k.startswith(("WEIGHTLAB_", "BASALT_", "PYTHON"))
        }
        env.update(WEIGHTLAB_OBSERVER=str(scratch / "observed.json"), PYTHONDONTWRITEBYTECODE="1")
        if arm not in ("vanilla", "patched_off", "tiered"):
            env["WEIGHTLAB_TRACE"] = str(scratch / "routes.tsv")
        if arm in ARMS:
            env["WEIGHTLAB_LOGITS"] = str(scratch / "head.f32")
            if arm != "baseline":
                env["WEIGHTLAB_ROUTE"] = ":".join(
                    map(
                        str,
                        (
                            where["layer"],
                            where["target"],
                            where["donor"],
                            int(arm == "reroute_control"),
                        ),
                    )
                )
        cmd = [
            str(executable),
            str(HERE / "observer.py"),
            "--engine-bin",
            str(tool),
            "--config",
            str(scratch / "basalt_config.json"),
        ]
        log = Path(work) / ("server-" + arm + "-" + str(time.time_ns()) + ".log")
        with log.open("xb") as f:
            child = sp.Popen(cmd, cwd=tool.parent.parent, env=env, stdout=f, stderr=sp.STDOUT)
            try:
                deadline = time.monotonic() + 900
                while True:
                    need(
                        child.poll() is None and time.monotonic() < deadline,
                        f"Basalt failed to start. See {log.name}",
                    )
                    try:
                        h = request("/health", timeout=3)
                    except (OSError, Blocked, http.client.HTTPException):
                        h = {}
                    if h.get("loaded") and h.get("service") == "basalt":
                        break
                    time.sleep(0.5)
                need(h["max_context"] == S["max_context"], "server context differs")
                yield child, scratch, h
            finally:
                if child.poll() is None:
                    child.terminate()
                    try:
                        child.wait(timeout=20)
                    except sp.TimeoutExpired:
                        child.kill()
                        child.wait()


def run_one(session, directory, gate, arm, example, *, stage, rep, where=None, receipt=None, lock=None):
    """Require reconciliation of observer, usage, pack identity and full grid before scoring."""
    child, temp, health = session
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    trace = arm not in ("vanilla", "patched_off", "tiered")
    quality = arm in ARMS
    if trace:
        (temp / "routes.tsv").touch(exist_ok=False)
    if quality:
        (temp / "head.f32").touch(exist_ok=False)
    body = {
        **PROTOCOL["controls"],
        "model": health["model"],
        "max_tokens": S["quality_tokens"] if quality else S["benchmark_tokens"],
        "messages": [{"role": "user", "content": example["prompt"]}],
    }
    need(child.poll() is None, "Basalt exited")
    # Private process; never call this against someone else's running server.
    request("/v1/cache/clear", {})
    with Monitor(child.pid) as mon:
        response = request("/v1/chat/completions", body, timeout=300)
    need(child.poll() is None, "Basalt exited during request")
    shutil.move(temp / "observed.json", directory / "observed.json")
    obs = json.loads((directory / "observed.json").read_text())
    usage = response["usage"]
    t = obs["timings"] or {}
    need(
        t.get("cache_n") == 0 and not obs.get("drafts_offered") and not t.get("draft_n"),
        "cached or speculative run: reject",
    )
    need(
        usage["prompt_tokens"] == obs["prompt_tokens"]
        and usage["completion_tokens"] == obs["output_tokens"] == len(obs["token_ids"]),
        "observer token count differs",
    )
    need(obs["logprobs"] and all(v is not None for v in obs["logprobs"]), "missing native logprob rows")
    metrics = request("/metrics?format=prometheus", text=True)
    lookups = obs["lookups"]
    hit = obs["hits"] / lookups if lookups and obs["hits"] is not None else None
    tel = dict.fromkeys(TELEMETRY)
    tel.update(
        ttft_ms=obs["ttft_ms"],
        prefill_tok_s=t.get("prompt_per_second"),
        decode_tok_s=t.get("predicted_per_second"),
        peak_vram_bytes=max(mon.vram, default=None),
        peak_host_rss_bytes=max(mon.host, default=None),
        cache_hit_rate=hit,
        hits=obs["hits"],
        file_reads=obs["file_reads"],
        lookups=lookups,
        offloaded=obs["offloaded"],
        ram_experts_bytes=metric(metrics, "basalt_ram_experts_bytes"),
        vram_experts_bytes=metric(metrics, "basalt_gpu_memory_part_bytes", 'gpu="0"', 'part="experts"'),
    )
    m = {
        "schema": SCHEMA,
        "origin": "LIVE_BASALT",
        "protocol_sha256": digest(PROTOCOL),
        "engine": E,
        "model": M,
        "arm": arm,
        "patched": arm != "vanilla",
        "trace_enabled": trace,
        "stage": stage,
        "rep": rep,
        "policy": gate["policy"],
        "config_sha256": digest(config(gate["policy"])),
        "binary_sha256": gate["binary_sha256"],
        "sampling": PROTOCOL["controls"],
        "hardware": gate["gpu"],
        "gate": {k: gate[k]["exit"] for k in ("flags", "doctor", "config_check")},
        "inputSha256": digest(body["messages"]),
        "pack": receipt["derived"] if receipt else gate["pack"],
        "cache_n": t["cache_n"],
        "prompt_tokens": obs["prompt_tokens"],
        "output_tokens": obs["output_tokens"],
        "speculated": False,
        "token_ids": obs["token_ids"],
        "group": example["group"],
        "task": example["task"],
        "split": example["split"],
        "telemetry": tel,
        "host_samples": len(mon.host),
        "gpu_samples": len(mon.vram),
        "response_logprob_sha256": digest(obs["logprobs"]),
        "observed_sha256": sha(directory / "observed.json"),
        "captured_unix": time.time(),
    }
    m["gate"].update(mode=gate["mode"], plan=gate["gpu_plan"]["exit"])
    if trace:
        with (
            (temp / "routes.tsv").open("rb") as f,
            gzip.open(directory / "routes.tsv.gz", "xb", compresslevel=4) as g,
        ):
            shutil.copyfileobj(f, g)
        (temp / "routes.tsv").unlink()
        m["routes_sha256"] = sha(directory / "routes.tsv.gz")
    if quality:
        import numpy as np

        logits = temp / "head.f32"
        data = np.fromfile(logits, dtype="<f4")
        need(
            len(data) == M["vocab_size"] and np.isfinite(data).all(),
            "full vocabulary logits missing, duplicated or invalid",
        )
        answer = (response["choices"][0]["message"].get("content") or "").strip().upper()
        m.update(
            correct=answer == example["key"],
            answer=answer,
            answer_key=example["key"],
            placement=where,
            derivation=receipt,
            preregistration_sha256=digest(lock),
            logit_count=len(data),
            logits_sha256=sha(logits),
        )
        logits.unlink()
    write_once(directory / "manifest.json", m)
    checked = manifest(directory, require_trace=trace)
    if trace:
        for _ in rows(directory, checked):
            pass
    return checked


def pilot_identity(session, example):
    """Discovery-only exact-head smoke check. No held-out labels or aggregate results."""
    import numpy as np

    child, temp, health = session
    need(child.poll() is None and example["split"] == "train", "discovery pilot required")
    (temp / "routes.tsv").touch(exist_ok=False)
    head = temp / "head.f32"
    head.touch(exist_ok=False)
    request("/v1/cache/clear", {})
    request(
        "/v1/chat/completions",
        {
            **PROTOCOL["controls"],
            "model": health["model"],
            "max_tokens": 1,
            "messages": [{"role": "user", "content": example["prompt"]}],
        },
    )
    obs = json.loads((temp / "observed.json").read_text())
    data = np.fromfile(head, dtype="<f4")
    need(
        len(data) == M["vocab_size"]
        and np.isfinite(data).all()
        and len(obs["token_ids"]) == 1
        and obs["timings"]["cache_n"] == 0
        and not obs["drafts_offered"]
        and len(obs["logprobs"]) == 1
        and obs["logprobs"][0] is not None,
        "invalid identity pilot",
    )
    return {
        "group": example["group"],
        "token": obs["token_ids"][0],
        "logits_sha256": sha(head),
        "output_logprob_sha256": digest(obs["logprobs"]),
    }
