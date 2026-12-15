"""Offline-first host gate and immutable protocol. Never installs packages or fetches weights."""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess as sp
from ctypes.util import find_library
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROTOCOL = json.loads((HERE / "protocol.json").read_text())
M = PROTOCOL["model"]
E = PROTOCOL["engine"]
S = PROTOCOL["study"]
GIB = 1 << 30
MIB = 1 << 20


class Blocked(ValueError):
    """No valid inference/measurement can be made under the requested conditions."""


def need(predicate, reason):
    if not predicate:
        raise Blocked(reason)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(data):
    return hashlib.sha256(
        json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def write_once(path, data):
    with Path(path).open("x") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def probe(*args, timeout=60):
    try:
        r = sp.run(
            list(map(str, args)),
            check=False,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
        )
        return {"exit": r.returncode, "stdout": r.stdout.strip(), "stderr": r.stderr.strip()}
    except (OSError, sp.TimeoutExpired) as exc:
        return {"exit": None, "stdout": "", "stderr": str(exc)}


def _version(v):
    return tuple(map(int, re.findall(r"\d+", v)))


def _ram():
    # Linux: physical availability constrained by the cgroup where reported.
    def read(name):
        try:
            return Path(name).read_text().strip()
        except OSError:
            return ""

    values = {
        k: int(v) * 1024
        for k, v in re.findall(r"^(\w+):\s*(\d+) kB", read("/proc/meminfo"), re.MULTILINE)
    }
    available = values.get("MemAvailable")
    cap, used = read("/sys/fs/cgroup/memory.max"), read("/sys/fs/cgroup/memory.current")
    if cap.isdigit() and used.isdigit():
        available = min(available or int(cap), max(0, int(cap) - int(used)))
    try:
        import resource

        soft = resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
    except (ImportError, AttributeError):
        soft = None
    return {
        "host_total_bytes": values.get("MemTotal"),
        "host_available_bytes": available,
        "memlock_soft_bytes": soft,
        "host_mlocked_bytes": values.get("Mlocked"),
    }


def _glibcxx():
    ld = probe("ldconfig", "-p")
    found = re.search(r"libstdc\+\+\.so\.6 .*?=> (\S+)", ld["stdout"])
    if not found:
        path = probe("g++", "-print-file-name=libstdc++.so.6")["stdout"]
    else:
        path = found.group(1)
    if not path or not Path(path).is_file():
        return None
    return max(
        (s.decode() for s in re.findall(rb"GLIBCXX_3\.4\.\d+", Path(path).read_bytes())),
        key=_version,
        default=None,
    )


def _pinned_probe():
    """Small actual CUDA pin, *not* a claim that all host experts fit."""
    try:
        lib = ctypes.CDLL(find_library("cudart") or "libcudart.so.13")
        buf = ctypes.c_void_p()
        code = lib.cudaMallocHost(ctypes.byref(buf), ctypes.c_size_t(64 * MIB))
        if code:
            return f"cudaMallocHost status {code}"
        return "64 MiB OK" if lib.cudaFreeHost(buf) == 0 else "cudaFreeHost failed"
    except (AttributeError, OSError) as exc:
        return str(exc)


def config(policy):
    need(policy in PROTOCOL["presets"], "unknown preset")
    path = HERE / policy / "basalt_config.json"
    need(sha(path) == PROTOCOL["presets"][policy], "preset checksum changed")
    return json.loads(path.read_text())


def budget(free_vram_mib, reserve_mib):
    # Pack-specific envelope, not a runtime measurement or a substitute for --gpu-plan.
    kv = 12 * 1024 * S["max_context"]
    fixed = 6 * GIB
    expert_room = max(0, (free_vram_mib - reserve_mib) * MIB - fixed - kv)
    spill = max(0, M["expert_bytes"] - expert_room)
    return {
        "kv_allowance_bytes": kv,
        "non_expert_allowance_bytes": fixed,
        "expert_spill_estimate_bytes": spill,
        "minimum_host_available_bytes": 4 * GIB + M["expert_bytes"],
        "reserve_mib": reserve_mib,
        "expert_room_bytes": expert_room,
    }


def preflight(binary=None, directory=".", pack=None, policy="default"):
    """Safe even when CUDA, Basalt, the pack and a capture are all absent."""
    work = Path(directory)
    while not work.exists():
        work = work.parent
    cfg = config(policy)
    mem = _ram()
    abi = _glibcxx()
    gpu = probe(
        "nvidia-smi",
        "--query-gpu=index,name,compute_cap,driver_version,memory.total,memory.free",
        "--format=csv,noheader,nounits",
    )
    toolkit = probe("nvcc", "--version")
    lib, version = platform.libc_ver()
    d = {
        "os": platform.platform(),
        "libc": lib,
        "libc_version": version,
        "glibcxx": abi,
        **mem,
        "disk_free_bytes": shutil.disk_usage(work).free,
        "gpu_probe": gpu,
        "toolkit_probe": toolkit,
        "gpu": None,
        "cuda_pin_probe": None,
        "policy": policy,
    }
    blockers = []

    def check(ok, why):
        if not ok:
            blockers.append(why)

    check(
        platform.system() == "Linux" and platform.machine() == "x86_64",
        "only Linux x86-64 is validated for this harness",
    )
    check(
        lib == "glibc" and _version(version) >= (2, 38),
        f"glibc {version or '?'}: prebuilt requires 2.38+ (Ubuntu 22.04 has 2.35); use compatible Linux",
    )
    check(
        abi is not None and _version(abi) >= (3, 4, 32),
        "libstdc++ ABI below prebuilt GLIBCXX_3.4.32 or unavailable",
    )
    check(gpu["exit"] == 0, "no usable nvidia-smi/NVIDIA driver")
    line = next((x for x in gpu["stdout"].splitlines() if x.startswith("0,")), "")
    if line:
        try:
            _, name, cc, driver, total, free = map(str.strip, line.split(","))
            d["gpu"] = {
                "name": name,
                "sm": "sm_" + cc.replace(".", ""),
                "driver": driver,
                "total_mib": int(total),
                "free_mib": int(free),
            }
        except ValueError:
            pass
    card = d["gpu"]
    check(card and card["sm"] in {"sm_120", "sm_121"}, "requires Blackwell sm_120 or sm_121 on GPU 0")
    check(os.environ.get("CUDA_VISIBLE_DEVICES") in (None, "0"), "use physical GPU 0 without remapping")
    check(
        toolkit["exit"] == 0 and "release 13." in toolkit["stdout"],
        "CUDA 13 toolkit (nvcc) not detected",
    )
    if card:
        check(_version(card["driver"]) >= (580, 95, 5), "requires Linux driver 580.95.05+")
        d["budget"] = budget(card["free_mib"], cfg["engine"]["vram-reserve-mib"])
        check(
            d["budget"]["expert_room_bytes"] >= GIB,
            "insufficient VRAM after non-expert, KV and policy reserve",
        )
    min_ram = d.get("budget", {}).get("minimum_host_available_bytes", 4 * GIB + M["expert_bytes"])
    check(
        (mem["host_available_bytes"] or 0) >= min_ram,
        "insufficient available host RAM for expert mirror + 4 GiB reserve",
    )
    if card and card["sm"] in {"sm_120", "sm_121"}:
        d["cuda_pin_probe"] = _pinned_probe()
        check(d["cuda_pin_probe"] == "64 MiB OK", "CUDA pinned memory probe failed")
    p = Path(pack) if pack else None
    enough = p and p.is_file() and p.stat().st_size == M["bytes"]
    check(
        d["disk_free_bytes"] >= (0 if enough else M["bytes"]) + 3 * GIB,
        "insufficient disk for pack plus 3 GiB margin",
    )
    tool = binary or shutil.which("basalt")
    d.update(binary_sha256=None, flags=None, doctor=None, config_check=None)
    if tool and Path(tool).is_file():
        tool = str(Path(tool).resolve())
        d["binary_sha256"] = sha(tool)
        d["flags"] = probe(tool, "--list-flags")
        required = {"--" + k for k in cfg["engine"]} | {
            "--gpu",
            "--serve",
            "--gpu-plan",
            "--model",
            "--relaxed-drafting",
        }
        absent = sorted(required - set(d["flags"]["stdout"].splitlines()))
        check(d["flags"]["exit"] == 0 and not absent, "unsupported engine flags: " + ", ".join(absent))
        d["doctor"] = probe(tool, "doctor")
        check(d["doctor"]["exit"] == 0, "basalt doctor failed: see doctor diagnostics")
        d["config_check"] = probe(
            tool, "config", "check", HERE / policy / "basalt_config.json", "--json"
        )
        check(d["config_check"]["exit"] == 0, "basalt config check failed")
    else:
        blockers.append("Basalt executable unavailable")
    d["host_ready"] = not blockers
    check(enough, "original pinned .basalt pack missing or wrong length; no automatic download")
    if not blockers:
        from placement import verify_pack

        try:
            d["pack"] = verify_pack(p)
            args = [tool, "--model", p.resolve(), "--serve", "--gpu", "0"]
            for key, value in cfg["engine"].items():
                args.append("--" + key)
                if value is not True:
                    args.append(str(value))
            d["gpu_plan"] = probe(*args, "--gpu-plan", timeout=180)
            check(d["gpu_plan"]["exit"] == 0, "basalt --gpu-plan failed")
            if not blockers:
                plan = json.loads(d["gpu_plan"]["stdout"])
                memory = plan.get("memory", {}) if isinstance(plan, dict) else {}
                host = memory.get("host", {})
                check(
                    memory.get("verdict") in {"fits", "ram"}
                    and memory.get("kv") == S["kv"]
                    and memory.get("context") == S["max_context"],
                    "unsupported or infeasible --gpu-plan: "
                    + str(memory.get("why", "missing memory block")),
                )
                check(
                    memory.get("experts", {}).get("bytes") == M["expert_bytes"]
                    and len(memory.get("cards", [])) == 1,
                    "plan does not describe single-GPU Qwen4-35B",
                )
                check(
                    0
                    < host.get("total", 0)
                    <= min(host.get("available", 0), mem["host_available_bytes"]) - GIB,
                    "--gpu-plan host memory does not fit",
                )
        except (OSError, ValueError) as exc:
            blockers.append(str(exc))
    d["blockers"] = blockers
    d["mode"] = "REPLAY_ONLY" if blockers else "LIVE_BASALT"
    return d


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary")
    parser.add_argument("--directory", default=".")
    parser.add_argument("--pack")
    parser.add_argument("--policy", default="default", choices=PROTOCOL["presets"])
    result = preflight(**vars(parser.parse_args()))
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["mode"] == "LIVE_BASALT" else 2)
