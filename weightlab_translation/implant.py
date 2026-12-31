"""Joint router + expert copies. Only one row may differ and the full gate is bound."""
from .artifacts import copy_slot, identity, load, rebind, save, validate
from .probe import gate_name, ROUTER_SIZE
from .quant import bf_decode
from .storage import bind, canonical, header, local, require, sha

import numpy as np


def combined_id(t, weights, gate):
    return sha(canonical([identity(t, weights), sha(gate)]))


def write_implant(path, target, old, new, before, after, report):
    chunks = {p+k: v for p, values in (("old/", old), ("new/", new)) for k, v in values.items()}
    chunks.update({"old/router": before, "new/router": after})
    save(path, "implant", dict(target=target, report=report), chunks)
    read_implant(path)


def read_implant(path):
    m, data = load(path, "implant")
    t, r = m["target"], m["report"]
    require(t["profile"] == "qwen4" and r["schema"] == "weightlab.simulation/1"
            and r["status"] == "experimental" and not r["blocks"], "Invalid or blocked simulation")
    require(set(data) == {p+k for p in ("old/", "new/") for k in (*t["records"], "router")},
            "Invalid implant dependencies")
    old, new = ({k: data[p+k] for k in t["records"]} for p in ("old/", "new/"))
    for group in (old, new):
        validate(t, group)
    a, b = data["old/router"], data["new/router"]
    start = t["slot"]*4096
    require(len(a) == len(b) == 256*4096 and a[:start] == b[:start] and a[start+4096:] == b[start+4096:]
            and all(np.isfinite(bf_decode(g)).all() for g in (a, b)), "Invalid or multi-row gate change")
    require(old != new and all(old[k] == new[k] for k in old if k.endswith(("input_scale", "weight_scale_2"))),
            "Receiver calibration changed or no expert change")
    require(r["baselineId"] == identity(t, old) and r["originalId"] == combined_id(t, old, a) and
            r["implantId"] == combined_id(t, new, b) and (r["layer"], r["slot"]) == (t["layer"], t["slot"]),
            "Implant identity mismatch")
    return t, {**old, "router": a}, {**new, "router": b}, r


def stage_implant(artifact, checkpoint, output, rollback=False):
    t, old, new, _ = read_implant(artifact)
    shard = t["records"]["gate.weight"]["shard"]

    def records(path):
        rebind(path, t)
        fields, meta = header(lambda a, n: local(path, a, n))
        gate = bind(fields, dict(shard=shard, **meta), {"router": gate_name(t["layer"])},
                    {"router": ("BF16", list(ROUTER_SIZE))})
        return {**t["records"], **gate}

    def verify(path, target):
        require(records(path) == target["records"], "Wrong layer or router location")

    target = {**t, "records": records(checkpoint)}
    return copy_slot(checkpoint, output, rollback, target, old, new, verify)
