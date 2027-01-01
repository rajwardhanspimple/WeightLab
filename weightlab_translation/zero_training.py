"""Whole-donor distillation. The student has the receiver's physical dimensions."""
import numpy as np

from .fit import activate, adapters, compress, features, match, reduce_width, relative, ridge, rms, teacher, train_student
from .quant import decode, encode
from .refinement import refine
from .simulation import forward
from .storage import ROLES, require


def resize(x, width):
    """Pool all coordinates or use the transpose of the same normalized pooling map."""
    n = x.shape[1]
    if n == width:
        return x
    if n > width:
        return reduce_width(x, width)
    counts = np.diff(np.arange(n+1)*width//n)
    return np.repeat(x/np.sqrt(counts.astype(np.float32)), counts, axis=1)


def seed_channels(g, u, hidden, down, width):
    """Preserve coupled gate/up neurons with high observed contribution energy."""
    if g.shape[1] <= width:
        return np.hstack([resize(v, width) for v in (g, u)])
    energy = np.sum(hidden**2, axis=0, dtype=np.float64)*np.sum(down**2, axis=0, dtype=np.float64)
    require(np.isfinite(energy).all(), "Non-finite donor neuron energy")
    keep = np.argsort(-energy, kind="stable")[:width]
    return np.hstack([g[:, keep], u[:, keep]])


def reference(src, raw, donor, x, base, split, width, paired=None):
    # Unpaired mode lifts receiver inputs into donor coordinates. Execute the
    # actual donor-width matrices before any student channel reduction.
    kimi = src["profile"] == "kimi"
    if paired is None:
        if kimi:
            down, up, norm = adapters(raw)

        def evaluate(rows, seed):
            internal = resize(rows, 7168 if kimi else src["hidden"])
            if kimi:
                internal = internal @ down.T
            g, u = (internal @ donor[k].T for k in ("gate", "up"))
            hidden = activate(g, u, src["profile"])
            channels = seed_channels(g, u, hidden, donor["down"], width) if seed else None
            response = hidden @ donor["down"].T
            if kimi:
                # Isolated unit-mass response. No other activations are invented.
                response = (response/np.sqrt((response**2).mean(1, keepdims=True)+1e-5)*norm) @ up.T
            return channels, resize(response, x.shape[1])

        # A different total row count can change BLAS kernel selection and
        # rounding on training rows. Never share a GEMM with the holdout.
        z, training = evaluate(x[:split], True)
        _, holdout = evaluate(x[split:], False)
        aligned = np.vstack((training, holdout))
    else:
        a, context = paired
        def evaluate(rows):
            ctx = tuple(v[rows] for v in context) if context is not None else None
            return teacher(src, donor, raw, a[rows], ctx)
        hidden, response = evaluate(slice(None, split))
        internal = a[:split] @ adapters(raw)[0].T if kimi else a[:split]
        g, u = (internal @ donor[k].T for k in ("gate", "up"))
        z = seed_channels(g, u, hidden, donor["down"], width)
        mapping = ridge(a[:split], x[:split])
        aligned = np.vstack((response @ mapping, evaluate(slice(split, None))[1] @ mapping))
    require(np.isfinite(aligned).all(), "Non-finite donor response")
    return z, scale_reference(aligned, base, split)


def scale_reference(aligned, base, split):
    signal = rms(aligned[:split])
    require(signal > 0 and rms(base[:split]) > 0, "Missing training signal")
    return aligned * np.float32(rms(base[:split])/signal)


def output_metrics(y, expected):
    require(np.isfinite(y).all() and np.isfinite(expected).all(), "Non-finite holdout values")
    denom = rms(y)*rms(expected)
    require(denom > 0, "Zero holdout signal")
    cosine = np.clip(np.mean(y*expected, dtype=np.float64)/denom, -1, 1)
    per_row = np.sqrt(np.mean((y-expected)**2, axis=1, dtype=np.float64))
    return dict(relativeL2=relative(y, expected), cosine=float(cosine), outputRms=rms(y),
                p95RowRmse=float(np.quantile(per_row, .95)))


def train(src, raw, t, original, x, split, paired=None, steps=32):
    require(0 < split < len(x) and 1 <= steps <= 128, "Invalid split or number of training steps")
    require(x.shape[1] == t["hidden"] and np.isfinite(x).all(), "Invalid receiver activations")
    donor, receiver = decode(src, raw), decode(t, original)
    def partitioned(weights):
        return np.vstack((forward(x[:split], weights, t["profile"]),
                          forward(x[split:], weights, t["profile"])))
    base = partitioned(receiver)
    inputs = x[:split]
    plain = ("split-swiglu", "stacked-swiglu", "gguf-swiglu", "qwen4")
    direct = (paired is None and src["profile"] in plain and t["profile"] in plain
              and src["hidden"] <= t["hidden"] and src["inner"] <= t["inner"])
    if direct:
        # Lift the input/output axes with the transpose of the known pooling
        # map. Duplicate complete neurons and divide their outgoing columns.
        def lifted(rows):
            return resize(forward(resize(rows, src["hidden"]), donor), t["hidden"])
        response = np.vstack((lifted(x[:split]), lifted(x[split:])))
        expected = scale_reference(response, base, split)
        front = ("gate", "up")
        matrices = [resize(w, t["hidden"]) for w in (donor["gate"], donor["up"], donor["down"].T)]
        if src["inner"] < t["inner"]:
            importance = np.linalg.norm(donor["down"], axis=0)
            matrices = compress(matrices, t["inner"], importance, False)
        initial = dict(zip(front, matrices[:2]))
        packed_front = encode(t, original, initial, roles=front)
        h = features(inputs, decode(t, packed_front, roles=front), "qwen4")
        anchor = matrices[2].T * np.float32(rms(base[:split])/rms(response[:split]))
        initial["down"] = anchor + ridge(h, expected[:split]-h@anchor.T, damping=.02).T
    else:
        z, expected = reference(src, raw, donor, x, base, split, t["inner"], paired)
        regressors = ridge(inputs, z, damping=.02).T
        initial = {k: match(v, receiver[k]) for k, v in zip(("gate", "up"), np.split(regressors, 2))}
        initial["down"] = ridge(features(inputs, initial, t["profile"]), expected[:split], damping=.05).T
    # Cover all 4,096 default rows in 32 steps, with a bounded gradient batch.
    batch = min(256, split, max(64, (split+steps-1)//steps))
    order = np.linspace(0, split, min(split, steps*batch), endpoint=False, dtype=int)
    weights = train_student(inputs[order], expected[order], initial, t, original, steps=steps, batch_size=batch)
    prior = decode(t, encode(t, original, weights))
    if direct:
        seed = decode(t, encode(t, original, initial))
        seed_error = relative(forward(inputs, seed), expected[:split])
        trained_error = relative(forward(inputs, prior), expected[:split])
        if seed_error <= trained_error:
            weights, prior = initial, seed
    weights, packed, adjustment = refine(weights, inputs, expected[:split], t, original)
    student = decode(t, packed)
    actual = partitioned(student)
    hold = slice(split, None)
    comparison = dict(donor=output_metrics(expected[hold], expected[hold]),
                      original=output_metrics(base[hold], expected[hold]),
                      expertZero=output_metrics(actual[hold], expected[hold]))
    if adjustment:
        comparison["beforeRefinement"] = output_metrics(forward(x[hold], prior, t["profile"]), expected[hold])
    projections = {k: dict(donorRms=rms(donor[k]), receiverRms=rms(receiver[k]),
                           expertZeroRms=rms(student[k]), packingError=relative(student[k], weights[k]))
                   for k in ROLES}
    projections["gate"]["initialization"] = "energy" if src["inner"] > t["inner"] else "resize"
    if direct:
        projections["gate"]["initialization"] = "direct"
        projections["down"]["anchor"] = dict(seedError=seed_error, gradientError=trained_error,
                                              keptSeed=seed_error <= trained_error)
    projections["gate"]["gradientRows"] = len(order)
    projections["gate"]["batchSize"] = batch
    if t["encoding"] == "NVFP4":
        center = decode(t, encode(t, original, weights, search=False))
        for k in ROLES:
            projections[k]["centerPackingError"] = relative(center[k], weights[k])
    if adjustment:
        projections["down"]["refinement"] = adjustment
    return receiver, base, expected, student, actual, packed, comparison, projections
