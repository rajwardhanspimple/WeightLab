"""Whole-donor distillation. The student has the receiver's physical dimensions."""
import numpy as np

from .fit import activate, adapters, features, match, reduce_width, relative, ridge, rms, teacher, train_student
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


def reference(src, raw, donor, x, base, split, width, paired=None):
    # Unpaired mode lifts receiver inputs into donor coordinates. Execute the
    # actual donor-width matrices before any student channel reduction.
    kimi = src["profile"] == "kimi"
    if paired is None:
        a = resize(x, 7168 if kimi else src["hidden"])
        internal = a
        if kimi:
            down, up, norm = adapters(raw)
            internal = a @ down.T
        g, u = (internal @ donor[k].T for k in ("gate", "up"))
        # Pool before applying the donor-specific nonlinearity, reusing the full projections.
        z = np.hstack([resize(v[:split], width) for v in (g, u)])
        hidden = activate(g, u, src["profile"])
        del g, u
        response = hidden @ donor["down"].T
        if kimi:
            # Isolated unit-mass response. No other expert activations are invented.
            response = (response/np.sqrt((response**2).mean(1, keepdims=True)+1e-5)*norm) @ up.T
        aligned = resize(response, x.shape[1])
    else:
        a, context = paired
        hidden, response = teacher(src, donor, raw, a, context)
        internal = a @ adapters(raw)[0].T if kimi else a
        z = np.hstack([resize(internal[:split] @ donor[k].T, width) for k in ("gate", "up")])
        aligned = response @ ridge(a[:split], x[:split])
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
    base = forward(x, receiver)
    z, expected = reference(src, raw, donor, x, base, split, t["inner"], paired)
    # Every feature contributes to initialization. The output loss uses the
    # complete nonlinear teacher response including every down column.
    inputs = x[:split]
    regressors = ridge(inputs, z, damping=.02).T
    initial = {k: match(v, receiver[k]) for k, v in zip(("gate", "up"), np.split(regressors, 2))}
    initial["down"] = ridge(features(inputs, initial, "qwen4"), expected[:split], damping=.05).T
    # Interleave across the entire training partition even with a short refinement budget.
    order = np.linspace(0, split, min(split, steps*64), endpoint=False, dtype=int)
    weights = train_student(inputs[order], expected[order], initial, t, original, steps=steps)
    prior = decode(t, encode(t, original, weights))
    weights, packed, adjustment = refine(weights, inputs, expected[:split], t, original)
    student = decode(t, packed)
    actual = forward(x, student)
    hold = slice(split, None)
    comparison = dict(donor=output_metrics(expected[hold], expected[hold]),
                      original=output_metrics(base[hold], expected[hold]),
                      expertZero=output_metrics(actual[hold], expected[hold]))
    if adjustment:
        comparison["beforeRefinement"] = output_metrics(forward(x[hold], prior), expected[hold])
    projections = {k: dict(donorRms=rms(donor[k]), receiverRms=rms(receiver[k]),
                           expertZeroRms=rms(student[k]), packingError=relative(student[k], weights[k]))
                   for k in ROLES}
    if adjustment:
        projections["down"]["refinement"] = adjustment
    return receiver, base, expected, student, actual, packed, comparison, projections
