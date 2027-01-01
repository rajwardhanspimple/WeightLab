"""Single routed expert refitting. Never run a checkpoint or change its router."""
import numpy as np

from .quant import bf_decode, decode, encode
from .storage import ROLES, require


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


def relative(actual, expected):
    reference = rms(expected)
    require(reference > 0 and np.isfinite(reference), "Missing signal for comparison")
    return rms(actual-expected)/reference


def match(x, reference):
    scale = rms(x)
    require(scale > 0 and rms(reference) > 0, "Cannot match a zero projection")
    return (x * (rms(reference)/scale)).astype(np.float32)


def reduce_width(x, width):
    """Normalized disjoint pooling, a geometry-only initialization, not a learned basis."""
    n = x.shape[1]
    if width > n:
        counts = np.diff(np.arange(n+1)*width//n)
        return np.repeat(x/np.sqrt(counts.astype(np.float32)), counts, axis=1)
    starts = np.arange(width)*n//width
    sizes = np.diff(np.r_[starts, n])
    return np.add.reduceat(x, starts, axis=1) / np.sqrt(sizes.astype(np.float32))


def ridge(x, y, damping=.001):
    # Solve on the smaller axis. Relative damping remains stable across different RMS scales.
    dual = len(x) < x.shape[1]
    gram = x @ x.T if dual else x.T @ x
    gram.flat[::len(gram)+1] += max(1e-10, damping*float(np.trace(gram))/len(gram))
    return x.T @ np.linalg.solve(gram, y) if dual else np.linalg.solve(gram, x.T @ y)


def silu(x):
    return x/(1+np.exp(-np.clip(x, -60, 60)))


def features(x, weights, profile):
    g, u = (x @ weights[k].T for k in ("gate", "up"))
    return activate(g, u, profile)


def activate(g, u, profile):
    if profile in ("kimi", "inkling"):
        return 4*np.tanh(g/4)/(1+np.exp(-np.clip(g, -60, 60))) * (25*np.tanh(u/25))
    if profile == "deepseek":
        g, u = np.minimum(g, 10), np.clip(u, -10, 10)
    return silu(g)*u


def adapters(raw):
    down = bf_decode(raw["adapter.down_proj"]).reshape(3584, 7168)
    up = bf_decode(raw["adapter.up_proj"]).reshape(7168, 3584)
    norm = bf_decode(raw["adapter.norm"])
    require(all(np.isfinite(t).all() for t in (down, up, norm)), "Invalid Kimi adapter")
    return down, up, norm


def teacher(desc, weights, raw, inputs, context):
    if desc["profile"] != "kimi":
        hidden = features(inputs, weights, desc["profile"])
        return hidden, hidden @ weights["down"].T
    down, up, norm = adapters(raw)
    hidden = features(inputs @ down.T, weights, "kimi")
    # Kimi normalizes the routed aggregate. Compute this expert's marginal
    # contribution against the actual remaining mixture on the same token.
    other, mass = context
    def output(z):
        return (z/np.sqrt(np.mean(z*z, axis=1, keepdims=True)+1e-5)*norm) @ up.T
    full = other+mass*(hidden @ weights["down"].T)
    return hidden, (output(full)-output(other))/mass


def geometry(desc, raw, weights, width, paired):
    g, u, d = (weights["gate"], weights["up"], weights["down"].T)
    if desc["profile"] == "kimi":
        down, up, norm = adapters(raw)
        # Fold the shared linear maps. Post-mixture RMS depends on other
        # experts and cannot be exactly represented by a fixed Qwen matrix.
        if paired is None:
            down, up = reduce_width(down, width), reduce_width(up.T, width).T
        else:
            down, up = down @ paired[0].T, paired[1].T @ up
        return [g @ down, u @ down, (d*norm) @ up.T]
    if paired is None:
        return [reduce_width(w, width) for w in (g, u, d)]
    return [g @ paired[0].T, u @ paired[0].T, d @ paired[1]]


def compress(matrices, width, importance, learn):
    n = len(matrices[0])
    if width > n:
        # Duplicate whole coupled neurons, splitting each output column across
        # its copies. The summed SwiGLU response is unchanged before scaling.
        counts = np.full(n, width//n)
        counts[np.argsort(-importance, kind="stable")[:width % n]] += 1
        g, u, down = matrices
        return [np.repeat(v, counts, axis=0) for v in
                (g, u, down/counts.astype(np.float32)[:, None])]
    if not learn:
        # Always keep gate/up rows and the same down columns together.
        take = np.argsort(-importance, kind="stable")[:width]
        return [m[take] for m in matrices]
    # Learn a shared channel subspace from the complete donor. Scaling each
    # projection separately prevents one matrix dominating the joint covariance.
    covariance = sum((m @ m.T)/(m.shape[1]*rms(m)**2) for m in matrices)
    gain = np.sqrt(importance/max(float(importance.mean()), 1e-12) + .01)
    covariance *= gain[:, None]*gain[None, :]
    _, vectors = np.linalg.eigh(covariance)
    basis = vectors[:, -width:][:, ::-1]
    sign = np.sign(basis[np.abs(basis).argmax(0), np.arange(width)])
    return [(basis*sign).T @ m for m in matrices]


def train_student(x, targets, start, target, original, steps=32, *, batch_size=64):
    """Straight-through gradients through the actual target weight quantizer."""
    weights = {k: w.copy() for k, w in start.items()}
    momentum = {k: np.zeros_like(w) for k, w in weights.items()}
    scales = {k: rms(w) for k, w in weights.items()}
    for i in range(steps):
        batch = (np.arange(min(len(x), batch_size)) + i*batch_size) % len(x)
        z = x[batch]
        # Cheap center-scale pass for gradients. Search neighboring scales for final weights.
        q = decode(target, encode(target, original, weights, search=False))
        g, u = z @ q["gate"].T, z @ q["up"].T
        sig = 1/(1+np.exp(-np.clip(g, -60, 60)))
        if target["profile"] in ("inkling", "kimi"):
            left, right = np.tanh(g/4), np.tanh(u/25)
            gate, value = 4*left*sig, 25*right
            dg = sig*(1-left*left)+gate*(1-sig)
            du = 1-right*right
        elif target["profile"] == "deepseek":
            clipped = np.minimum(g, 10)
            sig = 1/(1+np.exp(-np.clip(clipped,-60,60)))
            gate, value = clipped*sig, np.clip(u, -10, 10)
            dg = sig*(1+clipped*(1-sig))*(g<10)
            du = np.abs(u)<10
        else:
            gate, value = g*sig, u
        mixed = gate*value
        residual = mixed @ q["down"].T-targets[batch]
        grad = residual @ q["down"]
        gradients = dict(down=residual.T @ mixed)
        if target["profile"] in ("inkling", "kimi", "deepseek"):
            gradients.update(up=(grad*gate*du).T @ z, gate=(grad*value*dg).T @ z)
        else:
            gradients.update(up=(grad*g*sig).T @ z, gate=(grad*u*sig*(1+g*(1-sig))).T @ z)
        for key in ROLES:
            m = momentum[key]
            m *= .85
            m += .15*gradients[key]/max(rms(gradients[key]), 1e-12)
            weights[key] -= .02*(1-i/steps)*scales[key]*m
    return weights


def fit(source, raw, target, original, method, traces=None):
    require((source["container"], source["encoding"]) == (target["container"], target["encoding"]),
            "Container and quantization must both match")
    require(method in ("auto", "learn"), "Unknown method")
    donor, receiver = decode(source, raw), decode(target, original)
    paired = None
    report = dict(method=method, fidelity="unmeasured", calibrated=False,
                  compression=source["hidden"]*source["inner"]/(target["hidden"]*target["inner"]))
    if traces is not None:
        a, b, split, context = traces
        paired = ridge(b[:split], a[:split]), ridge(a[:split], b[:split])
        activations, responses = teacher(source, donor, raw, a, context)
        wanted = responses @ paired[1]
        # Use only the training partition to calibrate target contribution scale.
        base = features(b, receiver, target["profile"]) @ receiver["down"].T
        wanted *= rms(base[:split])/max(rms(wanted[:split]), 1e-12)
        importance = np.linalg.norm(activations[:split], axis=0)*np.linalg.norm(donor["down"], axis=0)
        report.update(calibrated=True, trainRows=split, holdoutRows=len(b)-split)
    else:
        importance = (np.linalg.norm(donor["gate"], axis=1)*np.linalg.norm(donor["up"], axis=1)
                      * np.linalg.norm(donor["down"], axis=0))
    mapped = geometry(source, raw, donor, target["hidden"], paired)
    g, u, d = compress(mapped, target["inner"], importance, method == "learn")
    weights = {k: match(w, receiver[k]) for k, w in zip(ROLES, (g, u, d.T))}
    if traces is not None:
        x, y = b[:split], wanted[:split]
        basis = features(x, weights, target["profile"])
        weights["down"] += ridge(basis, y-basis @ weights["down"].T).T
        if method == "learn":
            weights = train_student(x, y, weights, target, original)
    if traces is not None and method == "learn":
        from .refinement import refine
        weights, encoded, report["refinement"] = refine(weights, x, y, target, original)
    else:
        encoded = encode(target, original, weights)
    actual = decode(target, encoded)
    report["projections"] = {}
    for k in ROLES:
        v = actual[k]
        require(rms(v) > 0, "Quantization erased a projection")
        edges = np.linspace(-4, 4, 33)*rms(receiver[k])
        def histogram(w):
            return np.histogram(np.clip(w, edges[0], edges[-1]), edges)[0].tolist()
        report["projections"][k] = dict(beforeRms=rms(receiver[k]), afterRms=rms(v),
                                         packingRelativeL2=relative(v, weights[k]),
                                         before=histogram(receiver[k]), after=histogram(v))
    if traces is not None:
        predicted = features(b[split:], actual, target["profile"]) @ actual["down"].T
        error = relative(predicted, wanted[split:])
        baseline = relative(base[split:], wanted[split:])
        report.update(fidelity="held-out mapped expert outputs", relativeL2=error,
                      baselineRelativeL2=baseline, beatsOriginal=error < baseline)
    return encoded, report
