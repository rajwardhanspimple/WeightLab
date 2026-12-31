"""Identify reproducible routing associations without assigning skills from weights."""
import numpy as np

from .neural import Population
from .sensitivity import profile
from .storage import canonical, require, sha

PERMUTATIONS = 999
SHORTLIST = 3


def identify(rates, labels, ids, split, *, model, revision, layer, top, scope):
    """Rows preceding split train the readout AND select candidates. Freeze before evaluation."""
    x = np.asarray(rates, dtype=np.float64)
    require(x.ndim == 2 and 2 <= x.shape[1] <= 1024 and len(x) <= 8192
            and type(split) is int and 64 <= split <= len(x)-64 and len(labels) == len(ids) == len(x)
            and all(isinstance(k, str) and 0 < len(k.strip()) <= 256 for k in ids) and len(set(ids)) == len(x),
            "Need distinct training and held-out sample IDs")
    require(all(isinstance(k, str) and 0 < len(k.strip()) <= 80 for k in labels)
            and all(isinstance(s, str) and 0 < len(s.strip()) <= 160 for s in (model, revision))
            and type(layer) is int and 0 <= layer < 65536 and type(top) is int and 0 < top < x.shape[1]
            and scope in ('single-token', 'question', 'forward'), "Invalid routing provenance")
    require(np.isfinite(x).all() and x.min() >= 0 and x.max() <= 1 and
            np.allclose(x.sum(1), top, atol=1e-6, rtol=0), "Expected top-k selection fractions per sample")
    names, y = np.unique(labels, return_inverse=True)
    train, test = x[:split], x[split:]
    yt, yh = y[:split], y[split:]
    n = len(names)
    require(2 <= n <= 16 and all(np.bincount(part, minlength=n).min() >= 32 for part in (yt, yh)),
            "Need 32 training and 32 held-out cases per label")
    net = Population(train, yt)
    groups = []
    for i, name in enumerate(names):
        mask = yt == i
        gap = train[mask].mean(0)-train[~mask].mean(0)
        picks = [int(j) for j in np.argsort(-gap, kind="stable")
                 if gap[j] > 0 and np.count_nonzero(train[mask, j]) >= 8][:SHORTLIST]
        groups.append(dict(label=str(name), train=int(mask.sum()),
                           slots=[dict(slot=j, trainGap=float(gap[j])) for j in picks]))

    # A single held-out pass. Permute whole cases, never the correlated tokens within a question.
    probs = net.predict(test)
    require(np.isfinite(probs).all(), "Invalid neural readout")
    predicted, reference = probs.argmax(1), net.nearest(test)
    # Negative control reuses the observed rows and label frequencies.
    null = Population(train, np.random.default_rng(123).permutation(yt))
    permuted = null.predict(test).argmax(1)
    comparisons = sum(len(g['slots']) for g in groups)
    rng = np.random.default_rng(76)
    for i, group in enumerate(groups):
        mask = yh == i
        group.update(holdout=int(mask.sum()), correct=int(sum(predicted[mask] == i)),
                     baselineCorrect=int(sum(reference[mask] == i)), nullCorrect=int(sum(permuted[mask] == i)))
        picks = [s['slot'] for s in group['slots']]
        if not picks:
            continue
        values = test[:, picks]
        differences = values[mask].mean(0)-values[~mask].mean(0)
        exceed = np.zeros(len(picks), dtype=int)
        for _ in range(PERMUTATIONS):
            shuffled = rng.permutation(mask)
            exceed += values[shuffled].mean(0)-values[~shuffled].mean(0) >= differences-1e-12
        for k, slot in enumerate(group['slots']):
            j = slot['slot']
            muted = test[mask].copy()
            muted[:, j] = net.mean[j]
            drop = float((probs[mask, i]-net.predict(muted)[:, i]).mean())
            slot.update(rate=float(values[mask, k].mean()), control=float(values[~mask, k].mean()),
                        support=int(np.count_nonzero(values[mask, k])), readoutDrop=drop,
                        adjustedP=min(1., float((1+exceed[k])*comparisons/(1+PERMUTATIONS))))
    def score(key):
        return sum(g[key]/g["holdout"] for g in groups)/n
    accuracy = score("correct")
    null_accuracy = score("nullCorrect")
    for group in groups:
        for s in group['slots']:
            s['supported'] = (accuracy > max(1/n, null_accuracy) and s['support'] >= 8 and s['rate'] > s['control']
                              and s['adjustedP'] <= .05 and s['readoutDrop'] > 0)
    return dict(schema="weightlab.expert-map/1", model=model, revision=revision, layer=layer, scope=scope,
                width=x.shape[1], top=top, train=split, holdout=len(test), groups=groups,
                sensitivity=profile(net, train, yt, test, yh),
                balancedAccuracy=accuracy, baselineAccuracy=score("baselineCorrect"), nullAccuracy=null_accuracy,
                sampleSha256=sha(canonical(list(zip(ids, labels)))), ratesSha256=sha(x.astype('<f8').tobytes()))


def from_capture(folder, label, patch_path):
    """Use a labelled real Qwen4 forward capture from the existing simulator."""
    from .artifacts import patch
    from .probe import read_capture, ROUTER_SIZE
    from .quant import bf_decode
    from .simulation import routes, TOP
    from .storage import PINS

    manifest, _, _ = patch(patch_path)
    meta, inputs, raw = read_capture(folder, manifest)
    require(meta["kind"] == "forward" and meta["focus"] is not None and label and label.strip() not in ('Control', ''),
            "Provide a labelled forward capture and a distinct task name")
    x = routes(inputs @ bf_decode(raw).reshape(ROUTER_SIZE).T) > 0
    result = identify(x, [label if f else "Control" for f in meta["focus"]], [sha(i.encode()) for i in meta['sampleIds']], meta['split'],
                      model=PINS['qwen4'][0], revision=PINS['qwen4'][1], layer=meta['layer'], top=TOP, scope="forward")
    result.update(gateSha256=sha(raw), baselineId=meta['baselineId'])
    return result

def from_cases(data):
    """Sparse dispatch lists from a forward hook. Each sample has one independent prompt."""
    require(isinstance(data, dict) and data.get('schema') == 'weightlab.routing-cases/1' and data.get('realForwardPass') is True,
            "Expected real forward-pass cases")
    width, top, rows = data['width'], data['top'], data['cases']
    require(type(width) is int and 2 <= width <= 1024 and type(top) is int and 1 <= top < width
            and isinstance(rows, list) and 128 <= len(rows) <= 8192, "Invalid routing dimensions")
    rates = np.zeros((len(rows), width))
    for i, row in enumerate(rows):
        tokens = row['routes']
        require(isinstance(tokens, list) and 1 <= len(tokens) <= 4096, "Missing or oversized prompt")
        for slots in tokens:
            require(isinstance(slots, list) and len(slots) == top and
                    all(type(k) is int and 0 <= k < width for k in slots) and len(set(slots)) == top,
                    "Invalid or repeated expert within token")
        rates[i] = np.bincount(np.asarray(tokens).ravel(), minlength=width)/len(tokens)
    return identify(rates, [r['label'] for r in rows], [r['id'] for r in rows], data['split'],
                    model=data['model'], revision=data['revision'], layer=data['layer'],
                    top=top, scope='forward')
