"""Fit a fixed-width two-branch SwiGLU using calibration rows only."""
import numpy as np

from .fit import features, ridge
from .quant import decode, encode


def rank_channels(weights, inputs, routed, profile="qwen4"):
    """Energy of each hidden neuron's contribution, balancing general and routed examples."""
    hidden = features(inputs, weights, profile)
    energy = np.mean(hidden**2, axis=0) + np.mean(hidden[routed]**2, axis=0)
    return np.argsort(energy*np.sum(weights["down"]**2, axis=0), kind="stable")


def bounded_mix(base, receiver, donor, scale, drift):
    """Find a blend on the target RMS sphere within the receiver's drift budget.

    Intersect the normalized output path with the drift bound, using just six
    inner products. The packed output must still be checked by the caller.
    """
    def dot(a, b):
        return float(np.mean(a*b, dtype=np.float64))
    bb, rr, dd = dot(base, base), dot(receiver, receiver), dot(donor, donor)
    br, bd, rd = dot(base, receiver), dot(base, donor), dot(receiver, donor)
    if min(bb, rr, dd) <= 0 or not np.isfinite([bb, rr, dd, br, bd, rd]).all():
        return None
    def candidate(t):
        norm = (1-t)**2*rr + t*t*dd + 2*t*(1-t)*rd
        if norm <= 1e-12*bb:
            return None
        gain = scale*np.sqrt(bb/norm)
        distance2 = 1+scale**2-2*gain*((1-t)*br+t*bd)/bb
        if distance2 <= drift**2 and gain <= 2:
            return float(t), float(gain)
        return None
    # A feasible segment need not start at the receiver when the hidden
    # width is reduced. Locate its right edge, then refine that interval.
    for i in range(32, -1, -1):
        best = candidate(i/32)
        if best is None:
            continue
        high = min(1., (i+1)/32)
        for _ in range(12):
            mid = (best[0]+high)/2
            trial = candidate(mid)
            if trial is None:
                high = mid
            else:
                best = trial
        return best
    return None


def channel_candidates(target, original, receiver, student, inputs, base, teacher, routed, incumbent):
    """Keep the best receiver channels and insert complete student gate/up pairs."""
    width = target["inner"]
    if width < 8 or len(inputs) < 128 or routed.sum() < 32:
        return
    low = rank_channels(receiver, inputs, routed, target["profile"])
    high = rank_channels(student, inputs, routed, target["profile"])[::-1]
    # Reserve room for quantization and unseen traffic above the 0.70 RMS floor.
    scale = min(.74, max(.73, incumbent["rmsRatio"]))
    drift = min(.61, incumbent["relativeDrift"])-.042
    if drift <= 0:
        return
    sizes = [width//8, width//4]
    # Only try wider transfers with substantial routed evidence and sparse dispatch.
    if target.get("profile") == "qwen4" and routed.sum() >= 64 and routed.mean() < .5:
        sizes.extend((3*width//8, width//2))
    for size in sizes:
        dst, src = low[:size], high[:size]
        mixed = {k:v.copy() for k,v in receiver.items()}
        for key in ("gate", "up"):
            mixed[key][dst] = student[key][src]
        # Use the receiver's codebook and scales before solving the two heads.
        front = ("gate", "up")
        preview = encode(target, original, mixed, roles=front)
        hidden = features(inputs, decode(target, preview, roles=front), target["profile"])
        left = mixed["down"]
        left[:, dst] = 0
        right = np.zeros_like(left)
        right[:, dst] = student["down"][:, src]
        left += ridge(hidden, base-hidden@left.T, damping=.06).T
        right += ridge(hidden, teacher-hidden@right.T, damping=.06).T
        active = hidden[routed]
        # Wider replacements remove more of the original response. Reserve
        # another three points of drift and two points of RMS at half width.
        extra = max(0., 4*size/width-1)
        params = bounded_mix(base[routed], active@left.T, active@right.T,
                             scale + .02*extra, drift - .03*extra)
        if params is None:
            continue
        share, gain = params
        mixed["down"] = np.float32(gain)*((1-share)*left+share*right)
        packed = encode(target, preview, mixed, roles=("down",))
        actual = hidden @ decode(target, packed, roles=("down",))["down"].T
        yield packed, actual, dict(channels=size, blend=size/width, donorShare=share,
                                    gain=gain, correction=1., selected=False)


def compare_control(control, inputs, teacher, baseline, output, mask, target):
    """Replay a frozen control. Never return substitute weights or restart optimization."""
    from .fit import relative

    if not control:
        return None
    weights = decode(target, control["packed"])
    prior = features(inputs, weights, target["profile"]) @ weights["down"].T
    def measures(y):
        result = dict(error=relative(y, teacher))
        if mask.any():
            result.update(drift=relative(y[mask], baseline[mask]))
            if np.any(teacher[mask]):
                result["routedError"] = relative(y[mask], teacher[mask])
        return result
    return dict(channels=control["channels"], width=target["inner"], hits=int(mask.sum()),
                previous=measures(prior), candidate=measures(output))


def channel_blocks(comparison):
    """A frozen mix must beat its control without spending extra routed drift."""
    if not comparison:
        return []
    before, after = comparison["previous"], comparison["candidate"]
    blocks = []
    if after["error"] >= before["error"]:
        blocks.append("channel mix did not improve held-out donor agreement")
    if not comparison["hits"] or "routedError" not in after:
        blocks.append("channel mix lacks routed comparison")
    else:
        if after["drift"] > before["drift"]:
            blocks.append("channel mix increased held-out receiver drift")
        if after["routedError"] > before["routedError"]:
            blocks.append("channel mix increased held-out routed donor error")
    return blocks
