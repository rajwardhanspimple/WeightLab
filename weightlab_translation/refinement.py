"""Refit the output neurons of a packed SwiGLU network on calibration activations."""
import numpy as np

from .fit import features, relative, ridge
from .quant import decode, encode


def refine(weights, inputs, teacher, target, original):
    """Select packed output rows on a separate slice of training inputs. Never see test rows."""
    packed = encode(target, original, weights)
    if len(inputs) < 128:
        return weights, packed, None
    student = decode(target, packed)
    hidden = features(inputs, student, target["profile"])
    tune = np.arange(len(inputs)) % 5 == 4
    predicted = hidden @ student["down"].T
    # Solve the nonlinear feature residual with the ACTUAL deployed gate/up activations.
    delta = ridge(hidden[~tune], teacher[~tune]-predicted[~tune], damping=.1).T
    def fit_error(y):
        return np.sum((teacher[~tune]-y[~tune])**2, axis=0, dtype=np.float64)

    def errors(y):
        return np.sum((teacher[tune]-y)**2, axis=0, dtype=np.float64)
    fit_initial = fit_error(predicted)
    initial = errors(predicted[tune])
    best = initial.copy()
    down = weights["down"].copy()
    for gain in (.25, .75):
        trial = dict(weights, down=weights["down"]+np.float32(gain)*delta)
        # Only the down matrix changed. Preserve the exact packed gate/up bytes.
        candidate = encode(target, packed, trial, roles=("down",))
        actual = decode(target, candidate, roles=("down",))
        response = hidden @ actual["down"].T
        loss = errors(response[tune])
        keep = (loss < best) & (fit_error(response) < fit_initial)
        down[keep] = trial["down"][keep]
        best[keep] = loss[keep]
    chosen = dict(weights, down=down)
    result = encode(target, packed, chosen, roles=("down",))
    # Shared quantization groups may span rows. Check the complete reassembled projection.
    final = hidden @ decode(target, result, roles=("down",))["down"].T
    before, after = relative(predicted, teacher), relative(final, teacher)
    accepted = after < before and errors(final[tune]).sum() < initial.sum()
    report = dict(fit=int((~tune).sum()), selection=int(tune.sum()), before=before,
                  after=after if accepted else before, changedRows=int((best < initial).sum()) if accepted else 0)
    return (chosen, result, report) if accepted else (weights, packed, report)
