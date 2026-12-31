"""Decompose a neural readout's class margins by expert, relative to mean traffic."""
import numpy as np


def contributions(net, samples, labels):
    # For the one-hidden-layer network this is exact integrated gradients of
    # class logit minus mean logit along the normalized input path from zero.
    x = net.normalize(samples)
    w = net.w-net.w.mean(1, keepdims=True)
    b = net.b-net.b.mean()
    v = net.v-net.v.mean(1, keepdims=True)
    z = x @ w
    start = np.tanh(b)
    slope = np.broadcast_to(1-start**2, z.shape).copy()
    np.divide(np.tanh(z+b)-start, z, out=slope, where=np.abs(z)>1e-10)
    return x*((slope*v.T[labels]) @ w.T)


def profile(net, train, labels, test, held):
    """Freeze two matched-size masking plans on training inputs and compare on held-out data."""
    impact = contributions(net, train, labels)
    n = len(net.c)
    width = train.shape[1]
    # Equal weight to each class regardless of its prevalence.
    signatures = np.stack([impact[labels == k].mean(0) for k in range(n)])
    importance = np.mean(np.abs(signatures.round(8)), axis=0)
    count = max(1, width//2)
    def trial(scores):
        removed = np.argsort(scores, kind='stable')[:count]
        masked = test.copy()
        masked[:, removed] = net.mean[removed]
        predicted = net.predict(masked).argmax(1)
        return [int(np.count_nonzero((predicted == k) & (held == k))) for k in range(n)]
    return dict(schema="weightlab.route-sensitivity/1", masked=count,
                neuralCorrect=trial(importance), trafficCorrect=trial(net.mean.round(8)),
                traffic=net.mean.round(8).tolist(), signatures=signatures.round(8).tolist())
