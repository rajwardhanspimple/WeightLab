"""Small competitive neural readout shared by the evidence engines. NumPy on CPU."""
import numpy as np

from .storage import require


def _softmax(z):
    e = np.exp(z-z.max(axis=1, keepdims=True))
    return e/e.sum(axis=1, keepdims=True)


def _compete(z):
    # Subtract the population response before saturation (lateral inhibition).
    return np.tanh(z-z.mean(axis=1, keepdims=True))


class Population:
    """Each row is one independent observation, each column one measured channel."""

    def __init__(self, train, labels, size=32):
        x = np.asarray(train, dtype=np.float64)
        y = np.asarray(labels)
        require(x.ndim == 2 and 1 <= x.shape[1] <= 1024 and len(x) <= 8192 and np.isfinite(x).all()
                and y.shape == (len(x),) and y.dtype.kind in 'iu' and 2 <= size <= 128,
                "Expected finite observations and one class per row")
        classes, counts = np.unique(y, return_counts=True)
        require(2 <= len(classes) <= 16 and np.array_equal(classes, np.arange(len(classes))) and counts.min() >= 32,
                "Need 32 training examples per class and contiguous labels")
        self.mean = x.mean(0)
        self.scale = np.maximum(x.std(0), 1e-5)
        a = self.normalize(x)
        targets = np.eye(len(classes))[y]
        self.centres = targets.T @ a / counts[:, None]
        # Equal class weights. Randomness initializes model parameters only.
        weights = (1/(len(classes)*counts[y]))[:, None]
        rng = np.random.default_rng(42)
        self.w = rng.normal(size=(a.shape[1], size))/np.sqrt(a.shape[1])
        self.b = np.zeros(size)
        self.v = rng.normal(size=(size, len(classes)))/np.sqrt(size)
        self.c = np.zeros(len(classes))
        params = [self.w, self.b, self.v, self.c]
        m = [np.zeros_like(p) for p in params]
        u = [np.zeros_like(p) for p in params]
        for step in range(1, 81):
            h = _compete(a @ self.w+self.b)
            dz = (_softmax(h @ self.v+self.c)-targets)*weights
            dh = (dz @ self.v.T)*(1-h*h)
            dh -= dh.mean(axis=1, keepdims=True)
            gradients = [a.T @ dh, dh.sum(0), h.T @ dz, dz.sum(0)]
            for j, (p, g) in enumerate(zip(params, gradients)):
                if p.ndim == 2:
                    g += .002*p
                m[j] = .9*m[j]+.1*g
                u[j] = .999*u[j]+.001*g*g
                p -= .012*(m[j]/(1-.9**step))/(np.sqrt(u[j]/(1-.999**step))+1e-8)

    def normalize(self, x):
        return np.clip((x-self.mean)/self.scale, -6, 6)

    def predict(self, x):
        return _softmax(_compete(self.normalize(x) @ self.w+self.b) @ self.v+self.c)

    def nearest(self, x):
        """Simple nearest class mean to measure the value of a nonlinear readout."""
        return (2*self.normalize(x) @ self.centres.T-(self.centres**2).sum(1)).argmax(1)


def risk_probe(train, errors, test, outcomes, prior_train, prior_test):
    """Assess failure risk. Choose shrinkage on an inner partition, never on reported outcomes."""
    errors = np.asarray(errors, dtype=np.int64)
    if min(np.sum(errors == label) for label in (0, 1)) < 44:
        return None
    # Split each class in original order. No held-out features or outcomes enter fitting.
    valid = np.zeros(len(errors), dtype=bool)
    for label in (0, 1):
        valid[np.flatnonzero(errors == label)[::4]] = True

    def predict(mask, x):
        net = Population(train[mask], errors[mask], size=16)
        # Correct the uniform class prior used for training.
        p = net.predict(x) * np.bincount(errors[mask])
        return p[:, 1] / p.sum(axis=1)

    def brier(y, p):
        return float(np.mean((y-p)**2))

    def mix(a, b, w):
        return (1-w)*a+w*b

    p = predict(~valid, train[valid])
    weight = min((0., .125, .25, .5, 1.),
                 key=lambda w: brier(errors[valid], mix(prior_train[valid], p, w)))
    raw = predict(np.ones(len(errors), dtype=bool), test)
    selected = mix(prior_test, raw, weight)
    budget = max(1, len(test)//4)
    def hits(values):
        return int(np.sum(outcomes[np.argsort(-values, kind="stable")[:budget]]))
    return dict(train=len(errors), heldOut=len(test), neuralWeight=weight, reviewCount=budget,
                baselineBrier=brier(outcomes, prior_test), neuralBrier=brier(outcomes, raw),
                selectedBrier=brier(outcomes, selected), baselineHits=hits(prior_test),
                selectedHits=hits(selected), errors=int(outcomes.sum()))
