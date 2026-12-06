from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
from .common import canonical_hash


def normalize(p):
    p = np.asarray(p, dtype=np.float64)
    if np.any(~np.isfinite(p)) or np.any(p < 0) or np.any(p.sum(axis=-1) <= 0):
        raise ValueError("A probability vector must be finite, nonnegative and have positive mass.")
    return p / p.sum(axis=-1, keepdims=True)


def tilt(p, score, beta=1.0):
    p = normalize(p)
    score = np.broadcast_to(np.asarray(score, dtype=np.float64), p.shape)
    if not np.all(np.isfinite(score)):
        raise ValueError("Finite scores are required; hard deletion is not invertible.")
    z = beta * score
    z -= z.max(axis=-1, keepdims=True)
    return normalize(p * np.exp(z))


def sample_rows(p, n, rng):
    p = normalize(p)
    if int(n) != n or n <= 0:
        raise ValueError("n must be a positive integer.")
    flat = p.reshape(-1, p.shape[-1])
    draws = np.stack([rng.multinomial(int(n), row) for row in flat])
    return (draws / n).reshape(p.shape)


def gini(p):
    p = normalize(p)
    return 1 - np.square(p).sum(axis=-1)


def neutral_expectation(d0, n, generations):
    return d0 * (1 - 1 / n) ** np.asarray(generations)


def anchor_expectation(r, n, s, generations):
    if n <= 1 or not 0 <= s <= 1:
        raise ValueError("Requires n > 1 and 0 <= s <= 1.")
    d0 = float(gini(r))
    alpha = s * s * (1 - 1 / n)
    dinf = d0 * (n - 1) * (1 - s * s) / (n - (n - 1) * s * s)
    return dinf + (d0 - dinf) * alpha ** np.asarray(generations)


def quality_expectation(e0, er, eps, correction, s, generations):
    a = s * (1 - eps - correction)
    b = (1 - s) * er + s * eps
    if abs(1 - a) < 1e-14:
        return e0 + b * np.asarray(generations)
    einf = b / (1 - a)
    return einf + (e0 - einf) * a ** np.asarray(generations)


def kl(p, q):
    p, q = normalize(p), normalize(q)
    return np.sum(np.where(p > 0, p * (np.log(np.maximum(p, 1e-300)) -
                                        np.log(np.maximum(q, 1e-300))), 0), axis=-1)


@dataclass
class EvidenceBank:
    """Ledger for KNOWN source identities, not a detector of semantic independence.

    An event contributes a log-evidence potential exactly once. Independent events
    may add potentials; calibration revisions may add negative corrections. An
    unchanged ID with changed content is rejected rather than silently replaced.
    """
    shape: tuple
    events: dict = field(default_factory=dict)
    potential: object = None

    def __post_init__(self):
        self.shape = tuple(self.shape)
        if self.potential is None:
            self.potential = np.zeros(self.shape, dtype=np.float64)

    def add(self, event_id, log_evidence, independent_source, description=""):
        if not independent_source:
            raise ValueError("A documented source identity is required.")
        arr = np.asarray(log_evidence, dtype=np.float64)
        if arr.shape != self.shape or not np.all(np.isfinite(arr)):
            raise ValueError("Invalid evidence shape or nonfinite evidence.")
        digest = canonical_hash(arr.tolist())
        if event_id in self.events:
            if self.events[event_id]["hash"] != digest:
                raise ValueError("Same evidence ID with contradictory payload. Use a revision event.")
            return np.zeros(self.shape), False
        self.events[event_id] = {"hash": digest, "source": independent_source,
                                 "description": description, "log_evidence": arr.tolist()}
        self.potential = self.potential + arr
        return arr.copy(), True

    def state(self):
        return {"shape": list(self.shape), "events": self.events,
                "potential": self.potential.tolist()}


def categorical_metrics(p, valid_mask, rare_indices=()):
    p = normalize(p)
    mask = np.asarray(valid_mask, dtype=bool)
    valid = p[..., mask]
    quality = valid.sum(axis=-1)
    conditional = valid / np.maximum(quality[..., None], 1e-300)
    entropy = -(conditional * np.log(np.maximum(conditional, 1e-300))).sum(axis=-1)
    rare_mass = p[..., list(rare_indices)].sum(axis=-1) if rare_indices else np.zeros_like(quality)
    defined = quality > 0
    div = np.asarray(1 - (conditional ** 2).sum(axis=-1))
    modes = np.asarray(np.exp(entropy))
    return {"quality": float(np.mean(quality)),
            "valid_gini": float(np.mean(div[defined])) if np.any(defined) else None,
            "valid_effective_modes": float(np.mean(modes[defined])) if np.any(defined) else None,
            "valid_diversity_defined_fraction": float(np.mean(defined)),
            "rare_valid_mass": float(np.mean(rare_mass))}
