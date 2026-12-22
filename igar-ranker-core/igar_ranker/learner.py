"""Pure-CPU offline self-learning modules for IGAR.

Supports two zero-LLM, zero-GPU learning mechanisms:
1. LikelihoodLearner: Bayesian P(r | c) count table with Laplace smoothing that
   updates incrementally as verified incidents are resolved.
2. OnlineTelemetryClassifier: Pure-CPU streaming classifier (scikit-learn
   SGDClassifier with partial_fit) that learns telemetry-to-cause priors
   incrementally from verified incidents.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from sklearn.linear_model import SGDClassifier

from .models import IncidentEpisode, RootCause

DEFAULT_OUTCOMES: tuple[str, ...] = ("PASS", "FAIL", "TIMEOUT")


def split_episodes(
    episodes: Sequence[IncidentEpisode],
    train_ratio: float = 0.6,
    seed: int = 42,
) -> tuple[list[IncidentEpisode], list[IncidentEpisode]]:
    """Stratified train/test split by true_cause_id with zero data leakage."""
    if not 0.0 < train_ratio < 1.0:
        raise ValueError(f"train_ratio must be in (0, 1), got {train_ratio}")

    rng = random.Random(seed)
    by_cause: dict[str, list[IncidentEpisode]] = defaultdict(list)
    for ep in episodes:
        by_cause[ep.true_cause_id].append(ep)

    train: list[IncidentEpisode] = []
    test: list[IncidentEpisode] = []
    for cause_id in sorted(by_cause):
        group = list(by_cause[cause_id])
        rng.shuffle(group)
        if len(group) == 1:
            train.extend(group)
            continue
        cut = max(1, min(len(group) - 1, int(round(len(group) * train_ratio))))
        train.extend(group[:cut])
        test.extend(group[cut:])

    train_ids = {ep.episode_id for ep in train}
    test_ids = {ep.episode_id for ep in test}
    if not train_ids.isdisjoint(test_ids):
        raise RuntimeError("Data leakage detected between train and test episode IDs")

    return train, test


def split_train_val_test(
    episodes: Sequence[IncidentEpisode],
    train_ratio: float = 0.5,
    val_ratio: float = 0.25,
    seed: int = 42,
) -> tuple[list[IncidentEpisode], list[IncidentEpisode], list[IncidentEpisode]]:
    """Stratified 3-way train / validation / test split with zero episode overlap."""
    train, rest = split_episodes(episodes, train_ratio=train_ratio, seed=seed)
    rest_val_frac = min(0.8, max(0.2, val_ratio / max(1e-6, 1.0 - train_ratio)))
    val, test = split_episodes(rest, train_ratio=rest_val_frac, seed=seed + 10000)

    train_ids = {e.episode_id for e in train}
    val_ids = {e.episode_id for e in val}
    test_ids = {e.episode_id for e in test}
    if not (train_ids.isdisjoint(val_ids) and train_ids.isdisjoint(test_ids) and val_ids.isdisjoint(test_ids)):
        raise RuntimeError("Data leakage detected in train/val/test split")
    return train, val, test


class LikelihoodLearner:
    """Estimates and incrementally updates P(r | c) from verified incidents."""

    def __init__(
        self,
        cause_ids: Sequence[str],
        test_ids: Sequence[str],
        outcomes: Sequence[str] = DEFAULT_OUTCOMES,
        laplace_alpha: float = 1.0,
    ) -> None:
        self.cause_ids = list(cause_ids)
        self.test_ids = list(test_ids)
        self.outcomes = list(outcomes)
        self.laplace_alpha = float(laplace_alpha)
        self.counts: dict[str, dict[str, dict[str, int]]] = {
            t_id: {c_id: {r: 0 for r in self.outcomes} for c_id in self.cause_ids}
            for t_id in self.test_ids
        }
        self.observed_episodes: int = 0

    def register_test(self, test_id: str) -> None:
        """Ensure a dynamically added diagnostic test exists in the count table."""
        if test_id not in self.counts:
            self.test_ids.append(test_id)
            self.counts[test_id] = {
                c_id: {r: 0 for r in self.outcomes} for c_id in self.cause_ids
            }

    def fit(self, training_episodes: Iterable[IncidentEpisode]) -> "LikelihoodLearner":
        """Fit likelihood counts strictly on training episodes."""
        for ep in training_episodes:
            self.observe_verified_incident(ep.true_cause_id, ep.test_outcomes)
        return self

    def observe_verified_incident(
        self,
        true_cause_id: str,
        test_outcomes: dict[str, str],
    ) -> None:
        """Incrementally update outcome counts after a verified incident resolution."""
        if true_cause_id not in self.cause_ids:
            self.cause_ids.append(true_cause_id)
            for t_id in self.counts:
                self.counts[t_id][true_cause_id] = {r: 0 for r in self.outcomes}

        for test_id, outcome in test_outcomes.items():
            self.register_test(test_id)
            if outcome not in self.outcomes:
                self.outcomes.append(outcome)
                for t in self.counts.values():
                    for c in t.values():
                        c.setdefault(outcome, 0)
            self.counts[test_id][true_cause_id][outcome] += 1

        self.observed_episodes += 1

    def likelihood_table(self) -> dict[str, dict[str, dict[str, float]]]:
        """Return smoothed P(r | c) table: table[test_id][cause_id][outcome]."""
        table: dict[str, dict[str, dict[str, float]]] = {}
        k_outcomes = len(self.outcomes)
        alpha = self.laplace_alpha

        for test_id in self.test_ids:
            table[test_id] = {}
            for cause_id in self.cause_ids:
                cause_counts = self.counts[test_id][cause_id]
                total = sum(cause_counts.values())
                denom = total + alpha * k_outcomes
                if denom <= 0.0:
                    uniform = 1.0 / k_outcomes
                    table[test_id][cause_id] = {r: uniform for r in self.outcomes}
                else:
                    table[test_id][cause_id] = {
                        r: (cause_counts.get(r, 0) + alpha) / denom for r in self.outcomes
                    }
        return table

    def to_dict(self) -> dict:
        return {
            "cause_ids": self.cause_ids,
            "test_ids": self.test_ids,
            "outcomes": self.outcomes,
            "laplace_alpha": self.laplace_alpha,
            "observed_episodes": self.observed_episodes,
            "counts": self.counts,
        }

    @classmethod
    def from_dict(cls, payload: dict) -> "LikelihoodLearner":
        learner = cls(
            cause_ids=payload["cause_ids"],
            test_ids=payload["test_ids"],
            outcomes=payload.get("outcomes", DEFAULT_OUTCOMES),
            laplace_alpha=payload.get("laplace_alpha", 1.0),
        )
        learner.observed_episodes = int(payload.get("observed_episodes", 0))
        learner.counts = payload["counts"]
        return learner

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "LikelihoodLearner":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class OnlineTelemetryClassifier:
    """Pure-CPU online classifier learning telemetry -> root-cause priors incrementally."""

    def __init__(self, causes: Sequence[RootCause]) -> None:
        self.cause_ids = [c.id for c in causes]
        self._clf = SGDClassifier(loss="log_loss", random_state=42)
        self._fitted = False
        self.updates_count = 0

    def partial_fit_episode(self, episode: IncidentEpisode) -> None:
        """Update online classifier weights from a single verified incident."""
        x = np.array([episode.evidence.to_feature_vector()], dtype=float)
        y = np.array([episode.true_cause_id])
        self._clf.partial_fit(x, y, classes=np.array(self.cause_ids))
        self._fitted = True
        self.updates_count += 1

    def fit(self, episodes: Iterable[IncidentEpisode]) -> "OnlineTelemetryClassifier":
        """Incrementally fit across a sequence of verified training incidents."""
        for ep in episodes:
            self.partial_fit_episode(ep)
        return self

    def predict_priors(self, episode_evidence_vector: Sequence[float]) -> dict[str, float]:
        """Predict cause prior probabilities from a telemetry feature vector."""
        if not self._fitted:
            uniform = 1.0 / len(self.cause_ids) if self.cause_ids else 0.0
            return {c_id: uniform for c_id in self.cause_ids}
        x = np.array([list(episode_evidence_vector)], dtype=float)
        probs = self._clf.predict_proba(x)[0]
        return {str(cls_id): float(p) for cls_id, p in zip(self._clf.classes_, probs)}
