"""IGAR Adaptive Ranker Core & Pure-CPU Offline Self-Learner."""

from .investigator import EvidenceInvestigator, RecoveryVerdict, verify_recovery
from .learner import LikelihoodLearner, OnlineTelemetryClassifier, split_episodes
from .math_core import (
    adaptive_score,
    expected_information_gain,
    posterior_update,
    priors_from_evidence,
    rank_tests,
    shannon_entropy,
)
from .models import (
    DiagnosticTest,
    EvidenceBundle,
    IncidentEpisode,
    RankedTest,
    RootCause,
    StrategyRunResult,
    TestExecutionRecord,
)
from .strategies import (
    AdaptiveStrategy,
    FixedStrategy,
    RandomStrategy,
    RuleBasedStrategy,
    run_strategy,
)

__all__ = [
    "AdaptiveStrategy",
    "DiagnosticTest",
    "EvidenceBundle",
    "EvidenceInvestigator",
    "FixedStrategy",
    "IncidentEpisode",
    "LikelihoodLearner",
    "OnlineTelemetryClassifier",
    "RandomStrategy",
    "RankedTest",
    "RecoveryVerdict",
    "RootCause",
    "RuleBasedStrategy",
    "StrategyRunResult",
    "TestExecutionRecord",
    "adaptive_score",
    "expected_information_gain",
    "posterior_update",
    "priors_from_evidence",
    "rank_tests",
    "run_strategy",
    "shannon_entropy",
    "split_episodes",
    "verify_recovery",
]
