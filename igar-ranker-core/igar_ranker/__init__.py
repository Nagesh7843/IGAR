"""IGAR Adaptive Ranker Core & Pure-CPU Offline Self-Learner."""

from .investigator import EvidenceInvestigator, RecoveryVerdict, verify_recovery
from .learner import (
    LikelihoodLearner,
    OnlineTelemetryClassifier,
    split_episodes,
    split_train_val_test,
)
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
    UNKNOWN_CAUSE_ID,
    AdaptiveStrategy,
    FixedStrategy,
    LowestRiskCheapestStrategy,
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
    "LowestRiskCheapestStrategy",
    "OnlineTelemetryClassifier",
    "RandomStrategy",
    "RankedTest",
    "RecoveryVerdict",
    "RootCause",
    "RuleBasedStrategy",
    "StrategyRunResult",
    "TestExecutionRecord",
    "UNKNOWN_CAUSE_ID",
    "adaptive_score",
    "expected_information_gain",
    "posterior_update",
    "priors_from_evidence",
    "rank_tests",
    "run_strategy",
    "shannon_entropy",
    "split_episodes",
    "split_train_val_test",
    "verify_recovery",
]
