"""flexpyctt: model-free item and test analysis (NumPy / SciPy / pandas, no JAX)."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from flexpyctt import errors
from flexpyctt.correlation import PolychoricResult, polychoric
from flexpyctt.dif import (
    DeltaPlotResult,
    DIFResult,
    delta_plot,
    generalized_mantel_haenszel,
    logistic_dif,
    mantel,
    mantel_haenszel,
    ordinal_logistic_dif,
    sibtest,
    standardization,
    standardized_mean_difference,
)
from flexpyctt.dimensionality import (
    ComparisonDataResult,
    DetectResult,
    DimtestResult,
    EFAResult,
    EmpiricalKaiserResult,
    ExploratoryDetectResult,
    HullResult,
    MAPResult,
    ParallelAnalysisResult,
    comparison_data,
    detect,
    dimtest,
    efa,
    empirical_kaiser,
    exploratory_detect,
    hull,
    parallel_analysis,
    velicer_map,
)
from flexpyctt.item_analysis import (
    AlphaResult,
    OmegaResult,
    coefficient_alpha,
    coefficient_omega,
    distractor_analysis,
    item_analysis,
    score_responses,
)
from flexpyctt.measurement_error import CSEMResult, conditional_sem
from flexpyctt.reliability import (
    BayesianReliabilityPrior,
    BayesianReliabilityResult,
    GuttmanResult,
    ReliabilitySEResult,
    RevelleBetaResult,
    SplitHalfResult,
    bayesian_reliability,
    guttman_lambda,
    reliability_standard_errors,
    revelle_beta,
    split_half,
)

try:
    __version__ = version("flexpyctt")
except PackageNotFoundError:  # pragma: no cover - only when running from an unbuilt source tree
    __version__ = "0.0.0+unknown"

__all__ = [
    "AlphaResult",
    "BayesianReliabilityPrior",
    "BayesianReliabilityResult",
    "CSEMResult",
    "ComparisonDataResult",
    "DIFResult",
    "DeltaPlotResult",
    "DetectResult",
    "DimtestResult",
    "EFAResult",
    "EmpiricalKaiserResult",
    "ExploratoryDetectResult",
    "GuttmanResult",
    "HullResult",
    "MAPResult",
    "OmegaResult",
    "ParallelAnalysisResult",
    "PolychoricResult",
    "ReliabilitySEResult",
    "RevelleBetaResult",
    "SplitHalfResult",
    "__version__",
    "bayesian_reliability",
    "coefficient_alpha",
    "coefficient_omega",
    "comparison_data",
    "conditional_sem",
    "delta_plot",
    "detect",
    "dimtest",
    "distractor_analysis",
    "efa",
    "empirical_kaiser",
    "errors",
    "exploratory_detect",
    "generalized_mantel_haenszel",
    "guttman_lambda",
    "hull",
    "item_analysis",
    "logistic_dif",
    "mantel",
    "mantel_haenszel",
    "ordinal_logistic_dif",
    "parallel_analysis",
    "polychoric",
    "reliability_standard_errors",
    "revelle_beta",
    "score_responses",
    "sibtest",
    "split_half",
    "standardization",
    "standardized_mean_difference",
    "velicer_map",
]
