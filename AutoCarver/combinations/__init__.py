"""Set of combination tools for Carvers"""

from AutoCarver.combinations.binary.binary_combination_evaluators import (
    BicCombinations,
    BinaryCombinationEvaluator,
    CramervCombinations,
    TschuprowtCombinations,
)
from AutoCarver.combinations.continuous.continuous_combination_evaluators import (
    BicContinuousCombinations,
    ContinuousCombinationEvaluator,
    KruskalCombinations,
)
from AutoCarver.combinations.multiclass.multiclass_combination_evaluators import (
    BicMulticlassCombinations,
    CramervMulticlassCombinations,
    MulticlassCombinationEvaluator,
    TschuprowtMulticlassCombinations,
)
from AutoCarver.combinations.ordinal.ordinal_combination_evaluators import (
    BicOrdinalCombinations,
    KendallTauBCombinations,
    KendallTauCCombinations,
    OrdinalCombinationEvaluator,
    SomersDCombinations,
)
from AutoCarver.combinations.utils.combination_evaluator import CombinationEvaluator

__all__ = [
    "CombinationEvaluator",
    "BinaryCombinationEvaluator",
    "TschuprowtCombinations",
    "CramervCombinations",
    "BicCombinations",
    "ContinuousCombinationEvaluator",
    "KruskalCombinations",
    "BicContinuousCombinations",
    "OrdinalCombinationEvaluator",
    "KendallTauCCombinations",
    "KendallTauBCombinations",
    "SomersDCombinations",
    "BicOrdinalCombinations",
    "MulticlassCombinationEvaluator",
    "TschuprowtMulticlassCombinations",
    "CramervMulticlassCombinations",
    "BicMulticlassCombinations",
]
