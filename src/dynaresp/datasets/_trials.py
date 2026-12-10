"""Prepare user-defined cases on the sampling thread in dataset order."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from dynaresp.loads import Load, MatrixLoad
from dynaresp.systems import StructuralSystem
from dynaresp.types import CaseValue

if TYPE_CHECKING:
    from optuna.trial import Trial

TrialBuilder = Callable[["Trial"], tuple[StructuralSystem, Load | ArrayLike]]


@dataclass(frozen=True)
class PreparedTrial:
    system: StructuralSystem
    load: Load
    parameters: dict[str, CaseValue]
    categories: dict[str, list[object]]


class TrialCases:
    def __init__(self, builder: TrialBuilder, seed: int, record_parameters: bool):
        try:
            import optuna
        except ModuleNotFoundError as error:
            if error.name != "optuna":
                raise
            raise ImportError(
                "make_case requires the dynaresp[optuna] extra"
            ) from error

        sampler_seed = int(np.random.SeedSequence(seed).generate_state(1)[0])
        self.study = optuna.create_study(
            sampler=optuna.samplers.RandomSampler(seed=sampler_seed)
        )
        self.builder = builder
        self.record_parameters = record_parameters

    def prepare(self, index: int) -> PreparedTrial:
        from optuna.distributions import CategoricalDistribution
        from optuna.trial import TrialState

        trial = self.study.ask()
        try:
            system, excitation = self.builder(trial)
            if not isinstance(system, StructuralSystem):
                raise TypeError("make_case must return a StructuralSystem first")
            load = (
                excitation if isinstance(excitation, Load) else MatrixLoad(excitation)
            )
            parameters: dict[str, CaseValue] = {}
            categories: dict[str, list[object]] = {}
            if self.record_parameters:
                distributions = trial.distributions
                for name, value in trial.params.items():
                    distribution = distributions[name]
                    if isinstance(distribution, CategoricalDistribution) and any(
                        type(choice) not in (int, float)
                        for choice in distribution.choices
                    ):
                        categories[name] = list(distribution.choices)
                        parameters[name] = int(distribution.to_internal_repr(value))
                    elif isinstance(distribution, CategoricalDistribution) and any(
                        isinstance(choice, float) for choice in distribution.choices
                    ):
                        # Every row of a numeric target must share its storage dtype.
                        parameters[name] = float(value)
                    else:
                        parameters[name] = value
        except Exception as error:
            self.study.tell(trial, state=TrialState.FAIL)
            raise RuntimeError(f"failed to build dataset sample {index}") from error
        # This study samples cases. Its constant objective denotes a built case.
        self.study.tell(trial, 0.0)
        return PreparedTrial(system, load, parameters, categories)
