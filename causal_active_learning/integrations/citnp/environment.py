"""The true system for the CITNP integration (`ExperimentEnvironment`).

`LinearSCMEnvironment` wraps the evaluation code's `LinearSCM` (rows from
`LinearSCM.sample`, the
truth from `LinearSCM.do_dist`). Environments come from the training prior
(`from_prior_task`, the task sampler of `kshot-prior`) or from a fixed
example (`from_example_model`, the model files of `kshot-example`).

The true SCM is sampled with a numpy Generator, because the existing sampler
(`LinearSCM.sample`) takes one; it is separate from every torch generator of
the loop, so acquisition settings never change the real data drawn for a
given seed and sequence of experiments.
"""

from dataclasses import dataclass

import numpy as np
import torch

from causal_active_learning.distributions import (
    EvaluatedUnivariateDensity,
    UnivariateGaussianMixture,
)
from CITNP.datasets.nonlinear_scm_prior import NonlinearSCM
from CITNP.evaluation.oracle import LinearSCM


@dataclass
class LinearSCMEnvironment:
    """A linear Gaussian SCM as the environment.

    Attributes:
    ----------
    scm : LinearSCM
        x_j = sum_i B[i, j] x_i + e_j.

    do_value_distribution : dict | None
        The task's do-value distribution.

    graph : np.ndarray | None
        [D, D] adjacency, recorded for reporting.
    """

    scm: LinearSCM
    do_value_distribution: dict | None = None
    graph: np.ndarray | None = None

    @property
    def num_variables(self) -> int:
        """D."""
        return len(self.scm.s2)

    def sample_observational(self, num_rows, generator):
        x, _ = self.scm.sample(int(num_rows), None, None, generator)
        return torch.as_tensor(x, dtype=torch.float64)

    def run(self, acquisition, generator):
        R = acquisition.num_rows
        if acquisition.target_node is None:
            return self.sample_observational(R, generator)
        assert acquisition.intervention_value is not None
        values = np.full(R, float(acquisition.intervention_value))
        x, _ = self.scm.sample(R, int(acquisition.target_node), values, generator)
        return torch.as_tensor(x, dtype=torch.float64)

    def true_query_distribution(self, treatment, outcome, values):
        slope, variance = self.scm.do_dist(int(treatment), int(outcome))
        psi = torch.as_tensor(values, dtype=torch.float64)
        sd = torch.full_like(psi, float(np.sqrt(max(variance, 1e-12))))
        return UnivariateGaussianMixture.gaussian(slope * psi, sd)

    @classmethod
    def from_prior_task(
        cls,
        data_config,
        task_index: int,
        base_seed: int,
        num_variables: int,
        fixed_graph: np.ndarray | None = None,
    ) -> "LinearSCMEnvironment":
        """Task `task_index` of the data config's prior (`tasks.prior_scm`,
        the sampler of `kshot-prior`; with `fixed_graph`, that DAG). With
        normalise: true the SCM is internally standardised
        (`tasks.standardised_prior_scm`, iSCM): every node has mean 0 and
        variance 1 in the observational regime, and do-values are on that
        scale."""
        from CITNP.evaluation.tasks import prior_scm, standardised_prior_scm

        sampler = (
            standardised_prior_scm
            if getattr(data_config, "normalise", False)
            else prior_scm
        )
        scm, graph, do_dist, _ = sampler(
            data_config,
            task_index,
            base_seed,
            num_variables,
            fixed_graph=fixed_graph,
        )
        return cls(scm, do_dist, graph)

    @classmethod
    def from_example_model(cls, example) -> "LinearSCMEnvironment":
        """A fixed `ExampleModel` (`example_model.load_example_model` or
        `draw_example_model`)."""
        return cls(example.scm, dict(example.do_dist), example.graph)


@dataclass
class NonlinearSCMEnvironment:
    """A heterogeneous nonlinear / non-additive / non-Gaussian SCM environment.

    Computes ground-truth `p(X_outcome | do(X_treatment = psi))` via exact
    Rao-Blackwellized ancestral Monte Carlo over the outcome node's closed-form
    conditional log-density (`EvaluatedUnivariateDensity`).
    """

    scm: NonlinearSCM
    do_value_distribution: dict | None = None
    graph: np.ndarray | None = None
    num_mc: int = 2048
    quadrature_points: int = 1024
    truth_seed: int | tuple[int, ...] = 0

    @property
    def num_variables(self) -> int:
        return self.scm.num_variables

    def sample_observational(self, num_rows, generator):
        x, _ = self.scm.sample(int(num_rows), None, None, generator)
        return torch.as_tensor(x, dtype=torch.float64)

    def run(self, acquisition, generator):
        R = acquisition.num_rows
        if acquisition.target_node is None:
            return self.sample_observational(R, generator)
        assert acquisition.intervention_value is not None
        values = np.full(R, float(acquisition.intervention_value))
        x, _ = self.scm.sample(R, int(acquisition.target_node), values, generator)
        return torch.as_tensor(x, dtype=torch.float64)

    def true_query_distribution(
        self, treatment, outcome, values
    ) -> EvaluatedUnivariateDensity:
        if isinstance(values, torch.Tensor):
            psi = values.detach().cpu().numpy().astype(np.float64)
        else:
            psi = np.asarray(values, dtype=np.float64)
        seed_parts = (
            [int(s) for s in self.truth_seed]
            if isinstance(self.truth_seed, (tuple, list))
            else [int(self.truth_seed)]
        )
        rng = np.random.default_rng(
            [*seed_parts, int(treatment), int(outcome)]
        )
        points, weights, log_density = self.scm.rao_blackwell_query_density(
            int(treatment),
            int(outcome),
            psi,
            num_mc=self.num_mc,
            num_grid_points=self.quadrature_points,
            rng=rng,
        )
        return EvaluatedUnivariateDensity(
            points=torch.as_tensor(points, dtype=torch.float64),
            weights=torch.as_tensor(weights, dtype=torch.float64),
            log_density=torch.as_tensor(log_density, dtype=torch.float64),
        )

    @classmethod
    def from_prior_task(
        cls,
        data_config,
        task_index: int,
        base_seed: int,
        num_variables: int,
        fixed_graph: np.ndarray | None = None,
        *,
        num_mc: int = 2048,
        quadrature_points: int = 1024,
    ) -> "NonlinearSCMEnvironment":
        """Task `task_index` of a `nonlinear_scm` data config, using the exact
        same `_prior_task` key stream as `LinearSCMEnvironment.from_prior_task`."""
        from CITNP.evaluation.tasks import _prior_task

        task, debug = _prior_task(
            data_config, task_index, base_seed, num_variables, fixed_graph
        )
        scm = debug["nonlinear_scm"]
        return cls(
            scm=scm,
            do_value_distribution=dict(task.meta["do_dist"]),
            graph=task.graph.astype(int),
            num_mc=num_mc,
            quadrature_points=quadrature_points,
            truth_seed=(int(base_seed), int(task_index)),
        )


def environment_from_prior_task(
    data_config,
    task_index: int,
    base_seed: int,
    num_variables: int,
    fixed_graph: np.ndarray | None = None,
) -> LinearSCMEnvironment | NonlinearSCMEnvironment:
    """Dispatch `from_prior_task` to `NonlinearSCMEnvironment` for
    `function_generator: nonlinear_scm` and `LinearSCMEnvironment` otherwise."""
    if getattr(data_config, "function_generator", None) == "nonlinear_scm":
        return NonlinearSCMEnvironment.from_prior_task(
            data_config,
            task_index,
            base_seed,
            num_variables,
            fixed_graph=fixed_graph,
        )
    return LinearSCMEnvironment.from_prior_task(
        data_config,
        task_index,
        base_seed,
        num_variables,
        fixed_graph=fixed_graph,
    )
