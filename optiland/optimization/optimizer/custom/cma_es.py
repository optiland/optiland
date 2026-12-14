"""CMA-ES optimizer implementation."""

from __future__ import annotations

from collections import deque
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
from scipy import optimize

import optiland.backend as be
from optiland.optimization.failure import reject_hard_constraints

from ..scipy.base import _FAILED_EVALUATION_MERIT, OptimizerGeneric

if TYPE_CHECKING:
    from collections.abc import Callable

    from ...problem import OptimizationProblem


class CMAES(OptimizerGeneric):
    """Bounded covariance matrix adaptation evolution strategy optimizer.

    The optimizer runs in a normalized search space and implements weighted
    recombination, cumulative step-size adaptation, and rank-one plus rank-mu
    covariance updates. Fixed variables are excluded from the internal search
    space.

    Args:
        problem: The optimization problem to solve.
    """

    def __init__(self, problem: OptimizationProblem) -> None:
        super().__init__(problem)

    def optimize(
        self,
        maxiter: int = 500,
        population_size: int | None = None,
        sigma0: float = 0.3,
        tolx: float = 1e-8,
        tolfun: float = 1e-12,
        seed: int | None = None,
        disp: bool = True,
        callback: Callable[[int, np.ndarray, float], bool | None] | None = None,
    ) -> optimize.OptimizeResult:
        """Run CMA-ES.

        Args:
            maxiter: Maximum number of generations.
            population_size: Number of candidates per generation. If ``None``,
                uses ``4 + floor(3 * log(n))`` for ``n`` movable variables.
            sigma0: Initial global step size in normalized coordinates.
            tolx: Stop when the largest coordinate search scale falls below
                this value.
            tolfun: Stop when recent best objective values vary by no more than
                this value.
            seed: Random seed for reproducibility.
            disp: Whether to print generation progress.
            callback: Optional callback called as
                ``callback(generation, best_position, best_value)``. Returning
                ``True`` stops the optimization.

        Returns:
            A SciPy-style optimization result.

        Raises:
            ValueError: If an algorithm parameter, bound, or current variable
                value is invalid.
        """
        reject_hard_constraints(self.problem, type(self).__name__)
        x0_backend = [variable.value for variable in self.problem.variables]
        x0 = np.asarray(be.to_numpy(x0_backend), dtype=float)
        lower, upper = self._validate_bounds(x0)
        movable = upper > lower
        dimension = int(np.count_nonzero(movable))

        population_size = self._resolve_population_size(population_size, dimension)

        self._validate_parameters(
            maxiter=maxiter,
            population_size=population_size,
            sigma0=sigma0,
            tolx=tolx,
            tolfun=tolfun,
            has_movable_variables=dimension > 0,
        )

        self._x.append(x0_backend)
        best_position = x0.copy()
        best_value = float(self._fun(best_position))
        nfev = 1

        if dimension == 0:
            self._set_problem_state(best_position)
            return optimize.OptimizeResult(
                x=best_position,
                fun=best_value,
                nit=0,
                nfev=nfev,
                success=True,
                message="No movable variables to optimize.",
                population_size=0,
                sigma=0.0,
                mean=best_position.copy(),
                covariance=np.empty((0, 0), dtype=float),
                condition_number=1.0,
            )

        movable_lower = lower[movable]
        movable_span = upper[movable] - movable_lower
        to_physical = partial(
            self._to_physical,
            template=x0,
            movable=movable,
            lower=movable_lower,
            span=movable_span,
        )
        strategy = _Strategy(dimension, population_size)
        search = _SearchDistribution(
            (x0[movable] - movable_lower) / movable_span, sigma0
        )
        stopping = _Termination(tolx, tolfun, strategy.history_size)
        rng = np.random.default_rng(seed)

        success = False
        message = "Maximum number of generations reached."
        completed_generations = 0

        if disp:
            print(
                f"CMA-ES start: best merit = {best_value:.12g}, "
                f"population_size = {population_size}, ndim = {dimension}"
            )

        for generation in range(1, maxiter + 1):
            candidates, steps = self._sample_population(search, population_size, rng)
            fitness = self._evaluate_population(candidates, to_physical)
            nfev += population_size

            order = np.argsort(fitness)
            candidates = candidates[order]
            steps = steps[order]
            fitness = fitness[order]

            if fitness[0] < best_value:
                best_value = float(fitness[0])
                best_position = to_physical(candidates[0])

            if not search.adapt(strategy, candidates, steps, generation):
                message = "Covariance matrix lost positive semidefiniteness."
                completed_generations = generation
                break

            completed_generations = generation
            stopping.record(float(fitness[0]))

            self._report_generation(disp, generation, best_value, search)

            if self._callback_stops(callback, generation, best_position, best_value):
                success = True
                message = "Optimization stopped by callback."
                break

            verdict = stopping.check(search, fitness)
            if verdict is not None:
                success, message = verdict
                break

        success, message = self._note_failed_evaluations(success, best_value, message)

        self._set_problem_state(best_position)
        return optimize.OptimizeResult(
            x=best_position.copy(),
            fun=best_value,
            nit=completed_generations,
            nfev=nfev,
            success=success,
            message=message,
            population_size=population_size,
            sigma=search.sigma,
            mean=to_physical(search.mean),
            covariance=search.covariance * np.outer(movable_span, movable_span),
            condition_number=search.condition_number,
        )

    @staticmethod
    def _resolve_population_size(population_size: int | None, dimension: int) -> int:
        """The requested population size, or the classic default if ``None``.

        The default is 0 when no variable is movable.
        """
        if population_size is not None:
            return population_size
        if dimension > 0:
            return 4 + int(np.floor(3.0 * np.log(dimension)))
        return 0

    @staticmethod
    def _callback_stops(
        callback: Callable[[int, np.ndarray, float], bool | None] | None,
        generation: int,
        best_position: np.ndarray,
        best_value: float,
    ) -> bool:
        """Whether the user callback asks to stop after this generation."""
        if callback is None:
            return False
        return bool(callback(generation, best_position.copy(), best_value))

    @staticmethod
    def _note_failed_evaluations(
        success: bool, best_value: float, message: str
    ) -> tuple[bool, str]:
        """Withdraw a success whose best point is the failed-evaluation stand-in."""
        if success and best_value == _FAILED_EVALUATION_MERIT:
            message = (
                "No valid merit evaluation: every candidate failed (NaN or "
                "ValueError), so the returned point is not a solution. " + message
            )
            return False, message
        return success, message

    def _evaluate_population(
        self, candidates: np.ndarray, to_physical: Callable[[np.ndarray], np.ndarray]
    ) -> np.ndarray:
        """Merit of every normalized candidate, as a vector."""
        fitness = np.empty(len(candidates), dtype=float)
        for index, candidate in enumerate(candidates):
            fitness[index] = float(self._fun(to_physical(candidate)))
        return fitness

    @staticmethod
    def _report_generation(
        disp: bool, generation: int, best_value: float, search: _SearchDistribution
    ) -> None:
        """Print the progress line of a generation if ``disp``."""
        if not disp:
            return
        mean_shift = np.linalg.norm(search.mean - search.previous_mean)
        print(
            f"Generation {generation:4d} | "
            f"best merit = {best_value:.12g} | "
            f"sigma = {search.sigma:.6g} | mean shift = {mean_shift:.6g}"
        )

    def _validate_bounds(self, x0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Validate and return finite variable bounds."""
        bounds = [variable.bounds for variable in self.problem.variables]
        if any(bound is None or len(bound) != 2 for bound in bounds):
            raise ValueError("CMAES requires all variables to have finite bounds.")

        lower = np.asarray([bound[0] for bound in bounds], dtype=float)
        upper = np.asarray([bound[1] for bound in bounds], dtype=float)
        if np.any(~np.isfinite(lower)) or np.any(~np.isfinite(upper)):
            raise ValueError("CMAES requires all variables to have finite bounds.")
        if np.any(upper < lower):
            raise ValueError("Each variable bound must satisfy lower <= upper.")
        if np.any(~np.isfinite(x0)) or np.any(x0 < lower) or np.any(x0 > upper):
            raise ValueError("Current variable values must lie within their bounds.")
        return lower, upper

    @staticmethod
    def _validate_parameters(
        *,
        maxiter: int,
        population_size: int,
        sigma0: float,
        tolx: float,
        tolfun: float,
        has_movable_variables: bool,
    ) -> None:
        """Validate CMA-ES configuration."""
        if maxiter < 1:
            raise ValueError("maxiter must be at least 1.")
        if population_size != 0 and population_size < 2:
            raise ValueError("population_size must be at least 2.")
        if has_movable_variables and population_size == 0:
            raise ValueError("population_size must be at least 2.")
        if not np.isfinite(sigma0) or sigma0 <= 0.0:
            raise ValueError("sigma0 must be positive.")
        if not np.isfinite(tolx) or tolx < 0.0:
            raise ValueError("tolx must be non-negative.")
        if not np.isfinite(tolfun) or tolfun < 0.0:
            raise ValueError("tolfun must be non-negative.")

    @staticmethod
    def _sample_population(
        search: _SearchDistribution,
        population_size: int,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample a population and reflect candidates into the unit box."""
        mean, sigma = search.mean, search.sigma
        dimension = mean.size
        candidates = np.empty((population_size, dimension), dtype=float)
        steps = np.empty_like(candidates)

        for candidate_index in range(population_size):
            normal = rng.standard_normal(dimension)
            step = search.eigenvectors @ (search.deviations * normal)
            candidate = mean + sigma * step
            candidate = np.mod(candidate, 2.0)
            candidate = np.where(candidate <= 1.0, candidate, 2.0 - candidate)
            candidates[candidate_index] = candidate
            steps[candidate_index] = (candidate - mean) / sigma

        return candidates, steps

    @staticmethod
    def _to_physical(
        normalized: np.ndarray,
        template: np.ndarray,
        movable: np.ndarray,
        lower: np.ndarray,
        span: np.ndarray,
    ) -> np.ndarray:
        """Expand normalized movable coordinates into a physical vector."""
        physical = template.copy()
        physical[movable] = lower + normalized * span
        return physical

    def _set_problem_state(self, position: np.ndarray) -> None:
        """Update the problem to the supplied complete variable vector."""
        for index, variable in enumerate(self.problem.variables):
            variable.update(position[index])
        self.problem.update_optics()


class _Strategy:
    """CMA-ES strategy constants for a search dimension and population size.

    Args:
        dimension: Number of movable variables.
        population_size: Candidates per generation.

    Attributes:
        mu: Number of selected parents.
        weights: Recombination weights of the parents.
        mu_eff: Variance-effective selection mass.
        c_sigma: Learning rate of the step-size path.
        d_sigma: Damping of the step-size update.
        c_covariance: Learning rate of the covariance path.
        c1: Learning rate of the rank-one covariance update.
        c_mu: Learning rate of the rank-mu covariance update.
        expected_norm: Expected norm of a standard normal vector.
        history_size: Generations of best values kept for the stop test.
    """

    def __init__(self, dimension: int, population_size: int) -> None:
        self.dimension = dimension
        self.mu = population_size // 2
        weights = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        weights /= np.sum(weights)
        self.weights = weights
        mu_eff = 1.0 / np.sum(weights**2)
        self.mu_eff = mu_eff

        self.c_sigma = (mu_eff + 2.0) / (dimension + mu_eff + 5.0)
        self.d_sigma = (
            1.0
            + 2.0 * max(0.0, np.sqrt((mu_eff - 1.0) / (dimension + 1.0)) - 1.0)
            + self.c_sigma
        )
        self.c_covariance = (4.0 + mu_eff / dimension) / (
            dimension + 4.0 + 2.0 * mu_eff / dimension
        )
        self.c1 = 2.0 / ((dimension + 1.3) ** 2 + mu_eff)
        self.c_mu = min(
            1.0 - self.c1,
            2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((dimension + 2.0) ** 2 + mu_eff),
        )
        self.expected_norm = np.sqrt(dimension) * (
            1.0 - 1.0 / (4.0 * dimension) + 1.0 / (21.0 * dimension**2)
        )
        self.history_size = max(
            10,
            int(np.ceil(30.0 * dimension / population_size)),
        )


class _SearchDistribution:
    """The adapted search distribution of CMA-ES in normalized coordinates.

    Args:
        mean: Initial mean of the movable variables.
        sigma0: Initial global step size.

    Attributes:
        mean: Distribution mean.
        previous_mean: Mean before the last adaptation.
        sigma: Global step size.
        covariance: Covariance matrix.
        eigenvectors: Eigenvectors of the covariance.
        deviations: Square roots of the covariance eigenvalues.
        path_sigma: Evolution path of the step size.
        path_covariance: Evolution path of the covariance.
        condition_number: Condition number of the covariance.
    """

    def __init__(self, mean: np.ndarray, sigma0: float) -> None:
        dimension = mean.size
        self.mean = mean
        self.previous_mean = mean
        self.sigma = float(sigma0)
        self.covariance = np.eye(dimension)
        self.eigenvectors = np.eye(dimension)
        self.deviations = np.ones(dimension)
        self.path_sigma = np.zeros(dimension)
        self.path_covariance = np.zeros(dimension)
        self.condition_number = 1.0

    def adapt(
        self,
        strategy: _Strategy,
        candidates: np.ndarray,
        steps: np.ndarray,
        generation: int,
    ) -> bool:
        """Adapt mean, paths, covariance and step size to a ranked generation.

        Args:
            strategy: The strategy constants.
            candidates: Candidates of the generation, best first.
            steps: Their normalized steps, in the same order.
            generation: One-based generation number.

        Returns:
            False if the covariance lost positive semidefiniteness (the
            deviations and condition number are then left as they were).
        """
        weights, mu = strategy.weights, strategy.mu
        self.previous_mean = self.mean.copy()
        selected_steps = steps[:mu]
        self.mean = np.sum(weights[:, np.newaxis] * candidates[:mu], axis=0)
        weighted_step = np.sum(weights[:, np.newaxis] * selected_steps, axis=0)

        path_sigma_norm, h_sigma = self._update_paths(
            strategy, weighted_step, generation
        )
        self._update_covariance(strategy, selected_steps, h_sigma)

        self.sigma *= np.exp(
            (strategy.c_sigma / strategy.d_sigma)
            * (path_sigma_norm / strategy.expected_norm - 1.0)
        )

        eigenvalues, self.eigenvectors = np.linalg.eigh(self.covariance)
        largest_eigenvalue = float(np.max(eigenvalues))
        negative_tolerance = -1e-12 * max(1.0, largest_eigenvalue)
        if float(np.min(eigenvalues)) < negative_tolerance:
            return False

        eigenvalues = np.maximum(eigenvalues, np.finfo(float).eps)
        self.deviations = np.sqrt(eigenvalues)
        self.condition_number = float(np.max(eigenvalues) / np.min(eigenvalues))
        return True

    def _update_paths(
        self, strategy: _Strategy, weighted_step: np.ndarray, generation: int
    ) -> tuple[float, float]:
        """Update both evolution paths; return the step-size path norm and h_sigma."""
        c_sigma = strategy.c_sigma
        c_covariance = strategy.c_covariance
        mu_eff = strategy.mu_eff
        dimension = strategy.dimension
        inverse_sqrt_step = self.eigenvectors @ (
            (self.eigenvectors.T @ weighted_step) / self.deviations
        )
        self.path_sigma = (1.0 - c_sigma) * self.path_sigma + np.sqrt(
            c_sigma * (2.0 - c_sigma) * mu_eff
        ) * inverse_sqrt_step

        path_sigma_norm = np.linalg.norm(self.path_sigma)
        normalized_path = path_sigma_norm / np.sqrt(
            1.0 - (1.0 - c_sigma) ** (2 * generation)
        )
        h_sigma = float(
            normalized_path / strategy.expected_norm < 1.4 + 2.0 / (dimension + 1.0)
        )

        self.path_covariance = (
            1.0 - c_covariance
        ) * self.path_covariance + h_sigma * np.sqrt(
            c_covariance * (2.0 - c_covariance) * mu_eff
        ) * weighted_step
        return path_sigma_norm, h_sigma

    def _update_covariance(
        self, strategy: _Strategy, selected_steps: np.ndarray, h_sigma: float
    ) -> None:
        """Rank-one plus rank-mu update of the covariance matrix."""
        c1, c_mu, c_covariance = strategy.c1, strategy.c_mu, strategy.c_covariance
        rank_mu = np.zeros_like(self.covariance)
        for weight, step in zip(strategy.weights, selected_steps, strict=True):
            rank_mu += weight * np.outer(step, step)

        covariance = (
            (
                1.0
                - c1
                - c_mu
                + c1 * (1.0 - h_sigma) * c_covariance * (2.0 - c_covariance)
            )
            * self.covariance
            + c1 * np.outer(self.path_covariance, self.path_covariance)
            + c_mu * rank_mu
        )
        self.covariance = 0.5 * (covariance + covariance.T)


class _Termination:
    """Convergence tests of CMA-ES that end a run after a generation.

    Args:
        tolx: Stop when the largest coordinate search scale falls below this.
        tolfun: Stop when recent best objective values vary by no more than this.
        history_size: Generations of best values kept for the ``tolfun`` test.
    """

    def __init__(self, tolx: float, tolfun: float, history_size: int) -> None:
        self.tolx = tolx
        self.tolfun = tolfun
        self.history_size = history_size
        self.best_history: deque[float] = deque(maxlen=history_size)

    def record(self, best_fitness: float) -> None:
        """Append the best fitness of the generation to the history."""
        self.best_history.append(best_fitness)

    def check(
        self, search: _SearchDistribution, fitness: np.ndarray
    ) -> tuple[bool, str] | None:
        """Test the stopping criteria after a generation.

        Args:
            search: The adapted search distribution.
            fitness: Fitness values of the generation.

        Returns:
            ``(success, message)`` if the run must stop, else None.
        """
        coordinate_scale = search.sigma * float(
            np.max(np.sqrt(np.diag(search.covariance)))
        )
        if coordinate_scale <= self.tolx:
            return (
                True,
                f"Optimization converged: search scale fell below tolx={self.tolx}.",
            )

        current_fitness_range = float(np.max(fitness) - np.min(fitness))
        historic_fitness_range = max(self.best_history) - min(self.best_history)
        if len(self.best_history) == self.history_size and (
            current_fitness_range <= self.tolfun
            and historic_fitness_range <= self.tolfun
        ):
            return (
                True,
                "Optimization converged: recent objective values changed "
                f"by at most tolfun={self.tolfun}.",
            )

        if search.condition_number > 1e14:
            return False, "Covariance matrix condition number exceeded 1e14."
        return None
