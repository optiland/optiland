from __future__ import annotations

import importlib
import os
import warnings

import pytest

import optiland.backend as be
from optiland.optimization import glass_expert, optimization
from optiland.optimization.optimizer.scipy import least_squares as scipy_least_squares
from optiland.samples.microscopes import (
    Microscope20x,
    Objective60x,
    UVReflectingMicroscope,
)
from optiland.samples.objectives import CookeTriplet

from .utils import assert_allclose


class TestOptimizationProblem:
    def test_add_operand(self):
        lens = Objective60x()
        problem = optimization.OptimizationProblem()
        input_data = {"optic": lens}
        problem.add_operand(
            operand_type="f2",
            target=50,
            weight=1.0,
            input_data=input_data,
        )
        assert len(problem.operands) == 1
        assert problem.operands[0].operand_type == "f2"
        assert problem.operands[0].target == 50
        assert problem.operands[0].weight == 1.0
        assert problem.operands[0].input_data == input_data

    def test_add_variable(self):
        lens = Microscope20x()
        problem = optimization.OptimizationProblem()
        problem.add_variable(lens, "radius", surface_number=1, min_val=10, max_val=100)
        assert len(problem.variables) == 1
        assert problem.variables[0].type == "radius"
        assert problem.variables[0].min_val == 10
        assert problem.variables[0].max_val == 100
        assert problem.variables[0].surface_number == 1

    def test_clear_operands(self):
        lens = Objective60x()
        problem = optimization.OptimizationProblem()
        input_data = {"optic": lens}
        problem.add_operand(
            operand_type="f2",
            target=50,
            weight=1.0,
            input_data=input_data,
        )
        problem.clear_operands()
        assert len(problem.operands) == 0

    def test_clear_variables(self):
        lens = Microscope20x()
        problem = optimization.OptimizationProblem()
        problem.add_variable(lens, "radius", surface_number=1, min_val=10, max_val=100)
        problem.clear_variables()
        assert len(problem.variables) == 0

    def test_fun_array(self):
        lens = Objective60x()
        problem = optimization.OptimizationProblem()
        input_data = {"optic": lens}
        problem.add_operand(
            operand_type="f2",
            target=98.57864671748113,
            weight=1.0,
            input_data=input_data,
        )
        fun_array = problem.fun_array()
        assert be.allclose(fun_array, be.array([0.0]))

    def test_sum_squared(self):
        lens = Objective60x()
        problem = optimization.OptimizationProblem()
        input_data = {"optic": lens}
        problem.add_operand(
            operand_type="f2",
            target=90,
            weight=1.0,
            input_data=input_data,
        )
        sum_squared = problem.sum_squared()
        val = (lens.paraxial.f2() - 90) ** 2
        assert be.isclose(sum_squared, val)

    def test_rss(self):
        lens = UVReflectingMicroscope()
        problem = optimization.OptimizationProblem()
        input_data = {"optic": lens}
        problem.add_operand(
            operand_type="f2",
            target=90,
            weight=1.0,
            input_data=input_data,
        )
        rss = problem.rss()
        val = be.abs(lens.paraxial.f2() - 90)
        assert be.isclose(rss, val)

    def test_update_optics(self):
        lens = UVReflectingMicroscope()
        problem = optimization.OptimizationProblem()
        input_data = {"optic": lens}
        problem.add_operand(
            operand_type="f2",
            target=90,
            weight=1.0,
            input_data=input_data,
        )
        problem.update_optics()
        # No assertion needed, just ensure no exceptions are raised

    def test_operand_info(self, capsys):
        lens = UVReflectingMicroscope()
        problem = optimization.OptimizationProblem()
        input_data = {"optic": lens}
        problem.add_operand(
            operand_type="f2",
            target=9090,
            weight=1.0,
            input_data=input_data,
        )
        problem.operand_info()
        captured = capsys.readouterr()
        assert "Operand Type" in captured.out
        assert "Target" in captured.out
        assert "Min. Bound" in captured.out
        assert "Max. Bound" in captured.out
        assert "Weight" in captured.out
        assert "Value" in captured.out
        assert "Delta" in captured.out
        assert "Contrib. [%]" in captured.out

    def test_variable_info(self, capsys):
        lens = Microscope20x()
        problem = optimization.OptimizationProblem()
        problem.add_variable(lens, "radius", surface_number=1, min_val=10, max_val=100)
        problem.variable_info()
        captured = capsys.readouterr()
        assert "Variable Type" in captured.out
        assert "Surface" in captured.out
        assert "Value" in captured.out
        assert "Min. Bound" in captured.out
        assert "Max. Bound" in captured.out

    def test_merit_info(self, capsys):
        lens = Microscope20x()
        problem = optimization.OptimizationProblem()
        problem.add_variable(lens, "radius", surface_number=1, min_val=10, max_val=100)
        input_data = {"optic": lens}
        problem.add_operand(
            operand_type="f2",
            target=90,
            weight=1.0,
            input_data=input_data,
        )
        problem.merit_info()
        captured = capsys.readouterr()
        assert "Merit Function Value" in captured.out
        assert "Improvement (%)" in captured.out

        # case when initial merit value != 0.0
        problem.initial_value = 10.0
        problem.merit_info()
        captured = capsys.readouterr()
        assert "Merit Function Value" in captured.out
        assert "Improvement (%)" in captured.out

    def test_info(self, capsys):
        lens = UVReflectingMicroscope()
        problem = optimization.OptimizationProblem()
        problem.add_variable(lens, "radius", surface_number=1, min_val=10, max_val=100)
        input_data = {"optic": lens}
        problem.add_operand(
            operand_type="f2",
            target=90,
            weight=1.0,
            input_data=input_data,
        )
        problem.info()
        captured = capsys.readouterr()
        assert "Merit Function Value" in captured.out
        assert "Operand Type" in captured.out
        assert "Variable Type" in captured.out


class TestOptimizerGeneric:
    def test_optimize(self):
        lens = Microscope20x()
        problem = optimization.OptimizationProblem()
        problem.add_variable(lens, "radius", surface_number=1, min_val=10, max_val=100)
        input_data = {"optic": lens}
        problem.add_operand(
            operand_type="f2",
            target=90,
            weight=1.0,
            input_data=input_data,
        )
        optimizer = optimization.OptimizerGeneric(problem)
        result = optimizer.optimize(maxiter=10, disp=False, tol=1e-3)
        assert result.success

    def test_undo(self):
        lens = Microscope20x()
        problem = optimization.OptimizationProblem()
        problem.add_variable(lens, "radius", surface_number=1, min_val=10, max_val=100)
        input_data = {"optic": lens}
        problem.add_operand(
            operand_type="f2",
            target=90,
            weight=1.0,
            input_data=input_data,
        )
        optimizer = optimization.OptimizerGeneric(problem)
        optimizer.optimize(maxiter=10, disp=False, tol=1e-3)
        optimizer.undo()
        assert len(optimizer._x) == 0

    def test_fun_nan_rss(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            lens = UVReflectingMicroscope()
            # this will "break" the lens, resulting in NaN (for testing)
            lens.updater.set_radius(0.2, 3)
            problem = optimization.OptimizationProblem()
            input_data = {
                "optic": lens,
                "Hx": 0.0,
                "Hy": 0.1,
                "wavelength": 0.5,
                "num_rays": 100,
                "surface_number": -1,
            }
            problem.add_operand(
                operand_type="rms_spot_size",
                target=0.0,
                weight=1.0,
                input_data=input_data,
            )
            optimizer = optimization.OptimizerGeneric(problem)
            assert optimizer._fun(be.array([0.2])) == 1e10


class TestLeastSquares:
    def test_optimize(self):
        lens = Microscope20x()
        problem = optimization.OptimizationProblem()
        problem.add_variable(lens, "conic", surface_number=1, min_val=-1, max_val=1)
        input_data = {"optic": lens}
        problem.add_operand(
            operand_type="f2",
            target=90,
            weight=1.0,
            input_data=input_data,
        )
        optimizer = optimization.LeastSquares(problem)
        result = optimizer.optimize(maxiter=10, disp=False, tol=1e-3)
        assert result.success

    def test_no_bounds(self):
        lens = Microscope20x()
        problem = optimization.OptimizationProblem()
        problem.add_variable(lens, "conic", surface_number=1)
        input_data = {"optic": lens}
        problem.add_operand(
            operand_type="f2",
            target=90,
            weight=1.0,
            input_data=input_data,
        )
        optimizer = optimization.LeastSquares(problem)
        result = optimizer.optimize(maxiter=10, disp=False, tol=1e-3)
        assert result.success

    def test_verbose(self):
        lens = Microscope20x()
        problem = optimization.OptimizationProblem()
        problem.add_variable(
            lens,
            "radius",
            surface_number=1,
            min_val=-1000,
            max_val=None,
        )
        input_data = {"optic": lens}
        problem.add_operand(
            operand_type="f2",
            target=90,
            weight=1.0,
            input_data=input_data,
        )
        optimizer = optimization.LeastSquares(problem)
        result = optimizer.optimize(maxiter=100, disp=True, tol=1e-3)
        assert result.success

    def test_method_trf_with_bounds(self):
        lens = Microscope20x()
        problem = optimization.OptimizationProblem()
        min_b, max_b = 10, 100
        problem.add_variable(
            lens, "radius", surface_number=1, min_val=min_b, max_val=max_b
        )
        input_data = {"optic": lens}
        problem.add_operand(
            operand_type="f2",
            target=90,
            weight=1.0,
            input_data=input_data,
        )
        optimizer = optimization.LeastSquares(problem)
        result = optimizer.optimize(method_choice="trf", maxiter=10, tol=1e-3)
        assert result.success
        # Check if the optimized variable is within bounds (SciPy's TRF handles this)
        optimized_radius = lens.surfaces[1].geometry.radius
        assert min_b <= optimized_radius <= max_b

    def test_method_dogbox_with_bounds(self):
        lens = Microscope20x()
        problem = optimization.OptimizationProblem()
        min_b, max_b = 10, 100
        problem.add_variable(
            lens, "radius", surface_number=1, min_val=min_b, max_val=max_b
        )
        input_data = {"optic": lens}
        problem.add_operand(
            operand_type="f2",
            target=90,
            weight=1.0,
            input_data=input_data,
        )
        optimizer = optimization.LeastSquares(problem)
        result = optimizer.optimize(method_choice="dogbox", maxiter=10, tol=1e-3)
        assert result.success
        optimized_radius = lens.surfaces[1].geometry.radius
        assert min_b <= optimized_radius <= max_b

    def test_method_lm_with_bounds_warning(self, capsys):
        lens = Microscope20x()
        problem = optimization.OptimizationProblem()
        problem.add_variable(lens, "radius", surface_number=1, min_val=10, max_val=100)
        input_data = {"optic": lens}
        problem.add_operand(
            operand_type="f2",
            target=90,
            weight=1.0,
            input_data=input_data,
        )
        optimizer = optimization.LeastSquares(problem)
        with pytest.warns(UserWarning, match="does not support bounds") as record:
            optimizer.optimize(method_choice="lm", maxiter=5)
        # normcase: Windows may report the drive letter in either case
        assert any(
            os.path.normcase(w.filename) == os.path.normcase(__file__) for w in record
        )
        assert "does not support bounds" not in capsys.readouterr().out

    @staticmethod
    def _cooke_with_radius_bounds(min_val, max_val):
        lens = CookeTriplet()
        problem = optimization.OptimizationProblem()
        problem.add_variable(
            lens, "radius", surface_number=1, min_val=min_val, max_val=max_val
        )
        # two residuals for one variable, so 'lm' is not rejected for m < n
        for _ in range(2):
            problem.add_operand(
                operand_type="f2",
                target=80,
                weight=1.0,
                input_data={"optic": lens},
            )
        return lens, optimization.LeastSquares(problem)

    @pytest.mark.parametrize(
        "min_val, max_val", [(21.5, 22.5), (None, 22.5), (21.5, None)]
    )
    def test_default_method_respects_bounds(self, set_test_backend, min_val, max_val):
        lens, optimizer = self._cooke_with_radius_bounds(min_val, max_val)
        with pytest.warns(UserWarning, match="Switching to 'trf' method"):
            result = optimizer.optimize()
        assert result.success
        radius = float(be.to_numpy(lens.surfaces[1].geometry.radius))
        if min_val is not None:
            assert radius >= min_val - 1e-6
        if max_val is not None:
            assert radius <= max_val + 1e-6

    def test_default_method_without_bounds_stays_lm(
        self, set_test_backend, monkeypatch
    ):
        _, optimizer = self._cooke_with_radius_bounds(None, None)
        methods = []
        solve = scipy_least_squares.optimize.least_squares

        def spy(*args, **kwargs):
            methods.append(kwargs["method"])
            return solve(*args, **kwargs)

        monkeypatch.setattr(scipy_least_squares.optimize, "least_squares", spy)
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            optimizer.optimize()
        assert methods == ["lm"]
        assert not any("trf" in str(w.message) for w in record)

    def test_lm_too_few_residuals_warning(self, capsys):
        lens = Microscope20x()
        problem = optimization.OptimizationProblem()
        problem.add_variable(lens, "radius", surface_number=1)
        problem.add_variable(lens, "radius", surface_number=2)
        problem.add_operand(
            operand_type="f2",
            target=90,
            weight=1.0,
            input_data={"optic": lens},
        )
        optimizer = optimization.LeastSquares(problem)
        with pytest.warns(UserWarning, match="Switching to 'trf' method"):
            optimizer.optimize(method_choice="lm", maxiter=5)
        assert "Switching to 'trf'" not in capsys.readouterr().out

    def test_unknown_method_choice_warning(self, capsys):
        lens = Microscope20x()
        problem = optimization.OptimizationProblem()
        problem.add_variable(lens, "radius", surface_number=1)  # No bounds needed
        input_data = {"optic": lens}
        problem.add_operand(
            operand_type="f2",
            target=90,
            weight=1.0,
            input_data=input_data,
        )
        optimizer = optimization.LeastSquares(problem)
        with pytest.warns(
            UserWarning,
            match="Unknown method_choice 'unknown_method'. Defaulting to 'trf'",
        ):
            optimizer.optimize(method_choice="unknown_method", maxiter=5)
        assert "Unknown method_choice" not in capsys.readouterr().out

    @pytest.mark.parametrize("x_scale", [None, "jac", 2.0, [2.0]])
    def test_x_scale_forwarding(self, monkeypatch, x_scale):
        lens = Microscope20x()
        problem = optimization.OptimizationProblem()
        problem.add_variable(lens, "conic", surface_number=1)
        problem.add_operand(
            operand_type="f2",
            target=90,
            weight=1.0,
            input_data={"optic": lens},
        )
        least_squares_module = importlib.import_module(
            "optiland.optimization.optimizer.scipy.least_squares"
        )
        scipy_least_squares = least_squares_module.optimize.least_squares
        captured_kwargs = {}

        def spy_least_squares(*args, **kwargs):
            captured_kwargs.update(kwargs)
            return scipy_least_squares(*args, **kwargs)

        monkeypatch.setattr(
            least_squares_module.optimize,
            "least_squares",
            spy_least_squares,
        )

        optimizer = optimization.LeastSquares(problem)
        optimize_kwargs = {} if x_scale is None else {"x_scale": x_scale}
        result = optimizer.optimize(method_choice="trf", maxiter=10, **optimize_kwargs)

        assert result.success
        if x_scale is None:
            assert "x_scale" not in captured_kwargs
        else:
            assert captured_kwargs["x_scale"] == x_scale


class MockOperandNaN:
    def __init__(self, target=0, weight=1):
        self.target = target
        self.weight = weight
        self.operand_type = "mock_nan"
        self.input_data = {}

    def fun(self):
        return be.nan

    def delta(self):
        return be.nan

    def value(self):  # Add a value method
        return be.nan


class MockOperandException:
    def __init__(self, target=0, weight=1):
        self.target = target
        self.weight = weight
        self.operand_type = "mock_exception"
        self.input_data = {}

    def fun(self):
        raise RuntimeError("Test Exception from mock operand")

    def delta(self):
        raise RuntimeError("Test Exception from mock operand")

    def value(self):
        raise RuntimeError("Test Exception from mock operand")


class TestLeastSquaresErrorHandling:
    def test_nan_residual_handling(self):
        lens = Microscope20x()
        problem = optimization.OptimizationProblem()
        # Add a dummy variable, its properties don't matter much here
        problem.add_variable(lens, "radius", surface_number=1, min_val=10, max_val=100)

        mock_op = MockOperandNaN()
        problem.initial_value = (
            1.0  # Set to non-zero to prevent sum_squared in OptimizerGeneric init
        )
        problem.operands.operands.append(mock_op)  # Manually add mock operand

        optimizer = optimization.LeastSquares(problem)
        result = optimizer.optimize(maxiter=5)

        # Non-finite rows get the scale-aware penalty 10 * max(F_last, 1) / sqrt(m).
        # No evaluation is ever finite, so F_last = 0 and the single residual is
        # 10; cost = 0.5 * sum(residuals**2) = 50.
        assert be.isclose(result.cost, 0.5 * 10.0**2)
        # Check that optimization completed without crashing (status might vary)
        assert result.status is not None  # General check for completion

    def test_exception_in_residual_handling(self):
        lens = Microscope20x()
        problem = optimization.OptimizationProblem()
        problem.add_variable(lens, "radius", surface_number=1, min_val=10, max_val=100)

        mock_op = MockOperandException()
        problem.initial_value = (
            1.0  # Set to non-zero to prevent sum_squared in OptimizerGeneric init
        )
        problem.operands.operands.append(mock_op)

        optimizer = optimization.LeastSquares(problem)
        result = optimizer.optimize(maxiter=5)
        # A failed evaluation yields a full penalty vector: 10 / sqrt(1) per row
        assert be.isclose(result.cost, 0.5 * 10.0**2)
        assert result.status is not None

    def test_optimize_no_operands(self):
        lens = Microscope20x()
        problem = optimization.OptimizationProblem()
        problem.add_variable(lens, "radius", surface_number=1, min_val=10, max_val=100)
        # No operands are added
        problem.add_operand(
            operand_type="f2",
            target=lens.paraxial.f2(),
            weight=0.0,
            input_data={"optic": lens},
        )
        optimizer = optimization.LeastSquares(problem)
        problem.clear_operands()
        result = optimizer.optimize(maxiter=5)

        assert result.success  # Or a similar status indicating valid completion
        assert be.isclose(result.cost, 0.0)
        assert len(result.fun) == 0


class TestDualAnnealing:
    def test_optimize(self):
        lens = Microscope20x()
        problem = optimization.OptimizationProblem()
        problem.add_variable(
            lens,
            "thickness",
            surface_number=1,
            min_val=10,
            max_val=100,
        )
        input_data = {"optic": lens}
        problem.add_operand(
            operand_type="f2",
            target=95,
            weight=1.0,
            input_data=input_data,
        )
        optimizer = optimization.DualAnnealing(problem)
        result = optimizer.optimize(maxiter=10, disp=False)
        assert result.success

    def test_raise_error_no_bounds(self):
        lens = Microscope20x()
        problem = optimization.OptimizationProblem()
        problem.add_variable(lens, "thickness", surface_number=1)
        input_data = {"optic": lens}
        problem.add_operand(
            operand_type="f2",
            target=95,
            weight=1.0,
            input_data=input_data,
        )
        optimizer = optimization.DualAnnealing(problem)
        with pytest.raises(ValueError):
            optimizer.optimize(maxiter=10, disp=False)


class TestDifferentialEvolution:
    def test_optimize(self):
        lens = Microscope20x()
        problem = optimization.OptimizationProblem()
        problem.add_variable(
            lens,
            "index",
            surface_number=1,
            min_val=1.2,
            max_val=1.8,
            wavelength=0.5,
        )
        input_data = {"optic": lens}
        problem.add_operand(
            operand_type="f2",
            target=90,
            weight=1.0,
            input_data=input_data,
        )
        optimizer = optimization.DifferentialEvolution(problem)
        result = optimizer.optimize(maxiter=10, disp=False, workers=1)
        assert result.success

    def test_raise_error_no_bounds(self):
        lens = Microscope20x()
        problem = optimization.OptimizationProblem()
        problem.add_variable(lens, "index", surface_number=1, wavelength=0.5)
        input_data = {"optic": lens}
        problem.add_operand(
            operand_type="f2",
            target=95,
            weight=1.0,
            input_data=input_data,
        )
        optimizer = optimization.DifferentialEvolution(problem)
        with pytest.raises(ValueError):
            optimizer.optimize(maxiter=10, disp=False)

    def test_workers(self):
        lens = Microscope20x()
        problem = optimization.OptimizationProblem()
        problem.add_variable(
            lens,
            "index",
            surface_number=1,
            min_val=1.2,
            max_val=1.8,
            wavelength=0.5,
        )
        input_data = {"optic": lens}
        problem.add_operand(
            operand_type="f2",
            target=90,
            weight=1.0,
            input_data=input_data,
        )
        optimizer = optimization.DifferentialEvolution(problem)
        result = optimizer.optimize(maxiter=10, disp=False, workers=1)
        assert result.success


class TestSHGO:
    def test_optimize(self):
        lens = Microscope20x()
        problem = optimization.OptimizationProblem()
        problem.add_variable(lens, "radius", surface_number=1, min_val=10, max_val=100)
        input_data = {"optic": lens}
        problem.add_operand(
            operand_type="f2",
            target=90,
            weight=1.0,
            input_data=input_data,
        )
        optimizer = optimization.SHGO(problem)
        result = optimizer.optimize(n=3, workers=1)
        assert result.success

    def test_raise_error_no_bounds(self):
        lens = Microscope20x()
        problem = optimization.OptimizationProblem()
        problem.add_variable(lens, "radius", surface_number=1)
        input_data = {"optic": lens}
        problem.add_operand(
            operand_type="f2",
            target=90,
            weight=1.0,
            input_data=input_data,
        )
        optimizer = optimization.SHGO(problem)
        with pytest.raises(ValueError):
            optimizer.optimize()


class TestBasinHopping:
    def test_optimize(self):
        lens = Microscope20x()
        problem = optimization.OptimizationProblem()
        problem.add_variable(lens, "radius", surface_number=1)
        input_data = {"optic": lens}
        problem.add_operand(
            operand_type="f2",
            target=90,
            weight=1.0,
            input_data=input_data,
        )
        optimizer = optimization.BasinHopping(problem)
        result = optimizer.optimize(niter=10)
        assert result.fun < problem.initial_value

    def test_raise_error_with_bounds(self):
        lens = Microscope20x()
        problem = optimization.OptimizationProblem()
        problem.add_variable(lens, "radius", surface_number=1, min_val=10, max_val=100)
        input_data = {"optic": lens}
        problem.add_operand(
            operand_type="f2",
            target=90,
            weight=1.0,
            input_data=input_data,
        )
        optimizer = optimization.BasinHopping(problem)
        with pytest.raises(ValueError):
            optimizer.optimize(niter=10)


class TestGlassExpert:
    def test_optimize(self):
        lens = CookeTriplet()
        problem = optimization.OptimizationProblem()
        problem.add_variable(
            lens,
            "thickness",
            surface_number=1,
            min_val=10,
            max_val=100,
        )
        problem.add_variable(
            lens,
            "material",
            surface_number=1,
            glass_selection=["N-BK7", "N-SSK2", "N-SK2", "N-SK16"],
        )
        input_data = {"optic": lens}
        problem.add_operand(
            operand_type="f2",
            target=95,
            weight=1.0,
            input_data=input_data,
        )
        optimizer = glass_expert.GlassExpert(problem)
        result = optimizer.run(
            num_neighbours=2,
            maxiter=8,
            disp=False,
            verbose=False,
        )
        assert result.success

    def test_optimize_fail_num_neighbours(self):
        lens = CookeTriplet()
        problem = optimization.OptimizationProblem()
        problem.add_variable(
            lens,
            "thickness",
            surface_number=1,
            min_val=10,
            max_val=100,
        )
        problem.add_variable(
            lens,
            "material",
            surface_number=1,
            glass_selection=["N-BK7"],
        )
        input_data = {"optic": lens}
        problem.add_operand(
            operand_type="f2",
            target=95,
            weight=1.0,
            input_data=input_data,
        )
        optimizer = glass_expert.GlassExpert(problem)
        # Since there is a single glass in glass_selection
        # and num_neighbours=2, this should raise:
        # AssertionError: "Cannot keep more glasses
        # than available in the input dictionary".
        with pytest.raises(AssertionError):
            result = optimizer.run(
                num_neighbours=2,
                maxiter=8,
                disp=False,
                verbose=False,
            )
            assert result.success

    @staticmethod
    def _glass_problem():
        """Returns a Cooke triplet problem with a thickness and a glass."""
        lens = CookeTriplet()
        problem = optimization.OptimizationProblem()
        problem.add_variable(lens, "thickness", surface_number=2)
        problem.add_variable(
            lens, "material", surface_number=1, glass_selection=["N-SK16", "N-BK7"]
        )
        problem.add_operand(
            operand_type="f2", target=52, weight=1, input_data={"optic": lens}
        )
        return lens, problem

    def test_run_keeps_the_variables_of_the_problem(self, set_test_backend):
        """The problem must stay usable after a run."""
        lens, problem = self._glass_problem()
        manager, before = problem.variables, list(problem.variables)

        optimizer = glass_expert.GlassExpert(problem)
        optimizer.run(num_neighbours=2, maxiter=5, disp=False, verbose=False)

        assert problem.variables is manager
        assert list(problem.variables) == before
        problem.add_variable(lens, "radius", surface_number=1)
        assert len(problem.variables) == 3

    def test_failed_run_keeps_the_variables_of_the_problem(self, set_test_backend):
        """An error during a run must not drop the glass variables."""
        _, problem = self._glass_problem()
        manager = problem.variables

        optimizer = glass_expert.GlassExpert(problem)
        with pytest.raises(AssertionError):  # more neighbours than glasses
            optimizer.run(num_neighbours=3, maxiter=5, disp=False, verbose=False)

        assert problem.variables is manager
        assert len(problem.variables) == 2

    def test_run_optimizes_the_continuous_variables(self, set_test_backend):
        """The lens dimensions must change on both backends."""
        lens, problem = self._glass_problem()

        optimizer = glass_expert.GlassExpert(problem)
        result = optimizer.run(num_neighbours=2, maxiter=30, disp=False, verbose=False)

        assert len(result.x) == 1
        assert_allclose(lens.paraxial.f2(), 52.0, atol=0.05)

    def test_vprint_verbose_true(self, capsys):
        """vprint should print when verbose=True."""
        problem = optimization.OptimizationProblem()
        problem.add_operand(
            operand_type="f2",
            target=0,
            weight=0,
            input_data={"optic": CookeTriplet()},
        )
        optimizer = glass_expert.GlassExpert(problem)
        optimizer.vprint("Hello World")

        # Capture stdout
        captured = capsys.readouterr()
        assert "Hello World" in captured.out

    def test_vprint_verbose_false(self, capsys):
        """vprint should not print when verbose=False."""
        problem = optimization.OptimizationProblem()
        problem.add_operand(
            operand_type="f2",
            target=0,
            weight=0,
            input_data={"optic": CookeTriplet()},
        )
        optimizer = glass_expert.GlassExpert(problem)
        optimizer.verbose = False
        optimizer.vprint("This should not appear")

        # Capture stdout
        captured = capsys.readouterr()
        print("captured.out =", captured.out)
        assert captured.out == ""  # Nothing should be printed


class TestOptimizerWithBounds:
    def test_optimize_with_reciprocal_scaler_and_min_bounds(self):
        from optiland.optimization.scaling.reciprocal import ReciprocalScaler

        lens = Microscope20x()
        problem = optimization.OptimizationProblem()
        min_b = 500.0
        problem.add_variable(
            lens, "radius", surface_number=1, scaler=ReciprocalScaler(), min_val=min_b
        )
        input_data = {"optic": lens}
        problem.add_operand(
            operand_type="f2",
            target=90,
            weight=1.0,
            input_data=input_data,
        )
        optimizer = optimization.OptimizerGeneric(problem)
        result = optimizer.optimize(maxiter=10, disp=False, tol=1e-3)
        assert result.success
        optimized_radius = lens.surfaces[1].geometry.radius
        assert optimized_radius >= min_b

    def test_optimize_with_reciprocal_scaler_and_max_bounds(self):
        from optiland.optimization.scaling.reciprocal import ReciprocalScaler

        lens = Microscope20x()
        lens.updater.set_radius(-1000, 1)
        problem = optimization.OptimizationProblem()
        max_b = -500.0
        problem.add_variable(
            lens, "radius", surface_number=1, scaler=ReciprocalScaler(), max_val=max_b
        )
        input_data = {"optic": lens}
        problem.add_operand(
            operand_type="f2",
            target=90,
            weight=1.0,
            input_data=input_data,
        )
        optimizer = optimization.OptimizerGeneric(problem)
        result = optimizer.optimize(maxiter=10, disp=False, tol=1e-3)
        assert result.success
        optimized_radius = lens.surfaces[1].geometry.radius
        assert optimized_radius <= max_b

    def test_optimize_with_reciprocal_scaler_and_crossing_bounds(self):
        from optiland.optimization.scaling.reciprocal import ReciprocalScaler

        lens = Microscope20x()
        problem = optimization.OptimizationProblem()
        problem.add_variable(
            lens,
            "radius",
            surface_number=1,
            scaler=ReciprocalScaler(),
            min_val=-100,
            max_val=100,
        )
        with pytest.raises(ValueError):
            _ = problem.variables[0].bounds
