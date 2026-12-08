"""Launch the pinned PyRoki service with the Step 5 fixture's residual order."""

import inspect
from textwrap import dedent


def main():
    from capx.serving.launch_pyroki_server import main as serve
    from jaxls._py310 import _problem

    # This pinned jaxls release sorts groups by a string containing function
    # addresses. Row order changes floating-point roundoff across processes.
    # Match the order in the original solve_ik / solve_ik_vel_cost logs.
    def residual_order(cost):
        if cost.kind == "constraint_leq_zero":
            return 0
        return {"_pose_cost_analytical_jac": 1, "limit_velocity_cost": 2,
                "limit_residual": 3}[cost._get_name()]

    method = _problem.LeastSquaresProblem.analyze
    source = dedent(inspect.getsource(method))
    original = "sorted(costs_from_group.keys(), key=_sort_key)"
    if source.count(original) != 1:
        raise RuntimeError("Unexpected jaxls version for saved checkpoint")
    stable = "sorted(costs_from_group, key=lambda group: residual_order(costs_from_group[group][0]))"
    namespace = dict(method.__globals__, residual_order=residual_order)
    exec(source.replace(original, stable), namespace)
    _problem.LeastSquaresProblem.analyze = namespace["analyze"]
    serve()


if __name__ == "__main__":
    main()
