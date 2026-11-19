"""Console summaries of calibration inputs and results."""
from dataclasses import asdict

import pandas as pd

from .parameters import UNITS


def print_table(table, columns=None):
    """Print a DataFrame without its row index."""
    if columns is not None:
        table = table.loc[:, columns]
    print(table.to_string(index=False, na_rep="—", float_format=lambda x: f"{x:.6g}"))


def print_parameter_choices(material, parameters, *, show_fixed=True):
    rows = [
        {
            "Parameter": p.name,
            "Initial": getattr(material, p.name) if p.initial is None else p.initial,
            "Lower": p.lower,
            "Upper": p.upper,
            "Units": UNITS.get(p.name, "dimensionless"),
        }
        for p in parameters
    ]
    print("\nFitted parameters and bounds")
    print_table(pd.DataFrame(rows))
    if show_fixed:
        names = {p.name for p in parameters}
        fixed = [
            {"Parameter": name, "Value": value, "Units": UNITS.get(name, "dimensionless")}
            for name, value in asdict(material).items() if name not in names
        ]
        if fixed:
            print("\nFixed material inputs")
            print_table(pd.DataFrame(fixed))


def print_fit_summary(fit, *, show_fixed=False):
    table = fit.parameter_table()
    names = [p.name for p in fit.parameters]
    free = table.set_index("parameter").loc[names].reset_index()
    converged = fit.scores.get("selected_start_successful", fit.scores["all_starts_successful"])
    print(f"\n{fit.stage} — {'converged' if converged else 'stopped before convergence'}")
    print(f"RMSE: {fit.scores['rmse_percentage_points']:.4f} percentage points")
    print(f"Maximum absolute residual: {fit.scores['max_error_percentage_points']:.4f} percentage points")
    print(f"Elapsed time: {fit.elapsed_s:.1f} s")
    print_table(free, ["parameter", "value", "lower", "upper", "units"])
    if show_fixed:
        print("\nFixed material inputs")
        print_table(table.loc[~table.parameter.isin(names)], ["parameter", "value", "units"])
