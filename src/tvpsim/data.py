"""Explicit, replaceable FTIR input; no automatic percent/fraction guessing."""
from dataclasses import dataclass, field
from pathlib import Path
from importlib.resources import files
import hashlib
import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FTIRData:
    times_s: np.ndarray
    conversion: np.ndarray
    name: str = "FTIR"
    sigma_conversion: np.ndarray | None = None
    source: str = "in-memory"
    source_sha256: str | None = None
    columns: dict = field(default_factory=dict)

    def __post_init__(self):
        t, x = np.asarray(self.times_s, float), np.asarray(self.conversion, float)
        if t.ndim != 1 or x.shape != t.shape or len(t) < 2:
            raise ValueError("FTIR time and conversion must be equal-length 1D arrays (>= 2 points)")
        if not np.all(np.isfinite(t)) or not np.all(np.isfinite(x)) or np.any(t < 0) or np.any(np.diff(t) <= 0):
            raise ValueError("FTIR rows need finite values and strictly increasing nonnegative times")
        # Experimental noise is retained, including small negative conversion values.
        if np.any(x < -0.1) or np.any(x > 1.1):
            raise ValueError("Conversion outside [-0.1, 1.1]: check conversion_unit explicitly")
        object.__setattr__(self, "times_s", t.copy())
        object.__setattr__(self, "conversion", x.copy())
        if self.sigma_conversion is not None:
            s = np.asarray(self.sigma_conversion, float)
            if s.shape != t.shape or not np.all(np.isfinite(s)) or np.any(s <= 0):
                raise ValueError("Uncertainties must be finite, positive and match each observation")
            object.__setattr__(self, "sigma_conversion", s.copy())

    def subset(self, mask, name=None):
        return FTIRData(self.times_s[mask], self.conversion[mask], name or self.name,
                        None if self.sigma_conversion is None else self.sigma_conversion[mask],
                        self.source, self.source_sha256, self.columns.copy())


def bundled_data_path():
    return Path(str(files("tvpsim").joinpath("resources/Conversion_Data.xlsx")))


def load_ftir(path=None, *, time_column=0, conversion_column=1,
              time_unit="s", conversion_unit="percent", sheet_name=0,
              sigma_column=None, name=None):
    path = bundled_data_path() if path is None else Path(path)
    table = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_excel(path, sheet_name=sheet_name)
    def col(key):
        return table.iloc[:, key] if isinstance(key, int) else table[key]
    selected = pd.DataFrame({"t": col(time_column), "x": col(conversion_column)})
    if sigma_column is not None:
        selected["sigma"] = col(sigma_column)
    selected = selected.dropna(how="all").apply(pd.to_numeric, errors="coerce")
    if selected.isna().any().any():
        raise ValueError("The selected FTIR columns contain missing or nonnumeric values")
    if time_unit not in {"s", "min"} or conversion_unit not in {"fraction", "percent"}:
        raise ValueError("Specify time_unit='s'/'min' and conversion_unit='fraction'/'percent'")
    t_factor, x_factor = (60 if time_unit == "min" else 1), (0.01 if conversion_unit == "percent" else 1)
    return FTIRData(selected.t.to_numpy() * t_factor, selected.x.to_numpy() * x_factor,
                    name or path.stem, selected.sigma.to_numpy() * x_factor if sigma_column is not None else None,
                    str(path), hashlib.sha256(path.read_bytes()).hexdigest(),
                    {"sheet": None if path.suffix.lower() == ".csv" else sheet_name,
                     "time_column": time_column, "conversion_column": conversion_column,
                     "sigma_column": sigma_column, "time_unit": time_unit,
                     "conversion_unit": conversion_unit})
