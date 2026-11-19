"""Excel export of an FTIR calibration."""
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
from openpyxl.styles import Font, PatternFill


def export_excel(path, fit):
    """Write measured and predicted conversion, model parameters and fit settings."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    measurements = []
    settings = []
    for case, simulation in zip(fit.cases, fit.simulations):
        data = case.data
        prediction = simulation.observed_conversion
        table = pd.DataFrame({
            "case": data.name,
            "time_s": data.times_s,
            "observed_percent": 100 * data.conversion,
            "predicted_percent": 100 * prediction,
            "residual_percentage_points": 100 * (prediction - data.conversion),
        })
        if data.sigma_conversion is not None:
            table["sd_percentage_points"] = 100 * data.sigma_conversion
        measurements.append(table)
        settings.extend([(data.name, "data_file", Path(data.source).name),
                         (data.name, "data_sha256", data.source_sha256)])
        settings.extend((data.name, k, v) for k, v in data.columns.items())
        settings.extend((data.name, k, v) for k, v in asdict(case.experiment).items())
    for group, config in (("solver", fit.solver), ("optimizer", fit.optimizer)):
        settings.extend((group, k, v) for k, v in asdict(config).items())

    def cell(value):
        return json.dumps(value) if isinstance(value, (dict, tuple, list)) else value

    rows = [(group, key, cell(value)) for group, key, value in settings]
    scores = [(key, cell(value)) for key, value in fit.scores.items()]
    tables = {
        "Measurements": pd.concat(measurements, ignore_index=True),
        "Parameters": fit.parameter_table(),
        "Fit statistics": pd.DataFrame(scores, columns=["metric", "value"]),
        "Settings": pd.DataFrame(rows, columns=["group", "setting", "value"]),
    }
    with NamedTemporaryFile(dir=path.parent, suffix=".xlsx", delete=False) as temporary:
        staged = Path(temporary.name)
    try:
        with pd.ExcelWriter(staged, engine="openpyxl") as workbook:
            for name, table in tables.items():
                table.to_excel(workbook, sheet_name=name, index=False)
                sheet = workbook.sheets[name]
                sheet.freeze_panes = "B2"
                sheet.auto_filter.ref = sheet.dimensions
                for cells in sheet.columns:
                    header = cells[0]
                    header.font = Font(color="FFFFFF", bold=True)
                    header.fill = PatternFill("solid", fgColor="243C59")
                    width = max(len(str(c.value)) for c in cells if c.value is not None)
                    sheet.column_dimensions[header.column_letter].width = min(width + 3, 72)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)
    return path
