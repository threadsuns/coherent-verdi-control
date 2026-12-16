"""Fit HWP sweeps from calibrate_hwp.py and write the per-setpoint calibration.

    python fit_hwp_calibration.py "calibration_data/hwp_sweep_[0-9]W_*.csv"

Uses the fraction_of_setpoint column (enclosure-side power / laser setpoint), so
T is referenced to the setpoint the GUI knows. Model:
    T(theta; setpoint) = A(setpoint) * sin^2(2(theta - theta0)) + B(setpoint)
1. theta0: one value, from a free fit of all runs together.
2. A, B: fitted per setpoint with theta0 held fixed (runs at the same setpoint
   are fitted together). The GUI interpolates A and B between setpoints.
The HWP+PBS-only "transmission" column (vs --input-power-w) and the input/setpoint
fractions are printed and kept in the metadata for reference only: the input
readings were operator-averaged, so they are approximate.

Writes:
    hwp_calibration.json      per-setpoint calibration; hardware_gui.py loads it
    hwp_calibration_fit.html  measured points, per-setpoint curves and residuals
Review both before relying on the GUI's calculated angles.
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections.abc import Sequence
from glob import glob
from pathlib import Path
from typing import Any

from coherent_verdi.hwp_calibration import (
    HwpCalibration,
    HwpPowerCalibration,
    SetpointFit,
    fit,
    fit_fixed_offset,
)


def read_run(path: Path) -> dict[str, Any]:
    header: dict[str, str] = {}
    with path.open(encoding="utf-8") as f:
        lines = []
        for line in f:
            if line.startswith("#"):
                key, _, value = line[1:].partition(":")
                header[key.strip()] = value.strip()
            else:
                lines.append(line)
        rows = list(csv.DictReader(lines))
    return {"path": path, "header": header, "rows": rows}


def points(
    run: dict[str, Any], column: str, include_unstable: bool
) -> tuple[list[float], list[float]]:
    angles, ts = [], []
    for row in run["rows"]:
        if not row.get(column):
            continue
        if not include_unstable and row.get("meter_stable") == "False":
            continue
        angles.append(float(row["angle_meas_deg"]))
        ts.append(float(row[column]))
    return angles, ts


def describe(cal: HwpCalibration) -> str:
    m = cal.metadata
    return (
        f"A={cal.amplitude:.4f}  B={cal.leakage:.5f}  max={cal.max_transmission:6.2%}  "
        f"theta0={cal.offset_deg:7.3f}°  rms={m['rms_residual']:.5f}  n={m['points']}"
    )


def write_plot(
    path: Path,
    runs: list[tuple[float, str, list[float], list[float]]],
    model: HwpPowerCalibration,
) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.7, 0.3],
        subplot_titles=(
            "Fraction of setpoint vs stage angle",
            "Residual (measured - fit at that setpoint)",
        ),
    )
    lo = min(min(a) for _, _, a, _ in runs)
    hi = max(max(a) for _, _, a, _ in runs)
    grid = [lo + i * 0.25 for i in range(int((hi - lo) / 0.25) + 1)]
    for setpoint, label, angles, ts in runs:
        cal = model.at_setpoint(setpoint)
        fig.add_trace(go.Scatter(x=angles, y=ts, mode="markers", name=label,
                                 marker={"size": 4}), row=1, col=1)
        fig.add_trace(go.Scatter(x=grid, y=[cal.transmission(g) for g in grid], mode="lines",
                                 name=f"fit {setpoint:g} W", line={"width": 1}), row=1, col=1)
        residuals = [t - cal.transmission(a) for a, t in zip(angles, ts)]
        fig.add_trace(go.Scatter(x=angles, y=residuals, mode="markers", name=f"{label} residual",
                                 marker={"size": 3}, showlegend=False), row=2, col=1)
    fig.update_yaxes(title_text="P_enclosure / setpoint", tickformat=".0%", row=1, col=1)
    fig.update_yaxes(title_text="ΔT", row=2, col=1)
    fig.update_xaxes(title_text="Stage angle (deg)", row=2, col=1)
    fig.update_layout(title=f"HWP calibration: theta0 = {model.offset_deg:.3f}°", height=800)
    fig.write_html(path)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("csv", nargs="+", help="sweep CSVs from calibrate_hwp.py (wildcards OK)")
    p.add_argument("--out", type=Path, default=Path("hwp_calibration.json"))
    p.add_argument("--plot", type=Path, default=Path("hwp_calibration_fit.html"))
    p.add_argument("--include-unstable", action="store_true",
                   help="keep points whose meter reading never settled")
    args = p.parse_args(argv)
    # PowerShell and cmd pass wildcards through unexpanded, so expand them here.
    paths: list[Path] = []
    for pattern in args.csv:
        matches = sorted(glob(pattern)) if any(c in pattern for c in "*?[") else [pattern]
        if not matches:
            p.error(f"no files match {pattern}")
        paths += [Path(m) for m in matches if Path(m) not in paths]

    # Group usable runs by laser setpoint.
    by_setpoint: dict[float, list[tuple[str, list[float], list[float]]]] = {}
    hwp_only: dict[float, HwpCalibration] = {}
    input_fraction: dict[str, float] = {}
    for path in paths:
        run = read_run(path)
        angles, ts = points(run, "fraction_of_setpoint", args.include_unstable)
        try:
            setpoint = float(run["header"]["laser_setpoint_w"])
        except (KeyError, ValueError):
            setpoint = None
        if setpoint is None or len(ts) < 4:
            print(f"SKIP {path.name}: needs the laser setpoint and >= 4 meter points")
            continue
        by_setpoint.setdefault(setpoint, []).append((path.name, angles, ts))
        h_angles, h_ts = points(run, "transmission", args.include_unstable)
        if len(h_ts) >= 4:
            hwp_only[setpoint] = fit(h_angles, h_ts)
        fraction = run["header"].get("input_fraction_of_setpoint", "None")
        if fraction != "None":
            input_fraction[f"{setpoint:g}"] = float(fraction)
    if not by_setpoint:
        print("No usable runs.")
        return 1

    # 1. Shared theta0 from all runs together.
    all_angles = [a for runs in by_setpoint.values() for _, angles, _ in runs for a in angles]
    all_ts = [t for runs in by_setpoint.values() for _, _, ts in runs for t in ts]
    combined = fit(all_angles, all_ts)
    offset = combined.offset_deg
    print(f"Shared theta0 (all runs): {offset:.3f}°")

    # 2. A, B per setpoint at that theta0.
    fits: list[SetpointFit] = []
    plot_runs: list[tuple[float, str, list[float], list[float]]] = []
    print(f"\n{'setpoint':>9}  {'max % out':>9}  {'A':>7}  {'B':>8}  {'rms':>8}  "
          f"{'free theta0':>11}  {'HWP+PBS only max':>16}  {'input/setpoint':>14}")
    for setpoint in sorted(by_setpoint):
        runs = by_setpoint[setpoint]
        angles = [a for _, aa, _ in runs for a in aa]
        ts = [t for _, _, tt in runs for t in tt]
        fixed = fit_fixed_offset(angles, ts, offset)
        free = fit(angles, ts)
        fits.append(
            SetpointFit(
                setpoint_w=setpoint,
                amplitude=fixed.amplitude,
                leakage=fixed.leakage,
                metadata=fixed.metadata | {"runs": [name for name, _, _ in runs],
                                           "free_fit_offset_deg": free.offset_deg},
            )
        )
        plot_runs += [(setpoint, f"{setpoint:g} W ({name})", aa, tt) for name, aa, tt in runs]
        hwp = hwp_only.get(setpoint)
        frac = input_fraction.get(f"{setpoint:g}")
        print(
            f"{setpoint:>8g}W  {fixed.max_transmission:>9.2%}  {fixed.amplitude:>7.4f}  "
            f"{fixed.leakage:>8.5f}  {fixed.metadata['rms_residual']:>8.5f}  "
            f"{free.offset_deg:>10.3f}°  "
            f"{(f'{hwp.max_transmission:.2%}' if hwp else '-'):>16}  "
            f"{(f'{frac:.2%}' if frac is not None else '-'):>14}"
        )

    model = HwpPowerCalibration(
        offset_deg=offset,
        setpoints=tuple(fits),
        metadata={
            "reference": "laser setpoint (enclosure-side W = setpoint x T)",
            "runs": [str(p) for p in paths],
            "combined_free_fit": {
                "amplitude": combined.amplitude,
                "leakage": combined.leakage,
                "offset_deg": combined.offset_deg,
                "rms_residual": combined.metadata["rms_residual"],
            },
            "hwp_pbs_only_max_by_setpoint_w (approximate)": {
                f"{sp:g}": c.max_transmission for sp, c in hwp_only.items()
            },
            "input_fraction_of_setpoint_by_setpoint_w (approximate)": input_fraction,
        },
    )
    model.save(args.out)
    env = model.envelope()
    print(f"\nInterlock envelope (largest A, B): max {env.max_transmission:.2%} of setpoint")
    print(f"Wrote {args.out}")
    try:
        write_plot(args.plot, plot_runs, model)
        print(f"Wrote {args.plot}")
    except ImportError:
        print("plotly not installed; skipped the plot.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
