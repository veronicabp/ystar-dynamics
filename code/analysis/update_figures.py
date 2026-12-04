"""Draw the two real-time housing-yield figures from the research exports."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from matplotlib import dates as mdates
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator


FORWARD_RATE = "uk10y15_real"
ACCENT = "#07b3a4"
STYLE = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 12,
    "mathtext.fontset": "stix",
    "axes.spines.top": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.grid.axis": "y",
    "grid.color": "#e5e5e5",
    "grid.linewidth": 0.6,
    "legend.frameon": False,
}


def by_month(frame, path):
    dates = pd.to_datetime(frame[["year", "month"]].assign(day=1))
    if dates.isna().any() or dates.duplicated().any():
        raise ValueError(f"Expected one valid observation per month in {path}")
    return frame.set_index(pd.DatetimeIndex(dates, name="month")).sort_index()


def load_series(clean_dir, rates_file):
    monthly_path = clean_dir / "ystar_monthly_estimates.dta"
    monthly_columns = {"ystar_monthly": "ystar", "lb_monthly": "lb", "ub_monthly": "ub"}
    monthly = pd.read_stata(monthly_path, columns=["year", "month", *monthly_columns])
    monthly = by_month(monthly.rename(columns=monthly_columns).dropna(subset=["ystar"]), monthly_path)

    timeline_path = clean_dir / "ystar_estimates.dta"
    timeline = pd.read_stata(timeline_path, columns=["date", "freq", "ystar", "lb", "ub"])
    timeline = timeline.dropna(subset=["ystar"])
    if monthly.empty or timeline.empty:
        raise ValueError(f"Expected estimates in both time-series exports under {clean_dir}")

    # January is encoded as the year, with (month - 1) / 12 added for later months.
    months = (timeline["date"] * 12).round().astype(int)
    timeline = by_month(timeline.assign(year=months // 12, month=months % 12 + 1), timeline_path)
    recent = timeline.loc[timeline["freq"] == "monthly", "ystar"]
    if not recent.empty:
        expected = monthly.loc[recent.index[0]:, "ystar"]
        if not recent.index.equals(expected.index) or not np.allclose(recent, expected):
            raise ValueError("The monthly observations in the two research exports disagree")

    rates = pd.read_stata(rates_file, columns=["year", "month", FORWARD_RATE])
    rates = by_month(rates.loc[np.isfinite(rates[FORWARD_RATE])], rates_file)[FORWARD_RATE]
    comparison = monthly.join(rates)
    last_shared_month = comparison[FORWARD_RATE].last_valid_index()
    if last_shared_month is None:
        raise ValueError(f"No months overlap between the housing yield and the forward rates in {rates_file}")

    # Keep missing months as gaps in the lines.
    months = pd.date_range(monthly.index[0], monthly.index[-1], freq="MS", name="month")
    return timeline, comparison.reindex(months), rates.index[-1], last_shared_month


def make_axes():
    figure = Figure(figsize=(9, 4.8), layout="constrained")
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
    axis.xaxis.set_major_locator(locator)
    axis.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
    axis.set_ylabel(r"$y^*$ (%)")
    axis.margins(x=0.04, y=0.13)
    return figure, axis


def draw_band(axis, series):
    # The Stata figures highlight the latest estimate separately.
    history = series.iloc[:-1]
    axis.fill_between(
        history.index, history["lb"].to_numpy(), history["ub"].to_numpy(),
        color="#a6a6a6", alpha=0.30, linewidth=0, zorder=1,
    )


def mark_latest(axis, latest):
    left, right = axis.get_xlim()
    last_date = mdates.date2num(latest.name)
    axis.set_xlim(right=max(right, last_date + 0.10 * (right - left)))
    axis.scatter(latest.name, latest["ystar"], s=34, color=ACCENT, zorder=4)
    axis.annotate(
        latest.name.strftime("%B\n%Y"), (latest.name, latest["ystar"]),
        xytext=(8, 0), textcoords="offset points", va="center", color="#087e75", fontsize=11,
    )


def draw_housing_yield(timeline, target):
    figure, axis = make_axes()
    axis.spines["right"].set_visible(False)
    draw_band(axis, timeline)
    early = timeline.loc[:"2003"]
    later = timeline.loc["2003":]
    axis.plot(early.index, early["ystar"], color="black", linestyle="--", linewidth=1.4)
    axis.plot(later.index, later["ystar"], color="black", linewidth=1.4)
    monthly = timeline.loc[timeline["freq"] == "monthly"]
    if not monthly.empty:
        latest = monthly.iloc[-1]
        current_year = monthly.loc[str(latest.name.year)]
        axis.scatter(
            current_year.index, current_year["ystar"], color=ACCENT,
            s=14, label="Monthly real-time estimates", zorder=3,
        )
        mark_latest(axis, latest)
        axis.legend(loc="upper right")
    figure.savefig(target, dpi=180)


def draw_forward_comparison(comparison, target):
    figure, axis = make_axes()
    rates_axis = axis.twinx()
    rates_axis.grid(False)
    rates_axis.spines["left"].set_visible(False)
    rates_axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
    rates_axis.set_ylabel("UK real forward rate (%)")
    rates_axis.margins(y=0.13)
    axis.patch.set_visible(False)
    axis.set_zorder(rates_axis.get_zorder() + 1)

    draw_band(axis, comparison)
    axis.plot(comparison.index, comparison["ystar"], color="#777777", linewidth=1, zorder=2)
    yield_points = axis.scatter(
        comparison.index, comparison["ystar"], color="black", s=11,
        label=r"$y^*$ (left axis)", zorder=3,
    )
    rate_line, = rates_axis.plot(
        comparison.index, comparison[FORWARD_RATE], color="#555555", linestyle="--",
        linewidth=1.4, marker=".", markersize=2,
        label="UK 10-year, 15-year real forward rate (right axis)",
    )
    mark_latest(axis, comparison.iloc[-1])
    axis.legend(handles=[yield_points, rate_line], loc="upper left")
    figure.savefig(target, dpi=180)


def make_update_figures(data_folder, rates_file):
    data_folder = Path(data_folder)
    timeline, comparison, latest_rate, shared_month = load_series(data_folder / "clean", Path(rates_file))

    output = data_folder / "figures"
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".render-", dir=output) as temp, rc_context(STYLE):
        yield_chart = Path(temp) / "ystar_timeseries.png"
        comparison_chart = Path(temp) / "realtime_updates_with_forward_monthly.png"
        draw_housing_yield(timeline, yield_chart)
        draw_forward_comparison(comparison, comparison_chart)
        yield_chart.replace(output / yield_chart.name)
        comparison_chart.replace(output / comparison_chart.name)

    print(f"Saved update figures in {output}")
    print(
        f"Latest housing yield: {comparison.index[-1]:%Y-%m}. "
        f"Forward-rate file through {latest_rate:%Y-%m}. "
        f"Latest month with both series: {shared_month:%Y-%m}."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update-dir", type=Path, required=True, help="Completed research release")
    parser.add_argument("--rates-file", type=Path, required=True, help="Bank of England uk_interest_rates.dta")
    args = parser.parse_args()
    make_update_figures(args.update_dir, args.rates_file)
