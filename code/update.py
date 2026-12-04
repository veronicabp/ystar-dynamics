import argparse
import time
from pathlib import Path

from analysis.update_figures import make_update_figures
from clean.additional_datasets import make_timeseries
from clean.clean_interest_rates import get_boe_interest_rates
from clean.finalize_experiments import update_create_experiments
from clean.leases import find_full_lease_snapshot, update_leases
from clean.merge_hmlr import update_hmlr_merge
from clean.output_final_data import output_dta
from clean.price_paid import update_price_paid
from clean.rsi import update_rsi


DATA_ROOT = Path(__file__).resolve().parents[1] / "data" / "ystar-data" / "data"


def run_update(data_folder, original_data_folder, prev_data_folder, *, refresh_rates=False):
    find_full_lease_snapshot(data_folder)
    find_full_lease_snapshot(prev_data_folder)
    for folder in ("clean", "working"):
        (Path(data_folder) / folder).mkdir(exist_ok=True)
    if refresh_rates:
        get_boe_interest_rates(data_folder)

    # Clean price
    update_price_paid(data_folder)

    # Clean new leases
    start = time.time()
    update_leases(data_folder, prev_data_folder)
    end = time.time()
    print(f">> Time elapsed to update leases: {round((end-start)/60,2)} minutes.")

    # Merge new data
    start = time.time()
    update_hmlr_merge(data_folder, prev_data_folder, original_data_folder)
    end = time.time()
    print(f">> Time elapsed to merge updated data: {round((end-start)/60,2)} minutes.")

    # Create RSI
    start = time.time()
    update_rsi(data_folder, original_data_folder, n_jobs=1)
    end = time.time()
    print(f">> Time elapsed to update RSI: {round((end-start)/60,2)} minutes.")

    # Finalize experiments
    update_create_experiments(data_folder, prev_data_folder)

    # Create timeseries
    make_timeseries(data_folder)

    # Convert to stata
    output_dta(data_folder, update=True)

    # Draw the real-time update figures.
    rates_file = Path(data_folder) / "clean" / "uk_interest_rates.dta"
    if not rates_file.is_file():
        rates_file = Path(original_data_folder) / "clean" / "uk_interest_rates.dta"
    make_update_figures(data_folder, rates_file)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the housing-yield research update.")
    parser.add_argument("--update-dir", type=Path, default=DATA_ROOT / "update_03_12_26")
    parser.add_argument("--original-dir", type=Path, default=DATA_ROOT / "original")
    parser.add_argument("--previous-dir", type=Path, default=DATA_ROOT / "update_27_02_26")
    parser.add_argument("--refresh-rates", action="store_true")
    args = parser.parse_args()
    run_update(args.update_dir, args.original_dir, args.previous_dir, refresh_rates=args.refresh_rates)
