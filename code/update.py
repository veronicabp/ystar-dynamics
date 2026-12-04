from pathlib import Path

from analysis.update_figures import make_update_figures
from clean.price_paid import *
from clean.leases import *
from clean.merge_hmlr import *
from clean.rsi import *
from clean.finalize_experiments import *
from clean.additional_datasets import *
from clean.output_final_data import *

if __name__ == "__main__":
    root = "../data/ystar-data/data"
    # data_folder = f"{root}/update_03_12_24"
    # original_data_folder = f"{root}/original"
    # prev_data_folder = original_data_folder

    # data_folder = f"{root}/update_15_06_25"
    # original_data_folder = f"{root}/original"
    # prev_data_folder = f"{root}/update_03_12_24"

    data_folder = f"{root}/update_03_12_26"
    original_data_folder = f"{root}/original"
    prev_data_folder = f"{root}/update_27_02_26"

    find_full_lease_snapshot(data_folder)
    find_full_lease_snapshot(prev_data_folder)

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
