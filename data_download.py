# =========================================================
# DEEPMIMO DATASET LOADER
# FIXED VERSION FOR VARIABLE MATRIX SIZES
# =========================================================

import os
import numpy as np
from scipy.io import loadmat

# =========================================================
# STEP 1 — DATASET PATH
# =========================================================

# CHANGE THIS TO YOUR DATASET PATH
dataset_folder = r"o1_60_downloaded"

# =========================================================
# STEP 2 — STORAGE DICTIONARY
# =========================================================

deepmimo_data = {
    'aoa_az': [],
    'aod_az': [],
    'delay': [],
    'inter_pos': [],
    'inter': [],
    'phase': [],
    'power': [],
    'rx_pos': [],
    'tx_pos': []
}

# =========================================================
# STEP 3 — GET ALL MAT FILES
# =========================================================

all_files = [
    f for f in os.listdir(dataset_folder)
    if f.endswith('.mat')
]

print("=" * 60)
print("TOTAL MAT FILES FOUND:", len(all_files))
print("=" * 60)

# =========================================================
# STEP 4 — LOAD ALL MAT FILES
# =========================================================

for idx, file_name in enumerate(all_files):

    file_path = os.path.join(dataset_folder, file_name)

    try:

        # Load .mat file
        mat_data = loadmat(file_path)

        # Remove MATLAB metadata
        clean_data = {
            k: v for k, v in mat_data.items()
            if not k.startswith('__')
        }

        # =================================================
        # STORE DATA
        # =================================================

        for key in clean_data.keys():

            value = clean_data[key]

            # Replace NaN values with 0
            value = np.nan_to_num(value, nan=0)

            # Store
            if key in deepmimo_data:

                deepmimo_data[key].append(value)

        # Progress
        print(f"[{idx+1}/{len(all_files)}] Loaded: {file_name}")

    except Exception as e:

        print(f"ERROR loading {file_name}: {e}")

# =========================================================
# STEP 5 — FUNCTION TO PAD MATRICES
# =========================================================

def pad_and_combine(data_list):

    # Remove invalid arrays
    valid_arrays = []

    for arr in data_list:

        if isinstance(arr, np.ndarray):

            if arr.ndim == 2:

                valid_arrays.append(arr)

    # Find maximum columns
    max_cols = max(arr.shape[1] for arr in valid_arrays)

    padded_arrays = []

    for arr in valid_arrays:

        rows, cols = arr.shape

        # Create zero-padded matrix
        padded = np.zeros((rows, max_cols))

        # Copy original values
        padded[:, :cols] = arr

        padded_arrays.append(padded)

    # Combine all arrays
    combined = np.vstack(padded_arrays)

    return combined

# =========================================================
# STEP 6 — COMBINE ALL PARAMETERS
# =========================================================

combined_data = {}

print("\n" + "=" * 60)
print("COMBINING DATA")
print("=" * 60)

for key in deepmimo_data.keys():

    try:

        combined = pad_and_combine(
            deepmimo_data[key]
        )

        combined_data[key] = combined

        print(f"\n{key}")

        print("Combined Shape:", combined.shape)

    except Exception as e:

        print(f"\nERROR combining {key}: {e}")

# =========================================================
# STEP 7 — DISPLAY SAMPLE DATA
# =========================================================

print("\n" + "=" * 60)
print("SAMPLE OUTPUT")
print("=" * 60)

for key in combined_data.keys():

    print(f"\nParameter: {key}")

    print("Shape:", combined_data[key].shape)

    print("First 5 Rows:")

    print(combined_data[key][:5])

# =========================================================
# STEP 8 — ACCESS EXAMPLES
# =========================================================

# Example AoA
aoa = combined_data['aoa_az']

print("\nAoA Example Shape:")
print(aoa.shape)

# Example Power
power = combined_data['power']

print("\nPower Example Shape:")
print(power.shape)

# Example Delay
delay = combined_data['delay']

print("\nDelay Example Shape:")
print(delay.shape)

print("\nDONE SUCCESSFULLY!")