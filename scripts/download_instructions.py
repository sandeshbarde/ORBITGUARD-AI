"""Print official ESA Kelvins Collision Avoidance Challenge download instructions."""

from __future__ import annotations

ESA_KELVINS_URL = "https://kelvins.esa.int/collision-avoidance-challenge/data/"


def print_download_instructions() -> None:
    """Print manual download instructions for the ESA CDM dataset."""
    instructions = f"""
====================================================================
ESA Collision Avoidance Challenge Dataset - Download Instructions
====================================================================
Official URL: {ESA_KELVINS_URL}

ORBITGUARD AI does NOT auto-download or fabricate ESA data.
To use the full dataset:
1. Visit: {ESA_KELVINS_URL}
2. Log in / register on the ESA Kelvins platform and accept the
   competition rules.
3. Download `train_data.zip` and `test_data.csv` (and optionally
   `test_data_private.csv`).
4. Place the files in `data/raw/` or `Collision Avoidance Challenge - Dataset/kelvins_competition_data/`.
5. Run validation:
   python scripts/validate_dataset.py --data-path test_data.csv
====================================================================
"""
    print(instructions.strip())


if __name__ == "__main__":
    print_download_instructions()
