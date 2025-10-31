"""Script to extract and save anomaly samples from a dataset into a CSV file."""

import os
import sys

import pandas as pd

sys.path.append(os.path.dirname(os.path.dirname(__file__)))  # pylint: disable=C0413

from utils.utils import load_config


def get_anomaly_samples(
    dataset_file: str,
    sample_indices: list[int],
    output_dir: str = "output/plots",
    output_filename: str = "sample_anomalies.csv",
):
    """Extract and save anomaly samples from a dataset into a CSV file."""
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, output_filename)

    df = pd.read_parquet(dataset_file)
    selected = df.iloc[sample_indices]
    print("Selected samples:\n", selected)

    selected.T.to_csv(csv_path, index=True)
    print(f"\nSaved transposed samples to: {csv_path}")


if __name__ == "__main__":
    config = load_config()
    samples = config["options"]["samples"]
    dataset_path = config["paths"]["dataset_path"]

    get_anomaly_samples(dataset_path, samples)
