# pylint: disable=C0103
"""
Data preprocessing utilities for machine learning.

Includes functions to:
- Identify numeric and categorical columns.
- Scale numerical features.
- One-hot encode categorical features.
- Combine features and convert them to PyTorch tensors and DataLoaders.
- Split data into training and validation sets.
"""

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, TensorDataset


def get_columns(df: pd.DataFrame):
    """Get numerical and categorical column names."""
    number_cols = df.select_dtypes(include="number").columns.tolist()
    bool_cols = df.select_dtypes(include="bool").columns.tolist()

    for col in bool_cols:
        df[col] = df[col].astype(int)

    numeric_cols = number_cols + bool_cols
    categorical_cols = df.select_dtypes(
        include="object"
    ).columns.tolist()  # df.select_dtypes(include="string").columns.tolist()

    return numeric_cols, categorical_cols


def scale_numerical_columns(df: pd.DataFrame, numeric_cols):
    """Scale numerical columns."""
    scaler = StandardScaler()
    numeric_data = scaler.fit_transform(df[numeric_cols].astype("float32"))

    return numeric_data, scaler


def encode_categorical_columns(df: pd.DataFrame, categorical_cols, threshold: float = 0.05):
    """One-hot encode categorical columns with rare categories grouped as Other."""
    if not categorical_cols:
        return None, None

    df_one_hot = df.copy()

    # Replace rare categories with 'Other'
    for col in categorical_cols:
        frequency = df_one_hot[col].value_counts(normalize=True)
        rare_categories = frequency[frequency < threshold].index
        df_one_hot[col] = df_one_hot[col].where(~df_one_hot[col].isin(rare_categories), "Other")

    ohe = OneHotEncoder(sparse_output=True, handle_unknown="ignore")
    categorical_data = ohe.fit_transform(df_one_hot[categorical_cols])

    return categorical_data, ohe


def combine_features(numeric_data, categorical_data):
    """Horizontally stack numeric and categorical features."""
    if categorical_data is None:
        return numeric_data

    return np.hstack(
        [numeric_data, categorical_data.toarray()]
    )  # Convert sparse matrix to dense array


def convert_to_pytorch_tensor_and_dataloader(data: np.ndarray, batch_size: int = 256):
    """Convert NumPy array to PyTorch tensor and DataLoader."""
    tensor_data = torch.tensor(
        data, dtype=torch.float32
    )  # tensor_data is X_train as a PyTorch tensor
    dataloader = DataLoader(TensorDataset(tensor_data), batch_size=batch_size, shuffle=True)

    return tensor_data, dataloader


def preprocess_dataframe(df: pd.DataFrame, batch_size: int = 256):
    """
    Preprocess numerical and categorical columns from a DataFrame.

    Split dataset into train and validation datasets.
    """
    numeric_cols, categorical_cols = get_columns(df)

    numeric_data, scaler = scale_numerical_columns(df, numeric_cols)
    categorical_data, ohe = encode_categorical_columns(df, categorical_cols)

    combined_data = combine_features(
        numeric_data, categorical_data
    )  # combined_data is X_train in NumPy form

    X_train, X_val = train_test_split(combined_data, test_size=0.2, random_state=42, shuffle=True)

    train_tensor, train_loader = convert_to_pytorch_tensor_and_dataloader(X_train, batch_size)
    val_tensor, val_loader = convert_to_pytorch_tensor_and_dataloader(X_val, batch_size)

    return (
        numeric_cols,
        categorical_cols,
        train_loader,
        val_loader,
        train_tensor,
        val_tensor,
        scaler,
        ohe,
    )


def load_and_preprocess_data(file_path: str):
    """Main pipeline: Load dataset from parquet and preprocess it."""
    df = pd.read_parquet(file_path)

    return preprocess_dataframe(df)
