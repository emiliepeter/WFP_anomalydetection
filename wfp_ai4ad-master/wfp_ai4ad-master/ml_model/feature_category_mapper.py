"""Feature categorization module.

Provides the FeatureCategorizer class to assign anomalies into predefined categories and extract top
contributing features from reconstructed datasets.
"""

from collections import Counter

import numpy as np
import pandas as pd

CATEGORY_MAP = {
    "Data Quality & Integrity": [
        "DUPLICATE",
        "FLAG",
        "_DIFF",
        "MOBILE_NUMBER",
        "DISTINCT_",
        "_NOT_WITHIN_9_MONTHS",
        "MISMATCH",
        "NOT_DEFINED",
    ],
    "Enrollment & Beneficiary Status": [
        "RECIPIENT",
        "BENEFICIARY",
        "ENROLMENT",
        "DEACTIVATED",
        "_STATUS",
        "INTERVENTION",
        "TARGETGROUP",
        "TOKEN",
        "MODALITY",
        "_CATEGORY_",
    ],
    "Health, Nutrition & Vulnerability": [
        "HEIGHT",
        "WEIGHT",
        "BMI",
        "MALNOURISHED",
        "PREGNAN",
        "BREASTFEDING",
        "DISABLED",
        "OEDEMA",
        "_MAM",
    ],
    "Household Demographics & Age Profile": ["AGE", "YEAR", "DOB"],
    "Household Composition & Marital Status": [
        "MARRIED",
        "PARENT",
        "FAMILY",
        "RELATIVES",
        "GRAND",
        "_COUNT",
    ],
}


class FeatureCategorizer:
    """Categorize anomalies into predefined groups."""

    def __init__(self):
        """Initialize the feature categorizer class."""
        self.category_map = CATEGORY_MAP

    def extract_top_features(
        self,
        df_anomalies: pd.DataFrame,
        df_reconstructed: pd.DataFrame,
        anomalies: np.ndarray,
        n_top: int = 3,
    ):
        """Extract top-N contributing features for each anomalous sample."""
        # Select top N absolute-value features for each anomaly
        df_top_features = (
            df_reconstructed.loc[anomalies]
            .abs()
            .apply(lambda row: row.nlargest(n_top).index.tolist(), axis=1)
            .to_frame(name="top_features")
        )

        # Align errors by index and sort by descending error value
        df_top_features["errors"] = df_anomalies.loc[df_top_features.index, "errors"]
        df_top_features = df_top_features.sort_values("errors", ascending=False).reset_index()
        df_top_features.rename(columns={"index": "record_id"}, inplace=True)

        return df_top_features

    def extract_top_features_by_index(
        self,
        df_reconstructed: pd.DataFrame,
        df_anomalies: pd.DataFrame,
        index: int,
        n_top: int = 5,
    ):
        """Extract top-N contributing features for a specific anomalous sample."""
        if index not in df_reconstructed.index:
            raise KeyError(f"Index {index} not found in df_reconstructed")

        # Handle multi-row index gracefully
        row_errors = df_reconstructed.loc[index]
        if isinstance(row_errors, pd.DataFrame):
            row_errors = row_errors.iloc[0]

        abs_errors = row_errors.abs()
        top_features = abs_errors.nlargest(n_top)

        total_error = df_anomalies.loc[index, "errors"]
        if isinstance(total_error, pd.Series):
            total_error = total_error.iloc[0]

        result = pd.DataFrame(
            {
                "feature": top_features.index,
                "error_value": top_features.values,
                "total_error": total_error,
            }
        )

        return result

    def get_target_feature_index(self, df_top_features: pd.DataFrame, target_feature: str):
        """Get DataFrame row for a specific feature target."""
        df_filtered = df_top_features[
            df_top_features["top_features"].apply(
                lambda feats: isinstance(feats, (list, tuple))
                and len(feats) > 0
                and feats[0] == target_feature
            )
        ]

        return df_filtered

    def assign_categories(self, features: list):
        """Assign the most relevant category to a list of feature names.

        Parameters
        ----------
        features : list of str
            Feature or column names.
        category_map : dict
            Mapping of category names to keyword lists.

        Returns
        -------
        str
            The most relevant category, or Other / Unclassified if no match.
        """
        counts: Counter[str] = Counter()

        for f in features:
            for category, keywords in self.category_map.items():
                if any(k in f.upper() for k in keywords):
                    counts[category] += 1

        return counts.most_common(1)[0][0] if counts else "Other / Unclassified"

    def categorize_top_features(self, df_top_features: pd.DataFrame):
        """Assing categories to top features."""
        df_top_features["category"] = df_top_features["top_features"].apply(self.assign_categories)

        return df_top_features

    def explode_and_create_summary_statistics(self, df_top_features: pd.DataFrame):
        """Explode top feature lists into individual rows and aggregate summary statistics for
        treemap visualization."""
        df_exploded = df_top_features.explode("top_features")
        df_exploded_summary = df_exploded[df_exploded["errors"] > 0]

        summary_features = df_exploded_summary.groupby(
            ["category", "top_features"], as_index=False
        ).agg(count=("top_features", "size"), mean_error=("errors", "mean"))

        return summary_features

    def categorize_member_beneficiary_discrepancies(
        self, df_anomalies: pd.DataFrame, threshold: int = 100
    ):
        """Categorize household records into normal points, major discrepancies, and critical
        anomalies."""
        df_anomalies["Members vs Beneficiaries"] = (
            df_anomalies["TOTAL_MEMBERS"] - df_anomalies["TOTAL_BENEFICIARIES"]
        )
        member_beneficiaries = df_anomalies[["TOTAL_MEMBERS", "TOTAL_BENEFICIARIES"]]

        normal_points = []
        critical_outliers = []
        major_discrepancies = []

        for index, row in member_beneficiaries.iterrows():
            members = row["TOTAL_MEMBERS"]
            beneficiaries = row["TOTAL_BENEFICIARIES"]

            # Critical Outlier: More beneficiaries than members (impossible)
            if beneficiaries > members:
                critical_outliers.append({"x": members, "y": beneficiaries, "id": index})

            # Major Discrepancy: Large household, very few beneficiaries
            elif (members - beneficiaries) > threshold:
                major_discrepancies.append({"x": members, "y": beneficiaries, "id": index})

            else:
                normal_points.append({"x": members, "y": beneficiaries})

        return {
            "normal": normal_points,
            "major_discrepancy": major_discrepancies,
            "critical_outliers": critical_outliers,
        }
