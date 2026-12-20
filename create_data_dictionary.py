
import pandas as pd
import joblib

# Load the training dataset
train = pd.read_csv(
    "aps_failure_training_set.csv",
    skiprows=20,
    na_values="na"
)

# Load the trained model
package = joblib.load("aps_failure_model.joblib")

model = package["model"]
feature_names = package["feature_names"]

# Get the fitted variance filter
variance = model.named_steps["preprocessing"].named_steps["variance"]

# Identify features retained by the final model
used_features = {
    name for name, keep in zip(
        feature_names, variance.get_support()
    ) if keep
}

# Store information about each attribute
dictionary = []

for column in train.columns:

    if column == "class":

        description = (
            "Target variable: pos = APS component failure; "
            "neg = non-APS component failure"
        )

        role = "Target"
        identifier = "N/A"
        bin_id = "N/A"
        handling = "neg = 0, pos = 1"
        status = "Target variable"

    else:

        identifier, bin_id = column.rsplit("_", 1)

        description = (
            "Anonymized numerical operational attribute. "
            "Exact physical meaning and unit are not disclosed."
        )

        role = "Input Feature"
        handling = "Median imputation"

        if column in used_features:
            status = "Retained"
        else:
            status = "Removed by VarianceThreshold"

    dictionary.append({

        "Attribute Name": column,

        "Role": role,

        "Data Type": str(train[column].dtype),

        "Identifier": identifier,

        "Bin ID": bin_id,

        "Description": description,

        "Missing Count": train[column].isna().sum(),

        "Missing Percentage": round(
            train[column].isna().mean() * 100, 2
        ),

        "Unique Values": train[column].nunique(),

        "Preprocessing": handling,

        "Final Model Status": status
    })

# Convert information into a table
data_dictionary = pd.DataFrame(dictionary)

# Save the data dictionary
data_dictionary.to_csv(
    "data_dictionary.csv",
    index=False
)

print("Data Dictionary created successfully!")
print("Total Attributes:", len(data_dictionary))
print("Retained Features:", len(used_features))

print(data_dictionary.head())

