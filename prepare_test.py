
import pandas as pd

# Read the original testing dataset
data = pd.read_csv(
    "aps_failure_test_set.csv",
    skiprows=20,
    na_values="na"
)

# Remove the actual classification
data = data.drop(columns=["class"])

# Save the data without labels
data.to_csv("unlabeled_test.csv", index=False)

print("File created successfully!")
print(data.shape)