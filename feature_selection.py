# Import required modules
import pandas as pd
import numpy as np
from statsmodels.formula.api import logit

# Load the dataset
dataset = pd.read_csv("car_insurance.csv")

# Define mapping dictionaries for categorical variables to numerical values
driving_experience_map = {
    '0-9y': 0,
    '10-19y': 1,
    '20-29y': 2,
    '30y+': 3
}

education_map = {
    'none': 0,
    'high school': 1,
    'university': 2
}

income_map = {
    'poverty': 0,
    'working class': 1,
    'middle class': 2,
    'upper class': 3
}

vehicle_year_map = {
    'before 2015': 0,
    'after 2015': 1
}

vehicle_type_map = {
    'sedan': 0,
    'sports car': 1
}

# Apply mappings to convert categorical variables to numerical
dataset['driving_experience'] = dataset['driving_experience'].map(driving_experience_map)
dataset['education'] = dataset['education'].map(education_map)
dataset['income'] = dataset['income'].map(income_map)
dataset['vehicle_year'] = dataset['vehicle_year'].map(vehicle_year_map)
dataset['vehicle_type'] = dataset['vehicle_type'].map(vehicle_type_map)

# Get list of features, excluding 'id' and 'outcome'
features = dataset.columns.tolist()
features.remove('id')
features.remove('outcome')

# Initialize variables for tracking the best feature
best_feature = None
best_accuracy = 0

# Loop through each feature to find the one with highest prediction accuracy
for feature in features:
    # Fit logistic regression model
    model = logit(f"outcome ~ {feature}", data=dataset).fit(disp=False)
    # Make predictions (threshold at 0.5)
    preds = (model.predict(dataset) >= 0.5).astype(int)
    # Calculate accuracy
    accuracy = (preds == dataset["outcome"]).mean()

    # Update best feature if current accuracy is higher
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_feature = feature

# Create DataFrame with the best feature and its accuracy
best_feature_df = pd.DataFrame({
    "best_feature": [best_feature],
    "best_accuracy": [best_accuracy]
})

# Display the result
print(best_feature_df)
