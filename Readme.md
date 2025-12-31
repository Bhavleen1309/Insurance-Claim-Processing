# 🚗 Insurance Claim Prediction Project

![Insurance](image.png)

## Overview
Insurance companies invest significant time and resources into optimizing pricing and accurately estimating claim likelihood. In many countries, car insurance is a legal requirement for driving on public roads, making the market substantial!


## Project Goal
"On The Road" car insurance has requested assistance in building a model to predict whether a customer will make a claim during the policy period. Due to limited expertise and infrastructure for deploying ML models, they want to start with a simple model based on the single best predictive feature, measured by accuracy.

## Dataset
- **File**: `car_insurance.csv`
- **Task**: Identify the single feature that best predicts claims (the "outcome" column), excluding the "id" column.

## Deliverable
Create a DataFrame called `best_feature_df` with columns:
- `best_feature`: Name of the top-performing feature
- `best_accuracy`: Corresponding accuracy score
