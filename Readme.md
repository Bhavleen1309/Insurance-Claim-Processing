# 🚗 Car Insurance Claim Outcome Project

![Insurance](image.png)

## Overview
Insurance companies invest significant time and resources into optimizing pricing and accurately estimating claim likelihood. In many countries, car insurance is a legal requirement for driving on public roads, making the market substantial!

## Project Goal
"On The Road" car insurance has requested assistance in building a model to predict whether a customer will make a claim during the policy period. Due to limited expertise and infrastructure for deploying ML models, they want to start with a simple model based on the single best predictive feature, measured by accuracy.

## ML Workflow Pipeline

This project demonstrates a streamlined ML workflow pipeline for predictive modeling in an MLOps context.

### Pipeline Stages
1. **Data Ingestion**: Load `car_insurance.csv` dataset
2. **Data Preprocessing**: Encode categorical variables to numerical, exclude 'id' column
3. **Feature Selection & Training**: Train logistic regression models for each feature individually
4. **Model Evaluation**: Calculate accuracy, identify best performing feature
5. **Deployment**: (Future) Containerize and deploy model as REST API

## Dataset
- **File**: `car_insurance.csv`
- **Target**: `outcome` (binary: 0 = no claim, 1 = claim)
- **Features**: Customer demographics, driving experience, vehicle details

## Deliverable
Create a DataFrame called `best_feature_df` with columns:
- `best_feature`: Name of the top-performing feature
- `best_accuracy`: Corresponding accuracy score

## Environment Setup
```bash
# Install dependencies
pip install -r requirements.txt

# Run feature selection
python feature_selection.py
```

## MLOps Best Practices
- Reproducible environment with requirements.txt
- Modular code structure
- Version-controlled documentation
