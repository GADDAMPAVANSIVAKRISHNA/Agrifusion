# AgriFusion Phase 6 model development roadmap

Phase 6 is not started by this document.

## Step 1: Statistical and linear baselines

Train mean/median reference baselines and Ridge/linear regression using only the training fold. Use validation for model selection and lock the test set.

## Step 2: Random Forest

Use the 126-column pH and OC matrices, native missing support or the training-fold median configuration, and five spatial CV folds.

## Step 3: XGBoost

Install and validate a compatible XGBoost build in the same environment, then compare against Random Forest using consistent training/validation splits.

## Step 4: Spatial cross-validation and tuning

Perform tuning only inside the training partition. Fit preprocessors independently in each CV training fold.

## Step 5: Modality ablation

Run the documented S1, S2, Landsat, weather, terrain and combined configurations.

## Step 6: Temporal models

Use the numerical S1/S2/Landsat sequences with a temporal Transformer or 1D CNN. No spatial image input is available.

## Step 7: Multitask learning

Only after single-task baselines are stable, test masked pH/OC/available-N/EC multitask heads and loss weighting. Cross-task gains remain unproven.

## Step 8: Independent test and reporting

Select the final model family before the independent test. Report MAE, RMSE, R-squared, bias, spatial residuals and regional uncertainty.
