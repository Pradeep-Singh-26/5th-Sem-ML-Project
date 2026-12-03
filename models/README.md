# Trained Models Directory

This directory stores the serialized Multiple Linear Regression models saved via Joblib:
- `heating_load_model.joblib`: Trained regression model for Heating Load ($Y_1$).
- `cooling_load_model.joblib`: Trained regression model for Cooling Load ($Y_2$).

Both models were fitted on the 8 input features using an 80/20 train/test split from the official UCI Energy Efficiency dataset.
