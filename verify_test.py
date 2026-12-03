import os
import nbformat
import joblib
import pandas as pd
import numpy as np
from nbclient import NotebookClient

print("=" * 60)
print("1. DATASET VERIFICATION")
print("=" * 60)
excel_path = os.path.join("data", "ENB2012_data.xlsx")
csv_path = os.path.join("data", "energy_efficiency_data.csv")
assert os.path.exists(excel_path), "ENB2012_data.xlsx missing!"
assert os.path.exists(csv_path), "energy_efficiency_data.csv missing!"

df_excel = pd.read_excel(excel_path)
df_csv = pd.read_csv(csv_path)

print(f"Excel shape: {df_excel.shape} (768 rows, 10 columns)")
print(f"CSV shape  : {df_csv.shape} (768 rows, 10 columns)")
assert df_excel.shape == (768, 10), "Excel shape mismatch"
assert df_csv.shape == (768, 10), "CSV shape mismatch"

# Check columns
expected_cols = ['X1', 'X2', 'X3', 'X4', 'X5', 'X6', 'X7', 'X8', 'Y1', 'Y2']
assert df_excel.columns.tolist() == expected_cols, "Column mismatch in Excel"
assert df_csv.columns.tolist() == expected_cols, "Column mismatch in CSV"

# Check missing values
missing = df_excel.isnull().sum().sum()
print(f"Missing values count: {missing}")
assert missing == 0, "Dataset contains unexpected missing values!"

# Check duplicates
dups = df_excel.duplicated().sum()
print(f"Duplicate rows count: {dups}")
assert dups == 0, "Dataset contains unexpected duplicates!"

print(">> DATASET VERIFICATION: PASSED\n")

print("=" * 60)
print("2. NOTEBOOK EXECUTION & SECTION VERIFICATION")
print("=" * 60)
nb_path = os.path.join("notebooks", "building_energy_prediction.ipynb")
assert os.path.exists(nb_path), f"Notebook missing at {nb_path}"

with open(nb_path, "r", encoding="utf-8") as f:
    nb = nbformat.read(f, as_version=4)

sections_expected = [
    "SECTION 1", "SECTION 2", "SECTION 3", "SECTION 4",
    "SECTION 5", "SECTION 6", "SECTION 7", "SECTION 8",
    "SECTION 9", "SECTION 10", "SECTION 11", "SECTION 12"
]
sections_found = []
for cell in nb.cells:
    if cell.cell_type == "markdown":
        for sec in sections_expected:
            if sec in cell.source and sec not in sections_found:
                sections_found.append(sec)

print(f"Found {len(sections_found)} / 12 sections: {sections_found}")
assert len(sections_found) == 12, f"Missing sections: {set(sections_expected) - set(sections_found)}"

# Execute top-to-bottom
print("Executing notebook top to bottom with nbclient...")
client = NotebookClient(nb, timeout=60, kernel_name="python3", resources={'metadata': {'path': 'notebooks'}})
client.execute()

# Count graph outputs
graph_count = 0
for cell in nb.cells:
    if cell.cell_type == "code":
        for out in cell.outputs:
            if out.output_type == "display_data" and "image/png" in out.data:
                graph_count += 1

print(f"Verified generated embedded charts: {graph_count} figures")
assert graph_count >= 4, "Expected at least 4 generated charts"

# Save executed notebook
with open(nb_path, "w", encoding="utf-8") as f:
    nbformat.write(nb, f)

print(">> NOTEBOOK EXECUTION: PASSED\n")

print("=" * 60)
print("3. MODEL CONSISTENCY & SAVED ARTIFACTS VERIFICATION")
print("=" * 60)
h_model_path = os.path.join("models", "heating_load_model.joblib")
c_model_path = os.path.join("models", "cooling_load_model.joblib")
assert os.path.exists(h_model_path), "Heating model file missing in models/"
assert os.path.exists(c_model_path), "Cooling model file missing in models/"

model_h = joblib.load(h_model_path)
model_c = joblib.load(c_model_path)

expected_features = [
    'Relative_Compactness', 'Surface_Area', 'Wall_Area', 'Roof_Area',
    'Overall_Height', 'Orientation', 'Glazing_Area', 'Glazing_Area_Distribution'
]
print("Heating model feature names:", list(model_h.feature_names_in_))
print("Cooling model feature names:", list(model_c.feature_names_in_))
assert list(model_h.feature_names_in_) == expected_features, "Heating model feature names mismatch!"
assert list(model_c.feature_names_in_) == expected_features, "Cooling model feature names mismatch!"

# Test sample prediction
sample = pd.DataFrame([[0.76, 670.0, 318.5, 175.0, 7.0, 2, 0.25, 1]], columns=expected_features)
pred_h = float(model_h.predict(sample)[0])
pred_c = float(model_c.predict(sample)[0])
print(f"Sample prediction: Heating={pred_h:.2f} kWh/m², Cooling={pred_c:.2f} kWh/m²")
assert 5.0 <= pred_h <= 50.0, "Heating prediction outside realistic range"
assert 5.0 <= pred_c <= 50.0, "Cooling prediction outside realistic range"

print(">> MODEL CONSISTENCY: PASSED\n")

print("=" * 60)
print("4. STREAMLIT APP LOGIC & ERROR HANDLING VERIFICATION")
print("=" * 60)
import app

# 4a. Path resolution
h_p, c_p = app.get_model_paths()
assert h_p is not None and c_p is not None, "app.get_model_paths() failed to locate models!"
print(f"Resolved heating path: {h_p}")
print(f"Resolved cooling path: {c_p}")

# 4b. Missing model path behavior
fake_dir = os.path.join("models_nonexistent")
# Verify that non-existent directory returns None, None
orig_exists = os.path.exists
def mock_exists(p):
    if "heating_load_model.joblib" in p or "cooling_load_model.joblib" in p:
        return False
    return orig_exists(p)

os.path.exists = mock_exists
h_mock, c_mock = app.get_model_paths()
os.path.exists = orig_exists
print(f"Missing models check: returns ({h_mock}, {c_mock})")
assert h_mock is None and c_mock is None, "Missing model check did not return None!"

print(">> APP LOGIC & ERROR HANDLING: PASSED\n")

print("=" * 60)
print("ALL VERIFICATION SUITES COMPLETED WITH 0 ERRORS!")
print("=" * 60)
