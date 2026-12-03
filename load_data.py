"""
Building Thermal Load Prediction - Data Loading and Exploration Script
----------------------------------------------------------------------------
This beginner-friendly script demonstrates how to load the official UCI Energy
Efficiency dataset using Pandas and examine its structure, columns, data types,
missing values, and basic statistics.

Run this script from the terminal:
    python load_data.py
"""

import os
import pandas as pd

# Define paths to data files
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
EXCEL_PATH = os.path.join(DATA_DIR, "ENB2012_data.xlsx")
CSV_PATH = os.path.join(DATA_DIR, "energy_efficiency_data.csv")

# Standard column mapping from UCI code (X1-X8, Y1, Y2) to descriptive names
COLUMN_MAPPING = {
    "X1": "Relative_Compactness",
    "X2": "Surface_Area",
    "X3": "Wall_Area",
    "X4": "Roof_Area",
    "X5": "Overall_Height",
    "X6": "Orientation",
    "X7": "Glazing_Area",
    "X8": "Glazing_Area_Distribution",
    "Y1": "Heating_Load",
    "Y2": "Cooling_Load"
}

def load_energy_data():
    """
    Loads the official UCI Energy Efficiency dataset.
    Prioritizes the original Excel file, with CSV fallback.
    """
    if os.path.exists(EXCEL_PATH):
        print(f"-> Loading original Excel dataset from:\n   {EXCEL_PATH}\n")
        df = pd.read_excel(EXCEL_PATH)
    elif os.path.exists(CSV_PATH):
        print(f"-> Loading CSV dataset from:\n   {CSV_PATH}\n")
        df = pd.read_csv(CSV_PATH)
    else:
        raise FileNotFoundError(
            "Neither ENB2012_data.xlsx nor energy_efficiency_data.csv was found in data/."
        )
    return df

def main():
    print("=" * 70)
    print(" BUILDING THERMAL LOAD PREDICTION: DATASET EXPLORATION")
    print("=" * 70)

    # 1. Load raw dataset
    df = load_energy_data()

    # 2. Dataset Shape
    print(f"1. DATASET DIMENSIONS (SHAPE):")
    print(f"   - Number of Rows (Building samples) : {df.shape[0]}")
    print(f"   - Number of Columns (Variables)     : {df.shape[1]}")
    print("-" * 70)

    # 3. Column Names
    print(f"2. ORIGINAL COLUMN NAMES IN UCI DATASET:")
    print(f"   {df.columns.tolist()}")
    print("-" * 70)

    # 4. Display First 5 Rows (Raw)
    print("3. FIRST 5 ROWS (HEAD - RAW CODES):")
    print(df.head())
    print("-" * 70)

    # 5. Data Types
    print("4. DATA TYPES OF EACH COLUMN:")
    print(df.dtypes)
    print("-" * 70)

    # 6. Missing Values Check
    print("5. MISSING VALUE COUNTS:")
    missing = df.isnull().sum()
    print(missing)
    if missing.sum() == 0:
        print("   -> Result: Clean dataset! There are 0 missing values.")
    else:
        print(f"   -> Result: Found {missing.sum()} missing values.")
    print("-" * 70)

    # 7. Descriptive Statistics
    print("6. DESCRIPTIVE STATISTICS (MIN, MAX, MEAN, STD):")
    print(df.describe().round(2))
    print("-" * 70)

    # 8. Human-readable Renamed Preview
    df_renamed = df.rename(columns=COLUMN_MAPPING)
    print("7. DATASET WITH DESCRIPTIVE NAMES (FIRST 5 ROWS):")
    print(df_renamed.head().round(2))
    print("-" * 70)

    # 9. Simple Concept Explanation for Viva
    print("8. CONCEPT SUMMARY: FEATURES VS TARGETS")
    print("   INPUT FEATURES (Independent Variables X1 to X8):")
    print("   - Relative_Compactness, Surface_Area, Wall_Area, Roof_Area,")
    print("     Overall_Height, Orientation, Glazing_Area, Glazing_Area_Distribution")
    print("   -> These are the building's physical properties that we MEASURE or DESIGN.")
    print()
    print("   TARGET VARIABLES (Dependent Variables Y1 and Y2):")
    print("   - Heating_Load (Y1): Thermal load needed to heat the building space (kWh/m²)")
    print("   - Cooling_Load (Y2): Thermal load needed to cool the building space (kWh/m²)")
    print("   -> NOTE: These represent thermal energy demand dictated by building physics,")
    print("            NOT actual electricity drawn from the grid (which depends on HVAC COP).")
    print("=" * 70)

if __name__ == "__main__":
    main()
