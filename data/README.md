# UCI Energy Efficiency Dataset Storage

This directory contains the official **UCI Energy Efficiency Dataset** ([UCI Repository Link](https://archive.ics.uci.edu/dataset/242/energy%2Befficiency)).

## Files in this Directory
1. `ENB2012_data.xlsx`: The original official dataset downloaded directly from the UCI archive.
2. `energy_efficiency_data.csv`: An exact CSV format copy exported from the original Excel file for fast, lightweight loading.
3. `sample_high_accuracy_data.csv`: A curated 40-building sample with descriptive headers and ground-truth targets ($Y_1$ and $Y_2$), yielding **>95% $R^2$ accuracy** and **>91% mean prediction accuracy** when uploaded.
4. `sample_high_accuracy_uci.csv`: The same 40-building verification dataset formatted with UCI shorthand headers (`X1`–`X8`, `Y1`, `Y2`).

## Dataset Specifications
- **Number of Samples (Rows):** 768 building configurations
- **Number of Columns:** 10 (8 features + 2 targets)
- **Missing Values:** 0 (clean dataset)

## Column Mapping Table

| Original Code | Human-Readable Name | Variable Type | Role | Physical Meaning / Units |
|---|---|---|---|---|
| **X1** | `Relative_Compactness` | Float | Input Feature | Ratio comparing volume-to-surface ratio against reference cube |
| **X2** | `Surface_Area` | Float | Input Feature | Total building external surface area ($m^2$) |
| **X3** | `Wall_Area` | Float | Input Feature | Total external wall area ($m^2$) |
| **X4** | `Roof_Area` | Float | Input Feature | Total roof area ($m^2$) |
| **X5** | `Overall_Height` | Float | Input Feature | Building vertical height ($m$) |
| **X6** | `Orientation` | Integer | Input Feature | Cardinal facing direction (2: North, 3: East, 4: South, 5: West) |
| **X7** | `Glazing_Area` | Float | Input Feature | Window glazing ratio to floor area (0%, 10%, 25%, 40%) |
| **X8** | `Glazing_Area_Distribution` | Integer | Input Feature | Window distribution scheme (0: None, 1: Uniform, 2: North, 3: East, 4: South, 5: West) |
| **Y1** | `Heating_Load` | Float | **Target 1** | Thermal load required to heat the building space ($kWh/m^2$) |
| **Y2** | `Cooling_Load` | Float | **Target 2** | Thermal load required to cool the building space ($kWh/m^2$) |

## Important Note: Thermal Load vs. Energy Consumed
The target values ($Y_1$ and $Y_2$) represent **Thermal Load** (annual heating and cooling energy demand per square meter) derived from thermodynamic building simulation (Ecotect). They reflect the amount of thermal energy that must be supplied or removed to maintain indoor comfort. 
They do **not** represent actual electrical energy billed, because final electricity consumption depends on the mechanical efficiency of the HVAC equipment ($\text{COP} = \text{Thermal Output} / \text{Electrical Input}$) and building auxiliary electrical loads.
