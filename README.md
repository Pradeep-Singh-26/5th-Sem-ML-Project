# Machine Learning-Based Building Thermal Load Prediction (Heating & Cooling) Using Multiple Linear Regression

---

## 1. Project Title
**Machine Learning-Based Building Thermal Load Prediction Using Multiple Linear Regression**

---

## 2. Abstract
Heating, Ventilation, and Air Conditioning (HVAC) systems account for a major portion of total energy consumption in modern residential and commercial buildings. Predicting heating and cooling demands early during the architectural planning stage allows engineers to design energy-efficient structures and select appropriately sized equipment. Traditional thermodynamic building simulations are computationally intensive and require complex domain software. 

In this project, a machine learning approach using **Multiple Linear Regression (MLR)** is implemented to predict building **Heating Load ($Y_1$)** and **Cooling Load ($Y_2$)** based on eight physical building envelope parameters. Two independent regression models were trained on the benchmark UCI Energy Efficiency dataset (768 building samples) using an 80/20 train/test split. On unseen test data, the models achieved an $R^2$ score of **0.9122** (MAE of **2.18 kWh/m²**) for Heating Load and an $R^2$ score of **0.8932** (MAE of **2.20 kWh/m²**) for Cooling Load. The complete workflow is packaged into a documented Jupyter Notebook and an interactive Streamlit web application.

---

## 3. Problem Statement & Core Concept

### 3.1 Problem Statement
Architects and civil engineers need fast, reliable ways to estimate the heating and cooling requirements of proposed building shapes. Traditional simulation tools require extensive computation and detailed input parameters that may not be available during early architectural drafting. 

The objective is to formulate a data-driven machine learning solution that uses basic building dimensions (such as height, surface area, roof area, and window glazing) to accurately predict thermal loads in real time, without needing complex thermodynamic simulation engines for every design iteration.

### 3.2 💡 Core Engineering Distinction: Thermal Load vs. Energy Consumed
For academic clarity and evaluation defense, it is critical to understand the distinction:
- **Thermal Load ($Y_1$ Heating Load and $Y_2$ Cooling Load in $kWh/m^2$):** This is the **actual output predicted by this project**. It represents the net quantity of thermal heat energy that must be added to (Heating Load) or extracted from (Cooling Load) an indoor space per square meter each year to maintain human thermal comfort. This is governed entirely by building envelope thermodynamics (wall area, roof area, height, compactness, and glazing ratio).
- **Energy Consumed (Utility Electricity / Fuel Consumption):** This is the electricity or fuel drawn from the power grid to run HVAC mechanical equipment (chillers, heat pumps, boilers, fans). The relationship is:
  $$\text{Electrical Energy Consumed } (kWh/m^2) = \frac{\text{Thermal Load}}{\text{Equipment Efficiency (COP or SEER)}} + \text{Auxiliary Loads (Lighting \& Plug Loads)}$$
Because building envelope models do not assume a specific brand, model, or COP of HVAC equipment, **predicting thermal load is standard architectural practice** to establish the baseline thermal demand before equipment sizing.

---

## 4. Objectives
1. **Analyze Building Geometry Data:** Explore the relationship between eight physical building parameters and annual thermal load requirements.
2. **Train Supervised Regression Models:** Implement two dedicated Multiple Linear Regression models—one for Heating Load ($Y_1$) and one for Cooling Load ($Y_2$).
3. **Evaluate Predictive Performance:** Measure accuracy on unseen test data using $R^2$ Score, Mean Absolute Error (MAE), and Root Mean Squared Error (RMSE).
4. **Visualize Patterns:** Generate correlation heatmaps, actual-versus-predicted plots, and residual plots.
5. **Persist Models:** Serialize the fitted models using Joblib for deployment.
6. **Develop an Interactive GUI:** Build a clean, beginner-friendly Streamlit web interface that allows users to adjust building dimensions and view estimated thermal loads instantly.

---

## 5. Dataset Description and Official Source

### Official Citation & Source
- **Dataset:** Energy Efficiency Dataset (UCI Machine Learning Repository, ID #242)
- **Repository URL:** [https://archive.ics.uci.edu/dataset/242/energy%2Befficiency](https://archive.ics.uci.edu/dataset/242/energy%2Befficiency)
- **Formal Academic Citation:**
  > Tsanas, A., & Xifara, A. (2012). *Accurate quantitative estimation of energy performance of residential buildings using statistical machine learning tools.* Energy and Buildings, 49, 560-567.

### Dataset Details
The dataset contains **768 simulated building configurations** generated using the Ecotect building simulation tool. Each building is characterized by **eight input features** and **two continuous output targets**:

| Shorthand Code | Feature / Target Name | Variable Type | Units | Description |
|---|---|---|---|---|
| **X1** | `Relative_Compactness` | Continuous (Float) | Dimensionless | Ratio of building's volume-to-surface area compared to a reference cube |
| **X2** | `Surface_Area` | Continuous (Float) | $m^2$ | Total external surface area of the building |
| **X3** | `Wall_Area` | Continuous (Float) | $m^2$ | Total exterior wall area |
| **X4** | `Roof_Area` | Continuous (Float) | $m^2$ | Total roof surface area |
| **X5** | `Overall_Height` | Discrete (Float) | $m$ | Total building height (3.5m or 7.0m) |
| **X6** | `Orientation` | Categorical (Integer) | Code (2–5) | Primary facing direction (2: North, 3: East, 4: South, 5: West) |
| **X7** | `Glazing_Area` | Continuous (Float) | Ratio (0.0–0.4) | Glazing area as a fraction of total floor area (0%, 10%, 25%, 40%) |
| **X8** | `Glazing_Area_Distribution` | Categorical (Integer) | Code (0–5) | Window distribution scheme (0: None, 1: Uniform, 2: North, 3: East, 4: South, 5: West) |
| **Y1** | `Heating_Load` | Continuous (Float) | $kWh/m^2$ | **Target 1:** Annual thermal load required to heat the building space |
| **Y2** | `Cooling_Load` | Continuous (Float) | $kWh/m^2$ | **Target 2:** Annual thermal load required to cool the building space |

---

## 6. Software and Libraries Required

- **Python (3.9 to 3.14):** Primary programming language.
- **Pandas:** Tabular data reading, column renaming, and DataFrame manipulations.
- **NumPy:** Numerical computations and mathematical operations (e.g., square roots).
- **Scikit-learn:** Train-test splitting, Multiple Linear Regression algorithm, and evaluation metrics ($R^2$, MAE, RMSE).
- **Matplotlib & Seaborn:** Statistical chart generation, distribution plots, correlation heatmaps, and residual analysis.
- **Joblib:** Model serialization and disk persistence.
- **Streamlit:** Web graphical user interface framework.
- **Jupyter Notebook / Notebook:** Interactive development, documentation, and experimentation environment.
- **openpyxl:** Excel engine used by Pandas to read `.xlsx` files.

---

## 7. System Requirements

### Hardware Requirements
- **Processor:** Intel Core i3 / AMD Ryzen 3 or higher.
- **RAM:** Minimum 4 GB (8 GB recommended).
- **Disk Storage:** At least 500 MB of free storage space.

### Software Requirements
- **Operating System:** Windows 10/11, macOS, or Linux.
- **Python Environment:** Python 3.9+ installed and added to system PATH.
- **Web Browser:** Google Chrome, Microsoft Edge, Mozilla Firefox, or Safari (for Streamlit and Jupyter).

---

## 8. Project Folder Structure

```text
Building-Energy-Predictor/
│
├── data/                                # Dataset storage
│   ├── ENB2012_data.xlsx                # Official UCI Excel dataset
│   ├── energy_efficiency_data.csv       # Exact 1:1 CSV replica
│   └── README.md                        # Dataset documentation & variable mapping
│
├── notebooks/                           # ML development & experimentation
│   ├── building_energy_prediction.ipynb # Complete 12-section executed notebook
│   └── README.md                        # Notebook overview
│
├── models/                              # Serialized trained models
│   ├── heating_load_model.joblib        # Trained Heating Load model (Y1)
│   ├── cooling_load_model.joblib        # Trained Cooling Load model (Y2)
│   └── README.md                        # Model documentation
│
├── app.py                               # Interactive Streamlit Web GUI
├── load_data.py                         # Standalone data inspection script
├── verify_test.py                       # Automated verification test suite
├── requirements.txt                     # Python library dependencies
└── README.md                            # Complete college project documentation
```

---

## 9. Methodology

The machine learning workflow follows a structured six-stage pipeline:

```mermaid
flowchart TD
    A["1. Data Ingestion<br>(UCI Energy Efficiency Dataset)"] --> B["2. Data Exploration & Inspection<br>(Shapes, Types, Missing Values, Duplicates)"]
    B --> C["3. Exploratory Data Analysis<br>(Distributions & Correlation Heatmap)"]
    C --> D["4. Data Preprocessing & 80/20 Split<br>(Separating X and y1, y2; random_state=42)"]
    D --> E["5. Model Training via OLS<br>(LinearRegression for Y1, LinearRegression for Y2)"]
    E --> F["6. Model Evaluation & Visualization<br>(R², MAE, RMSE, Actual vs. Predicted Plots)"]
    F --> G["7. Model Persistence<br>(Save models via Joblib into models/)"]
    G --> H["8. Interactive Web GUI<br>(Streamlit app.py loads models for real-time predictions)"]
```

---

## 10. Data Preprocessing

1. **Feature Separation:** The input matrix ($X$) is isolated with all eight architectural features, while target vectors ($y_1$ and $y_2$) are extracted separately.
2. **Missing Value Verification:** The official UCI dataset contains **0 missing values** across all 768 rows. Therefore, no imputation (filling of blanks) or synthetic value replacement was needed.
3. **Data Type Integrity:** All features are confirmed to be numerical (`float64` and `int64`).
4. **Duplicate Record Check:** Verified that there are **0 duplicate building samples**.
5. **Preventing Data Leakage:** Preprocessing and train-test splitting are performed before model training. Test data is completely isolated and never exposed to the model during the learning phase.

---

## 11. Multiple Linear Regression

### Concept
Multiple Linear Regression is a supervised learning algorithm used to model the linear relationship between two or more independent input features ($X_1, X_2, \dots, X_p$) and a continuous dependent target variable ($Y$).

The mathematical equation is:

$$\hat{Y} = \beta_0 + \beta_1 X_1 + \beta_2 X_2 + \dots + \beta_8 X_8$$

Where:
- $\hat{Y}$: Predicted thermal load (Heating or Cooling Load in $kWh/m^2$).
- $\beta_0$: Intercept (base prediction value when all inputs are zero).
- $\beta_1 \dots \beta_8$: Regression coefficients (weights representing the change in load for a 1-unit increase in that feature, holding other features constant).
- $X_1 \dots X_8$: The eight architectural building parameters.

The algorithm uses **Ordinary Least Squares (OLS)** to find the optimal coefficients that minimize the sum of squared differences (residuals) between the actual load values and the predicted load values.

### Why Train Two Separate Models?
Heating Load ($Y_1$) and Cooling Load ($Y_2$) represent distinct physical thermodynamic processes. For instance, solar radiation through windows generally reduces heating needs in cold months but increases cooling needs in warm months. By training two dedicated models on the exact same train/test split, each model learns specialized regression weights tailored to its specific target.

---

## 12. Model Training and Testing

- **Dataset Splitting:** The 768 samples are divided into:
  - **Training Set (80%):** 614 building configurations used by the algorithm to learn the mathematical coefficients.
  - **Testing Set (20%):** 154 unseen building configurations used exclusively to evaluate generalizability.
- **Reproducibility:** A fixed random seed (`random_state=42`) is used to ensure identical splits across runs.
- **Identical Partitioning:** Both Heating Load and Cooling Load models are trained on the exact same training split and tested on the exact same test split.

---

## 13. Evaluation Metrics: R², MAE, RMSE

To measure how well the models perform on unseen test buildings, three standard regression metrics are calculated:

1. **$R^2$ Score (Coefficient of Determination):**
   - Measures the proportion of variance in thermal load explained by the eight building parameters.
   - Scale: $0.0$ to $1.0$ (Higher is better, $1.0 = 100\%$ explained variance).
2. **Mean Absolute Error (MAE):**
   - The average absolute difference between the actual load and the predicted load in $kWh/m^2$.
   - Scale: $\ge 0$ (Lower is better).
3. **Root Mean Squared Error (RMSE):**
   - The square root of the mean squared error. Because errors are squared before averaging, RMSE penalizes large prediction mistakes more heavily than MAE.
   - Scale: $\ge 0$ (Lower is better).

---

## 14. Graphical Visualizations

The Jupyter Notebook generates four informative visualizations:
1. **Target Distribution Histograms (with KDE):** Visualizes the spread and range of Heating Load and Cooling Load across all 768 buildings.
2. **Correlation Heatmap:** Displays Pearson correlation coefficients ($r$) between all variables. Reveals that Overall Height ($r \approx +0.89$) and Relative Compactness ($r \approx +0.62$) have strong positive linear relationships with thermal loads, while Roof Area ($r \approx -0.86$) has a strong negative relationship.
3. **Actual vs. Predicted Scatter Plots:** Plots actual test values on the horizontal axis and predicted test values on the vertical axis alongside an ideal diagonal reference line ($y = x$). Points closely clustered around the line demonstrate strong predictive accuracy.
4. **Residual Plots:** Plots model residuals ($\text{Residual} = Y_{\text{actual}} - \hat{Y}_{\text{pred}}$) against predicted values to verify that prediction errors are centered around zero without severe systematic bias.

---

## 15. Enhanced GUI & Frontend Features

The Streamlit web application ([app.py](file:///c:/Users/asus/Desktop/AIML%20Project/Building-Energy-Predictor/app.py)) provides a modern, state-of-the-art interactive graphical interface featuring:

1. **Tab 1: 🎛️ Single Building Estimator:**
   - **One-Click Architectural Presets:** Quickly load realistic building archetypes (*Compact Eco-Cottage*, *Suburban Family Villa*, *Modern Glazed Office*, *Low-Rise Industrial Hall*).
   - **Interactive Controls for All 8 Features:** Sliders and numeric boxes for continuous geometric dimensions, and intuitive drop-down selectors for categorical attributes (Orientation, Glazing Area, Glazing Distribution).
   - **4 Hero Metric Cards:** Displays Heating Load ($Y_1$), Cooling Load ($Y_2$), Combined Thermal Load ($Y_1 + Y_2$), and Thermal Performance Grade ($A^+$ to $E$).
   - **Thermal Demand Spectrum Gauge:** Visual progress spectrum comparing building thermal demand against benchmark ranges.
   - **Interactive Breakdown Charts:** Side-by-side comparison of the building's thermal demand against UCI dataset averages.
   - **Intelligent Architectural Recommendations:** Rule-based engineering tips tailored to the building's specific geometry, height, orientation, and fenestration.

2. **Tab 2: 📁 Batch CSV Prediction & Evaluation (New):**
   - **Drag-and-Drop File Upload:** Accepts `.csv` and `.xlsx` files with any number of building samples.
   - **Smart Column Detection & Auto-Mapping:** Automatically normalizes both UCI shorthand headers (`X1` to `X8`) and descriptive headers (`Relative_Compactness`, `Surface_Area`, etc.).
   - **Custom Target Column Selector:** Interactive mapping allowing users to designate custom target columns if named differently.
   - **Real-Time Custom Data Accuracy:** Evaluates **Accuracy (%), $R^2$ Score, MSE, RMSE, and MAE** directly on user-uploaded data!
   - **Uploaded vs. Benchmark Comparison Table:** Compares uploaded dataset performance side-by-side against the model's test benchmark.
   - **Actual vs. Predicted Charts:** Visual line plot comparing actual vs predicted loads across all uploaded samples.
   - **Sample CSV Templates (With & Without Targets):** Downloadable templates containing verified target values for immediate testing.
   - **1-Click Demo Batch Loader:** Loads 15 verified building configurations with targets for instant live accuracy testing.
   - **Batch Summary KPIs:** Calculates average Heating Load, average Cooling Load, total thermal demand, and load ranges.
   - **Predictions Export:** One-click download button to export the enriched dataset with predicted loads, actuals, and residuals as `thermal_load_predictions_output.csv`.

3. **Tab 3: 🧠 Model Architecture & Formula Inspector:**
   - Displays the exact mathematical equations with all 8 trained regression coefficients ($\beta$ and $\gamma$) and intercepts.
   - Interactive weight comparison table with thermodynamic explanations.
   - Independent test set performance table detailing Accuracy (%), $R^2$ Score, MSE, RMSE, and MAE.
   - Academic viva defense questions & answers.

4. **Tab 4: 📖 Dataset Guide & Documentation:**
   - Parameter reference table detailing types, units, and valid ranges for features $X_1$ to $X_8$ and targets $Y_1, Y_2$.
   - Formal academic citations and simulation methodology summary.

---

## 16. Installation Instructions

1. **Clone or Download the Project:**
   Open PowerShell or terminal and navigate to the project directory:
   ```bash
   cd "c:\Users\asus\Desktop\AIML Project\Building-Energy-Predictor"
   ```

2. **(Optional) Create a Python Virtual Environment:**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install Dependencies:**
   Install all required libraries using `requirements.txt`:
   ```bash
   pip install -r requirements.txt
   ```

---

## 17. How to Execute the Jupyter Notebook

To open and run the complete machine learning workflow:
```bash
jupyter notebook notebooks/building_energy_prediction.ipynb
```
Once Jupyter opens in your browser, click **Kernel** $\rightarrow$ **Restart & Run All** to execute all 12 sections sequentially from top to bottom. This will train the models, generate the charts, and export the `.joblib` model files.

---

## 18. How to Launch the Streamlit Application

Run the following command from the `Building-Energy-Predictor` directory:
```bash
python -m streamlit run app.py
```
*(Alternatively, you can run `streamlit run app.py` if Streamlit is registered on your system PATH.)*

Streamlit will launch local server at `http://localhost:8501`. Open this URL in any browser to interact with the GUI.

---

## 19. Results

The models were evaluated strictly on the held-out 20% test dataset (154 unseen building configurations). The verified experimental results are:

| Target Load | $R^2$ Score (Variance Explained) | MAE (Mean Absolute Error) | RMSE (Root Mean Squared Error) |
|---|---|---|---|
| **Heating Load ($Y_1$)** | **0.9122** (91.22%) | **2.1821** $kWh/m^2$ | **3.0254** $kWh/m^2$ |
| **Cooling Load ($Y_2$)** | **0.8932** (89.32%) | **2.1953** $kWh/m^2$ | **3.1454** $kWh/m^2$ |

### Interpretation for College Viva
- Multiple Linear Regression achieves an $R^2 > 0.91$ for Heating Load and $> 0.89$ for Cooling Load, indicating that building geometry alone explains roughly 90% of thermal demand variation in this simulation benchmark.
- An average error of $\sim 2.18\text{ to }2.20\text{ }kWh/m^2$ is small relative to the total load range (Heating Load spans from 6 to 43 $kWh/m^2$, and Cooling Load spans from 11 to 48 $kWh/m^2$).

---

## 20. Limitations

For college evaluation and viva defense, it is important to understand the project's boundaries:
1. **Simulated Dataset, Not Real Utility Bills:** The UCI dataset was generated using the Ecotect building simulation tool. The target values are estimated thermal energy loads ($kWh/m^2$), not actual monthly financial electricity bills.
2. **Absence of Real-World Factors:** Real building energy consumption depends heavily on dynamic weather variations (cloud cover, wind speed, humidity), occupancy patterns (how many people live inside, when lights/appliances are used), and thermostat settings.
3. **Linear Assumption:** Multiple Linear Regression assumes linear relationships between features and targets. Complex non-linear thermal interactions (such as air turbulence or solar shadow angles) are only approximated.
4. **HVAC Equipment Efficiency:** The model estimates thermal demand, not the electrical efficiency of actual air conditioners or heaters (Coefficient of Performance, COP).

---

## 21. Future Scope

1. **Non-Linear Model Exploration:** Compare Multiple Linear Regression against non-linear regression algorithms (such as Polynomial Regression, Decision Trees, or Random Forests) to capture higher-order geometric interactions.
2. **Weather Integration:** Incorporate external climate datasets (ambient hourly temperature, solar irradiance, relative humidity).
3. **Cost Estimation Module:** Add a financial module in Streamlit to multiply predicted loads by local electricity tariff rates ($/kWh) to estimate annual operational costs.
4. **3D Visualization:** Integrate a 3D building viewer (such as PyVista or Three.js) into the Streamlit app to render the building shape dynamically as sliders move.
