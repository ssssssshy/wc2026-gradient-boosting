# 🏆 World Cup 2026 Simulator & Predictor

An end-to-end Machine Learning project that simulates the FIFA World Cup 2026 and predicts individual match outcomes. The system uses a **LightGBM Regressor** to predict expected goals ($\lambda$) for each team based on historic match data, Elo ratings, and form, applying a **Poisson distribution** for joint score probabilities.

To maximize efficiency, the simulator utilizes a **precompute cache strategy**, reducing the Monte Carlo simulation time for 1,000 tournament iterations from ~25 minutes to **under 5 seconds**.

---

## 🛠️ Tech Stack & Methods
* **ML Model:** LightGBM (Gradient Boosting)
* **Simulation:** Monte Carlo Method (1,000+ iterations)
* **Math/Stats:** Poisson Distribution (`scipy.stats.poisson`) for score matrices
* **Data Environment:** Python, Pandas, NumPy, Scikit-learn, Mamba/Conda

---

## 📁 Project Structure

```text
.
├── data/
│   └── archive/
│       ├── df_modern.csv         # Processed dataset with team ELO and features
│       └── results.csv           # Historic match results
├── model/
│   └── lightgbm_wc2026_model.pkl # Saved LightGBM model & features (Pickle)
├── notebooks/
│   └── eda.ipynb                 # Data analysis, model training & tournament simulation
└── predict.py                    # Interactive CLI match predictor

```

---

## 🚀 Getting Started

### 1. Prerequisites & Environment

Ensure you have your environment activated (e.g., via `mamba` or `conda` as configured in the project):

```bash
mamba activate ml

```

### 2. Save the Trained Model

Before running the standalone script, make sure your trained model and feature list are exported from your Jupyter notebook:

```python
import pickle

model_data = {'model': model, 'features': features}
with open('model/lightgbm_wc2026_model.pkl', 'wb') as f:
    pickle.dump(model_data, f)

```

### 3. Run the Interactive Predictor

You can predict any specific match outcome directly from your terminal without opening Jupyter:

```bash
python predict.py

```

**Example Output:**

```text
📊 PREDICTING: Spain vs Germany
ELO Rating: Spain (1945) | Germany (1820)
Expected Goals (λ): 1.64 - 1.12
--------------------------------------------------
🟢 Win Spain: 51.2%
🟡 Draw: 23.4%
🔵 Win Germany: 25.4%
--------------------------------------------------
🎯 Most Likely Score: 1:1 (Probability: 12.3%)

```

---

## 📈 Tournament Simulation Features

The simulation strictly reflects the official **48-team World Cup 2026 format**:

* **12 Groups** of 4 teams each.
* Top 2 teams from each group + the **8 best third-placed teams** advance to the Round of 32.
* Dynamic penalty shoot-out fallback based on ELO safety thresholds for knockout stages.

### Performance Optimization (The Precompute Trick)

Instead of invoking the LightGBM `.predict()` method inside the nested loops of 1,000 Monte Carlo runs (which causes massive overhead), the pipeline **pre-calculates $\lambda$** for all possible pairs of the 48 tournament teams upfront. The simulation queries a highly optimized Python dictionary cache, making it blindingly fast.

---

## 📋 Data & Model Versioning Note

The `.gitignore` is pre-configured to exclude large raw binaries and CSV datasets (`model/*.pkl`, `data/archive/*.csv`) keeping the repository clean and lightweight.

```

---
