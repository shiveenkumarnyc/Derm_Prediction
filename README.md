# Dermatology & Vitamin D Prediction Engine

A standalone browser-based machine learning tool that estimates melanoma relative risk and vitamin D response using pre-trained models from clinical study data.

The main app is now self-contained in `index.html`, so it can be opened directly from Finder or a browser without installing dependencies.

## Models

### Melanoma Relative Risk (3-Model Ensemble)

| Study | Type | Participants | Key Predictors | Accuracy |
|-------|------|-------------|----------------|----------|
| **Cho 2005** | Prospective cohort | 3,035 | Age, sex, family history, nevi, sunburns, hair color, UV | 82.6% |
| **Holly 1987** | Case-control | 260 | Nevi count, dysplastic nevi, sunburns, hair, prev. skin cancer | 73.5% |
| **Landi 2001** | Case-control | 362 | Hair/eye/skin color, tanning, dysplastic nevi, nevi, sunburns, sunbed | 72.9% |

User inputs are passed through all three logistic regression models and the ensemble average determines a Low / Moderate / High risk category.

### Vitamin D Response

| Model | Dataset | Method | R² / Accuracy |
|-------|---------|--------|---------------|
| **UV Photosynthesis** | 30 healthy participants | Linear + Logistic Regression | R²=0.68, Class=96.7% |
| **Kidney Disease (CKD)** | 4 patients × 3 timepoints | Multi-output Linear Regression | R²>0.95 (all targets) |

## Quick Start

### Open directly

Double-click `index.html`, or open it from your browser with:

```bash
open index.html
```

### Optional local server

If your browser restricts local files, serve the folder:

```bash
python3 -m http.server 8000
```

Then visit `http://localhost:8000`.

### Legacy Vite workflow

The original React/Vite source remains in `src/`. If you want to run or rebuild that version, install Node dependencies first:

```bash
# Install dependencies
npm install

# Start dev server
npm run dev

npm run build
```

## Tech Stack

- **Frontend:** Standalone HTML/CSS/JavaScript app
- **Legacy source:** React 18 + Vite files remain in `src/`
- **ML Models:** scikit-learn (coefficients pre-computed and embedded in JS)
- **Styling:** Inline CSS with CSS variables

No backend required — all models run entirely client-side.

## Project Structure

```
dermatology-prediction-engine/
├── index.html              # Standalone app entry point
├── package.json            # Dependencies & scripts
├── vite.config.js          # Vite configuration
├── README.md               # This file
└── src/
    ├── main.jsx            # React entry point
    └── App.jsx             # Main application (models + UI)
```

## Data Sources

All models were trained on synthetic/structured datasets derived from published clinical studies:

- Cho et al. (2005) — "Risk Factors and Individual Probabilities of Melanoma for Whites"
- Holly et al. (1987) — "Number of melanocytic nevi as a major risk factor for malignant melanoma"
- Landi et al. (2001) — Melanoma risk in Mediterranean populations (BJC)
- Photosynthesis study — UV exposure and vitamin D production in healthy participants
- Krause et al. (2018) — "Partial Body UV Exposure in Chronic Kidney Disease" (Anticancer Research)

## Disclaimer

This tool is for **research and demonstration purposes only**. It is not intended for clinical decision-making. The datasets contain synthetic/structured data based on reported study variables and trends. Consult a healthcare professional for medical advice.
