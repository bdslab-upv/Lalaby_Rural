# Lalaby

## Background

Perceived health and quality of life in older adults fluctuate with daily functioning, routines, and context, yet clinical assessments rarely capture this day-to-day variability. Digital phenotyping, combining brief self-reports with passive smartphone sensing, may offer a low-burden approach to capturing behavioral and contextual markers of health in everyday life. However, evidence remains limited on whether passive smartphone features are associated with daily self-perceived health among older adults living in rural settings under real-world data-collection conditions.

## Objective

To examine whether passively collected smartphone sensing features are associated with daily self-perceived health among older adults living in rural Spain.

## Methods

An exploratory, longitudinal, naturalistic study using the **Lalaby** smartphone app across seven rural municipalities in Spain. Passive sensing streams included accelerometer-derived activity, steps, GPS mobility, ambient light, mobile data traffic, and call-related information. Local weather variables were aligned to the same daily windows.

Daily self-perceived health was assessed with a single app-based item (*'How are you today?'*) and dichotomized as Very good/Good versus Fair/Bad. Sensing data were harmonized into questionnaire-anchored 24-hour windows, from which behavioral, contextual, and mobility features were extracted.

Associations were estimated using **weighted logistic generalized linear mixed models** with participant-specific random intercepts and a within–between decomposition. Models adjusted for age, BMI, gender, and weekend, and completeness-based weights were used to account for heterogeneous sensing coverage.

## Key Findings

Of 241 participants, 112 contributed sufficient data. Within individuals:
- **Warmer nighttime temperatures** → 24%–29% lower odds of the modeled outcome (OR 0.71–0.76)
- **Higher light use** → 14%–19% lower odds (OR 0.81–0.86)
- **Higher daytime received data** → 14%–20% higher odds (OR 1.14–1.20)
- **Greater max distance from home** → 30%–32% lower odds (OR 0.68–0.70)

Between-person associations were weaker and less stable.

## Setup

### Python

```bash
pip install -r requirements.txt
```

Key dependencies: `torch`, `pandas`, `numpy`, `optuna`, `scikit-learn`, `scipy`.

### R

```r
install.packages(c("lme4", "ggplot2", "ggrepel", "dplyr", "scales", "mice", "svglite"))
```

## Running the Analysis

### R pipeline (publication)

```r
source("analysis_pipeline.R")
```

Runs MICE imputation, sensitivity analysis (γ = 0, 0.5, 1, 2), univariate screening with FDR correction, and final multivariable GLMMs with profile likelihood CIs.

### Python pipeline (ML models)

```bash
python main.py
```

Runs CNN-LSTM hyperparameter optimization with Optuna and evaluates against a per-user mean baseline.

## License

This analysis code is provided for research purposes.
