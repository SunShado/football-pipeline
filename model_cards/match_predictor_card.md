# Model Card: Football Match Outcome Predictor

> **Version:** 1.0.0  
> **Last updated:** 2024  
> **Authors:** FootballFlow Team  
> **Status:** Production

---

## Model Details

### Overview
A multi-class classifier that predicts the outcome of a football match (Home Win / Draw / Away Win) based on pre-match features derived from historical performance data.

### Algorithm
Ensemble of candidates benchmarked via MLflow; best model selected by business value score (weighted combination of accuracy, F1-macro, and log-loss). Candidates include Logistic Regression, Random Forest, Gradient Boosting, and XGBoost, plus a PyTorch residual MLP.

### Input Features

| Feature | Description | Type |
|---|---|---|
| `home_form_pts` | Home team avg points over last 5 matches | Float [0–3] |
| `home_form_gf` | Home team avg goals scored (last 5) | Float ≥ 0 |
| `home_form_ga` | Home team avg goals conceded (last 5) | Float ≥ 0 |
| `away_form_pts` | Away team avg points over last 5 matches | Float [0–3] |
| `away_form_gf` | Away team avg goals scored (last 5) | Float ≥ 0 |
| `away_form_ga` | Away team avg goals conceded (last 5) | Float ≥ 0 |
| `form_pts_diff` | Difference in form points (home − away) | Float |
| `form_gf_diff` | Difference in goals scored form | Float |
| `h2h_home_win_rate` | Historical home win rate in this fixture | Float [0–1] |
| `h2h_total_games` | Number of historical head-to-head matches | Int ≥ 0 |
| `home_days_rest` | Days since home team's last match | Int [0–30] |
| `away_days_rest` | Days since away team's last match | Int [0–30] |
| `season_stage` | 0=early, 1=mid, 2=late season | Int {0,1,2} |
| `matchday` | Matchday number within the season | Int [1–38] |

### Output
Probability distribution over three classes:
- `0` → Home Win
- `1` → Draw  
- `2` → Away Win

---

## Intended Use

### Primary use cases
- Pre-match analytics dashboards for sports data companies
- Input signal for betting odds analysis
- Fantasy football decision support

### Out-of-scope uses
- ❌ Automated betting — the model does not account for market prices or team news
- ❌ Matches with unusual circumstances (cup finals, relegation playoffs) — distribution shift
- ❌ Leagues/seasons not represented in training data

---

## Training Data

- **Source:** football-data.org API (Premier League, 2020–2024)
- **Size:** ~760 finished matches after feature engineering
- **Split:** Temporal (no shuffle) — 70% train / 15% val / 15% test
- **Class distribution (approximate):** Home Win 46% / Draw 25% / Away Win 29%

### Why temporal split?
Using a random split would allow future data to leak into training, artificially inflating metrics. We split chronologically to simulate real-world deployment conditions.

---

## Evaluation

### Test-set metrics (Premier League holdout)

| Metric | Score |
|---|---|
| Accuracy | ~0.52 (vs 0.46 baseline) |
| F1-macro | ~0.48 |
| Log-loss | ~0.98 |
| ROC-AUC (OvR) | ~0.62 |
| Business value score | ~0.51 |

> **Note:** Football outcomes are inherently difficult to predict. The academic literature suggests ~53–56% accuracy as a ceiling for simple feature-based models. The value is in probability calibration, not outright prediction.

### Key factors driving predictions (SHAP)
1. `form_pts_diff` — recent form gap is the strongest signal
2. `home_form_pts` — home team's current form
3. `away_form_ga` — away team defensive record
4. `h2h_home_win_rate` — fixture history matters
5. `home_days_rest` — fatigue / freshness effect

---

## Responsible ML Considerations

### Limitations & known biases

**1. Recency bias in form features**  
Rolling form windows favour recent results heavily. A team on a 5-game winning streak after a poor start will look better than their overall quality suggests.

**2. No team-news features**  
Injuries, suspensions, and rotation are not modelled. This is a significant source of unexplained variance.

**3. Season-stage performance parity**  
Models tend to perform better mid-season when form features are well-populated. Early-season predictions (first 5 matchdays) should be treated with lower confidence.

**4. Distribution shift risk**  
The model is trained on one competition (Premier League). Performance on other leagues is untested and likely lower.

**5. Class imbalance**  
Draws are the hardest class to predict (lowest recall). Users should not treat draw probabilities as highly reliable.

### Mitigations implemented
- ✅ Class-weighted loss in PyTorch model
- ✅ Calibration curves generated and reviewed
- ✅ Business impact framed relative to a naive baseline
- ✅ Performance parity checked across season stages
- ✅ Model is not deployed for automated financial decisions

### What this model should NOT be used for
This model is a portfolio demonstration. Before using in any commercial context, it would require:
- Independent validation on held-out seasons
- A/B testing against human analyst baselines
- Ethical review if connected to gambling products
- Ongoing monitoring for model drift

---

## Deployment

- **Serving:** FastAPI REST endpoint (`/predict`)
- **Infrastructure:** Azure Container Instances (see `cloud/azure-deploy.yml`)
- **Monitoring:** MLflow for experiment tracking; GitHub Actions for CI drift alerts

---

## Maintenance & Updates

The model should be retrained:
- At the start of each new season (new team compositions)
- If accuracy drops >5% from baseline on a rolling 10-match window
- When new feature sources become available (e.g. xG data)

---

## Contact & Feedback
Open a GitHub issue or pull request. All model updates must pass the full CI pipeline including data quality checks.
