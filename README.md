# Credit Underwriter

Should we lend to this person? This project answers that for a personal loan application with four things: a **decision** (approve, refer to an analyst, decline), a **probability of default**, a **risk grade** (A to G), and the **reasons**, each with its exact contribution to the score. It merges two portfolio briefs: an AI credit underwriter with a decision app (project 40) and explainable credit scoring with SHAP (project 53).

All numbers come from `outputs/metrics.json`, which `src/report.py` writes.

Demo video: [outputs/demo.mp4](outputs/demo.mp4)

## The question and the answer

The model is trained on 453,804 Lending Club loans issued 2007-2014, calibrated on the 375,543 issued in 2015, and tested on the 293,057 issued in 2016. It never saw a 2016 loan, so the test is out of time, the way a lender would actually use it.

- **Ranking.** On 2016 loans the glass-box model reaches an AUC of 0.661, against 0.597 for the FICO score alone and 0.662 for an unrestricted gradient-boosted model. Making the model fully explainable costs 0.0017 of AUC.
- **Money.** With a 12% gain on a repaid loan and a 60% loss on a default, lending breaks even at a probability of default of 16.7%. The policy approves 32% of 2016 applicants, and those loans return **+3.1%** per dollar lent. Approving the same share by FICO cut-off (707+) returns -0.1%; lending to everyone returns -5.8%.
- **Reasons.** Because the model is a sum of one curve per factor, each reason is an exact contribution, not an approximation. TreeSHAP on the unrestricted model ranks the same factor first for 89% of 50,000 test applicants.
- **Fairness.** No location, sex, age or nationality enters the model. Adding the state of residence would raise the full model's AUC only to 0.665.

![Model performance](outputs/charts/model_performance.png)

## The app

`outputs/underwriter.html` is one self-contained page. Enter an applicant (income, loan amount, debt-to-income, FICO, years in job, purpose, home ownership) and it shows:

- the decision, probability of default, grade and expected value per dollar;
- the factors that raised the risk, in plain language with the applicant's percentile;
- a contribution chart for every factor, where this applicant sits among 2016 applicants, and the model's response curve for any factor;
- sliders for the gain if repaid, the loss if the borrower defaults and the width of the refer band, so the policy follows the lender's own economics;
- a batch mode that scores a CSV of applicants.

The page runs `app/engine.js`, a line-by-line port of `src/underwrite.py`. `tests/parity_test.js` runs both on 6,000 cases (2,000 test applicants under three economic settings) and compares every probability, grade, decision, reason, contribution, formatted value and percentile; then it opens the page in Chromium and checks what it shows.

## Method

**Data.** The [Lending Club granting-model dataset](https://zenodo.org/records/11295916) keeps only loans that ended fully paid or charged off, and only what was known at application time. Lending Club's interest rate and grade are left out because they are the output of Lending Club's own risk model. Loans issued in 2017-2018 (225,277) are excluded: many had not yet run to term when the data was collected, so those years over-represent early defaults and early payoffs.

**Features.** Annual income, debt-to-income (excluding the new loan and the mortgage, as Lending Club defined it; values of 100 or more are treated as missing), loan amount, loan size relative to income, FICO, years in the current job, purpose (14 categories) and home ownership.

**Models.**

1. A weight-of-evidence scorecard: each numeric variable cut into ten bins, a logistic regression on the bin log-odds. This is the industry baseline.
2. A full gradient-boosted model (LightGBM, 218 trees, early-stopped on 2015).
3. The glass box: the same booster restricted to trees with a single split (733 stumps), with monotone constraints so a higher FICO or income can never raise the risk and a higher debt-to-income or loan-to-income can never lower it. Summing the stumps by feature gives one step function per factor, exported to JSON; the export reproduces LightGBM's raw score to 8e-15.

Each score is calibrated with isotonic regression on 2015 loans.

**Decision rule.** The expected value per dollar is (1 - PD) x gain - PD x loss, so lending pays when PD < gain / (gain + loss). Applicants within 2.5 points of that break-even are referred to a person.

**Explanations.** A factor's contribution is its curve's value for this applicant minus the curve's average over the training set, in log-odds. For an additive model this is the exact Shapley value, so the contributions add up to the score. To check that the glass box is not hiding anything, the unrestricted model is explained with TreeSHAP (`pred_contrib`) and the two are compared.

![Shape functions](outputs/charts/shape_functions.png)

![Explanations](outputs/charts/explanations.png)

## Results

| Model (2016 loans) | AUC | Gini | KS | Brier |
|---|---|---|---|---|
| FICO score alone | 0.597 | 0.193 | 0.144 | n/a |
| Weight-of-evidence scorecard (logistic) | 0.660 | 0.320 | 0.226 | 0.1698 |
| Glass-box GBM (one stump per tree, monotone) | 0.661 | 0.321 | 0.228 | 0.1698 |
| Full gradient-boosted trees | 0.662 | 0.325 | 0.231 | 0.1696 |

2016 defaults ran at 23.3%, against 20.2% in 2015 and 17.0% in the training years. The ranking held: the population stability index of the score from training to test is 0.0011, and quarterly AUC in 2016 stayed between 0.657 and 0.666. The level did not: every risk grade defaulted more than predicted. A lender would recalibrate on the latest vintage before using it.

| Grade | PD band | Share of 2016 | Predicted PD | Actual default rate |
|---|---|---|---|---|
| A | 0% to 5% | 3.6% | 3.4% | 4.6% |
| B | 5% to 10% | 11.0% | 7.7% | 10.2% |
| C | 10% to 15% | 22.6% | 12.9% | 16.2% |
| D | 15% to 20% | 19.9% | 17.7% | 21.5% |
| E | 20% to 30% | 29.0% | 24.3% | 28.6% |
| F | 30% to 40% | 11.9% | 34.2% | 39.8% |
| G | 40% to 100% | 2.0% | 43.9% | 50.3% |

![Economics](outputs/charts/lending_economics.png)

The 3D chart below repeats the policy under every combination of gain and loss: the surface is the realised return per dollar and the colour is the share approved.

![Policy surface](outputs/charts/policy_surface_3d.png)

### German Credit check

On the 1,000-applicant [German Credit](https://www.openml.org/d/31) data (five repetitions of 5-fold cross-validation, cost 5 for approving a bad loan and 1 for declining a good one):

| Inputs | Logistic AUC | Glass-box GBM AUC | Cost per applicant (glass box) | Approve everyone |
|---|---|---|---|---|
| All 20 attributes | 0.782 | 0.778 | 0.539 | 1.50 |
| Without sex, age and nationality | 0.776 | 0.777 | 0.547 | 1.50 |

Removing the protected attributes changes the glass box's AUC by -0.000.

## Limits

- Only approved loans are in the data. The model learns who defaults among people Lending Club accepted, not among all applicants (reject inference is not attempted).
- AUC around 0.66 is typical for application-only data without bureau detail; FICO already summarises most of the credit file.
- The gain and loss are simple assumptions per dollar, not a cash-flow model with prepayment and recoveries.
- This is a portfolio project, not a lending product, and it is not financial advice.

## Run it

```
pip install -r requirements.txt
python -m playwright install chromium
python src/fetch.py          # downloads the two datasets into data/raw (about 170 MB, not in the repo)
python src/report.py         # models, metrics, model.json, parity cases, app and charts (about 2 minutes)
pytest -q tests
node tests/parity_test.js    # needs: npm install playwright
python src/video.py          # demo video, needs ffmpeg
```

## Files

- `src/features.py` features and the time split
- `src/models.py` scorecard, gradient boosting, the glass-box export and calibration
- `src/underwrite.py` decision, grade, expected value and reasons for one applicant
- `src/report.py` training, test metrics, economics, stability, explanations and the German Credit check
- `src/parity.py`, `app/engine.js`, `app/index.html`, `src/build_app.py` the app and its parity cases
- `src/charts.py`, `src/video.py` charts and demo

## Development process and use of AI

I built this with Claude (Anthropic) as a pair programmer. I set the problem, the decision rule and what the app had to show. Claude helped write the code, the JavaScript port and the tests. The choices that mattered were checked, not assumed. The export of the glass box is tested against LightGBM. The JavaScript engine is tested against Python value by value. The out-of-time test, the comparison with TreeSHAP and the stability tables were added so the model's weaknesses (the 2016 calibration drift) show up in the results instead of being hidden.

## Sources

- Lending Club granting-model dataset, Zenodo record 11295916 (CC BY 4.0): https://zenodo.org/records/11295916
- Hofmann, H. Statlog (German Credit Data), UCI Machine Learning Repository; OpenML dataset 31: https://www.openml.org/d/31
- Lundberg, S. et al. (2020). From local explanations to global understanding with explainable AI for trees. Nature Machine Intelligence 2, 56-67.
- Lou, Y., Caruana, R., Gehrke, J., Hooker, G. (2013). Accurate intelligible models with pairwise interactions. KDD.
- Siddiqi, N. (2017). Intelligent Credit Scoring, 2nd ed. Wiley (weight of evidence and scorecards).
- Ke, G. et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. NeurIPS.
- Consumer Financial Protection Bureau, Regulation B (ECOA), 12 CFR 1002.9, adverse action notices.
