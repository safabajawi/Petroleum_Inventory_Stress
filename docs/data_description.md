# Supplementary data description

## S1. Data and observation assignment

### S1.1 United States weekly data

The source input consists of six EIA Friday-dated weekly series and Atlantic historical HURDAT2 track observations (NOAA/National Hurricane Center). The bundled source files preserve their original names and content. From 1 January 2010 through 26 December 2025, the common Friday calendar contains **835 weeks**. EIA XLS files are read using sheet `Data 1`, skipping the two introductory rows; dates and numeric values are parsed, repeated dates retain the last record, and histories are joined on the common calendar. Nonpositive stocks and refinery inputs are excluded from the coverage measure. EIA monthly or annual aggregate values are not substituted for missing weekly observations.

The HURDAT2 parser retains 2009–2025 Atlantic track observations and aggregates them by week ending Friday. Exposure includes track points in the Gulf bounding box (18–31°N, 98–81°W) or within 350 km of an illustrative offshore point (27.5°N, 91°W), or within 250 km of an illustrative coastal point (29.5°N, 91°W). The two illustrative points are not physical asset locations. Weekly exposure variables are track-record count, distinct-storm count, maximum wind, record count with wind >=64 knots, offshore-near records and coastal-near records. Weeks with no qualifying observations have zero exposure. The model uses lagged and four-week prior weather aggregates, not contemporaneous storm measurements.

The 98 EIA-derived predictors (including coverage features) and 18 supplementary weather features are identified in `us_feature_sets.csv`. WTI-price features are conservatively shifted by one week before other transformations. Missing EIA features, where the target remains valid, are imputed by the median within the development partition only, with missing-value indicators, inside the Random Forest pipeline. Predictors in the exported table remain pre-imputation.

For each quantile q in {0.10, 0.20, 0.30}, the coverage threshold uses 104 historical weeks including the origin week and at least 78 observed values. An origin is eligible when coverage is at or above its threshold and all one- or four-week outcome observations are available. Positive labels require a future crossing below the origin-frozen threshold. Weather predictor history must also be available. Outcome timing is based on calendar weeks, not successive nonmissing rows.

For each of the 18 combinations of quantile, horizon and test era, the source code assigns all eligible origins in the test calendar years to testing. Past origins whose outcomes end strictly before the test era form the history; the last 25% of that history is the score-calibration partition (recorded as `validation` in the split table). Training origins must have completed their outcome windows strictly before the calibration partition's first origin. The 2018–2019, 2020–2022 and 2023–2025 test eras are evaluated separately.

- `data/processed/us_eia_noaa_weekly.csv`: merged raw-value calendar and weekly exposure summaries.
- `data/model_inputs/us_origin_features.csv`: labeled eligible origins by quantile and horizon (3,281 rows), with pre-imputation features.
- `data/model_inputs/us_feature_sets.csv`: authoritative feature membership for EIA-only and EIA+NOAA models.
- `data/splits/us_split_assignments.csv`: 7,796 assignment rows recording date, quantile, horizon, era, partition and label.
- `data/splits/us_split_summary.csv`: 18 completed scenarios, including row and positive-label counts.
- `data/splits/us_skipped_scenarios.csv`: any infeasible cases (none in the archived design).

### S1.2 International monthly JODI data

The archived input is `data/processed/jodi_monthly_43_countries_2008_2025.csv`, comprising **9,288 country–month records** (43 economies × 216 months, January 2008–December 2025). The raw source archive contains the original annual JODI files for 2008–2025 and the country notes. The reconstruction is restricted to the archived 43-country study cohort; it does not claim to reconstruct an undocumented initial country-selection search.

The source records are filtered to product CRUDEOIL and closing stocks (CLOSTLV, KBBL), refinery intake (REFINOBS, KBD and KBBL), production (INDPROD, KBBL), imports (TOTIMPSB, KBBL), and exports (TOTEXPSB, KBBL). The prepared daily-intake field is the source KBD value, with the corresponding monthly KBBL volume also retained. Placeholder/non-numeric observation values are treated as missing. The code checks uniqueness of the country/month/flow/unit source records before pivoting. Assessment codes for stocks and daily refinery intake are preserved; they are not predictors. A complete country–month index is retained. The archived descriptive coverage field is rounded to nine significant digits and allows observed zero stocks when intake is positive. The learning code explicitly recalculates coverage after treating nonpositive stocks or intake as unavailable; it yields **9,164** positive stock/intake pairs. This distinction explains why 9,175 descriptive coverage values are computable in the archived input, whereas 9,164 are eligible for positive-coverage construction.

The supplied raw-to-panel replication script reproduces the exact SHA-256 checksum of the archived CSV. It preserves the existing country cohort and source-snapshot identifier.

The primary definition is Q20 with alternative Q10 and Q30 sensitivity settings. For each country, the historical threshold is the empirical quantile of the preceding 24 months, excluding the origin month and requiring at least 18 valid coverage observations. Eligibility requires finite positive threshold, currently non-stressed coverage and all future outcome months observed. For horizon h in {1,3}, the positive label denotes at least one future month below the origin-specific threshold; its event ID records the first crossing month and country. The label is an onset of low coverage, not an externally verified physical disruption.

The exported features preserve the original 25 relative/calendar predictors and five log-scale absolute predictors. The former include current coverage gap and rolling rank, one- and three-month coverage changes, stocks and crude flows relative to monthly refinery intake, calendar sine/cosine, and relative changes plus deviations from trailing flow means. Relative changes and relative deviations are clipped as implemented in the code. Absolute predictors are log1p of nonnegative reported volumes/rates. XGBoost handles remaining missing predictors; the feature and split tables are pre-augmentation. SIL uses the relative/calendar predictors; conventional XGBoost and CSA use all 30. CSA and EBL transform or weight training observations inside the original model implementation only.

The 12 scenarios per quantile include pooled and unseen-country testing at one- and three-month horizons in both eras, and small-to-large / large-to-small transfer at the three-month horizon in both eras. For 2020–2022 the validation starts in 2018-01; for 2023–2025 it starts in 2021-01. Training and validation only contain origins whose future outcome windows finish strictly before the subsequent partition begins. The test partitions are calendar-origin windows 2020-01–2022-12 and 2023-01–2025-12, subject to eligibility and complete outcomes. Test origin windows may extend beyond an era boundary if the required outcome months exist, exactly as implemented in the original study. The same calendar and group rules apply to alternative quantiles; actual eligible rows can change when q changes.

- `data/model_inputs/jodi_origin_features.csv`: 37,015 labeled origin rows by quantile and horizon, each stored once.
- `data/model_inputs/jodi_feature_sets.csv`: exact feature membership by model family.
- `data/splits/jodi_split_assignments.csv`: 144,545 observation assignments by quantile, setting, era and horizon.
- `data/splits/jodi_split_summary.csv`: all 36 scenario counts and positive-label counts; the 12 Q20 rows correspond to the principal experiment.
- `data/splits/jodi_country_groups.csv`: per-era scale grouping, historical median intake, and fixed unseen-country membership.

### S1.3 Recovering model datasets

Model-input tables store each eligible origin once per quantile/horizon. The split-manifest approach avoids duplicating the same feature rows across overlapping settings. Filter the split table by one complete scenario, and join the selected assignments to the feature table on the unique keys listed below.

| Environment | Scenario filters | Join key |
|---|---|---|
| U.S. | quantile, horizon_weeks, test_era, split | quantile, horizon_weeks, date |
| International | quantile, setting, era, horizon, split | quantile, horizon, country, month |

Example for the Q20 JODI pooled 2020–2022 three-month training dataset:

```python
import pandas as pd
x = pd.read_csv("data/model_inputs/jodi_origin_features.csv")
m = pd.read_csv("data/splits/jodi_split_assignments.csv")
selected = m.query("quantile == 0.20 and setting == 'pooled' and era == '2020-2022' and horizon == 3 and split == 'train'")
keys = ["quantile", "horizon", "country", "month"]
train = selected.merge(x, on=keys, how="left", validate="one_to_one", suffixes=("_assignment", ""))
assert (train.label_assignment == train.label).all()
feature_sets = pd.read_csv("data/model_inputs/jodi_feature_sets.csv")
X = train[feature_sets.loc[feature_sets.conventional_XGBoost, "feature"]]
y = train["label"]
```

Identifiers, split indicators, future outcome timestamps, targets, event IDs and the historical rule score must not be passed as predictors unless explicitly included in the relevant published feature list. For the primary data the assignments are independent of model configuration and training seed. Augmented copies, event weights and learned imputation parameters are computed on training data by the original modeling code, not included as materialized test data. Parameter sensitivity uses the corresponding Q20 pooled three-month training/validation assignments and does not create a new test-selection procedure.

## S2. Variable definitions and geographic groups

The accompanying `data_dictionary.csv` provides the variable name, description, unit and role for the processed data, engineered features, basis feature sets and assignments. `country_classification.csv` lists all 43 study economies using the names from the source JODI country notes. The pooled setting includes every listed economy; the fixed unseen-country holdout includes nine, with 34 for training/validation. The cross-scale groups use the median positive daily refinery intake computed strictly before each era's validation start (21 smaller and 22 larger); the two directions reverse the train/validation and test groups. There are no independent replications implied by overlapping settings.

## S3. Reproducibility code

The README identifies the original experiment notebooks, the revised sensitivity notebooks, dataset export and reconstruction scripts, and the separate paired-bootstrap and operational-relevance scripts. The experiment notebooks retain the implemented modeling decisions; filenames and presentation have been standardized for publication. The revised analysis computes 5,000 six-month moving-block resamples (pointwise 95% percentile intervals) from paired saved predictions; it does not change or refit the predictions. The operational diagnostic uses the primary pooled one-month Q20 test assignments in both eras with observed follow-up values and comparisons of gross production plus imports expressed as daily rates. It is descriptive and does not validate physical disruptions.

See `verification.md` for exact checks already completed on the supplied archived materials and for the remaining provenance limitations.
