"""Export model-input rows and split assignments for the original and threshold-sensitivity international designs.
No model fitting, no synthetic augmentation and no test-data selection. Exact feature and split implementations
are adapted from jodi_threshold_sensitivity.ipynb.
Run: python code/data_preparation/export_jodi_model_inputs.py
"""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from IPython.display import display
ROOT=Path(__file__).resolve().parents[2]
file_path=ROOT/'data/processed/jodi_monthly_43_countries_2008_2025.csv'
OUT=ROOT/'data'
SEEDS = [11, 23, 37, 51, 73]
HORIZONS = [1, 3]
# Run Q20 first as an audit of the original specification.
QUANTILES = [0.20, 0.10, 0.30]
PRIMARY_QUANTILE = 0.20
WINDOW_MONTHS = 24
MIN_HISTORY = 18
CSA_AUGMENTED_COPIES = 2
CSA_LOG_SCALE_STD = 0.75
N_ESTIMATORS = 240
COUNTRY_SPLIT_SEED = 42
REVIEW_BUDGET = 0.20
ERAS = [
    {'era': '2020-2022', 'val_start': '2018-01', 'test_start': '2020-01', 'test_end': '2022-12'},
    {'era': '2023-2025', 'val_start': '2021-01', 'test_start': '2023-01', 'test_end': '2025-12'},
]
SETTINGS = ['pooled','unseen_country','small_to_large','large_to_small']
raw = pd.read_csv(file_path)
needed = ['country', 'month', 'crude_stocks_kbbl', 'refinery_intake_kbd',
          'crude_production_kbbl_month', 'crude_imports_kbbl_month',
          'crude_exports_kbbl_month']
missing = sorted(set(needed) - set(raw.columns))
if missing:
    raise ValueError(f'Input CSV missing columns: {missing}')
if raw.duplicated(['country', 'month']).any():
    raise ValueError('Duplicate country-month combinations found. Inspect before proceeding.')
raw['country'] = raw['country'].astype(str).str.strip()
raw['month'] = pd.PeriodIndex(raw['month'].astype(str), freq='M')
raw = raw.sort_values(['country', 'month']).reset_index(drop=True)
for c in needed[2:]:
    raw[c] = pd.to_numeric(raw[c], errors='coerce')

# Zero stocks are treated as missing; the source snapshot already flags unusable coverage.
raw.loc[raw['crude_stocks_kbbl'] <= 0, 'crude_stocks_kbbl'] = np.nan
raw.loc[raw['refinery_intake_kbd'] <= 0, 'refinery_intake_kbd'] = np.nan
raw['coverage'] = raw['crude_stocks_kbbl'] / raw['refinery_intake_kbd']
raw['coverage'] = raw['coverage'].replace([np.inf, -np.inf], np.nan)

countries = sorted(raw['country'].unique())
assert len(countries) == 43, f'Expected 43 countries; found {len(countries)}'
assert str(raw['month'].min()) == '2008-01' and str(raw['month'].max()) == '2025-12'
assert len(raw) == 43 * 216, f'Expected a 43x216 country-month grid; got {len(raw)} rows'

file_sha256 = hashlib.sha256(Path(file_path).read_bytes()).hexdigest()
print('Rows:', len(raw), '| Countries:', len(countries), '| Coverage available:', raw['coverage'].notna().sum())
print('Sample:', ', '.join(countries[:14]), '...')
print('SHA256:', file_sha256)
display(raw.head(3))

base_panel=raw.copy(deep=True)
def build_threshold_panel(q):
    global raw, PRIMARY_QUANTILE, feature_free, feature_absolute, feature_baseline
    PRIMARY_QUANTILE = float(q)
    raw = base_panel.copy(deep=True)
    def clean_ratio(num, den):
        den = den.where(den.abs() > 1e-9)
        z = num / den
        return z.replace([np.inf, -np.inf], np.nan)

    def relative_change(s, k):
        lag = s.groupby(raw['country'], sort=False).shift(k)
        z = clean_ratio(s - lag, lag)
        return z.clip(lower=-5.0, upper=5.0)

    # Exact monthly ordering for group operations.
    raw['threshold'] = raw.groupby('country', sort=False)['coverage'].transform(
        lambda s: s.shift(1).rolling(WINDOW_MONTHS, min_periods=MIN_HISTORY).quantile(PRIMARY_QUANTILE))
    raw['eligible'] = (raw['coverage'].notna() & raw['threshold'].notna() &
                       (raw['threshold'] > 0) & (raw['coverage'] >= raw['threshold']))
    raw['rule_score'] = clean_ratio(raw['threshold'] - raw['coverage'], raw['threshold'])
    raw['rule_score'] = raw['rule_score'].where(raw['eligible'])

    # Label: require ALL months in the horizon to be nonmissing.
    for h in HORIZONS:
        future = np.column_stack([raw.groupby('country', sort=False)['coverage'].shift(-k).to_numpy()
                                  for k in range(1, h + 1)])
        future_complete = np.isfinite(future).all(axis=1)
        crosses = future < raw['threshold'].to_numpy()[:, None]
        any_cross = crosses.any(axis=1)
        valid = raw['eligible'].to_numpy() & future_complete
        raw[f'y_h{h}'] = np.where(valid, any_cross.astype(float), np.nan)
        first_k = np.where(any_cross, np.argmax(crosses, axis=1) + 1, 0)
        # Assign positives to first crossing of their origin-specific frozen threshold.
        raw[f'event_id_h{h}'] = np.where(valid & any_cross & (first_k > 0),
            raw['country'] + ':' + (raw['month'] + first_k).astype(str), None)

    feature_free = ['coverage_gap', 'coverage_rank', 'cov_change_1', 'cov_change_3',
                    'stocks_share_intake', 'production_share_intake', 'imports_share_intake',
                    'exports_share_intake', 'season_sin', 'season_cos']
    raw['coverage_gap'] = clean_ratio(raw['coverage'] - raw['threshold'], raw['threshold'])
    raw['cov_change_1'] = relative_change(raw['coverage'], 1)
    raw['cov_change_3'] = relative_change(raw['coverage'], 3)
    raw['coverage_rank'] = raw.groupby('country', sort=False)['coverage'].transform(
        lambda s: s.rolling(24, min_periods=12).apply(lambda z: np.mean(z <= z[-1]), raw=True))

    n_days = raw['month'].dt.days_in_month.astype(float)
    monthly_intake = raw['refinery_intake_kbd'] * n_days
    raw['stocks_share_intake'] = clean_ratio(raw['crude_stocks_kbbl'], monthly_intake)
    for name, source in [('production','crude_production_kbbl_month'), ('imports','crude_imports_kbbl_month'),
                         ('exports','crude_exports_kbbl_month')]:
        raw[f'{name}_share_intake'] = clean_ratio(raw[source], monthly_intake).clip(-20, 20)
    raw['season_sin'] = np.sin(2 * np.pi * raw['month'].dt.month / 12)
    raw['season_cos'] = np.cos(2 * np.pi * raw['month'].dt.month / 12)

    flow_cols = {'stocks': 'crude_stocks_kbbl', 'intake': 'refinery_intake_kbd',
                 'production': 'crude_production_kbbl_month',
                 'imports': 'crude_imports_kbbl_month', 'exports': 'crude_exports_kbbl_month'}
    for name, col in flow_cols.items():
        raw[f'{name}_chg1'] = relative_change(raw[col], 1)
        raw[f'{name}_chg3'] = relative_change(raw[col], 3)
        prior = raw[col].groupby(raw['country'], sort=False).transform(
            lambda s: s.shift(1).rolling(12, min_periods=6).mean())
        raw[f'{name}_rel12'] = clean_ratio(raw[col] - prior, prior).clip(-5, 5)
        raw[f'abs_{name}'] = np.log1p(raw[col].clip(lower=0))
        feature_free += [f'{name}_chg1', f'{name}_chg3', f'{name}_rel12']

    feature_absolute = [f'abs_{k}' for k in flow_cols]
    feature_baseline = feature_free + feature_absolute
    raw[feature_baseline] = raw[feature_baseline].replace([np.inf, -np.inf], np.nan)
    assert raw[feature_baseline].select_dtypes(include='number').shape[1] == len(feature_baseline)

    print('Scale-free features:', len(feature_free), '| Absolute features:', len(feature_absolute))
    for h in HORIZONS:
        y = raw[f'y_h{h}'].dropna().astype(int)
        print(f'H={h} | eligible complete origins={len(y):,}, positive windows={y.sum():,}, prevalence={y.mean():.3f}, distinct onset events={raw.loc[raw[f"y_h{h}"]==1,f"event_id_h{h}"].nunique():,}')
    display(raw[['country','month','coverage','threshold','eligible','rule_score'] +
                [f'y_h{h}' for h in HORIZONS]].head(29).tail(5))
    return raw
rng_country = np.random.default_rng(COUNTRY_SPLIT_SEED)
shuffled = np.array(countries)
rng_country.shuffle(shuffled)
heldout = sorted(shuffled[:9].tolist())
seen = sorted(set(countries) - set(heldout))

# Same training-period refinery-intake grouping rule as the original notebook.
scale_groups = {}
grouping_rows = []
for era in ERAS:
    val0 = pd.Period(era['val_start'], freq='M')
    hist = base_panel.loc[base_panel['month'] < val0, ['country','refinery_intake_kbd']]
    sizes = hist.groupby('country')['refinery_intake_kbd'].median().dropna().sort_values()
    if len(sizes) != len(countries):
        raise ValueError(f'{era["era"]}: incomplete historical market-scale group.')
    median_idx = len(sizes) // 2
    small = set(sizes.index[:median_idx])
    large = set(sizes.index[median_idx:])
    assert len(small) == 21 and len(large) == 22 and not (small & large)
    scale_groups[era['era']] = (small, large)
    for country in countries:
        grouping_rows.append({
            'era': era['era'], 'country': country,
            'unseen_country_group': 'held_out_test' if country in heldout else 'train_validation',
            'market_scale_group': 'small' if country in small else 'large',
            'historical_median_refinery_intake_kbd': float(sizes.loc[country])
        })

def masks_for_threshold(data, h, era, setting):
    months = data['month']
    v0 = pd.Period(era['val_start'], freq='M')
    t0 = pd.Period(era['test_start'], freq='M')
    t1 = pd.Period(era['test_end'], freq='M')
    labelled = data[f'y_h{h}'].notna() & data['rule_score'].notna()
    train = labelled & ((months + h) < v0)
    valid = labelled & (months >= v0) & ((months + h) < t0)
    test = labelled & (months >= t0) & (months <= t1)
    if setting == 'unseen_country':
        train &= data.country.isin(seen)
        valid &= data.country.isin(seen)
        test &= data.country.isin(heldout)
    elif setting in ('small_to_large', 'large_to_small'):
        small, large = scale_groups[era['era']]
        src, target = (small, large) if setting == 'small_to_large' else (large, small)
        train &= data.country.isin(src)
        valid &= data.country.isin(src)
        test &= data.country.isin(target)
    elif setting != 'pooled':
        raise ValueError(setting)
    assert not ((train & valid).any() or (train & test).any() or (valid & test).any())
    assert ((months[train] + h) < v0).all() and ((months[valid] + h) < t0).all()
    return {'train': train, 'validation': valid, 'test': test}

print('Held-out countries:', heldout)
print('Market-scale groups: 21 small / 22 large in each era.')
# Store the feature matrix once per quantile, horizon and origin; join to membership
# by (quantile, horizon, country, month) to recover each actual analytical partition.
features=[]; membership=[]; audits=[]
for q in QUANTILES:
    build_threshold_panel(q)
    qkey={'threshold':f'Q{int(round(100*q))}','quantile':q}
    for h in HORIZONS:
        eligible=raw.loc[raw[f'y_h{h}'].notna()&raw.rule_score.notna()].copy()
        cols=['country','month','coverage','threshold','rule_score',f'y_h{h}',f'event_id_h{h}']+feature_baseline
        f=eligible[cols].rename(columns={'threshold':'coverage_threshold_days',f'y_h{h}':'label',f'event_id_h{h}':'event_id'})
        f.insert(0,'quantile',q);f.insert(1,'horizon',h)
        f['last_outcome_month']=(f.month+h).astype(str)
        f['label']=f.label.astype(int)
        features.append(f)
    for setting in SETTINGS:
        for era in ERAS:
            for h in ([3] if setting in ('small_to_large','large_to_small') else HORIZONS):
                masks=masks_for_threshold(raw,h,era,setting)
                key={**qkey,'setting':setting,'era':era['era'],'horizon':h}
                parts={}
                for split,mask in masks.items():
                    p=raw.loc[mask,['country','month',f'y_h{h}',f'event_id_h{h}']].copy()
                    p=p.rename(columns={f'y_h{h}':'label',f'event_id_h{h}':'event_id'})
                    p['label']=p.label.astype(int)
                    for k,v in key.items():p[k]=v
                    p['split']=split
                    p['last_outcome_month']=(p.month+h).astype(str)
                    parts[split]=p
                    membership.append(p)
                tr,va,te=[parts[s] for s in ['train','validation','test']]
                audit={**key,'train_rows':len(tr),'validation_rows':len(va),'test_rows':len(te),
                    'train_positive':int(tr.label.sum()),'validation_positive':int(va.label.sum()),'test_positive':int(te.label.sum()),
                    'test_prevalence':float(te.label.mean()),'train_countries':tr.country.nunique(),
                    'test_countries':te.country.nunique(),'distinct_events':te.loc[te.label==1,'event_id'].nunique()}
                audits.append(audit)
ff=pd.concat(features,ignore_index=True)
mm=pd.concat(membership,ignore_index=True)
assert not ff.duplicated(['quantile','horizon','country','month']).any()
assert not mm.duplicated(['quantile','horizon','country','month','era','setting']).any()
ff.to_csv(OUT/'model_inputs/jodi_origin_features.csv',index=False)
mm[['quantile','threshold','setting','era','horizon','split','country','month','last_outcome_month','label','event_id']].to_csv(OUT/'splits/jodi_split_assignments.csv',index=False)
pd.DataFrame(audits).to_csv(OUT/'splits/jodi_split_summary.csv',index=False)
pd.DataFrame(grouping_rows).to_csv(OUT/'splits/jodi_country_groups.csv',index=False)
pd.DataFrame({'feature':feature_baseline,'SIL': [c in feature_free for c in feature_baseline],'conventional_XGBoost':True,'CSA':True}).to_csv(OUT/'model_inputs/jodi_feature_sets.csv',index=False)
print(f'Exported {len(ff)} origin rows, {len(mm)} split memberships and {len(audits)} evaluation scenarios.')
