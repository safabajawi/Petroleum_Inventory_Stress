"""Descriptive Q20, pooled, one-month test origin analysis. No retraining."""
from pathlib import Path
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
raw=pd.read_csv(ROOT/'data/processed/jodi_monthly_43_countries_2008_2025.csv').sort_values(['country','month'])
raw['month']=pd.PeriodIndex(raw.month,freq='M')
raw['stocks']=raw.crude_stocks_kbbl.where(raw.crude_stocks_kbbl>0)
raw['intake']=raw.refinery_intake_kbd.where(raw.refinery_intake_kbd>0)
raw['coverage']=raw.stocks/raw.intake
raw['threshold_value']=raw.groupby('country').coverage.transform(lambda x:x.shift(1).rolling(24,min_periods=18).quantile(.2))
raw['production']=raw.crude_production_kbbl_month.where(raw.crude_production_kbbl_month>=0)/raw.month.dt.days_in_month
raw['imports']=raw.crude_imports_kbbl_month.where(raw.crude_imports_kbbl_month>=0)/raw.month.dt.days_in_month
raw['gross_inflows']=raw.production+raw.imports
for c in ['coverage','stocks','intake','production','imports','gross_inflows']:
    for k in ([1,2,3] if c=='coverage' else [1]):
        raw[f'{c}_t{k}']=raw.groupby('country')[c].shift(-k)
o=pd.read_csv(ROOT/'data/splits/jodi_split_assignments.csv').query("quantile==0.2 and setting=='pooled' and horizon==1 and split=='test'").copy()
o['month']=pd.PeriodIndex(o.month,freq='M')
m=o.merge(raw,on=['country','month'],validate='one_to_one')
assert len(m)==2171 and (m.label==(m.coverage_t1<m.threshold_value).astype(int)).all()
m['coverage_change_pct']=100*(m.coverage_t1/m.coverage-1)
m['stock_change_pct']=100*(m.stocks_t1/m.stocks-1)
m['below_t2']=(m.coverage_t2<m.threshold_value).where(m.coverage_t2.notna())
m['below_t2_and_t3']=((m.coverage_t2<m.threshold_value)&(m.coverage_t3<m.threshold_value)).where(m.coverage_t2.notna()&m.coverage_t3.notna())
m['stock_decline']=m.stocks_t1.lt(m.stocks)
m['intake_rise']=m.intake_t1.gt(m.intake)
m['stock_decline_without_intake_rise']=m.stock_decline&~m.intake_rise
m['intake_rise_without_stock_decline']=m.intake_rise&~m.stock_decline
m['both_stock_decline_and_intake_rise']=m.stock_decline&m.intake_rise
for c in ['production','imports','gross_inflows']:
    m[c+'_decline']=m[c+'_t1'].lt(m[c]).where(m[c+'_t1'].notna()&m[c].notna())
rows=[]
for y,g in m.groupby('label'):
    for col in ['coverage_change_pct','stock_change_pct']:
        rows.append(dict(label=int(y),indicator=col,statistic='median_percent_change',value=g[col].median(),numerator='',denominator=g[col].notna().sum()))
    for col in ['below_t2','below_t2_and_t3','stock_decline_without_intake_rise','intake_rise_without_stock_decline','both_stock_decline_and_intake_rise','production_decline','imports_decline','gross_inflows_decline']:
        s=g[col].dropna()
        rows.append(dict(label=int(y),indicator=col,statistic='percentage',value=100*s.mean(),numerator=int(s.sum()),denominator=len(s)))
out=pd.DataFrame(rows)
out.to_csv(ROOT/'results/diagnostics/operational_relevance.csv',index=False)
print(out.to_string(index=False))
