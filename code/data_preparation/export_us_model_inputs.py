"""Recreate the V9 U.S. weekly features and split masks from the bundled EIA and NOAA inputs.
No network requests or model fitting. Source: us_weekly_inventory_stress.ipynb (preprocessing/partition cells).
Run: python code/data_preparation/export_us_model_inputs.py
"""
import io, os, re, csv, json, hashlib, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from IPython.display import display
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'data/raw/us'
OUT=ROOT/'data'
SEED=42
np.random.seed(SEED)
START_DATE='2010-01-01'
LAST_YEAR=2025
TEST_START=pd.Timestamp('2023-01-01')
HORIZONS=(1,4)
COVER_Q=0.20
HISTORY_WEEKS=104
MIN_HISTORY=78
ALERT_FRACTION=0.20
FALSE_ALERT_COST=1.0
MISSED_EVENT_COST=5.0

EIA_SERIES={
    'WCRIMUS2': ('imports_kbpd','WCRIMUS2w.xls'),
    'WCESTUS1': ('stocks_kbbl','WCESTUS1w.xls'),
    'WCRFPUS2': ('production_kbpd','WCRFPUS2w.xls'),
    'WPULEUS3': ('refinery_util_pct','WPULEUS3w.xls'),
    'RWTC': ('wti_usd_bbl','RWTCw.xls'),
    'WCRRIUS2': ('refinery_crude_input_kbpd','WCRRIUS2w.xls')
}

def read_eia(path,col):
    df=pd.read_excel(path,sheet_name='Data 1',skiprows=2,engine='xlrd')
    if df.shape[1]<2: raise ValueError('Expected EIA historical XLS Data 1 sheet')
    df=df.iloc[:,:2].copy();df.columns=['date',col]
    df['date']=pd.to_datetime(df.date,errors='coerce')
    df[col]=pd.to_numeric(df[col].astype(str).str.replace(',','',regex=False),errors='coerce')
    df=df.dropna(subset=['date']).drop_duplicates('date',keep='last').sort_values('date')
    if len(df)<100 or not df.date.dt.dayofweek.eq(4).all():
        raise ValueError('Not a recognized Friday-dated weekly EIA history')
    return df.set_index('date')


paths={code:SOURCE/filename for code,(col,filename) in EIA_SERIES.items()}
frames={col:read_eia(paths[code],col) for code,(col,filename) in EIA_SERIES.items()}
hurdat_path=SOURCE/'hurdat2-1851-2025-092326.txt'
def signed_coord(s):
    s=s.strip().upper()
    if len(s)<2 or s[-1] not in ('N','S','E','W'):return np.nan
    try:v=float(s[:-1])
    except ValueError:return np.nan
    return -v if s[-1] in ('S','W') else v

def parse_hurdat(text):
    rows=[];storm_id=None;storm_name=None
    for fields in csv.reader(io.StringIO(text)):
        fields=[s.strip() for s in fields]
        if not fields:continue
        if re.fullmatch(r'AL\d{6}',fields[0]):
            storm_id=fields[0];storm_name=fields[1] if len(fields)>1 else ''
            continue
        if storm_id is None or len(fields)<8:continue
        if not re.fullmatch(r'\d{8}',fields[0]):continue
        try:
            dt=pd.to_datetime(fields[0]+fields[1].zfill(4),format='%Y%m%d%H%M',errors='raise')
            lat=signed_coord(fields[4]);lon=signed_coord(fields[5]);wind=float(fields[6])
        except (ValueError,IndexError):continue
        if not (-90<=lat<=90 and -180<=lon<=180):continue
        rows.append({'datetime':dt,'storm_id':storm_id,'storm_name':storm_name,
                     'lat':lat,'lon':lon,'max_wind_kt':wind,'status':fields[3]})
    if not rows:raise ValueError('HURDAT2 parser returned no track positions')
    return pd.DataFrame(rows).sort_values('datetime').reset_index(drop=True)

tracks=parse_hurdat(hurdat_path.read_text(encoding='utf-8-sig',errors='replace'))
tracks=tracks.loc[(tracks.datetime.dt.year>=2009)&(tracks.datetime.dt.year<=LAST_YEAR)].copy()
print('NOAA observations in chosen years:',len(tracks),'| unique storms:',tracks.storm_id.nunique(),
      '| last observation:',tracks.datetime.max())

def haversine(lat,lon,point_lat,point_lon):
    lat=np.radians(lat); lon=np.radians(lon)
    point_lat=np.radians(point_lat); point_lon=np.radians(point_lon)
    a=np.sin((point_lat-lat)/2)**2+np.cos(lat)*np.cos(point_lat)*np.sin((point_lon-lon)/2)**2
    return 6371.0088*2*np.arctan2(np.sqrt(a),np.sqrt(np.maximum(1-a,0)))

tracks['gulf_region']=tracks.lat.between(18,31)&tracks.lon.between(-98,-81)
# Offshore illustrative point / Louisiana coastal illustrative point; NOT physical facility coordinates
tracks['offshore_350km']=haversine(tracks.lat.to_numpy(),tracks.lon.to_numpy(),27.5,-91.0)<=350
tracks['coastal_250km']=haversine(tracks.lat.to_numpy(),tracks.lon.to_numpy(),29.5,-91.0)<=250
tracks['week']=tracks.datetime.dt.to_period('W-FRI').dt.end_time.dt.normalize()
near=tracks.loc[tracks.gulf_region|tracks.offshore_350km|tracks.coastal_250km].copy()
all_fridays=pd.date_range('2009-01-02',f'{LAST_YEAR}-12-31',freq='W-FRI',name='date')
weather=pd.DataFrame(index=all_fridays)
weather['gulf_storm_observations']=near.groupby('week').size()
weather['gulf_unique_storms']=near.groupby('week').storm_id.nunique()
weather['gulf_max_wind_kt']=near.groupby('week').max_wind_kt.max()
weather['gulf_hurricane_observations']=(near.max_wind_kt>=64).groupby(near.week).sum()
weather['offshore_near_observations']=near.offshore_350km.groupby(near.week).sum()
weather['coast_near_observations']=near.coastal_250km.groupby(near.week).sum()
weather=weather.fillna(0).astype(float)
print('Historic weeks with Gulf exposure:',int((weather.gulf_storm_observations>0).sum()),'of',len(weather))
start=max(pd.Timestamp(START_DATE),max(x.index.min() for x in frames.values()))
end=min(pd.Timestamp(f'{LAST_YEAR}-12-26'),min(x.index.max() for x in frames.values()))
calendar=pd.date_range(start,end,freq='W-FRI',name='date')
raw=pd.DataFrame(index=calendar)
for col,df in frames.items():raw=raw.join(df,how='left')
raw.loc[raw.refinery_crude_input_kbpd<=0,'refinery_crude_input_kbpd']=np.nan
raw.loc[raw.stocks_kbbl<=0,'stocks_kbbl']=np.nan
raw['days_cover']=raw.stocks_kbbl.div(raw.refinery_crude_input_kbpd)
COVER=raw.days_cover.copy()
COVER_THRESHOLD=COVER.rolling(HISTORY_WEEKS,min_periods=MIN_HISTORY).quantile(COVER_Q)
IS_NORMAL=COVER.notna() & COVER_THRESHOLD.notna() & COVER.ge(COVER_THRESHOLD)
print('Common EIA dates:',str(start.date()),'to',str(end.date()),'calendar weeks',len(calendar))
display(raw.isna().sum().to_frame('missing weeks'))

feat=pd.DataFrame(index=calendar)
for name in raw.columns:
    val=raw[name].copy()
    if name=='wti_usd_bbl':val=val.shift(1)  # conservative lag due to price-series timing ambiguity
    feat[name]=val
    for lag in (1,2,4,8):feat[f'{name}_lag{lag}']=val.shift(lag)
    for n in (4,8,13):
        feat[f'{name}_mean{n}']=val.rolling(n,min_periods=n).mean()
        feat[f'{name}_std{n}']=val.rolling(n,min_periods=n).std()
    for lag in (1,4):feat[f'{name}_pct{lag}']=val.pct_change(lag,fill_method=None).replace([np.inf,-np.inf],np.nan)
feat['cover_q20_past104']=COVER_THRESHOLD
feat['cover_minus_q20']=COVER-COVER_THRESHOLD
feat['cover_ratio_to_q20']=COVER.div(COVER_THRESHOLD.replace(0,np.nan))
feat['cover_change4']=COVER.pct_change(4,fill_method=None)
feat['stocks_change4']=raw.stocks_kbbl.pct_change(4,fill_method=None)
weeknum=calendar.isocalendar().week.to_numpy(dtype=float)
feat['week_sin']=np.sin(2*np.pi*weeknum/52.18)
feat['week_cos']=np.cos(2*np.pi*weeknum/52.18)

weather=weather.reindex(calendar).fillna(0)
WEATHER_COLS=[]
for name in weather.columns:
    for suffix,values in [('lag1',weather[name].shift(1)),
                          ('prior4_sum',weather[name].shift(1).rolling(4,min_periods=4).sum()),
                          ('prior4_max',weather[name].shift(1).rolling(4,min_periods=4).max())]:
        key=f'{name}_{suffix}';feat[key]=values;WEATHER_COLS.append(key)
EIA_COLS=[c for c in feat if c not in WEATHER_COLS]

# Each target explicitly tests ANY occurrence over the following h calendar weeks.
# Missing future weeks make the entire target unavailable.
LABELS={}
for h in HORIZONS:
    future=pd.concat({f'future_w{k}':COVER.shift(-k) for k in range(1,h+1)},axis=1)
    complete=future.notna().all(axis=1)
    incident=future.lt(COVER_THRESHOLD,axis='index').any(axis=1)
    eligible=IS_NORMAL & complete
    label=pd.Series(np.nan,index=calendar,dtype=float,name='y')
    label.loc[eligible]=incident.loc[eligible].astype(int)
    LABELS[h]=pd.DataFrame({'y':label,'current_cover_days':COVER,'cutoff_q20':COVER_THRESHOLD,
                             'normal_at_origin':IS_NORMAL,'all_future_weeks_observed':complete,
                             'last_outcome_friday':calendar+pd.Timedelta(weeks=h),
                             'first_future_crossing_friday':pd.NaT},index=calendar)
    for k in range(h,0,-1):
        cond=eligible & future[f'future_w{k}'].lt(COVER_THRESHOLD)
        LABELS[h].loc[cond,'first_future_crossing_friday']=calendar[cond]+pd.Timedelta(weeks=k)
    n=int(eligible.sum());ev=int(label.loc[eligible].sum())
    print(f'H={h}: eligible normal origins={n}, new-onset-positive origins={ev}, prevalence={ev/n:.2%}' if n else f'H={h}: no samples')
print('EIA predictor columns:',len(EIA_COLS),'| NOAA predictor columns:',len(WEATHER_COLS))


SEED=42
QUANTILES=(0.10,0.20,0.30)
LEADS=(1,4)
ERAS=((2018,2019),(2020,2022),(2023,2025))
CAL_FRACTION=.25
HIST_WEEKS=104;MIN_WEEKS=78
ALERT_FRAC=.20
MIN_TRAIN_N=70
MIN_TRAIN_POS=3
MIN_CAL_N=20
MIN_EVAL_N=10

# V7 feature variables that depend on the historical coverage quantile are rebuilt for every q.
Q_DEPENDENT=['cover_q20_past104','cover_minus_q20','cover_ratio_to_q20']
EIA_BASE=[k for k in EIA_COLS if k not in Q_DEPENDENT]
NOAA_BASE=list(WEATHER_COLS)
assert not set(Q_DEPENDENT).intersection(EIA_BASE)

def sample_variant(q,h):
    cutoff=COVER.rolling(HIST_WEEKS,min_periods=MIN_WEEKS).quantile(q)
    normal=COVER.notna()&cutoff.notna()&(COVER>=cutoff)
    future=pd.concat({k:COVER.shift(-k) for k in range(1,h+1)},axis=1)
    complete=future.notna().all(axis=1)
    label=future.lt(cutoff,axis='index').any(axis=1)
    valid=normal&complete
    X=feat.drop(columns=Q_DEPENDENT).copy()
    X['cover_q_past104']=cutoff
    X['cover_minus_cutoff']=COVER-cutoff
    X['cover_ratio_to_cutoff']=COVER.div(cutoff.replace(0,np.nan))
    X['y']=np.where(valid,label.astype(float),np.nan)
    X['last_outcome_friday']=X.index+pd.Timedelta(weeks=h)
    X=X.loc[valid&X[NOAA_BASE].notna().all(axis=1)].copy()
    X['y']=X.y.astype(int)
    X['risk_rule_score']=1-X.cover_ratio_to_cutoff
    xcols=EIA_BASE+['cover_q_past104','cover_minus_cutoff','cover_ratio_to_cutoff']
    assert not set(['y','last_outcome_friday','risk_rule_score']).intersection(xcols)
    return X,xcols,xcols+NOAA_BASE


weekly=raw.join(weather)
weekly.to_csv(OUT/'processed/us_eia_noaa_weekly.csv',index_label='date')
features=[]; membership=[]; summaries=[]; skips=[]
for q in QUANTILES:
    for h in LEADS:
        sample,cols_eia,cols_aug=sample_variant(q,h)
        data=sample.copy().reset_index().rename(columns={'y':'label'})
        data.insert(0,'quantile',q);data.insert(1,'horizon_weeks',h)
        features.append(data)
        for yr0,yr1 in ERAS:
            key=dict(quantile=float(q),horizon_weeks=int(h),test_era=f'{yr0}-{yr1}')
            evaluation=sample.loc[(sample.index.year>=yr0)&(sample.index.year<=yr1)].copy()
            history=sample.loc[sample.last_outcome_friday < pd.Timestamp(f'{yr0}-01-01')].copy()
            if len(evaluation)<MIN_EVAL_N or len(history)<(MIN_TRAIN_N+MIN_CAL_N):
                skips.append({**key,'reason':'insufficient history/evaluation size'});continue
            cal_start_ix=int(len(history)*(1-CAL_FRACTION))
            calibration=history.iloc[cal_start_ix:].copy()
            development=history.loc[history.last_outcome_friday<calibration.index.min()].copy()
            if len(development)<MIN_TRAIN_N or len(calibration)<MIN_CAL_N or development.y.sum()<MIN_TRAIN_POS or development.y.nunique()<2:
                skips.append({**key,'reason':'too few fit/calibration observations or positive outcomes'});continue
            for split,part in [('train',development),('validation',calibration),('test',evaluation)]:
                x=part[['y','last_outcome_friday']].reset_index().rename(columns={'y':'label'})
                for k,v in key.items():x[k]=v
                x['split']=split
                membership.append(x)
            summaries.append({**key,'train_n':len(development),'train_positive':int(development.y.sum()),
                'calibration_n':len(calibration),'calibration_positive':int(calibration.y.sum()),
                'eval_n':len(evaluation),'eval_positive':int(evaluation.y.sum())})
ff=pd.concat(features,ignore_index=True);mm=pd.concat(membership,ignore_index=True)
assert not ff.duplicated(['quantile','horizon_weeks','date']).any()
assert not mm.duplicated(['quantile','horizon_weeks','date','test_era']).any()
ff.to_csv(OUT/'model_inputs/us_origin_features.csv',index=False)
mm[['quantile','horizon_weeks','test_era','split','date','last_outcome_friday','label']].to_csv(OUT/'splits/us_split_assignments.csv',index=False)
pd.DataFrame(summaries).to_csv(OUT/'splits/us_split_summary.csv',index=False)
pd.DataFrame(skips,columns=['quantile','horizon_weeks','test_era','reason']).to_csv(OUT/'splits/us_skipped_scenarios.csv',index=False)
pd.DataFrame({'feature':cols_aug,'EIA_only':[c in cols_eia for c in cols_aug],'EIA_NOAA':True}).to_csv(OUT/'model_inputs/us_feature_sets.csv',index=False)
print(f'Exported {len(ff)} origin rows, {len(mm)} memberships and {len(summaries)} completed scenarios.')
