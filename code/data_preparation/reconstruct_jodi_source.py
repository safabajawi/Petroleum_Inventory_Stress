"""Reproduction of the archived JODI monthly analysis panel.
The fixed 43-country cohort is taken from the original study. No new country selection is performed.
Run: python code/data_preparation/reconstruct_jodi_source.py
"""
from pathlib import Path
import zipfile, hashlib
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'data/raw/jodi/jodi_oil_2008_2025.zip'
REFERENCE=ROOT/'data/processed/jodi_monthly_43_countries_2008_2025.csv'
COUNTRIES='AT AU AZ BE BG BN CA CH CL CZ DE DK DZ ES FI FR GB GR HR HU IE IQ IT JP KR LT MX NG NL NO PE PH PL PT RO SA SE SK TH TR TW US ZA'.split()
FIELDS={'crude_stocks_kbbl':('CLOSTLV','KBBL'),
        'refinery_intake_kbd':('REFINOBS','KBD'),
        'refinery_intake_kbbl_month':('REFINOBS','KBBL'),
        'crude_production_kbbl_month':('INDPROD','KBBL'),
        'crude_imports_kbbl_month':('TOTIMPSB','KBBL'),
        'crude_exports_kbbl_month':('TOTEXPSB','KBBL')}
ASSESS={'assessment_stock':('CLOSTLV','KBBL'),'assessment_intake':('REFINOBS','KBD')}
def rebuild():
    parts=[]
    with zipfile.ZipFile(SOURCE) as z:
        for year in range(2008,2026):
            d=pd.read_csv(z.open(f'{year}.csv'),dtype=str)
            d=d.loc[d.REF_AREA.isin(COUNTRIES)&d.ENERGY_PRODUCT.eq('CRUDEOIL')&
                d.FLOW_BREAKDOWN.isin({x[0] for x in FIELDS.values()})&
                d.UNIT_MEASURE.isin(['KBBL','KBD'])].copy()
            parts.append(d)
    d=pd.concat(parts,ignore_index=True)
    keys=['REF_AREA','TIME_PERIOD','FLOW_BREAKDOWN','UNIT_MEASURE']
    if d.duplicated(keys).any(): raise ValueError('Duplicate raw records; investigate before selection.')
    d=d.rename(columns={'REF_AREA':'country','TIME_PERIOD':'month'})
    d['obs']=pd.to_numeric(d.OBS_VALUE,errors='coerce')
    d['assess']=pd.to_numeric(d.ASSESSMENT_CODE,errors='coerce')
    idx=pd.MultiIndex.from_product([COUNTRIES,pd.period_range('2008-01','2025-12',freq='M').astype(str)],names=['country','month'])
    v=d.pivot(index=['country','month'],columns=['FLOW_BREAKDOWN','UNIT_MEASURE'],values='obs').reindex(idx)
    a=d.pivot(index=['country','month'],columns=['FLOW_BREAKDOWN','UNIT_MEASURE'],values='assess').reindex(idx)
    r=pd.DataFrame({c:v[k] for c,k in FIELDS.items()},index=idx)
    r['study_positive_pair']=r.crude_stocks_kbbl.gt(0)&r.refinery_intake_kbd.gt(0)
    r['coverage_computable']=r.crude_stocks_kbbl.notna()&r.refinery_intake_kbd.gt(0)
    # The archived descriptive CSV retains zero-stock coverage; all learning notebooks
    # recalculate coverage after masking nonpositive stocks and throughput.
    r['coverage_days']=(r.crude_stocks_kbbl/r.refinery_intake_kbd).where(r.coverage_computable)
    r['coverage_days']=r.coverage_days.map(lambda x:float(format(x,'.9g')) if np.isfinite(x) else np.nan)
    for c,k in ASSESS.items():r[c]=a[k].astype('Int64')
    r['source_snapshot']='uploaded_2026-11-12'
    return r.reset_index()[['country','month','crude_stocks_kbbl','refinery_intake_kbd','refinery_intake_kbbl_month','coverage_days','study_positive_pair','coverage_computable','crude_production_kbbl_month','crude_imports_kbbl_month','crude_exports_kbbl_month','assessment_stock','assessment_intake','source_snapshot']]
if __name__=='__main__':
    reconstructed=rebuild()
    archived=pd.read_csv(REFERENCE)
    pd.testing.assert_frame_equal(reconstructed,archived,check_dtype=False,check_exact=False,rtol=1e-12,atol=1e-10)
    output=ROOT/'data/processed/jodi_reconstructed_verified.csv'
    reconstructed.to_csv(output,index=False,float_format='%.9g')
    print('All 9,288 rows and all 14 fields match archived study panel within numerical tolerance.')
    print('Reference SHA256:',hashlib.sha256(REFERENCE.read_bytes()).hexdigest())
    print('Reconstructed SHA256:',hashlib.sha256(output.read_bytes()).hexdigest())
    print('Positive stock/intake pairs:',int(reconstructed.study_positive_pair.sum()))
