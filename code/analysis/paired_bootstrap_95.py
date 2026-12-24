"""Fixed six-month moving-block bootstrap, 5,000 draws, 95% pointwise intervals.
The original seed 994+h and repeated-month inclusion rule are preserved. The 200-draw 90%
intervals are reproduced for auditing only. Vectorized weighted AP is verified against
explicit repeated-row sklearn AP, including ties.
"""
import pandas as pd, numpy as np, zipfile
from sklearn.metrics import average_precision_score
from pathlib import Path
import math, argparse
ROOT=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser(description='Paired 95% AP intervals from archived, seed-averaged prediction rows. No fitting.')
parser.add_argument('predictions',type=Path,help='Original integrated results ZIP, threshold sensitivity ZIP, or out_of_sample_predictions.csv')
parser.add_argument('--output',type=Path,default=ROOT/'results/diagnostics/paired_bootstrap_95.csv')
args=parser.parse_args()
if args.predictions.suffix.lower()=='.zip':
    with zipfile.ZipFile(args.predictions) as z:
        d=pd.read_csv(z.open('out_of_sample_predictions.csv'))
else:
    d=pd.read_csv(args.predictions)
if 'threshold' in d.columns:
    d=d[d.threshold.eq('Q20')].copy()
assert d[['setting','era','horizon']].drop_duplicates().shape[0]==12
n_boot=5000
B=6
methods=['XGBoost','SIL+EBL','CSA+EBL','SIL+CSA+EBL']
rows=[]
# Repeated month counts, exactly equivalent to replicating all its country rows.
def ap_bootstrap(y,scores,month_code,counts,batch_size=200):
    idx=np.argsort(-scores,kind='stable')
    ends=np.r_[np.flatnonzero(scores[idx][1:]!=scores[idx][:-1]),len(idx)-1]
    arr=[]
    for start in range(0,len(counts),batch_size):
        w=counts[start:start+batch_size,month_code[idx]]
        total=np.cumsum(w,axis=1)[:,ends]
        tp=np.cumsum(w*y[idx],axis=1)[:,ends]
        prec=np.divide(tp,total,out=np.zeros_like(tp,dtype=float),where=total>0)
        step_tp=np.diff(tp,axis=1,prepend=0)
        denom=tp[:,-1]
        values=np.divide((step_tp*prec).sum(axis=1),denom,out=np.full(len(denom),np.nan),where=denom>0)
        values[(denom==0)|(denom==total[:,-1])]=np.nan
        arr.extend(values)
    return np.array(arr)
for key, g in d.groupby(['setting','era','horizon'],sort=False):
    setting,era,h=key
    g=g[g.method.isin(methods)].copy()
    n_before=len(g)
    p=g.pivot(index=['country','month','label'],columns='method',values='score').reset_index()
    assert len(p)*len(methods)==n_before and p[methods].notna().all().all()
    y=p.label.to_numpy(int)
    periods=pd.PeriodIndex(p.month,freq='M')
    uniq=sorted(periods.unique())
    M=len(uniq)
    assert M>=6 and all(uniq[i]+1==uniq[i+1] for i in range(M-1))
    codes=np.array([uniq.index(x) for x in periods])
    starts=np.arange(M-B+1)
    seed=994+h
    rng=np.random.default_rng(seed)
    initial=rng.choice(starts,size=(n_boot,math.ceil(M/B)),replace=True)
    selected=(initial[:,:,None]+np.arange(B)[None,None,:]).reshape(n_boot,-1)[:,:M]
    counts=np.zeros((n_boot,M),dtype=int)
    np.add.at(counts,(np.arange(n_boot)[:,None],selected),1)
    assert (counts.sum(axis=1)==M).all()
    # Confirm vectorized month sampling follows the original scalar sequence.
    rng_old=np.random.default_rng(seed)
    for b in range(12):
        old=[]
        while len(old)<M:
            start=int(rng_old.choice(starts))
            old.extend(range(start,start+B))
        assert np.array_equal(selected[b],old[:M])
    dists={m:ap_bootstrap(y,p[m].to_numpy(float),codes,counts) for m in methods}
    pts={m:average_precision_score(y,p[m]) for m in methods}
    # Validate against exact repeated-row sklearn computation, including identical-score ties.
    for i in range(5):
        ix=np.concatenate([np.flatnonzero(codes==m) for m in selected[i]])
        if np.unique(y[ix]).size!=2: continue
        for model in methods:
            expected=average_precision_score(y[ix],p[model].to_numpy()[ix])
            assert abs(dists[model][i]-expected)<1e-12
    for method,ref in [('SIL+CSA+EBL','XGBoost'),('SIL+EBL','XGBoost'),('CSA+EBL','XGBoost'),('SIL+CSA+EBL','SIL+EBL'),('SIL+CSA+EBL','CSA+EBL')]:
        a=dists[method]-dists[ref]
        v=a[np.isfinite(a)]
        q_old=np.nanquantile(a[:200],[.05,.95]); q95=np.quantile(v,[.025,.975])
        q90=np.quantile(v,[.05,.95])
        rows.append(dict(setting=setting,era=era,horizon=h,method=method,reference=ref,test_rows=len(p),months=M,valid_resamples=len(v),AP=pts[method],reference_AP=pts[ref],delta_AP=pts[method]-pts[ref],ci95_lower=q95[0],ci95_upper=q95[1],old_ci90_lower=q_old[0],old_ci90_upper=q_old[1],ci90_5000_lower=q90[0],ci90_5000_upper=q90[1]))
    main=rows[-5]
    print(setting,era,h,'delta=',round(main['delta_AP'],6),'old90=',f"[{main['old_ci90_lower']:.6f},{main['old_ci90_upper']:.6f}]",'new95=',f"[{main['ci95_lower']:.6f},{main['ci95_upper']:.6f}]",'valid=',main['valid_resamples'],flush=True)
out=pd.DataFrame(rows)
args.output.parent.mkdir(parents=True,exist_ok=True)
out.to_csv(args.output,index=False)
for (a,b),g in out.groupby(['method','reference']):
    print('PAIR',a,b,'POINT WINS',int((g.delta_AP>0).sum()),'MEAN',g.delta_AP.mean(),'CI_POS',int((g.ci95_lower>0).sum()),'CI_NEG',int((g.ci95_upper<0).sum()),'CI_ZERO',int(((g.ci95_lower<=0)&(g.ci95_upper>=0)).sum()),'valid resamples min',g.valid_resamples.min(),flush=True)
