"""G1: day-ahead battery peak shaving on measured 2025 grid draw (hypothetical battery, advisory, laptop).

Plans are fixed at midnight from forecasts each made 24 h before its slot (so all known at midnight), an LP minimises
the forecast peak, and the plan is replayed open loop on the actual load. The battery starts and ends each day half
full, 90 % round trip. Only complete days (96 slots, every forecast present) of the blocked test weeks.
It cuts peaks, not energy or carbon: losses add a little consumption.
    python3 forecast_2025/g1_peak_shaving.py   ->  results/g1_peak_shaving.{md,json}
"""
# Day-ahead battery peak shaving on measured 2025 grid draw. Plans are fixed at midnight from forecasts each made 24 h
# before its slot, then replayed open loop on the actual load. Hypothetical battery; starts and ends the day half full.
import json, pathlib
import numpy as np, pandas as pd
from scipy.optimize import linprog
RES = pathlib.Path(__file__).resolve().parent / 'results'
d=pd.read_parquet(RES / 'e1_rows_grid_24h.parquet')
assert ((d['T']-d.origin)==pd.Timedelta('24h')).all()
d['day']=(d['T']-pd.Timedelta('15min')).dt.date
need={'same time yesterday':'baseline same_time_yesterday','same time last week':'baseline same_time_last_week','deployed guided_24h':'deployed guided_24h','LSTM':'LSTM forecast','LightGBM':'LightGBM forecast','perfect forecast':'y'}
full=[g.sort_values('T') for _,g in d.groupby('day') if len(g)==96 and g[list(need.values())].notna().all().all()]
print('rows',len(d),'days',d.day.nunique(),'complete days',len(full), 'zeros', sum((g.y<.05).any() for g in full))
def plan(f,E,P,eff=.9):
    n=96;h=.25;e=eff**.5
    # vars c[n],d[n],peak ; soc = E/2 + cumsum(c*e-d/e)*h
    c=np.r_[np.full(2*n,1e-4),1]
    L=np.tril(np.ones((n,n)))*h
    A=[np.c_[np.eye(n),-np.eye(n),-np.ones(n)],np.c_[L*e,-L/e,np.zeros(n)],np.c_[-L*e,L/e,np.zeros(n)]]
    b=[-f,np.full(n,E/2),np.full(n,E/2)]
    Ae=np.r_[np.full(n,h*e),np.full(n,-h/e),0][None]
    r=linprog(c,np.vstack(A),np.concatenate(b),Ae,[0],bounds=[(0,P)]*(2*n)+[(0,None)],method='highs');assert r.status==0,r.message
    return r.x[:n]-r.x[n:2*n]
out={'complete_days':[str(g.day.iloc[0]) for g in full],'mean_peak_kW':float(np.mean([g.y.max()*1e3 for g in full])),'batteries':{}}
md=['# G1: day-ahead battery peak shaving','',f"Built by [g1_peak_shaving.py](../g1_peak_shaving.py). {len(full)} complete 2025 test days; mean daily peak {out['mean_peak_kW']:.1f} kW. 95 % intervals resample days. Hypothetical battery, offline; it cuts peaks, not energy or carbon.",'']
for E,P in ((500,125),(1000,250)):
    R={k:np.array([g.y.max()*1e3-(g.y.values*1e3+plan(g[col].values.astype(float)*1e3,E,P)).max() for g in full]) for k,col in need.items()}
    rng=np.random.default_rng(0);ix=rng.integers(0,len(full),(4000,len(full)))
    ci=lambda v:[float(q) for q in np.percentile(v[ix].mean(1),[2.5,97.5])]
    o={k:{'cut_kW':float(v.mean()),'ci':ci(v),'days_worse':int((v<0).sum())} for k,v in R.items()}
    diff={k:{'diff_kW':float((R['LightGBM']-R[k]).mean()),'ci':ci(R['LightGBM']-R[k])} for k in need if k not in('LightGBM','perfect forecast')}
    out['batteries'][f'{E}kWh_{P}kW']={'plans':o,'lightgbm_minus':diff}
    md+=[f'## {E} kWh / {P} kW','','| Plan from | Mean peak cut (kW) [95 %] | Days worse | LightGBM better by (kW) |','|---|---|---|---|']
    for k,v in o.items():
        x=diff.get(k); md.append(f"| {k} | {v['cut_kW']:.1f} [{v['ci'][0]:.1f}, {v['ci'][1]:.1f}] | {v['days_worse']}/{len(full)} | "+(f"{x['diff_kW']:.1f} [{x['ci'][0]:.1f}, {x['ci'][1]:.1f}]" if x else '–')+' |')
    md.append('')
(RES/'g1_peak_shaving.json').write_text(json.dumps(out,indent=1)); (RES/'g1_peak_shaving.md').write_text('\n'.join(md)); print('\n'.join(md))
