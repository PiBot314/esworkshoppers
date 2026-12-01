# Scores the grid shadow run of 27 Nov - 1 Dec on identical bins: python3 score.py (from this folder)
import gzip
import json,collections,numpy as np,datetime as dt
best={}
for f,names in (('shadow_grid.jsonl.gz',None),('history.jsonl.gz',None)):
    for l in gzip.open(f,'rt'):
        try:q=json.loads(l)
        except: continue
        if f=='history.jsonl.gz': 
            best.setdefault('H',[]).append(q); continue
        if q['signal']!='grid':continue
        best[(q['model'],q['t'])]=q
H=best.pop('H')
print('hist keys',list(H[-1].keys()))
start=min(t for (m,t) in best if m=='grid_1h_lgbm')
by=collections.defaultdict(dict)
for (m,t),q in best.items():
    if t>=start: by[m][t]=q
for q in H:
    if q.get('signal')=='grid' and q.get('t',0)>=start:
        by['LIVE '+str(q.get('model'))][q['t']]=q
fmt=lambda t:dt.datetime.utcfromtimestamp(t+19800).strftime('%d %b %H:%M')
end=max(by['grid_1h_lgbm']); print('span',fmt(start),fmt(end),'bins expected',(end-start)//900+1)
for m,d in sorted(by.items()): print(m,len(d),'backfill',sum(bool(q.get('backfill')) for q in d.values()))
def score(ms,excl=False):
    c=set.intersection(*[set(by[m]) for m in ms])
    if excl: c={t for t in c if by['grid_1h_lgbm'][t]['actual_kW']>50}
    c=sorted(c); print('\ncommon',len(c),'excl zeros' if excl else '')
    for m in ms:
        a=np.array([by[m][t]['actual_kW'] for t in c],float);f=np.array([by[m][t]['forecast_kW'] for t in c],float)
        fl=[by[m][t].get('flagged') for t in c]
        print(f"{m:28s} R2 {1-((a-f)**2).sum()/((a-a.mean())**2).sum():7.3f} MAE {abs(a-f).mean():6.1f} RMSE {((a-f)**2).mean()**.5:6.1f} bias {(f-a).mean():6.1f} flags {sum(bool(x) for x in fl)}/{len(c)} {'' if fl[0] is not None else '(no limits)'}")
ms=[m for m in by if len(by[m])>0.5*len(by['grid_1h_lgbm'])]
score(ms);score(ms,True)
n=by['grid_1h_lgbm_npu'];c=sorted(set(n)&set(by['grid_1h_lgbm']))
x=np.array([abs(n[t]['forecast_kW']-by['grid_1h_lgbm'][t]['forecast_kW']) for t in c]);print('npu-cpu',len(c),x.mean(),x.max())
for t in sorted(by['grid_1h_lgbm']):
    q=by['grid_1h_lgbm'][t]
    if q['flagged'] or q['actual_kW']<50: print(fmt(t),q['actual_kW'],q['forecast_kW'],q['flagged'])
ts=sorted(by['grid_1h_lgbm']);gaps=[(fmt(a),fmt(b),(b-a)//900-1) for a,b in zip(ts,ts[1:]) if b-a>900];print('gaps',gaps)
