"""Offline evaluation. Execute from the ClearRoute root using Python 3.12."""
import sys, json, hashlib
from pathlib import Path
sys.path.insert(0,str(Path('src').resolve()))
import pandas as pd
from day2_sim import Traffic, best, Prediction
from day2_queue import Rates, Timeline, projected_costs, queue_costs
from phase3b_survival import KaplanMeier, Forecast, forecast_costs
from math import inf
from collections import Counter
base=Path('reports/v3/phase3b_empirical')
sc=Path('reports/v2/day2/study01/scenarios')
hashes={}
def read(path):
    hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
    return path
def screen(s,v):
    def cost(delay):
        return projected_costs(s,v,(s.t+delay,))[0]
    if not s.active:
        return 'cleared',best(projected_costs(s,v,(v.observed_clear,))),None
    assert s.horizons[0] is not None and all(x is None for x in s.horizons[1:])
    alt=best(s.normal[1:])+1
    threshold=s.normal[alt]
    if cost(inf)<=threshold: return 'stay',0,None
    if cost(0)>threshold: return 'divert',alt,None
    # Last clearance delay for which staying wins, including ties.
    lo,hi=0.,s.horizons[0]+(cost(inf)-s.normal[0])/60+1
    assert cost(hi)>threshold
    for _ in range(38):
        t=(lo+hi)/2
        if cost(t)<=threshold: lo=t
        else: hi=t
    assert cost(lo)<=threshold<cost(hi) and hi-lo<1e-6
    return 'sensitive',None,lo

def main(out):
    if not __debug__: raise ValueError('Run with assertions enabled')
    out.mkdir(parents=True,exist_ok=False)
    tr=pd.read_csv(read(base/'training_followup.csv.gz'))
    km={k:KaplanMeier(f.follow_min,f.event) for k,f in [('KM-Global',tr),('KM-Recent',tr[tr.recent])]}
    data={p.stem:json.loads(read(p).read_text()) for p in sorted(sc.glob('A-*.json'))}
    summary=[]; details=[]
    for c in pd.read_csv(read(base/'conditions.csv')).itertuples():
        trips=pd.read_csv(read(base/f'trips_{c.index}.csv.gz'),float_precision='round_trip')
        fixed=pd.read_csv(read(base/f'fixed_{c.index}.csv.gz')).set_index(['incident','seed','vehicle'])
        for (idx,seed,m),rows in trips.groupby(['incident','seed','method']):
            if m not in ['status','v2',*km]:continue
            d=data[idx]; g=Traffic(d,c.multiplier,1.); e=g.edge
            clock=Timeline(Rates(g.ambient[e]/60,g.cap[e]/60,c.retained,c.ramp_min),d['simulated_clear_min'])
            pred=Prediction(Forecast(d['median_min'],c.scale),d['q50'],min(1.,(d['hi']-d['lo'])/300))
            counts=Counter(dict(stay=0,divert=0,cleared=0,sensitive=0))
            assert len(rows)==100
            for j,r in enumerate(rows.itertuples()):
                assert j==r.vehicle
                t=d['seed_schedules_min'][str(seed)][j]
                s=g.snapshot(t,t<clock.clear);v=clock.observe(t)
                k,i,limit=screen(s,v); counts[k]+=1
                if i is None:
                    i=best(forecast_costs(s,v,km[m]) if m in km else queue_costs(m,s,v,pred,c.nodes))
                assert i==r.route and abs(v.backlog-r.observed_queue_veh)<1e-6
                if m=='status':
                    ref=fixed.loc[(idx,seed,j)]
                    if k=='sensitive':
                        details.append([c.index,idx,seed,j,t,s.horizons[0],limit,ref.remaining_min,ref.oracle_route!=i])
                        assert (ref.remaining_min<=limit+1e-7)==(ref.oracle_route==0)
                    else:assert ref.oracle_route==i
                if i==0:clock.assign(t+s.horizons[0],j)
                g.assign(i);g.load[e]=g.ambient[e]
            summary.append(dict(condition=c.index,demand=c.multiplier,retained=c.retained,incident=idx,seed=seed,policy=m,**counts))
        print('Verified',c.index,flush=True)
    a=pd.DataFrame(summary)
    assert len(a)==1200
    a.to_csv(out/'per_run.csv',index=False)
    a.groupby(['condition','demand','retained','policy'])[['cleared','stay','divert','sensitive']].sum().to_csv(out/'summary.csv')
    pd.DataFrame(details,columns=['condition','incident','seed','vehicle','age_min','approach_min','break_even_remaining_min','observed_remaining_min','oracle_changed']).to_csv(out/'thresholds.csv',index=False)
    (out/'input_hashes.json').write_text(json.dumps(hashes,indent=2))
if __name__=='__main__':main(Path(sys.argv[1]))
