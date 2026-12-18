"""Read-only audit of frozen inputs. Pass a new directory for tables and plots."""
import json, sys, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path('reports')
O=Path(sys.argv[1])
O.mkdir(parents=True,exist_ok=False)
def save(x,name):
    x.to_csv(O/(name+'.csv'),index=False)
def read(f):
    return pd.read_csv(R/f)
def gain(b,x):
    return 100*(b-x)/b
def err(y,p):
    a=np.abs(y-p)
    assert (y>0).all()
    return dict(mae_min=a.mean(),medae_min=a.median(),rmse_min=np.sqrt((a*a).mean()),mape_pct=100*(a/y).mean())
records=[]
def add(file,group,method,**kw):
    records.append(dict(source=file,cohort=group,method=method,**kw))
L='reliability/'
S='v3/phase3b_empirical/'
D='v2/day2/study01/'
F=L+'calibrated_test_predictions.parquet'
a=pd.read_parquet(R/F).set_index('ID',verify_integrity=True)
g=pd.read_parquet(R/L/'reliability_gate_test_results.parquet').set_index('ID',verify_integrity=True).loc[a.index]
demo='phase1/final_gated_predictions_85k.csv'
b=read(demo).set_index('ID',verify_integrity=True)
assert set(a.index)==set(b.index) and len(a)==7577
b=b.loc[a.index]
t=a[a.event_observed==1]
assert len(t)==7536
full='Reliability exact test'
h=L+'hbdm_model_comparison.csv'
weib=read(h).iloc[0]
for r in read(h).itertuples():
    add(h,full,r.model,n=len(t),medae_min=r.test_medae_exact,mae_min=r.test_mae_exact,train_c_index=r.concordance_index_train,aic=r.AIC,medae_gain_vs_weibull_pct=gain(weib.test_medae_exact,r.test_medae_exact))
for k in ['pred_q50','pred_aft_time']:
    v=err(t.duration_time,t[k])
    add(F,full,k,n=len(t),**v,medae_gain_vs_weibull_pct=gain(weib.test_medae_exact,v['medae_min']))
for r in read(L+'selective_status_metrics.csv').itertuples():
    z=t if r.subset=='ALL_TEST_UNFILTERED' else t[g.loc[t.index,'reliability_status']==r.subset]
    v=err(z.duration_time,z.pred_q50)
    assert len(z)==r.n and np.allclose(list(v.values())[:3],[r.mae,r.medae,r.rmse])
    add(L+'selective_status_metrics.csv','Exact selective Q50',r.subset,n=r.n,retained_pct=100*r.share,**v)
w=L+'journal_naive_width_filter_comparison.csv'
r=read(w).iloc[1]
add(w,'Exact selective Q50',r.Filter_Method,n=r.Kept_N,retained_pct=r.Coverage_Pct,mae_min=r.MAE_min,medae_min=r.MedAE_min,rmse_min=r.RMSE_min)
for r in read(L+'calibration_metrics.csv').itertuples():
    if r.split=='test':
        lo,hi=(t.pred_q10,t.pred_q90) if r.method=='raw' else (t.cal_q10,t.cal_q90)
        assert np.isclose(t.duration_time.between(lo,hi).mean(),r.picp)
    add(L+'calibration_metrics.csv','Exact '+r.split,r.method,n=r.n,picp_pct=100*r.picp,mpiw_min=r.mpiw,interval_score=r.interval_score)
f=L+'survival_lower_bound_metrics.csv'
r=read(f).iloc[0]
add(f,full,r.method,lower_bound_coverage_pct=100*r.test_lower_bound_coverage)
f=L+'horizon_classifier_metrics.csv'
for r in read(f).itertuples():
    add(f,'SHAP diagnostic sample','Horizon classifier',horizon_min=r.horizon_min,n=r.n_test,auc=r.auc,brier=r.brier)
for f in [S+'persistence.csv','v3/diagnostics/persistence.csv']:
    cells=read(f)
    for k,x in cells.groupby('method'):
        assert len(x)==63
        ref=cells[cells.method=='v2'].brier.mean()
        if f.startswith(S):
            assert np.isclose(x.brier.mean(),read(S+'prediction_means.csv').set_index('method').loc[k,'brier'])
        add(f,'3B persistence' if f.startswith(S) else '3A diagnostic',k,cells=len(x),brier=x.brier.mean(),ece=x.ece.mean(),bias=x.bias.mean(),brier_gain_vs_v2_pct=gain(ref,x.brier.mean()))
for name in ['overall_modality_ablation_85k','ablation_metrics_comprehensive','overall_modality_ablation_v2','tail_events_ablation_v2']:
    f='phase0/'+name+'.csv'
    x=read(f)
    if name.endswith('85k'):
        pd.testing.assert_frame_equal(x,read('phase0/ablation_metrics_comprehensive_85k.csv'))
    for _,r in x.iterrows():
        extra={}
        if name.endswith('85k'):
            base=x[(x.Architecture==r.Architecture)&x.Dataset.str.contains('Struct Only')].iloc[0]
            extra['medae_gain_vs_struct_pct']=gain(base['MedAE (Mins)'],r['MedAE (Mins)'])
        add(f,name,r.Architecture,features=r.Dataset,mae_min=r['MAE (Mins)'],medae_min=r['MedAE (Mins)'],rmse_min=r.RMSE,mape_pct=r['MAPE (%)'],**extra)
for r in read('phase0/ablation_metrics.csv').itertuples():
    add('phase0/ablation_metrics.csv','Legacy MAE only',r.Model,mae_min=r.MAE)
for r in read('phase1/traditional_hbdm_metrics.csv').values:
    add('phase1/traditional_hbdm_metrics.csv','Legacy HBDM',r[0],mae_min=r[5],medae_min=r[4])
for r in read('phase1/benchmark_comparison_khan_gao.csv').values:
    add('phase1/benchmark_comparison_khan_gao.csv','Unverified analogue only',r[0],medae_min=r[3],mae_min=r[4],rmse_min=r[5])
for r in read('phase1/conformal_calibration_metrics.csv').values:
    add('phase1/conformal_calibration_metrics.csv','Legacy '+r[0],r[1],picp_pct=r[3],mpiw_min=r[5])
add(demo,'Demo stored target','pred_soft_moe_aft',n=len(b),**err(b.actual_duration,b.pred_soft_moe_aft))
pred=pd.DataFrame(records)
print(pred.iloc[:4,:12].to_string(index=False))
print('point >1, q50 >1, bad density',((b.pred_soft_moe_aft-a.pred_aft_time).abs()>1).sum(),((b.pred_q50-a.pred_q50).abs()>1).sum(),(~b.gate_q_semantic_density.between(0,1)).sum())
print(pred.tail(1)[['mae_min','medae_min','rmse_min','mape_pct']])
# Reconcile graph, path order and all ten forecast links.
import networkx as nx
graph=Path('data/cache/osm_us_32p7732_m96p7849_2500m.graphml')
assert hashlib.sha256(graph.read_bytes()).hexdigest()=='39fe5a2e1723238c7af88de381e69c1e24e4ac48929f0bcbcde8b8d14b711d7d'
G=nx.read_graphml(graph,node_type=int)
fused=pd.read_parquet('data/processed/fused_multimodal_table.parquet').set_index('ID',verify_integrity=True)
sem=fused.filter(regex='^sem_')
links=[]
for file in sorted((R/D/'scenarios').glob('A-*.json')):
    q=json.loads(file.read_text())
    i=q['incident']
    for k,c in [('median_min','pred_aft_time'),('q50','pred_q50'),('lo','cal_q10'),('hi','cal_q90'),('simulated_clear_min','raw_duration_mins')]:
        assert q[k]==a.loc[i,c]
    assert all(p[0]==q['origin'] and p[-1]==q['destination'] and all(G.has_edge(u,v) for u,v in zip(p,p[1:])) for p in q['paths'])
    links.append(dict(ID=i,paths=len(q['paths']),description_chars=len(fused.at[i,'Description'].strip()),semantic_fields=sem.loc[i].count(),tag_cache=Path('demo_output',f'tags_{i}.json').exists(),status=g.at[i,'reliability_status'],aft=q['median_min'],q50=q['q50'],lo=q['lo'],hi=q['hi'],demo_point=b.at[i,'pred_soft_moe_aft'],demo_q50=b.at[i,'pred_q50']))
assert len(links)==10
save(pd.DataFrame(links),'DALLAS_LINKS')
print(pd.DataFrame(links).iloc[:,:6])
# Per-condition paired comparisons. Static comes only from Day 2.
tables=[]; incidents=[]
def summarize(x,label,src):
    keys=['incident','seed']
    settings=[k for k in ['multiplier','retained','scale','ramp_min','nodes'] if k in x]
    for _,cell in x.groupby(settings):
        ref=cell[cell.method=='status'].set_index(keys).sort_index()
        for k,group in cell.groupby('method'):
            u=group.set_index(keys).sort_index()
            assert u.index.equals(ref.index) and u.index.is_unique and (u.vehicles==100).all()
            row=dict(study=label,source=src,method=k,**{s:u[s].iloc[0] for s in settings})
            delta=ref.mean_travel_s-u.mean_travel_s
            per=delta.groupby(level=0).mean()
            for i,v in per.items():
                incidents.append(dict(**row,incident=i,seconds_saved_per_trip_vs_status=v,mean_trip_s=u.loc[i].mean_travel_s.mean()))
            stats={col:u[col].mean() for col in ['mean_travel_s','total_delay_s','p95_s','mean_regret_s','unnecessary_rate','missed_rate','queue_peak_veh','queue_clear_veh','recovery_min','mean_observed_queue_veh','diversion_rate'] if col in u}
            stats['mean_run_p95_s']=stats.pop('p95_s')
            stats['mean_fleet_delay_s']=stats.pop('total_delay_s')
            tables.append(dict(**row,**stats,runs=len(u),trips=u.vehicles.sum(),sum_fleet_delay_s=u.total_delay_s.sum(),unnecessary=round((u.unnecessary_rate*u.vehicles).sum()),missed=round((u.missed_rate*u.vehicles).sum()),trip_gain_pct=gain(ref.mean_travel_s.mean(),u.mean_travel_s.mean()),delay_gain_pct=gain(ref.total_delay_s.sum(),u.total_delay_s.sum()),seconds_saved_per_trip=delta.mean(),best_incident_gain_s=per.max(),worst_incident_gain_s=per.min(),incident_gain_sd_s=per.std(),wins=(delta>1e-8).sum(),losses=(delta< -1e-8).sum(),ties=(delta.abs()<=1e-8).sum()))
for tag in ['bpr_pilot','bpr_expanded','queue_pilot','queue_grid','queue_sensitivity']:
    file=D+tag+'/comparison.csv'
    summarize(read(file),tag,file)
z=read(S+'runs.csv')
summarize(z,'3B',S+'runs.csv')
routes=pd.DataFrame(tables)
save(pd.DataFrame(incidents),'INCIDENT_VARIATION')
main=routes.query("study=='3B'").copy()
keys=['method','multiplier','retained']
check=main.merge(read(S+'by_condition.csv'),on=keys,validate='1:1',suffixes=('','_reported'))
for k,j in [('mean_travel_s','mean_trip_s'),('trip_gain_pct','saved_pct'),('delay_gain_pct','delay_saved_pct'),('sum_fleet_delay_s','delay_s'),('missed','missed_reported'),('unnecessary','unnecessary_reported')]:
    assert np.allclose(check[k],check[j],atol=1e-8), (k,(check[k]-check[j]).abs().max())
common=main.merge(routes.query("study=='queue_grid'"),on=keys,suffixes=('','_day2'))
assert len(common)==36
for k in ['mean_travel_s','mean_fleet_delay_s','mean_regret_s','mean_run_p95_s']:
    assert np.allclose(common[k],common[k+'_day2'],rtol=0,atol=1e-7)
for tag in ['multi_incident_us_benchmark','ebksp_vs_baseline_comparison','ablations_a_to_f']:
    f='routing/us_eval/'+tag+'.csv'
    for _,r in read(f).iterrows():
        tables.append(dict(study='legacy '+tag,source=f,method=r.iloc[0],mean_travel_s=r.get('Avg_Travel_Time_Sec',r.get('Avg_TT_Mean_Sec')),mean_fleet_delay_s=r.get('Total_Delay_Sec',r.get('Total_Delay_Mean_Sec')),mean_regret_s=r.get('Regret_Sec',r.get('Regret_Mean_Sec')),unnecessary_rate=r.get('UDR',r.get('UDR_Mean')),missed_rate=r.get('MDR',r.get('MDR_Mean')),legacy_queue=r.get('Mean_Queue_Length'),legacy_csi=r.get('CSI',r.get('CSI_Mean'))))
print(main.query('multiplier==1 and retained==0.35')[['method','mean_travel_s','mean_fleet_delay_s','mean_run_p95_s','mean_regret_s','trip_gain_pct','unnecessary','missed']].round(5).to_string(index=False))
# Compare fresh replay and raw trial totals across hosts.
base=R/'v3/limited_stage2_replay'
new=Path(sys.argv[2])
for name in ['summary','per_run','thresholds']:
    u,v=[pd.read_csv(path/(name+'.csv')) for path in [base,new/'replay']]
    pd.testing.assert_frame_equal(u,v,check_exact=False,rtol=0,atol=1e-12)
    print(name,len(u),(u.select_dtypes('number')-v.select_dtypes('number')).abs().max().max())
for fn in [R/S/'input_sha256.txt',base/'input_hashes.json']:
    hashes=json.loads(fn.read_text()) if fn.suffix=='.json' else {p:h for h,p in (s.split(None,1) for s in fn.read_text().splitlines())}
    exact=0
    for p,h in hashes.items():
        data=Path(p).read_bytes()
        if hashlib.sha256(data).hexdigest()==h:exact+=1
        else:assert hashlib.sha256(data.replace(b'\r\n',b'\n')).hexdigest()==h
    print(fn,exact,len(hashes)-exact)
times=[]
for host,folder in [('Original',base),('Windows',new)]:
    path=folder/'benchmark'
    raw=pd.read_csv(path/'timings.csv')
    assert len(raw)==96 and not raw.duplicated(['policy','trial','condition']).any()
    total=raw.groupby(['policy','trial'])[['ordinary_ns','screened_ns','active_screen_ns']].sum()/1e9
    ref=pd.read_csv(path/'summary.csv').set_index('policy')
    for k,x in total.groupby(level=0):
        p=gain(x.ordinary_ns,x.screened_ns)
        assert len(x)==4 and np.isclose(p.median(),ref.loc[k,'median_saved_pct'])
        if host=='Original':assert round(p.median(),2)==dict(status=-44.98,v2=87.47,**{'KM-Global':75.58,'KM-Recent':79.88})[k]
        row=dict(host=host,method=k,paired_pct=p.median(),pct_min=p.min(),pct_max=p.max(),faster=(p>0).sum())
        for col in x:
            for stat in ['min','median','max']:
                row[col[:-2]+stat+'_s']=getattr(x[col],stat)()
        times.append(row)
pd.testing.assert_frame_equal(*[pd.read_csv(p/'benchmark/counts.csv') for p in [base,new]])
bt=pd.DataFrame(times)
save(bt,'TIMING_CHECK')
print(bt.round(4).to_string(index=False))
# Figures use unrounded results. Save editable vector text and 320 dpi raster.
plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,'axes.spines.left':False,'axes.titleweight':'bold','axes.titlelocation':'left','pdf.fonttype':42,'text.color':'#152f45','axes.labelcolor':'#152f45'})
blue,green,red='#24527a','#087b72','#b34528'
def finish(fig,name):
    for ext in ['pdf','png']:
        fig.savefig(O/(name+'.'+ext),dpi=320,bbox_inches='tight')
    plt.close(fig)
def bars(ax,labels,values,title,fmt,unit):
    ax.barh(labels,values,color=[blue]*(len(labels)-1)+[green],height=.56)
    ax.invert_yaxis()
    ax.set_xlim(0,max(values)*1.29)
    for i,v in enumerate(values):ax.text(v+max(values)*.025,i,format(v,fmt),va='center')
    ax.set_title(title,pad=12)
    ax.set_xlabel(unit)
    ax.tick_params(axis='y',length=0)
fig,ax=plt.subplots(1,2,figsize=(11,3.4),layout='constrained')
bars(ax[0],['Weibull','Log-normal','MoE Q50','Routing AFT'],pred.iloc[:4].medae_min,'A   Exact durations  ·  7,536 reports','.2f','Median absolute error (min)')
p=pred[pred.cohort=='3B persistence'].set_index('method').loc[['status','point','v2','KM-Global','KM-Recent']]
bars(ax[1],['Status','Point','AFT V2','KM-Global','KM-Recent'],p.brier,'B   Persistence  ·  63 age–horizon cells','.3f','Mean Brier score')
finish(fig,'prediction')
fig,ax=plt.subplots(1,2,figsize=(11,4.4),layout='constrained')
m=main.query('multiplier==1 and retained==0.35').set_index('method')
labels=['static','dynamic','ebksp','point','status','v2','KM-Global','KM-Recent','oracle']
vals=[routes.query("study=='queue_grid' and multiplier==1 and retained==0.35 and method=='static'").mean_travel_s.iloc[0]]+list(m.loc[labels[1:]].mean_travel_s)
bars(ax[0],labels,vals,'A   Main FIFO setting  ·  5,000 trips','.2f','Mean travel time (s)')
for j,(d,c) in enumerate([(1,blue),(1.25,red)]):
    a1=main[(main.multiplier==d)&(main.retained==.35)].set_index('method')
    y=np.arange(3)+j*.22
    v=a1.loc[['v2','KM-Global','KM-Recent']].seconds_saved_per_trip*1000
    ax[1].scatter(v,y,color=c,label=f'{d:g}× demand',s=45)
    for yy,vv in zip(y,v):ax[1].annotate(f'{vv:+.2f}',(vv,yy),xytext=(6,0),textcoords='offset points',va='center',color=c)
ax[1].set(yticks=np.arange(3)+.11,yticklabels=['AFT V2','KM-Global','KM-Recent'],xlim=(-11,22),ylim=(2.95,-.35),xlabel='Mean milliseconds saved per trip vs status')
ax[1].axvline(0,color='gray',lw=.8,zorder=0)
ax[1].legend(loc='lower left',ncol=2,frameon=False)
ax[1].set_title('B   Forecast effects  ·  35% capacity',pad=12)
finish(fig,'routing')
fig,ax=plt.subplots(figsize=(9,3.8),layout='constrained')
for j,(host,c) in enumerate([('Original',blue),('Windows',green)]):
    b1=bt[bt.host==host].set_index('method').loc[['status','v2','KM-Global','KM-Recent']]
    ax.errorbar(b1.paired_pct,np.arange(4)+j*.24,xerr=[b1.paired_pct-b1.pct_min,b1.pct_max-b1.paired_pct],color=c,fmt='o',capsize=4,label=host)
ax.axvline(0,color='gray',lw=.8)
ax.set(yticks=np.arange(4)+.12,yticklabels=['Status','AFT V2','KM-Global','KM-Recent'],xlabel='Decision time saved (%)   ·   negative values indicate slowdown',ylim=(3.65,-.4))
ax.set_title('Offline screening   /   median and range of four paired trials',pad=12)
ax.legend(frameon=False,loc='lower left')
finish(fig,'screening')
# Separate approach-level persistence from cohort cells.
for r in read(S+'route_persistence.csv').itertuples():
    add(S+'route_persistence.csv','3B fixed active approaches',r.method,n=r.n,multiplier=r.multiplier,retained=r.retained,brier=r.brier,ece=r.ece,bias=r.bias)
save(pd.DataFrame(records),'PREDICTION_COMPARISON')
for f in sorted((R/'v2').glob('v2-seed42-*/run.json')):
    j=json.loads(f.read_text())
    trip=pd.read_csv(f.parent/'routes.csv').query('chosen==True')
    assert len(trip)==100 and np.isclose(trip.realized_s.mean(),j['mean_travel_s'])
    tables.append(dict(study='Day 1 repeat',source=str(f.relative_to(R).as_posix()),method='v2',runs=1,trips=100,mean_travel_s=j['mean_travel_s'],mean_run_p95_s=trip.realized_s.quantile(.95),mean_fleet_delay_s=j['total_delay_vs_free_flow_s'],sum_fleet_delay_s=j['total_delay_vs_free_flow_s']))
for tag in ['routing/','routing/real_eval/']:
    f=tag+'routing_kpis.csv'
    j=read(f).iloc[0]
    tables.append(dict(study='legacy '+tag,source=f,method='reported aggregate',mean_travel_s=j.avg_travel_time_sec,mean_fleet_delay_s=j.total_delay_sec,mean_regret_s=j.mean_rerouting_regret_sec,legacy_queue=j.mean_queue_length,legacy_csi=j.congestion_shift_index_csi,unnecessary_rate=j.udr,missed_rate=j.mdr))
out=pd.DataFrame(tables)
out.loc[out.study=='3B',['scale','ramp_min','nodes']]=[.82,0,32]
save(out,'ROUTING_COMPARISON')
# Check alignment of committed predictions and show why journal selective gains are excluded.
moe=read('phase1/moe_split_predictions.csv').set_index('ID',verify_integrity=True).loc[a.index]
for k in ['pred_q10','pred_q50','pred_q90','pred_aft_time']:
    assert np.allclose(moe[k],a[k],rtol=0,atol=1e-10)
j=read(L+'journal_unified_baseline_comparison.csv')
assert np.allclose(gain(j.MedAE_min.iloc[0],j.MedAE_min).round(2),j.MedAE_Improv_vs_Weibull_Pct)
print('Matched historical journal arithmetic. Last row changes coverage.')
print('Main aggregate')
print(out.query("multiplier==1 and retained==.35 and (study=='3B' or (study=='queue_grid' and method=='static'))")[['method','sum_fleet_delay_s','queue_peak_veh','mean_regret_s','trip_gain_pct','delay_gain_pct','missed','unnecessary']].round(5).to_string(index=False))
