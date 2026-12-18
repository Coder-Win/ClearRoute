import pandas as pd
from .catalog import read,metric,compatible,compare
from .pages import *
def table(i):
    return read('reports/'+('mentor_review/inventory' if i==19 else pages[i][1])+'.csv')
def focus(i,x):
    if x.empty:return x
    if i==5:return x[(x.cohort=='Reliability exact test') & x.medae_min.notna()][['method','medae_min','mae_min','rmse_min','mape_pct']]
    if i in (10,11,18):
        if i==11:x=x[(x.study=='3B')|((x.study=='queue_grid')&(x.method=='static'))]
        x=x[(x.multiplier==1)&(x.retained==.35)]
        keys={10:'queue_peak_veh recovery_min',11:'mean_travel_s mean_fleet_delay_s mean_regret_s',18:'mean_trip_s saved_per_trip_s'}[i]
        return x[['method']+keys.split()]
    if i==4:return x.iloc[:5,:5].drop(columns='sha256').assign(file=lambda z:z.file.str.split('/').str[-1])
    if i==6:return x[x.split=='test'][['method','picp','mpiw','interval_score']]
    if i==15:return x[x.Architecture.str.contains('MoE')].drop(columns='Architecture')
    if i==19:return x.groupby('status').size().reset_index(name='files')
    if i in (14,17):return x[['method','host','paired_pct','ordinary_median_s','screened_median_s']]
    if i==2:return x.groupby('leakage_risk').feature_count.sum().reset_index()
    if i==13:return x[['condition','sensitive','switches','cleared','stay','divert']]
    if i==9:return x[['ID','paths','aft','demo_point','q50']]
    return x
def contrasts():
    rows=[]
    def emit(i,group,label,ref,b,p,k,points=False):
        diff,gain,verdict=compare(b,p,metric(k)[2],points)
        rows.append(dict(section=i,setting=group,metric=k,baseline=ref,proposed=label,reference_value=b,value=p,change=diff,absolute_difference=abs(diff) if diff is not None else None,improvement_pct=gain,unit='percentage points' if points else metric(k)[1],direction=metric(k)[2],result=verdict))
    for i,x,keys,label,ref,metrics in [
        (5,focus(5,table(5)).assign(group='Exact test'),['group'],'method','Weibull','mae_min medae_min'),
        (8,table(8).assign(group='Conditional cohort'),['group'],'method','v2','brier ece'),
        (15,table(15),['Architecture'],'Dataset','1. Struct Only','MedAE (Mins)|MAE (Mins)|RMSE|MAPE (%)'),
        (11,table(11).query("study=='3B' or study=='queue_grid' or study=='bpr_expanded'"),['study','multiplier','retained'],'method','status','mean_travel_s mean_fleet_delay_s mean_run_p95_s mean_regret_s missed_rate unnecessary_rate queue_peak_veh recovery_min'),
        (11,read('reports/'+S+'runs.csv'),['incident','seed','multiplier','retained'],'method','status','mean_travel_s total_delay_s mean_regret_s'),
        (12,read('reports/'+S+'route_persistence.csv'),['multiplier','retained'],'method','v2','brier ece')]:
        for name,g in x.groupby(keys):
            base=g[g[label]==ref]
            if len(base)!=1:continue
            a=base.iloc[0]
            for _,r in g[g[label]!=ref].iterrows():
                if not compatible(a,r,keys):continue
                for k in (metrics.split('|') if '|' in metrics else metrics.split()):
                    if pd.notna(a[k]) and pd.notna(r[k]):emit(i,' · '.join(f'{j}={r[j]}' for j in keys),r[label],ref,a[k],r[k],k)
    for split,g in table(6).groupby('split'):
        z=g.set_index('method')
        for k in ['coverage_gap','interval_score']:
            scale=100 if k=='coverage_gap' else 1
            emit(6,split,'global_cqr','raw',z.at['raw',k]*scale,z.at['global_cqr',k]*scale,k,scale==100)
    for host,folder in [('Original',V),('Windows','final_review/')]:
        for r in read('reports/'+folder+'benchmark/trials.csv').itertuples():
            emit(14,f'{host} · {r.policy} · trial {r.trial}','Screened','Ordinary',r.ordinary_s,r.screened_s,'ordinary_s')
    result=pd.DataFrame(rows)
    def explain(r):
        label='lower' if r.change<0 else 'higher' if r.change>0 else 'unchanged'
        return f'{r.proposed} vs {r.baseline} · {r.metric} is {label}. {r.direction} is preferred. Descriptive only.'
    result['interpretation']=result.apply(explain,axis=1)
    return result
# Small supporting exhibits derived only from recorded data.
def figures():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np,json,networkx as nx
    navy,teal='#163552','#087971'
    plt.rcParams.update({'font.size':9,'text.color':navy,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.titleweight':'bold'})
    for i in range(20):
        x=focus(i,table(i))
        fig,(a,b)=plt.subplots(1,2,figsize=(11,3.4),layout='constrained')
        def bars(ax,labels,values,title):
            names=[str(y).replace('pred_','').replace('_',' ')[:24] for y in labels]
            ax.barh(range(len(names)),values,color=teal if ax==a else navy,height=.62)
            ax.set_yticks(range(len(names)),names)
            ax.invert_yaxis()
            ax.set_title(title)
        if i in (0,8,12):
            bars(a,x.method,x.brier,'Conditional Brier · lower is better')
            if i==8:
                z=read('reports/'+S+'reliability_bins.csv').query('elapsed_min==30 and horizon_min==30 and n>0')
                b.plot([0,1],[0,1],'--',color='grey')
                for k,g in z.groupby('method'):b.scatter(g.predicted,g.observed,label=k)
                b.set(xlabel='Forecast',ylabel='Observed',title='Age 30 min · next 30 min')
                b.legend(fontsize=7)
            elif i==12:
                for k in ['KM-Recent','KM-Global']:
                    z=read('reports/'+S+k+'.csv')
                    b.step(z.minute,z.survival,where='post',label=k)
                b.set(xlim=(0,360),title='Training survival',xlabel='Elapsed minutes')
                b.legend()
            else:bars(b,x.method,x.ece,'Calibration error · lower is better')
        elif i==1:
            z=read('reports/phase0/us_duration_group_distribution.csv')
            bars(a,z.duration_group,z.row_count,'US duration groups · records')
            bars(b,x.split,x.rows,'Fused chronological split')
        elif i==2:
            z=read('reports/phase0/column_profile.csv').nlargest(8,'missing_percentage')
            bars(a,z.feature_name,z.missing_percentage,'Highest missingness · %')
            bars(b,x.leakage_risk,x.feature_count,'Fields by leakage risk')
        elif i==3:
            bars(a,x.field,x.TFIDF_F1,'TF-IDF agreement with silver labels')
            z=pd.read_parquet(ROOT/'data/processed/fused_multimodal_table.parquet',columns=[k for k in __import__('pyarrow.parquet',fromlist=['read_schema']).read_schema(ROOT/'data/processed/fused_multimodal_table.parquet').names if k.startswith('sem_incident_type__')]).sum()
            bars(b,[k.split('__')[-1] for k in z.index],z,'Encoded incident type counts')
        elif i==4:
            z=x.iloc[[1,3,2,0]]
            bars(a,['Structure','Semantics','Embeddings','Joined'],z.rows,'Input sizes · distinct processing stages')
            bars(b,['Structure','Semantics','Embeddings','Joined'],z['columns'],'Columns including metadata')
        elif i in (5,6):
            z=pd.read_parquet(ROOT/'reports/reliability/calibrated_test_predictions.parquet',columns=['duration_time','pred_q50','event_observed','cal_q10','cal_q90']).query('event_observed==1')
            if i==5:
                a.scatter(z.duration_time,z.pred_q50,s=3,alpha=.3,color=teal)
                a.set(xlabel='Recorded minutes',ylabel='Q50 minutes',title='Exact test reports')
                b.hist(z.pred_q50-z.duration_time,bins=60,color=navy)
                b.set(title='Q50 minus recorded minutes',ylabel='Reports')
            else:
                t=z.head(24)
                a.vlines(range(len(t)),t.cal_q10,t.cal_q90,color=teal)
                a.scatter(range(len(t)),t.duration_time,color=navy,s=10)
                a.set(title='First 24 intervals and outcomes',ylabel='Minutes')
                bars(b,x.method,x.picp,'Observed coverage · target dashed')
                b.axvline(.8,ls='--',color='orange')
        elif i==7:
            z=read('reports/reliability/global_shap_importance.csv').nlargest(8,'mean_abs_shap')
            bars(a,z.feature,z.mean_abs_shap,'Mean absolute SHAP')
            bars(b,x.modality,x.percent,'Attribution share · %')
        elif i==9:
            g=nx.read_graphml(ROOT/'data/cache/osm_us_32p7732_m96p7849_2500m.graphml',node_type=int)
            q=json.loads((ROOT/'reports'/D/'scenarios'/(x.ID.iloc[0]+'.json')).read_text())
            for j,path in enumerate(q['paths']):
                a.plot(*zip(*[(g.nodes[n]['x'],g.nodes[n]['y']) for n in path]),alpha=.75,lw=4-j*.65)
            a.set(title=q['incident']+' · schematic paths',xlabel='Longitude',ylabel='Latitude')
            z=pd.read_csv(ROOT/'reports/routing/us_eval/route_diversity_overlap.csv',index_col=0)
            fig.colorbar(b.imshow(z,cmap='GnBu'),ax=b)
            b.set(title='Legacy US route overlap',xlabel='Candidate index')
        elif i==10:
            z=read('reports/'+S+'trips_0.csv.gz').query("method=='status'")
            t=z.loc[z.observed_queue_veh.idxmax()]
            z=z[(z.incident==t.incident)&(z.seed==t.seed)]
            a.plot(z.depart_min,z.observed_queue_veh,color=teal)
            a.set(title=f'{t.incident} · seed {t.seed} · peak case',xlabel='Departure minute',ylabel='Observed vehicles')
            bars(b,x.method,x.recovery_min,'Mean recovery · minutes')
        elif i==11:
            bars(a,x.method,x.mean_travel_s,'Main cell · seconds per trip')
            bars(b,x.method,x.mean_fleet_delay_s,'Mean fleet delay · seconds')
        elif i==13:
            bars(a,['Cleared','Stay','Divert','Sensitive'],x[['cleared','stay','divert','sensitive']].sum(),'Status regimes · all settings')
            b.hist(read('reports/final_review/replay/thresholds.csv').break_even_remaining_min,bins=28,color=navy)
            b.set(title='Break-even remaining minutes',ylabel='Sensitive decisions')
        elif i in (14,17):
            for ax,(host,z) in zip([a,b],x.groupby('host')):
                bars(ax,z.method,z.paired_pct,host+' · paired time saved (%)')
        elif i==15:
            for ax,k in zip([a,b],['MedAE (Mins)','MAE (Mins)']):bars(ax,x.Dataset,x[k],'Soft MoE · '+k)
        elif i==16:
            for ax,(mode,z) in zip([a,b],x.groupby('gate_mode')):bars(ax,z.status,z.percentage,mode.replace('_',' ')+' (%)')
        elif i==18:
            z=table(18).query("retained==.35 and method in ['v2','KM-Recent','KM-Global']")
            for ax,d in zip([a,b],[1,1.25]):
                t=z[z.multiplier==d]
                bars(ax,t.method,t.saved_per_trip_s*1000,f'{d}× demand · ms saved vs status')
        else:
            bars(a,x.status,x.files,'Artifacts by provenance')
            z=table(i).groupby('module').size().nlargest(8)
            bars(b,z.index,z,'Largest module collections')
        fig.savefig(OUT/f'{i:02}.png',dpi=160)
        plt.close(fig)




def context(i):
    import json
    z=read('reports/reliability/split_summary.csv')
    ids=read('reports/final_review/DALLAS_LINKS.csv')
    meta=read('reports/v3/diagnostics/input_inventory.csv')
    if z.empty or ids.empty or meta.empty:return populations[i]
    test=z[z.split=='test'].iloc[0]
    text=populations[i]
    if i in (0,1,2,3,4,5,6,7,8,12,15):
        text+=f" · Fused table {z.rows.sum():,} × {meta.iloc[0]['columns']} columns including metadata · {test.rows:,} test · {test.exact:,} exact"
    if i in (9,10,11,13,18):text+=f" · {len(ids)} incidents · {ids.paths.sum()} paths"
    if i in (14,17):
        s=read('reports/final_review/benchmark/summary.csv')
        if not s.empty:text+=f" · {s.decisions.sum():,} policy decisions"
    return text

