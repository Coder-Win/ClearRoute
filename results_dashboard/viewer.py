import streamlit as st
import pandas as pd
from .pages import *
from .catalog import read,metric
from .evidence import table,focus,context

@st.cache_data(show_spinner=False)
def data(path,stamp,limit=None):
    return read(path,limit)

def get(f,limit=None):
    return data(f.relative_to(ROOT).as_posix(),f.stat().st_mtime_ns,limit) if f.is_file() else pd.DataFrame()

def grid(df,key,filtering=True):
    if df.empty:
        st.info('No matching records available.')
        return
    if filtering:
        with st.expander('Search and filter · '+str(len(df))+' rows'):
            query=st.text_input('Search any column',key=key+'q')
            cols=st.columns(3)
            keys=['cohort','dataset','study','split','method','policy','incident','ID','seed','multiplier','retained','Architecture','Dataset','features','model','metric','host','condition','trial','section','setting','status','module','direction','result','proposed']
            for j,k in enumerate(c for c in keys if c in df):
                options=df[k].dropna().unique().tolist()
                if len(options)>2000:continue
                pick=cols[j%3].multiselect(k,options,key=key+k)
                if pick:df=df[df[k].isin(pick)]
            if query:df=df[df.astype(str).apply(lambda s:s.str.contains(query,regex=False,case=False)).any(axis=1)]
            measures=st.multiselect('Metric columns',list(df.select_dtypes('number')),key=key+'measure')
            if measures:df=df[list(dict.fromkeys([c for c in df if c in keys]+measures))]
    st.dataframe(df,hide_index=True,width='stretch',height=min(405,40+36*max(len(df),1)))
    st.download_button(f'CSV  ·  {len(df):,} rows',df.to_csv(index=False).encode('utf-8-sig'),key+'.csv',key=key+'dl')

def explorer(i,inv):
    subset=inv if i==19 else inv[inv.module==titles[i]]
    if i==19:grid(inv,'inventory')
    files=subset.path.tolist()
    if not files:return
    path=st.selectbox('Inspect a source artifact',files,index=None,placeholder='Type a filename or folder')
    if not path:return
    r=subset[subset.path==path].iloc[0]
    st.caption(f'{r.status} · {r.dataset} · {r.population}')
    f=(ROOT/path).resolve()
    if not r.included or not f.is_relative_to(ROOT) or not f.is_file():
        st.warning(str(r.exclusion) if not r.included else 'File unavailable')
        return
    if path.endswith(('.parquet','.csv','.csv.gz','.tsv')):
        cap=500 if f.suffix=='.parquet' or r.bytes>8000000 or path.endswith('.gz') else None
        if cap:st.caption('First 500 rows shown. Full original available below.')
        grid(get(f,cap),'artifact'+str(r.name))
    elif f.suffix=='.png':st.image(str(f))
    elif f.suffix in ['.txt','.json','.log','.md','.py','.yaml','.sha256']:
        with f.open(encoding='utf8',errors='replace') as stream:st.text(stream.read(60000))
    st.code(path)
    if st.button('Prepare original download'):
        st.download_button('Save original',f.read_bytes(),file_name=f.name)

def move(i):
    st.session_state.section=titles[i]
def show():
    st.set_page_config(page_title='ClearRoute · Evidence',layout='wide')
    st.markdown("""<style>.stApp,header[data-testid=stHeader]{background:#f5f8fb;color:#132f49}
    [data-testid=stSidebar]{background:white;color:#14314d}
    h1,h2,h3,p,label,li,summary{color:#14314d!important}
    [data-testid=stMetric]{background:white;padding:12px;border-top:3px solid #087971;border-radius:6px}
    .block-container{max-width:1260px;padding-top:3.6rem}button[kind=primary]{background:#09776e;border:0}
    button[kind=primary] p{color:white!important}</style>""",unsafe_allow_html=True)
    with st.sidebar:
        st.title('ClearRoute')
        mode=st.radio('View',['Presentation','Detailed research'],horizontal=True)
        i=titles.index(st.radio('Research sequence',titles,key='section'))
        for f in ['ClearRoute_All_Results.xlsx','ClearRoute_Mentor_Report.pdf','MENTOR_PRESENTATION_GUIDE.md']:
            if (OUT/f).exists():st.download_button(f.split('.')[-1].upper()+' · '+f.split('.')[0],(OUT/f).read_bytes(),f)
    title,src,code,q,m,verdict,limit,formula=pages[i]
    st.caption('CLEARROUTE     /     RESEARCH REVIEW     •     SAVED EVIDENCE     /     '+('HISTORICAL' if i in [2,3,15] else 'SIMULATED' if i in [9,10,11,13,18] else 'PAIRED REPLAY' if i in [14,17] else 'ARCHIVE'))
    st.title(titles[i])
    st.progress((i+1)/len(pages))
    st.subheader(q)
    st.write(m)
    st.caption(context(i))
    try:
        inv=get(OUT/'inventory.csv')
        x=table(i)
        if x.empty:st.warning('Primary evidence missing. Review the inventory.')
        else:
            z=focus(i,x)
            cols=st.columns(3)
            cols[0].metric('Source rows',f'{len(x):,}')
            cols[1].metric('Source columns',len(x.columns))
            cols[2].metric('Section',f'{i+1} / {len(pages)}')
            st.caption('Input · '+src+'   |   '+code)
            if (OUT/f'{i:02}.png').exists():st.image(str(OUT/f'{i:02}.png'),width='stretch')
            st.info(verdict)
            st.write('**Limitations**  '+limit)
            if i in [10,11,18]:st.caption('Main comparison · 1× demand · 35% retained capacity · static from the matched Day 2 grid.')
            if i==1:
                import json
                audit=ROOT/'reports/phase0/phase0_audit_summary.json'
                if audit.exists():
                    h=json.loads(audit.read_text())
                    st.write(f"US source {h['initial_rows']:,} → audited structural rows {h['audited_rows']:,} → fused cohort {int(x.rows.sum()):,}. These are successive eligibility stages.")
            if i==0:
                st.write('Use Next to follow the review. Detailed research opens full tables. Section 19 includes the searchable dictionary, archived figures, reports and original downloads.')
            if i==7:
                st.info('Legacy phase1/treeshap_importance_rankings.csv ranks the outcome raw_duration_mins first. Keep those historical explanations separate from the reliability analysis shown here.')
            if i==17:
                for f in [ROOT/'reports/final_review/tests.txt',OUT/'tests.txt']:
                    if f.exists():st.text(f.read_text(encoding='utf-8-sig')[-350:])
            if i==11:
                t=x.query("study=='3B' and multiplier==1 and retained==.35")
                st.bar_chart(t.set_index('method')[['unnecessary','missed']],stack=False)
            if i==5:st.bar_chart(z.set_index('method')[['mae_min','medae_min']],stack=False)
            if mode=='Detailed research':
                if i==5:
                    x=x.copy()
                    x['dataset']=x.source.str.split('/').str[0]
                    x['dataset']=x.dataset.map({'reliability':'US fused reliability','phase0':'Historical modality tables','phase1':'Legacy prediction tables','v3':'US persistence / Dallas approaches'})
                    x['split']=x.cohort.map({'Reliability exact test':'test','Exact selective Q50':'test subset','Exact test':'test','Exact calibration':'calibration','3B persistence':'test','3B fixed active approaches':'Dallas status histories'}).fillna('See cohort')
                grid(x,'main'+str(i))
                choices={1:['phase0/us_split_summary','phase0/us_duration_group_distribution','phase0/column_profile'],2:['phase0/column_profile','v3/diagnostics/feature_provenance'],3:['phase0/keyword_baseline_metrics','phase0/tfidf_baseline_metrics'],7:['reliability/global_shap_importance','reliability/horizon_classifier_metrics'],8:[S+'reliability_bins',S+'persistence'],9:['routing/us_eval/route_diversity_overlap'],16:['reliability/us_iowa_feature_shift','reliability/iowa_ood_attribution'],5:['reliability/selective_status_metrics'],6:['reliability/selective_status_metrics','reliability/risk_coverage'],10:[D+'queue_grid/comparison'],11:[S+'runs',S+'by_incident',S+'by_pair','final_review/INCIDENT_VARIATION'],12:[S+'persistence',S+'route_persistence'],13:['final_review/replay/thresholds'],14:['final_review/benchmark/trials',V+'benchmark/trials','final_review/benchmark/timings'],15:[D+'queue_sensitivity/comparison','phase0/tail_events_ablation_v2']}.get(i)
                if i==11:
                    with st.expander('Trip and same-state source files'):
                        idx=st.selectbox('Condition index',range(6))
                        grid(get(ROOT/'reports'/S/'conditions.csv'),'settings',False)
                        if st.checkbox('Load this condition'):
                            kind=st.radio('Evidence',['trips','fixed'])
                            grid(get(ROOT/'reports'/S/f'{kind}_{idx}.csv.gz'),'traces'+kind+str(idx))
                if choices:
                    s=st.selectbox('Detailed experiment',choices)
                    grid(get(ROOT/'reports'/(s+'.csv')),'extra'+str(i))
            elif i!=19:grid(z,'summary'+str(i),False)
            with st.expander('Technical notes and metric definitions'):
                if formula:st.code(formula)
                for k in x.columns:
                    name,unit,d,desc=metric(k)
                    if not desc.startswith('Recorded '):st.write(f'**{name}** · {unit} · {d} · {desc}')
                st.code(code)
        comps=get(OUT/'comparisons.csv')
        section={0:8,10:11,18:11}.get(i,i)
        if not comps.empty and section in comps.section.values:
            with st.expander('Matched comparisons · direction and magnitude',expanded=mode=='Detailed research'):
                st.caption('Change = proposed minus reference. Savings use the preferred direction. Blank percentages indicate a nonpositive reference or a percentage-point gap. Labels describe arithmetic only.')
                part=comps[comps.section==section]
                if i==10:part=part[part.metric.isin(['queue_peak_veh','recovery_min'])]
                grid(part,'deltas'+str(i))
        else:st.caption('Not directly comparable · no matched performance contrast for this exhibit.')
        with st.expander('What to explain to your mentor',expanded=True):st.write(speech(i))
        if i in (0,17,18):
            f=ROOT/pages[i][2]
            if f.exists():
                with st.expander('Read the complete supporting report'):
                    st.text(f.read_text(encoding='utf-8-sig'))
        if not inv.empty:
            st.subheader('Evidence library')
            explorer(i,inv)
        if st.checkbox('Open searchable metric dictionary',value=i==19,key='dict'+str(i)):grid(get(OUT/'metrics.csv'),'dictionary')
    except (OSError,KeyError,ValueError,pd.errors.ParserError) as e:st.warning(f'Evidence unavailable · {e}')
    prev,nxt=st.columns(2)
    prev.button('← Previous',disabled=i==0,on_click=move,args=(i-1,))
    nxt.button('Next → '+(titles[i+1] if i<19 else 'End'),disabled=i==19,on_click=move,args=(i+1,),type='primary')





