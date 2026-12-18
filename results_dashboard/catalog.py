import re,json,csv,math
import pandas as pd
import pyarrow.parquet as pq
from .pages import ROOT,OUT,pages,titles,P,R
spec={}
def define(keys,name,unit,direction,meaning):
    for k in keys.split(): spec[k.lower()]=(name,unit,direction,meaning)
for keys,name,formula in [
 ('mae mae_min','Mean absolute error','Mean |forecast − outcome|. Typical absolute loss including large misses.'),
 ('medae medae_min','Median absolute error','Median |forecast − outcome|. Half of errors are at or below this value.'),
 ('rmse rmse_min','Root mean squared error','Square root of mean squared residual. Large misses weigh more.'),
 ('mpiw mpiw_min','Mean prediction interval width','Mean upper minus lower limit. Compare only at similar coverage.')]:
    define(keys,name,'min','Lower' if 'mpiw' not in keys else 'Context',formula)
define('mape mape_pct','Mean absolute percentage error','%','Lower','Mean of 100 × absolute error / actual duration. Small outcomes receive more weight. Archived ablations floor the denominator at one minute.')
define('brier','Brier score','probability squared','Lower','Mean (probability − binary event)². Measures probability error.')
define('ece','Expected calibration error','fraction','Lower','Sum of bin frequency × absolute difference between predicted and observed event frequency.')
define('picp picp_pct','Prediction interval coverage probability','% or fraction as labelled','Target','Share with lower ≤ observation ≤ upper. Aim for nominal coverage.')
define('coverage_gap','Absolute coverage gap','fraction','Lower','Distance from target coverage. Multiply by 100 for percentage points.')
define('coverage retained_pct','Selective coverage','fraction or %','Context','Share retained for prediction. Assess alongside error.')
define('bias','Probability bias','fraction','Target','Mean predicted probability minus observed share. Zero is ideal.')
define('legacy_csi csi congestion_shift_index_csi','Congestion shift index','ratio','Lower','Population standard deviation of edge load / capacity. Low dispersion can coexist with uniformly heavy traffic.')
define('udr unnecessary_rate','Unnecessary diversion rate','fraction','Lower','Unnecessary bypasses / trips. Controlled runs flag a faster exposed alternative.')
define('mdr missed_rate','Missed diversion rate','fraction','Lower','Missed bypasses / trips. Controlled runs flag a faster bypass when staying exposed.')
define('regret_s mean_regret_s','Routing regret','s/trip','Lower','Chosen travel seconds minus best candidate seconds under the same state, averaged for a summary.')
define('mean_travel_s mean_trip_s travel_s','Travel time','s/trip','Lower','Elapsed journey time including delay. Mean rows average vehicle times.')
define('mean_run_p95_s p95_s','95th percentile journey time','s','Lower','95th percentile within a run. Consolidation averages these percentiles.')
define('mean_fleet_delay_s total_delay_s sum_fleet_delay_s delay_s','Routed delay','s','Lower','Travel minus original free-flow time. Totals sum routed vehicles. Mean fleet delay averages run totals.')
define('queue_peak_veh mean_peak_veh max_peak_veh','Peak backlog','vehicles','Lower','Maximum waiting vehicles in a run. Mean and max prefixes summarize peaks.')
define('queue_clear_veh','Backlog at clearance','vehicles','Lower','Vehicles still waiting when the reported disruption ends.')
define('recovery_min','Recovery time','min','Lower','Elapsed time after clearance until backlog drains.')
define('observed_queue_veh mean_observed_queue_veh','Observed backlog','vehicles','Lower','Waiting vehicles at departure, averaged for summary rows.')
define('interval_score','Interval score','min','Lower','Width plus 2 / alpha times the distance outside the interval, zero penalty inside.')
define('auc auroc','Area under ROC curve','fraction','Higher','Probability a positive ranks above a negative with half credit for ties.')
define('precision','Precision','fraction','Higher','True positives / predicted positives.')
define('recall','Recall','fraction','Higher','True positives / actual positives.')
define('f1_score','F1 score','fraction','Higher','Harmonic mean of precision and recall.')
define('mean_abs_shap','Mean absolute SHAP contribution','model output','Context','Average magnitude of feature contribution, irrespective of sign.')
define('survival','Survival probability','fraction','Context','Probability of remaining active beyond the time shown.')
define('break_even_remaining_min','Break-even remaining duration','min','Context','Remaining time at which exposed and bypass costs agree.')
define('aic','Akaike information criterion','score','Lower','2 × parameter count − 2 × log likelihood. Compare on identical outcomes.')
define('train_c_index concordance_index_train','Training concordance index','fraction','Higher','Fraction of comparable pairs ranked consistently on training data.')
define('paired_pct saved_pct trip_gain_pct delay_gain_pct','Relative saving','%','Higher','100 × (reference − method) / reference. Paired timing takes the median over trials.')
def metric(key):
    k=key.lower().strip().replace(' (mins)','_min').replace(' (%)','_pct')
    if k in spec:return spec[k]
    name=key.replace('_',' ')
    if 'f1' in k:return spec['f1_score']
    if any(s in k for s in ('ordinary','screened','active_screen','runtime','policy_ms')) and k.endswith(('_ns','_s','_ms')):
        return name,k.split('_')[-1],'Lower','Elapsed computation. Active screen isolates gross bounds cost already included in screened timing.'
    unit=next((v for suf,v in [('_min','min'),('_s','s'),('_veh','vehicles'),('_pct','%'),('percentage','%'),('_rate','fraction'),('count','records')] if k.endswith(suf)),'source scale')
    return name,unit,'Context','Recorded '+name+'. Read within the linked source grouping. No universal preference assigned.'
def compare(b,p,d,points=False):
    if pd.isna(b) or pd.isna(p) or d not in ('Lower','Higher'):return None,None,'Insufficient evidence'
    change=p-b
    benefit=change if d=='Higher' else -change
    return change,None if points or b<=0 else 100*benefit/b,'Equivalent' if abs(change)<1e-10 else ('Improved' if benefit>0 else 'Worse')
def compatible(a,b,keys):
    return all(k in a and k in b and pd.notna(a[k]) and a[k]==b[k] for k in keys)
def module(path):
    for i,x in enumerate(pages):
        if path=='reports/'+x[1]+'.csv':return i
    if path.startswith('cache/'):return 9
    for i,pat in [(0,'summary.md|final_performance'),(16,'iowa|transfer|domain_shift'),(7,'shap|waterfall|beeswarm|factor|importance'),(15,'ablation|sensitivity|robust|bootstrap|significance'),(14,'benchmark/|timing|runtime|screening'),(17,'check|hash|verify|test_results|tests.txt|inventory|reproduc|sha256|audit_checks|environment|verification'),(13,'threshold|opportunity|decision|switch|limited_stage|validation/|break_even'),(12,'km-|survival|persistence|phase3b.*prediction'),(8,'brier|reliability_bins|calibration.png'),(11,'trips|fixed_|comparison|routing_performance|by_incident|by_pair|by_condition|trajectory|runs.csv|routing.png'),(10,'queue|capacity|congestion|heatmap'),(9,'graph|route_diversity|scenarios|candidate_route|map.html|edge_matrix'),(11,'routing/|v2/|phase3b'),(6,'reliability|conformal|calibrat|quantile|anomaly|ood|risk'),(3,'semantic|keyword|tfidf|annotation|extraction|tags_'),(4,'embedd|fusion|fused|dumb_join|correlation'),(2,'feature|structur|spatiotemporal|provenance'),(1,'phase0|duration|duplicate|split|data/raw|missing'),(5,'phase1|moe|predict|model'),(18,'md$|findings')]:
        if re.search(pat,path.lower()):return i
    return 19
def discover():
    for folder in ['reports','validation','review_outputs','demo_output','data','models','annotations','schemas','cache','configs','ClearRoute-Sprint','catboost_info']:
        for f in (ROOT/folder).rglob('*'):
            if f.is_file() and OUT not in f.parents and '__pycache__' not in f.parts and not f.is_symlink():yield f
    yield from ROOT.glob('*.md')
def read(path,limit=None):
    f=ROOT/path
    if not f.is_file():return pd.DataFrame()
    if path.endswith('.parquet'):
        batch=next(pq.ParquetFile(f).iter_batches(batch_size=limit or 500),None)
        return batch.to_pandas() if batch else pd.DataFrame()
    return pd.read_csv(f,nrows=limit,low_memory=False,sep=chr(9) if path.endswith('.tsv') else ',')
def inventory():
    rows=[]; examples={}
    for f in sorted(discover()):
        path=f.relative_to(ROOT).as_posix()
        i=module(path)
        cols=[]; reason=''; pop='See source or caption'
        try:
            if path.endswith(('.csv','.csv.gz','.parquet','.tsv')):
                df=read(path,10)
                cols=list(df.columns)
                if path.endswith('.parquet'):pop=str(pq.ParquetFile(f).metadata.num_rows)+' records'
                else:pop=', '.join(k for k in cols if k.lower() in ['incident','method','id','vehicle','seed','split','model','policy','cohort','study','dataset','n','rows','field','feature','architecture','condition']) or 'Source table rows'
                for k in cols:
                    if k not in examples and not re.search('^(struct_|emb_|sem_|incident_type__)',k):
                        values=df[k].dropna()
                        if len(values) and pd.api.types.is_numeric_dtype(values):examples[k]=(str(values.iloc[0]),path)
            elif f.suffix=='.json' and f.stat().st_size<2000000:
                obj=json.loads(f.read_text(encoding='utf-8-sig'))
                if isinstance(obj,dict):cols=list(obj)
            elif f.suffix.lower() in ['.pkl','.joblib','.cbm','.bin','.ubj','.model','.npy','.pt','.safetensors']:reason='Binary model or cache. No deserialization.'
        except Exception as e:reason='Unreadable schema '+type(e).__name__
        stage='Historical' if re.search('phase0|phase1|routing/|legacy|demo_output|review_outputs|catboost_info',path) else 'Independent review' if 'final_review' in path else 'Controlled' if re.search('v2/|v3/|validation/',path) else 'Reference'
        dataset='Iowa' if i==16 else 'Dallas synthetic / frozen scenarios' if i in [9,10,11,13,14] and stage=='Controlled' else 'US fused chronological' if i in [5,6,7,8,12] and stage!='Historical' else 'Multiple or source-specific'
        split=next((s for s in ['test','train','calib','split'] if s in f.stem.lower()),'See source')
        rows.append(dict(module=titles[i],path=path,experiment=f.parent.relative_to(ROOT).as_posix(),description=f.stem.replace('_',' ')+' · '+pages[i][0],metrics=', '.join(cols),dataset=dataset,split=split,population=pop,units=', '.join(sorted({metric(k)[1] for k in cols})) or 'See source',status=stage,included=not bool(reason),exclusion=reason,bytes=f.stat().st_size))
    dictionary=pd.DataFrame([dict(abbreviation=k,name=describe(k,s)[0],definition=describe(k,s)[3],unit=describe(k,s)[1],direction=describe(k,s)[2],example=v,source=s) for k,(v,s) in sorted(examples.items())])
    return pd.DataFrame(rows),dictionary


# Variants have different meanings across generations of the simulator.
define('legacy_csi csi csi_mean','US congestion shift index','ratio','Lower','US legacy evaluation averages the RMS of max(0, capped load/capacity − 0.50) over candidate edges at each step. The older closed loop instead uses the network standard deviation.')
define('udr udr_mean','Legacy unnecessary diversion rate','fraction','Lower','US legacy flags departures that divert when inactive, divided by all trips. Controlled unnecessary_rate uses realized alternative costs.')
define('mdr mdr_mean','Legacy missed diversion rate','fraction','Lower','US legacy flags departures that stay while active, divided by all trips. Controlled missed_rate checks which route was faster.')
define('diversion_rate','Bypass rate','fraction','Context','Share choosing a path that avoids the exposed edge.')
define('off_original_rate','Off-original share','fraction','Context','Fraction choosing a path other than candidate zero.')
define('queue_in_veh queue_out_veh','Queue flow','vehicles','Context','Cumulative arrivals into or departures from the queue through simulation end.')
define('final_queue_veh','Remaining backlog','vehicles','Lower','Vehicles still queued at the simulation endpoint.')
define('direct_delay_s extra_s','Direct extra time','s','Lower','Time above the chosen route’s current normal cost. Direct delay sums this over the run.')
define('mean_peak_vc peak_route_vc','Peak volume to capacity ratio','ratio','Lower','Largest load divided by capacity on the assigned path. Run summary averages these peaks.')
define('saved_per_trip_s seconds_saved_per_trip','Seconds saved per trip','s/trip','Higher','Matched status mean travel time minus policy mean travel time.')
define('sensitive','Sensitive states','decisions','Context','Active states whose minimizing choice may change between immediate and persistent disruption.')
define('switches oracle_changes','Oracle switches','decisions','Context','Fixed status states where recorded clearance changes the minimizing choice.')
define('stay divert cleared','Decision regime count','decisions','Context','Cleared reports or active departures with a fixed stay or bypass decision at both timing bounds.')
define('missed unnecessary','Diversion errors','trips','Lower','Count of exposed choices with faster bypass or bypass choices with faster exposed route, respectively.')
define('recovered','Recovered oracle switches','decisions','Higher','Fixed-state oracle route changes matched by the evaluated method.')
define('harmful new_errors','Harmful changes','decisions','Lower','Harmful changes increase travel on fixed histories. New errors depart from an already oracle-matched status choice.')
define('fixed_changes same_state_diff replay_diff','Changed assignments','decisions','Context','Difference from status on identical states for fixed choices or on independently evolving histories for replay.')
define('survival mass','Survival or event mass','probability','Context','Survival is the remaining product-limit probability. Mass is its downward step at an event time.')
define('risk events censored','Survival counts','reports','Context','At risk just before the time, observed endings at the time or follow-ups ending without an event.')
define('censor_rate','Censoring rate','fraction','Context','Share of records without an observed ending within follow-up.')
define('event_observed exact right_censored','Outcome availability','records or indicator','Context','Exact indicates an observed ending. Right censoring provides a lower bound only.')
define('multiplier demand','Ambient demand multiplier','factor','Context','Synthetic background flow relative to the main demand setting.')
define('retained','Retained capacity','fraction','Context','Disrupted service capacity divided by normal capacity.')
define('nodes','Integration nodes','points','Context','Number of midpoint samples used for numerical integration in queue settings.')
define('ramp_min','Restoration ramp','min','Context','Time over which service capacity is restored.')
define('scale','AFT scale','log-time','Context','Spread of the working logistic log-duration distribution.')
define('interval_score','Interval score','min','Lower','Width plus 2 / alpha times distance outside bounds, with no added penalty inside.')
define('median_width','Median width','min','Context','Middle interval span. Interpret with measured coverage.')
define('auprc','Area under precision–recall curve','fraction','Higher','Precision integrated across recall levels for the specified positive class.')
define('percent','Percentage share','%','Context','Component weight divided by total, multiplied by 100. SHAP shares use absolute attribution.')
define('mean_signed_shap local_shap_value','Signed SHAP contribution','model output','Context','Contribution relative to the reference model output. Positive increases the score.')
define('log_likelihood log-likelihood','Log likelihood','log units','Higher','Sum of fitted log probabilities or densities with censoring contributions. Match sample and outcome.')
define('coef','Coefficient','model scale','Context','Fitted effect per input unit, with sign determined by the fitted model.')
define('exp(coef)','Exponentiated coefficient','ratio','Context','Exponent of the coefficient. In an AFT location model it scales duration.')
define('forecasts_avoided active_calls_avoided','Avoided evaluations','calls','Context','Active bound decisions resolved before full scoring. Status has no distribution forecast.')
define('distributions_before distributions_after','Distribution evaluations','calls','Context','Number requiring integration before or after the endpoint check.')
define('missing_percentage','Missingness','%','Lower','100 × missing records / records in the source column.')
define('pred_aft_time aft aft_min','AFT working time','min','Context','Stored clipped and scaled time used as the forecast median in V2.')
define('edge_jaccard','Edge Jaccard overlap','fraction','Context','Number of common directed edges divided by the size of their union.')
define('train_c_index','Training concordance','fraction','Higher','Share of comparable training pairs ranked in agreement with durations.')
define('replay_saved_s fixed_saved_s','Saved travel time','s','Higher','Status time minus evaluated time summed over independent replays or fixed states respectively.')
for alias,target in {'regret_mean_sec':'regret_s','regret_sec':'regret_s','avg_travel_time_sec':'travel_s','avg_tt_mean_sec':'travel_s','total_delay_sec':'total_delay_s','total_delay_mean_sec':'total_delay_s','coverage_pct':'coverage','mean_recovery_min':'recovery_min','delay_saved_pct':'delay_gain_pct','medae_improv_vs_weibull_pct':'paired_pct','concordance index':'train_c_index'}.items():spec[alias]=spec[target]
base_metric=metric
def metric(key):
    k=key.lower().strip().replace(' (min)','_min').removeprefix('test ')
    if k in spec:return spec[k]
    for prefix in ['status_','v2_','delta_','pct_']:
        if k.startswith(prefix):
            n,u,d,s=base_metric(k[len(prefix):])
            if prefix in ('delta_','pct_'):
                return key.replace('_',' '),'%' if prefix=='pct_' else u,'Context','Day 2 paired table uses V2 minus status'+(' divided by status × 100. ' if prefix=='pct_' else '. ')+s
            if not s.startswith('Recorded'):return prefix[:-1]+' '+n,u,d,s
    if re.search('ordinary|screened|active_screen|runtime|policy_ms',k):
        return key.replace('_',' '),'ns' if k.endswith('_ns') else 'ms' if k.endswith('_ms') else 's','Lower','Elapsed time for the named timing scope. Active bounds are already included in screened timing.'
    if k.endswith('_p'):return key,'probability','Context','Estimated chance that disruption persists to entry.'
    if k.endswith('_saved_s'):return key,'s','Higher','Reference minus policy travel time within the specified state or run.'
    if k.endswith('_wait_s'):return key,'s','Lower','Queue waiting time under the named timing assumption.'
    if k.endswith('_route'):return key,'index','Context','Index of the chosen path in the saved candidate order.'
    if re.search('q10|q50|q90',k) and 'diff' not in k:return key,'min','Context','Recorded duration quantile or corresponding interval endpoint. Calibrated bounds include the conformal adjustment.'
    if 'brier' in k and 'wins' not in k:return spec['brier']
    if 'ece' in k and 'wins' not in k:return spec['ece']
    if 'gain_' in k and k.endswith('pct'):return spec['paired_pct']
    if k in ['n','rows','vehicles','trips','runs','cells','incident_count','feature_count','count','row_count','decisions','columns','unique_count','missing_count']:
        return key.replace('_',' '),'count','Context','Number of '+key.replace('_',' ')+' within this source group. Check the population before comparing.'
    return base_metric(k)


def enrich(frame):
    for idx,r in frame.iterrows():
        i=int(r.module[:2]); path=r.path
        if r.status=='Controlled' and ('phase3b' in path or 'study01' in path):
            frame.at[idx,'dataset']='Dallas synthetic' if i in [9,10,11,13,15] or re.search('trips|fixed_|by_pair|routing|queue_',path) else r.dataset
        if 'final_review' in path and 'benchmark' not in path and 'replay' not in path:
            frame.at[idx,'status']='Consolidated review'
        if path.startswith('reports/final_review/benchmark') or path.startswith('reports/v3/limited_stage2') or path.startswith('validation/results'):
            frame.at[idx,'dataset']='Frozen Dallas policy histories'
            frame.at[idx,'split']='Offline replay'
        elif 'phase0' in path and i!=16:
            frame.at[idx,'dataset']='US historical / source cohort'
        elif '/routing/us_eval/' in path or '/day1-legacy/' in path:
            frame.at[idx,'dataset']='Legacy US routing'
        elif path.startswith('reports/reliability/') and i!=16:
            frame.at[idx,'dataset']='US reliability cohort'
        if path.endswith('.csv') and r.included:
            try:
                x=read(path,50)
                if len(x)<50:frame.at[idx,'population']=f'{len(x)} rows · '+r.population
                if 'split' in x and len(x)<50:frame.at[idx,'split']=', '.join(x.split.dropna().astype(str).unique())
                if 'cohort' in x or 'study' in x:frame.at[idx,'split']='Multiple · see row'
            except (ValueError,OSError):pass
        for j,page in enumerate(pages[:-1]):
            if path=='reports/'+page[1]+'.csv':
                from .pages import populations
                frame.at[idx,'population']=populations[j]
                frame.at[idx,'description']=page[4]
                break
    return frame


for keys,title,unit,direction,meaning in [
 ('nonconformity','Conformal score','min','Context','Larger of lower minus true duration and true duration minus upper. Negative values lie inside the interval.'),
 ('time_ratio','Time ratio','ratio','Context','Exponentiated duration-model coefficient. A ratio above one stretches fitted time.'),
 ('mean_signed_shap','Mean signed SHAP','model scale','Context','Average contribution with sign. Positive and negative contributions can cancel.'),
 ('p_value','Significance probability','probability','Context','Probability under the stated null of a statistic at least as extreme. Check the null before interpreting.'),
 ('bin_left','Calibration bin start','probability','Context','Lower edge used to group forecasts. Last bin includes one.'),
 ('mean_predicted predicted pred','Mean predicted persistence','probability','Context','Mean estimated probability of remaining active among eligible reports in a probability table.'),
 ('observed_rate observed','Observed frequency','fraction','Context','Observed positive outcomes divided by the eligible group in calibration tables.'),
 ('standardized_mean_difference','Standardized mean difference','standard deviations','Context','Iowa minus US mean divided by US standard deviation. Larger magnitude indicates greater separation.'),
 ('joint_score quality_score composite_risk_score','Anomaly or risk score','model score','Context','Archived gate diagnostic for the named feature group. Assess using the recorded percentile and gate thresholds.'),
 ('sensitive switches','Decision opportunities','departures','Context','Sensitive counts decisions whose bound choices differ. Switches count departures where status and oracle disagree.'),
 ('median_saved_pct','Median paired saving','%','Higher','Median of per-trial percentage reductions. Never take a ratio of marginal medians.'),
 ('mean_rerouting_regret_sec','Mean rerouting regret','s','Lower','Mean chosen travel time above the retrospective best option.'),
 ('mean_queue_length legacy_queue','Legacy queue measure','source vehicles','Lower','Mean queue measure in the historical simulator. Keep separate from FIFO backlog.'),
 ('test_lower_bound_coverage','One-sided coverage','fraction','Target','Share of known test outcomes above the lower limit. Compare against nominal coverage.'),
 ('throughput_vehicles','Vehicle throughput','vehicles','Context','Vehicles completing the recorded simulation run.'),
 ('normal_s','Current normal travel time','s','Lower','Candidate travel given current traffic before disruption cost.'),
 ('observed_remaining_min remaining_min','Recorded time remaining','min','Context','Reported end time relative to current departure. Retrospective use only.'),
 ('active active_at_departure','Active status','indicator','Context','Whether a disruption is still reported at departure.'),
 ('risk_coverage','Risk coverage','fraction','Context','Share of predictions retained when computing selective risk.'),
 ('wins losses ties better worse tied','Paired run outcome','runs','Context','Count of matched runs with an improvement, deterioration or tie under the reported comparison.'),
 ('max_bracket_min width_min','Threshold bracket','min','Lower','Width of final bisection interval, a numerical precision diagnostic.'),
 ('queue_veh','Current backlog','vehicles','Lower','Current number of waiting vehicles on the affected edge.'),
 ('direction_agreement','Direction agreement','indicator','Context','Checks association sign consistency between model explanations.'),
 ('n_positive positives predicted_positive support_positive_true','Positive support','records','Context','Positive count in the named target or prediction group. Zero support limits F1 interpretation.'),
 ('iqr','Interquartile range','source unit','Context','75th percentile minus 25th percentile, measuring spread of the middle half.'),
 ('ramp_min','Restoration duration','min','Context','Delay from reported termination until capacity is fully restored.')]:
    define(keys,title,unit,direction,meaning)
for alias,key in [('test_mae_exact','mae'),('test_medae_exact','medae'),('median_width','mpiw'),('empirical picp_pct','picp'),('target_coverage','coverage'),('coverage gap_pct','coverage_gap')]:
    if alias!='median_width':spec[alias]=spec[key]
def describe(key,source):
    n,u,d,s=metric(key)
    if not s.startswith('Recorded'):return n,u,d,s
    k=key.lower()
    rules=[
    ('^d[0-9]+$','coordinate','One coordinate of the text embedding. Its sign alone has no accuracy interpretation.'),
    ('^ann_|^tfidf_|^kw_|__','indicator','Encoded text label or attribute state. Use the prefix to distinguish annotation, keyword or TF-IDF output.'),
    ('_percentile$','percentile','Rank of the named signal relative to its reference distribution. Compare within feature groups.'),
    ('_risk$|at_risk','records','Subjects still followed just before the stated duration.'),
    ('_vc$|saturation','load ratio or labelled %','Flow relative to effective capacity. Larger values indicate a more loaded road.'),
    ('residual|error','source unit','Deviation from the corresponding reference. Signed and absolute errors have different interpretations.'),
    ('_gain_s$|_lost_s$|positive_s$','s','Sum or contrast of realized travel time within the specified comparison. Positive losses and gains have opposite meanings.'),
    ('^pct_|_pct$|percentage','%','Percentage on the population or comparison named by the source. Check the reference before comparing.'),
    ('^p[0-9]|^q[0-9]','source unit','Sample or predicted quantile at the probability indicated by the digits.'),
    ('_min$|duration|_time$|^minute','min','Duration or time offset from the source experiment clock. Use the named baseline or event for alignment.'),
    ('_s$|_sec$','s','Elapsed or accumulated seconds in the named simulation or benchmark quantity.'),
    ('_rate$|_share$','fraction','Proportion of the indicated source group satisfying this condition.'),
    ('_changes|harmful|beneficial|_neutral|_saves_|_better|_worse|recovered|recoveries','decisions','Count of changes or outcomes on the specified history. Do not sum fixed and replay histories.'),
    ('matches|overlap|duplicate|_different|_missing|_count|_rows|_unavailable|_records|_overlap|^near_|^common_|^n_','records','Count of source entries meeting the named audit or matching criterion.'),
    ('incident|vehicle|seed|condition|trial|index|^id$','key','Identifier for grouping and matching observations. No quality ranking applies.')]
    for pattern,unit,meaning in rules:
        if re.search(pattern,k):return n,unit,d,meaning
    if source.startswith(('data/','annotations/')):return n,u,d,'Input variable in '+source.split('/')[-1]+'. Retained in its original encoding. No performance interpretation.'
    return n,u,d,s



define('ks_statistic','Two-sample Kolmogorov–Smirnov statistic','fraction','Context','Maximum absolute separation between empirical cumulative distributions. Larger means stronger sample shift.')
define('ks_pvalue','KS test probability','probability','Context','Tail probability under identical distributions. Sample sizes affect significance.')
define('standardized_mean_difference','Standardized mean difference','US standard deviations','Context','Iowa mean minus US mean, divided by the US standard deviation. Larger magnitude indicates more shift.')
define('legacy_csi csi csi_mean','Congestion shift index','ratio','Lower','For US routing, average across departures of root mean square positive load/capacity excess above 0.5 over candidate edges, with ratio capped at 2. Earlier closed loop uses saturation standard deviation.')
define('cal_q10 cal_q90 lo hi','Adjusted interval endpoint','min','Context','Stored lower or upper conformal duration bound. Assess coverage and width jointly.')
define('gate_weight_0 gate_weight_1 gate_weight_2','Expert mixture weight','fraction','Context','Normalized gate weight controlling each expert’s contribution to the log-time blend.')
define('p_active p_active_at_entry','Probability of disruption','fraction','Context','Estimated probability the report is active at arrival on the affected edge.')
define('pred_soft_moe_aft demo_point','Legacy point prediction','min','Context','Saved demo duration. It differs from the validated AFT time.')
define('ci_95_low ci_95_high','Confidence limit','metric scale','Context','Lower or upper endpoint of the reported bootstrap interval around a summary estimate.')
define('queue_peak_veh mean_peak_veh max_peak_veh','Peak queue length','vehicles','Lower','Largest simulated backlog over the run. Mean and max columns aggregate run peaks.')
define('mean median minimum maximum','Distribution summary','source scale','Context','Arithmetic average, middle observation or extreme in the source group as indicated.')
define('legacy_queue mean_queue_length','Historical queue summary','vehicles','Context','Source simulation queue measure. No conversion to FIFO waiting time is justified.')
define('description_chars','Description length','characters','Context','Number of characters in the stored narrative after trimming.')
define('wins better faster','Favorable count','pairs','Context','Number of comparisons favoring the stated method or screened path.')
define('improvement','Absolute change','score units','Context','Consult the source pair and reference. Semantic agreement against the label provider is circular.')
define('oracle_changed oracle_change','Oracle switch','indicator','Context','A hindsight decision that differs from status on the same state.')
define('gate_q_semantic_density','Semantic density','source scale','Context','Saved tag density proxy. The historical demo column exceeds the intended range and is not authoritative.')
define('fdr_q','False discovery rate adjusted value','fraction','Context','Multiplicity adjusted significance measure. Interpret with the source test and hypothesis family.')
define('train_only_matches full_matches','Preprocessing matches','rows','Context','Number of stored features reproduced with train-only or full-cohort transformation.')
define('mean_signed_shap','Mean signed SHAP value','model output','Context','Average signed shift from the model reference. Opposite effects can cancel.')
define('active_calls_avoided forecasts_avoided','Calls skipped','calls','Context','Active states resolved by bounds before invoking the scorer or forecast.')
spec['improvement (tfidf to llm)']=('Silver reference difference','F1 units','Context','Assigned silver reference F1 minus TF-IDF F1. This cannot measure independent LLM accuracy.')
spec['coverage gap_pct']=('Coverage gap','percentage points','Lower','Absolute distance between empirical and nominal coverage in percentage points.')
spec['nominal target_pct']=('Nominal coverage','%','Target','Desired fraction of outcomes inside prediction intervals.')
spec['median width_min']=('Median interval width','min','Context','Middle value of upper minus lower endpoint across eligible reports.')


