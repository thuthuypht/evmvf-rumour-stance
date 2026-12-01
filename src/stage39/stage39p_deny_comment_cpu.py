#!/usr/bin/env python3
"""Stage 39P. Event-disjoint CPU pilot for target-aware Deny/Comment specialist.

Protocol: frozen outer GroupKFold 3-fold from Stage39 data; for every fold/seed,
select a gate using ONLY an event-disjoint inner validation subset of the outer
training portion. Fit final models on full outer train. Outer labels are used
exclusively for retrospective evaluation AFTER predictions are frozen.

This is an exploratory feasibility study on a repeatedly used cohort, not
blind independent testing or a validated target-resolution benchmark.
"""
from __future__ import annotations
import argparse, hashlib, io, json, pathlib, re, time, traceback, zipfile, warnings
from dataclasses import dataclass
from collections import Counter
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix,hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.metrics import f1_score, fbeta_score, confusion_matrix, precision_recall_fscore_support
from sklearn.preprocessing import MaxAbsScaler

LABELS=['support','deny','query','comment']; L2I={c:i for i,c in enumerate(LABELS)}
SEEDS=[42]
SMALL_FEATURES=['root_overlap','parent_overlap','overlap_gap','root_char_log','parent_char_log','reply_char_log',
                'parent_available','depth_norm','cue_deny','cue_query','cue_support','cue_hedge',
                'cue_negation','cue_cite','cue_root_reference','cue_sarcasm','cue_correction']
NUM_ARM=['TEXT_LR','TARGET_LR','DC_SPECIALIST','INNER_SELECTED']

CONFIG=dict(splits=3,seeds=SEEDS,alpha_grid=[0,.25,.50,.75,1.0],deny_odds_grid=[.6,.85,1.0,1.2,1.6],
            text_c_grid=[.4,1.5],specialist_c=1.0,weight_grid=[1.,1.7],
            threshold_go_macro=0.0,threshold_go_deny=0.02,bootstrap=120,
            status='RETROSPECTIVE_EXPLORATORY_NOT_BLIND_TEST')

# Only text, never labels, enters engineered features.
URL=re.compile(r'https?://\S+|www\.\S+',re.I)
MENTION=re.compile(r'(?<!\w)@[\w_]+')
def safe(x):
    return '' if x is None or (isinstance(x,float) and np.isnan(x)) else str(x)
def clean(x):
    t=safe(x);t=URL.sub(' URL ',t);t=MENTION.sub(' USER ',t)
    return re.sub(r'\s+',' ',t).strip()[:900]

def setup_rows(df):
    a=df.copy()
    a['reply_clean']=a.post_text.map(clean)
    a['root_clean']=a.root_text.map(clean)
    a['parent_clean']=[clean(p) if int(k)==1 else '' for p,k in zip(a.parent_text,a.parent_known)]
    # Context text itself is a candidate feature, NOT an adjudicated evidence span.
    a['target_pair']=['ROOT: '+r[:260]+' PARENT: '+p[:220]+' REPLY: '+q[:360]
                      for r,p,q in zip(a.root_clean,a.parent_clean,a.reply_clean)]
    return a

class FeatureSpace:
    def __init__(self):
        self.vw=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_df=.995,max_features=12000,
                                sublinear_tf=True,strip_accents='unicode',token_pattern=r'(?u)\b\w+\b',dtype=np.float32)
        self.vc=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=3,max_features=18000,
                                sublinear_tf=True,strip_accents='unicode',dtype=np.float32)
        self.vpair=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=12000,
                                sublinear_tf=True,strip_accents='unicode',dtype=np.float32)
    def fit(self,df):
        self.vw.fit(df.reply_clean);self.vc.fit(df.reply_clean);self.vpair.fit(df.target_pair)
        return self
    def transform(self,df,variant):
        pieces=[self.vw.transform(df.reply_clean),self.vc.transform(df.reply_clean)]
        if variant=='context':
            pieces.append(self.vpair.transform(df.target_pair))
            f=df[SMALL_FEATURES].fillna(0).to_numpy(np.float32)
            f=np.clip(f,-5,5)
            pieces.append(csr_matrix(f*2.,dtype=np.float32))
        return hstack(pieces,format='csr',dtype=np.float32)

def new_model(C, binary=False, balanced=1.):
    # Weight minority Deny for D/C expert, in a reproducible train-only fashion.
    cw={0:1.,1:balanced} if binary else 'balanced'
    return SGDClassifier(loss='log_loss',alpha=1e-4/float(C),max_iter=180,tol=2e-3,
                         average=True,class_weight=cw,random_state=42,n_jobs=1)

def fit_models(train, tuning):
    fs=FeatureSpace().fit(train)
    xt=fs.transform(train,'reply');xc=fs.transform(train,'context')
    y=train.gold_id.to_numpy(int)
    # Explicit class orders are checked before predictions.
    text_model=new_model(tuning['C']);text_model.fit(xt,y)
    target_model=new_model(tuning['C']);target_model.fit(xc,y)
    m=np.isin(y,[1,3]); assert m.sum()>=20
    expert=new_model(tuning['expert_C'],binary=True,balanced=tuning['expert_weight'])
    expert.fit(xc[m],(y[m]==1).astype(int))
    return fs,text_model,target_model,expert

def probs(models,frame):
    fs,txt,ctx,exp=models
    xr=fs.transform(frame,'reply');xc=fs.transform(frame,'context')
    # sklearn probabilities are indexed by the explicit sorted class order.
    if list(txt.classes_)!=[0,1,2,3] or list(ctx.classes_)!=[0,1,2,3] or list(exp.classes_)!=[0,1]:
        raise AssertionError('MODEL_CLASS_ORDER_MISMATCH')
    return txt.predict_proba(xr),ctx.predict_proba(xc),exp.predict_proba(xc)[:,1]

def specialist(base,expert_prob,alpha,deny_odds):
    out=base.copy().astype(np.float64)
    q=np.clip(out[:,1]/np.maximum(out[:,1]+out[:,3],1e-12),1e-6,1-1e-6)
    e=np.clip(expert_prob,1e-6,1-1e-6)
    # Tilt only the D/C conditional, preserve total mass of (Deny+Comment).
    e=(e*deny_odds)/(1-e+e*deny_odds)
    d=(1-alpha)*q+alpha*e
    dc=out[:,1]+out[:,3]
    out[:,1]=dc*d;out[:,3]=dc*(1-d)
    out/=out.sum(axis=1,keepdims=True)
    return out

def score(y,p,group):
    y=np.asarray(y,dtype=int);pr=p.argmax(1)
    m=per_metrics(y,pr,group)
    # Pre-registered exploratory validation utility prioritizes Deny without
    # automatically collapsing Comment precision.
    return m['macro_f1']+.25*m['deny_f1']+.06*m['event_balanced_f1']

def per_metrics(y,pr,g):
    f1=f1_score(y,pr,labels=range(4),average=None,zero_division=0)
    precision,recall,_,_=precision_recall_fscore_support(y,pr,labels=range(4),zero_division=0)
    events=pd.Series(np.asarray(g,dtype=str));cnt=events.value_counts()
    w=events.map(lambda v:1/cnt[v]).to_numpy()
    f2=fbeta_score(y,pr,labels=range(4),beta=2,average=None,zero_division=0)
    return {'macro_f1':float(f1.mean()),'deny_f1':float(f1[1]),'deny_precision':float(precision[1]),
            'deny_recall':float(recall[1]),'support_f1':float(f1[0]),'query_f1':float(f1[2]),
            'comment_f1':float(f1[3]),'weighted_f2':float(f2@np.array([.4,.4,.15,.05])),
            'event_balanced_f1':float(f1_score(y,pr,labels=range(4),average='macro',sample_weight=w,zero_division=0)),
            'accuracy':float(np.mean(y==pr))}

def inner_split(df,seed,fold):
    splitter=GroupShuffleSplit(n_splits=100,test_size=.22,random_state=seed+fold*31)
    yy=df.gold_id.to_numpy(int);g=df.event_group.to_numpy(str);best=None
    for itr,(tr,va) in enumerate(splitter.split(df,yy,g)):
        c1=np.bincount(yy[tr],minlength=4);c2=np.bincount(yy[va],minlength=4)
        if np.min(c1)<15 or np.min(c2)<3:continue
        s=np.abs(c1/c1.sum()-c2/c2.sum()).sum()+abs(len(va)/len(df)-.22)
        if best is None or s<best[0]:best=(s,tr,va)
    if best is None:raise ValueError('EVENT_INNER_SPLIT_FAILED')
    _,tr,va=best
    assert not set(g[tr])&set(g[va])
    return df.iloc[tr],df.iloc[va]

def select_on_inner(train,valid):
    y=valid.gold_id.to_numpy(int);g=valid.event_group.to_numpy(str)
    records=[];best=None
    # Fit representation ONCE on inner train (strictly no outer test nor validation fit).
    fs=FeatureSpace().fit(train)
    tr=fs.transform(train,'reply');tc=fs.transform(train,'context')
    vr=fs.transform(valid,'reply');vc=fs.transform(valid,'context')
    ty=train.gold_id.to_numpy(int);dc=np.isin(ty,[1,3])
    for C in CONFIG['text_c_grid']:
        text_model=new_model(C).fit(tr,ty)
        target_model=new_model(C).fit(tc,ty)
        ptxt=text_model.predict_proba(vr);pctx=target_model.predict_proba(vc)
        for weight in CONFIG['weight_grid']:
            expert=new_model(CONFIG['specialist_c'],binary=True,balanced=weight).fit(tc[dc],(ty[dc]==1).astype(int))
            pdc=expert.predict_proba(vc)[:,1]
            candidates=[('TEXT_LR',ptxt,0.,1.),('TARGET_LR',pctx,0.,1.)]
            for alpha in CONFIG['alpha_grid']:
                for odds in CONFIG['deny_odds_grid']:
                    if alpha==0:continue
                    candidates.append(('DC_SPECIALIST',specialist(pctx,pdc,alpha,odds),alpha,odds))
            for arm,p,alpha,odds in candidates:
                sc=score(y,p,g)
                m=per_metrics(y,p.argmax(1),g)
                row={'arm':arm,'C':C,'expert_weight':weight,'alpha':alpha,'deny_odds':odds,'val_utility':sc,
                     'val_macro_f1':m['macro_f1'],'val_deny_f1':m['deny_f1']}
                records.append(row)
                complexity={'TEXT_LR':0,'TARGET_LR':1,'DC_SPECIALIST':2}[arm]
                key=(round(sc,9),-complexity,-abs(alpha),-abs(np.log(odds)))
                if best is None or key>best[0]:best=(key,row)
    return best[1],pd.DataFrame(records)

def choose_final(outer_train,inner_choice):
    return fit_models(outer_train,{'C':inner_choice['C'],'expert_C':CONFIG['specialist_c'],
                                   'expert_weight':inner_choice['expert_weight']})

def write_preds(subset,fold,seed,model,p):
    return pd.DataFrame({'post_id':subset.post_id.to_numpy(str), 'event_group':subset.event_group.to_numpy(str),
                         'platform':subset.platform.to_numpy(str),'fold':fold,'seed':seed,'model':model,
                         'pred_id':p.argmax(1).astype(int),
                         **{'p_'+LABELS[i]:p[:,i] for i in range(4)}})

def sha(b):return hashlib.sha256(b).hexdigest()
def load_data(prep_zip,stage38_zip):
    with zipfile.ZipFile(prep_zip) as z:
        raw=z.read('STAGE39_CASES_WITH_WEAK_EVIDENCE_PRIVATE.csv')
        df=pd.read_csv(io.BytesIO(raw),dtype={'post_id':str,'root_id':str,'event_group':str},keep_default_na=False)
    with zipfile.ZipFile(stage38_zip) as z:
        r=pd.read_csv(io.BytesIO(z.read('STAGE38_OOF_PREDICTIONS_PRIVATE.csv')),
                      dtype={'post_id':str,'event_group':str})
    r=r[r.model.eq('STAGE38_EVCM') & r.seed.isin(CONFIG['seeds'])].copy()
    if len(df)!=6636 or df.event_group.nunique()!=49 or df.post_id.duplicated().any():
        raise ValueError('COHORT_INVALID_OR_NOT_LOCKED')
    if not (df.label.map(L2I).to_numpy()==pd.to_numeric(df.gold_id).to_numpy()).all():
        raise ValueError('GOLD_LABEL_MAPPING_MISMATCH')
    for k in SMALL_FEATURES+['parent_known','fold','gold_id']:
        df[k]=pd.to_numeric(df[k],errors='raise')
    if df[SMALL_FEATURES].isna().any().any():raise ValueError('INVALID_FEATURES')
    if len(r)!=len(CONFIG['seeds'])*len(df) or r.duplicated(['post_id','seed']).any():raise ValueError('BAD_LOCKED_REFERENCE')
    rr=r.merge(df[['post_id','fold','gold_id','event_group']],on='post_id',suffixes=('_ref',''),validate='many_to_one')
    for k in ['fold','gold_id','event_group']:
        if not (rr[k].astype(str)==rr[k+'_ref'].astype(str)).all():raise ValueError('LOCKED_'+k+'_MISALIGNMENT')
    if not set(rr.seed)==set(CONFIG['seeds']):raise ValueError('BASELINE_SEED_MISMATCH')
    return setup_rows(df.sort_values('post_id').reset_index(drop=True)),r

def simulate_test():
    # Synthetic non-leakage and specialist mass conservation checks.
    a=np.array([[.1,.2,.2,.5],[.3,.3,.1,.3]],float);x=specialist(a,np.array([.8,.1]),.5,1.)
    assert np.allclose(x.sum(1),1.)
    assert np.allclose(x[:,0],a[:,0]) and np.allclose(x[:,2],a[:,2])
    assert np.allclose(x[:,1]+x[:,3],a[:,1]+a[:,3])
    fake=pd.DataFrame({'post_text':['No, this is not true','This is interesting'],
                       'root_text':['Breaking: claim A','Breaking: claim B'],
                       'parent_text':['It is real','What now?'],'parent_known':[1,1]})
    fx=setup_rows(fake)
    assert fx.target_pair.iloc[0].endswith('REPLY: No, this is not true')
    fake['label']=['deny','comment']
    assert (setup_rows(fake).target_pair.to_numpy()==fx.target_pair.to_numpy()).all()
    return {'status':'PASS','gold_invariance':True,'specialist_probability_conservation':True}

def bootstrap_by_event(a,b,metric='macro_f1',B=300):
    """Fast exact paired event-cluster bootstrap via per-event confusion matrices.

    Each event is a resampling cluster. The same event indices are sampled for
    both models and all seeds; no post instances are treated as independent.
    """
    join=a.merge(b,on=['post_id','seed'],suffixes=('_a','_b'),validate='one_to_one')
    if not (join.gold_id_a==join.gold_id_b).all() or not(join.event_group_a==join.event_group_b).all():
        raise AssertionError('UNPAIRED_GOLD_OR_EVENT')
    seeds=sorted(join.seed.unique());evs=sorted(join.event_group_a.unique());n=len(evs)
    cms_a=np.zeros((len(seeds),n,4,4),float);cms_b=cms_a.copy();sizes=np.zeros((len(seeds),n),float)
    for si,seed in enumerate(seeds):
        js=join[join.seed.eq(seed)]
        for ei,event in enumerate(evs):
            v=js[js.event_group_a.eq(event)]
            if v.empty:raise RuntimeError('MISSING_EVENT_IN_SEED')
            cms_a[si,ei]=confusion_matrix(v.gold_id_a,v.pred_id_a,labels=range(4))
            cms_b[si,ei]=confusion_matrix(v.gold_id_b,v.pred_id_b,labels=range(4))
            sizes[si,ei]=len(v)
    def getf(cm):
        tp=np.diagonal(cm,axis1=-2,axis2=-1)
        denom=cm.sum(axis=-1)+cm.sum(axis=-2)
        f1=np.divide(2*tp,denom,out=np.zeros_like(tp),where=denom>0)
        if metric=='deny_f1':return f1[...,1]
        return f1.mean(axis=-1)
    def delta(indices):
        if metric=='event_balanced_f1':
            qa=(cms_a[:,indices]/sizes[:,indices,None,None]).sum(axis=1)
            qb=(cms_b[:,indices]/sizes[:,indices,None,None]).sum(axis=1)
        else:
            qa=cms_a[:,indices].sum(axis=1)
            qb=cms_b[:,indices].sum(axis=1)
        return float(np.mean(getf(qa)-getf(qb)))
    rg=np.random.default_rng(3902)
    observed=delta(np.arange(n))
    samples=np.asarray([delta(rg.integers(0,n,size=n)) for _ in range(int(B))])
    return dict(metric=metric,observed_delta=observed,ci95_low=float(np.quantile(samples,.025)),
                ci95_high=float(np.quantile(samples,.975)),n_events=n,bootstrap=int(B),
                note='Repeated public cohort; exploratory, not independent external test')

def report(df,pred,locked,out):
    # Outer gold is introduced only once all model predictions are frozen.
    gold=df[['post_id','gold_id','event_group']].copy()
    pred=pred.merge(gold[['post_id','gold_id']],on='post_id',validate='many_to_one')
    keep=['post_id','event_group','platform','fold','seed','model','pred_id','gold_id']+[f'p_{i}' for i in LABELS]
    locked=locked[keep]
    allp=pd.concat([pred[keep],locked],ignore_index=True)
    if allp.duplicated(['post_id','seed','model']).any():raise ValueError('DUPLICATE_OOF_PREDICTIONS')
    expected=len(df)*len(CONFIG['seeds'])
    for nm,part in allp.groupby('model'):
        if len(part)!=expected or part.post_id.nunique()!=len(df):raise ValueError('OOF_INCOMPLETE:'+nm)
    metrics=[];cms=[];per=[]
    for (nm,sd),part in allp.groupby(['model','seed']):
        m=per_metrics(part.gold_id.to_numpy(int),part.pred_id.to_numpy(int),part.event_group)
        metrics.append(dict(model=nm,seed=int(sd),**m))
        cm=confusion_matrix(part.gold_id,part.pred_id,labels=range(4))
        for i in range(4):
            for j in range(4):cms.append(dict(model=nm,seed=int(sd),gold=LABELS[i],pred=LABELS[j],count=int(cm[i,j])))
        p,r,f,_=precision_recall_fscore_support(part.gold_id,part.pred_id,labels=range(4),zero_division=0)
        for i in range(4):per.append(dict(model=nm,seed=int(sd),label=LABELS[i],precision=float(p[i]),recall=float(r[i]),f1=float(f[i])))
    mtab=pd.DataFrame(metrics);mtab.to_csv(out/'PAPER_TABLE_01_PER_SEED.csv',index=False)
    mean=mtab.drop(columns='seed').groupby('model',as_index=False).mean(numeric_only=True)
    mean.to_csv(out/'PAPER_TABLE_02_MEAN_SEEDS.csv',index=False)
    pd.DataFrame(per).to_csv(out/'PAPER_TABLE_03_PER_CLASS.csv',index=False)
    pd.DataFrame(cms).to_csv(out/'PAPER_TABLE_04_CONFUSION.csv',index=False)
    allp.to_csv(out/'STAGE39P_OOF_PREDICTIONS_PRIVATE.csv',index=False)
    for arm in ('TEXT_LR','TARGET_LR','DC_SPECIALIST','INNER_SELECTED'):
        a=allp[allp.model==arm];b=allp[allp.model=='STAGE38_EVCM']
        if a.empty:continue
        aa=a[['post_id','seed','event_group','gold_id','pred_id']];bb=b[['post_id','seed','event_group','gold_id','pred_id']]
        ci=[]
        for k in ['macro_f1','deny_f1','event_balanced_f1']:
            ci.append(dict(method=arm,comparator='STAGE38_EVCM',**bootstrap_by_event(aa,bb,k,CONFIG['bootstrap'])))
        pd.DataFrame(ci).to_csv(out/('PAIRED_EVENT_CI_'+arm+'.csv'),index=False)
    base=mean[mean.model=='STAGE38_EVCM'].iloc[0]
    chosen=mean[mean.model=='INNER_SELECTED'].iloc[0]
    go=(chosen.macro_f1>=base.macro_f1+CONFIG['threshold_go_macro'] and
        chosen.deny_f1>=base.deny_f1+CONFIG['threshold_go_deny'] and
        chosen.event_balanced_f1>=base.event_balanced_f1-.01)
    summary=dict(status='SUCCESS_CPU_EXPLORATORY',n_posts=len(df),n_events=int(df.event_group.nunique()),
                 outer_event_disjoint=True,baseline='STAGE38_EVCM',
                 baseline_macro_f1=float(base.macro_f1),baseline_deny_f1=float(base.deny_f1),
                 selected_macro_f1=float(chosen.macro_f1),selected_deny_f1=float(chosen.deny_f1),
                 go_gpu=bool(go),decision='CONSIDER_GPU_REPLICATION' if go else 'DO_NOT_RUN_FULL_GPU_YET',
                 decision_note='Exploratory screening only. True independent holdout is needed for paper claims.',
                 no_gold_target_available=True,prior_stages_repeatedly_inspected=True)
    (out/'STAGE39P_SUMMARY.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    (out/'PAPER_READINESS.md').write_text(
        '# Stage39P limitations\n\n- CPU models are diagnostic, not transformer SOTA.\n'
        '- Deny/Comment expert uses supervised stance labels on outer training events ONLY.\n'
        '- Root/parent features are proxies; there are NO human-verified target labels.\n'
        '- All comparisons are retrospective on repeatedly used RumourEval events; not independent confirmation.\n'
        '- Before any IEEE TCSS novelty claim, obtain annotations, run strong published baselines on a common protocol, and evaluate on new held-out events.\n',encoding='utf8')
    return mean,summary

def main(prep,stage38,out,quick=False):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    audit=simulate_test();print('SELFTEST',audit,flush=True)
    df,locked=load_data(prep,stage38)
    folds=list(GroupKFold(n_splits=3).split(df,df.gold_id,df.event_group))
    for i,(tr,te) in enumerate(folds):
        assert (df.fold.iloc[te].to_numpy(int)==i).all(),'FOLD_REFERENCE_MISMATCH'
        assert not set(df.event_group.iloc[tr])&set(df.event_group.iloc[te])
    (out/'PRE_FLIGHT.json').write_text(json.dumps(dict(audit=audit,n=len(df),events=int(df.event_group.nunique()),
                                     leakage='GROUP_DISJOINT_CHECK_PASSED',outer_gold_for_fitting=False),indent=2))
    arms=[];choices=[];validations=[]
    for fold,(train_idx,test_idx) in enumerate(folds):
        train=df.iloc[train_idx].copy();test=df.iloc[test_idx].copy()
        for seed in CONFIG['seeds'][:1 if quick else None]:
            tic=time.time()
            it,iv=inner_split(train,seed,fold)
            choice,grid=select_on_inner(it,iv)
            grid.insert(0,'fold',fold);grid.insert(1,'seed',seed)
            validations.append(grid)
            print('INNER_SELECT',fold,seed,choice,flush=True)
            models=choose_final(train,choice)
            ptxt,pctx,pden=probs(models,test.drop(columns=['gold_id','label'],errors='ignore'))
            # Fixed global ablation, independent of outer labels.
            pp={'TEXT_LR':ptxt,'TARGET_LR':pctx,
                'DC_SPECIALIST':specialist(pctx,pden,.5,1.),
                'INNER_SELECTED': (ptxt if choice['arm']=='TEXT_LR' else pctx if choice['arm']=='TARGET_LR'
                     else specialist(pctx,pden,float(choice['alpha']),float(choice['deny_odds'])))}
            for arm,p in pp.items():arms.append(write_preds(test.drop(columns=['gold_id','label'],errors='ignore'),fold,seed,arm,p))
            choices.append(dict(fold=fold,seed=seed,**choice,seconds=float(time.time()-tic)))
            pd.concat(arms,ignore_index=True).to_csv(out/'PROGRESS_PREDICTIONS_NO_GOLD.csv',index=False)
            pd.DataFrame(choices).to_csv(out/'INNER_VALIDATION_CHOICE.csv',index=False)
            print('FOLD_DONE',fold,seed,round(time.time()-tic,1),'sec',flush=True)
    pd.concat(validations,ignore_index=True).to_csv(out/'INNER_VALIDATION_GRID.csv',index=False)
    p=pd.concat(arms,ignore_index=True)
    if quick:
        (out/'QUICK_ONLY.json').write_text(json.dumps({'status':'SMOKE_QUICK_NOT_FULL_TEST','n_pred':len(p)}))
        return None
    print("EVALUATING_FINAL_OOF",len(p),flush=True)
    mean,summary=report(df,p,locked,out)
    print('MEAN_SEEDS',mean[['model','macro_f1','deny_f1','event_balanced_f1']].to_string(index=False),flush=True)
    print('DECISION',summary['decision'],flush=True)
    return summary

def package(out,filename):
    with zipfile.ZipFile(filename,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p in pathlib.Path(out).rglob('*'):
            if p.is_file():z.write(p,p.relative_to(out).as_posix())

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--prep',required=True);ap.add_argument('--stage38',required=True)
    ap.add_argument('--out',required=True);ap.add_argument('--quick',action='store_true')
    ap.add_argument('--seeds',default='42',help='42 for pilot; 42,123 for replication')
    ap.add_argument('--bootstrap',type=int,default=200)
    a=ap.parse_args();CONFIG['seeds']=[int(x) for x in a.seeds.split(',')];CONFIG['bootstrap']=a.bootstrap
    out=pathlib.Path(a.out);out.mkdir(exist_ok=True,parents=True)
    try:main(a.prep,a.stage38,out,quick=a.quick)
    except Exception:
        (out/'FAILURE.json').write_text(json.dumps({'traceback':traceback.format_exc()},indent=2))
        traceback.print_exc();raise
    finally:package(out,out.parent/'IEEE_TCSS_STAGE39P_CPU_PILOT_RESULTS.zip')
