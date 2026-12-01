#!/usr/bin/env python3
"""Stage 38: event-validated contextual mixture, zero-GPU analysis of *frozen* Stage 37 predictions.

Exploratory, not independently confirmatory. Every fusion/calibration selection uses
ONLY inner event-validation labels; no outer-held-out gold is read before predictions
have been frozen. The frozen Stage37 input has been repeatedly inspected, therefore
later reuse of its outer outcomes to select this algorithm prevents honest SOTA claims.
"""
from __future__ import annotations
import argparse,hashlib,io,json,math,pathlib,zipfile
import numpy as np,pandas as pd
from sklearn.model_selection import GroupKFold,GroupShuffleSplit
from sklearn.metrics import f1_score,fbeta_score,accuracy_score,confusion_matrix

LABELS=['support','deny','query','comment']
SEEDS=[42,123]
SO=[.8,1.,1.25]
DO=[.8,1.,1.4,1.8,2.4]
# Predefined candidate pool. Critically, includes NO fitted outer-test information.
CANDIDATES={
    'GATE':[0.0], 'STATIC':[0.0],
    'GATE_REPLY':[.1,.2,.3,.4,.5],
    'STATIC_REPLY':[.1,.2,.3,.4,.5],
    'GATE_STATIC':[.1,.2,.3,.4,.5],
    'GATE_CONTEXT':[.1,.2,.3,.4,.5],
}
CONFIG={'stage':38,'method':'Event-Validated Contextual Mixture (EVCM)',
        'nature':'Exploratory post-hoc probabilistic combination; not ontology reasoning and not a new trained neural model',
        'validation_scope':'Inner-event-only calibration and fusion selection',
        'n_outer_folds':3,'seeds':SEEDS,'candidate_families':CANDIDATES,
        'support_odds':SO,'deny_odds':DO,'bootstraps':800,
        'external_test':'NOT_RUN','novelty_note':'Incremental ensemble/calibration alone is not a sufficient TCSS methodological contribution',
        'source_references':['https://aclanthology.org/2024.lrec-main.253/','https://aclanthology.org/2020.aacl-main.92/']}

def write(df,p): df.to_csv(p,index=False,encoding='utf-8-sig')
def dump(obj,p):pathlib.Path(p).write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
def sha(buf):return hashlib.sha256(buf).hexdigest()

def scale(p,so,do):
 a=np.maximum(np.asarray(p,dtype=np.float64),1e-9).copy()
 a[:,0]*=so;a[:,1]*=do
 return a/a.sum(1,keepdims=True)

def metrics(y,pr,ev):
 y=np.asarray(y,dtype=np.int64);pr=np.asarray(pr,dtype=np.int64)
 ev=np.asarray(ev,dtype=str)
 f=f1_score(y,pr,labels=list(range(4)),average=None,zero_division=0)
 f2=fbeta_score(y,pr,labels=list(range(4)),beta=2,average=None,zero_division=0)
 _,inverse,count=np.unique(ev,return_inverse=True,return_counts=True)
 w=1./count[inverse].astype(float)
 return {'macro_f1':float(f.mean()),'support_f1':float(f[0]),'deny_f1':float(f[1]),
         'query_f1':float(f[2]),'comment_f1':float(f[3]),
         'weighted_f2':float(f2@np.asarray([.4,.4,.15,.05])),
         'event_balanced_macro_f1':float(f1_score(y,pr,labels=list(range(4)),average='macro',sample_weight=w,zero_division=0)),
         'accuracy':float(accuracy_score(y,pr))}

def val_metric(y,p,ev):
 m=metrics(y,np.argmax(p,axis=1),ev)
 return m['macro_f1']+.12*(m['support_f1']+m['deny_f1'])+.08*m['event_balanced_macro_f1']

def inner_event_split(outer,seed,fold):
 y=outer.label.map({x:i for i,x in enumerate(LABELS)}).to_numpy(int)
 group=outer.event_group.astype(str).to_numpy()
 splitter=GroupShuffleSplit(n_splits=140,test_size=.22,random_state=int(seed)+int(fold)*97+76)
 pool=[]
 for tr,va in splitter.split(np.zeros(len(y)),y,group):
  a=np.bincount(y[tr],minlength=4); b=np.bincount(y[va],minlength=4)
  if min(a)<8 or min(b)<3:continue
  delta=np.abs(b/b.sum()-a/a.sum()).sum()+abs(len(va)/len(y)-.22)
  pool.append((delta,tr,va))
 if not pool:raise RuntimeError('No valid inner event-disjoint validation')
 _,tri,vi=min(pool,key=lambda t:t[0])
 assert not (set(group[tri])&set(group[vi]))
 return outer.iloc[tri].reset_index(drop=True),outer.iloc[vi].reset_index(drop=True)

def check_probability(arr,n):
 assert arr.shape==(n,4),('P_SHAPE',arr.shape,n)
 assert np.isfinite(arr).all() and (arr>=0).all(), 'BAD_PROBS'
 assert np.allclose(arr.sum(1),1,atol=1e-5),'BAD_ROW_SUM'

def candidate_probs(zg,zs,which,family,weight):
 # Read only validation arrays during model selection; held-out TEST is accessed after locking.
 a=zg[which];b=zs[which]
 if family=='GATE':return a
 if family=='STATIC':return b
 if family=='GATE_REPLY':return (1-weight)*a+weight*zg[which+'_reply']
 if family=='STATIC_REPLY':return (1-weight)*b+weight*zg[which+'_reply']
 if family=='GATE_STATIC':return (1-weight)*a+weight*b
 if family=='GATE_CONTEXT':return (1-weight)*a+weight*zg[which+'_context']
 raise ValueError(family)

def choose_on_inner_val(zg,zs,yv,ev):
 best=None;rows=[]
 for family,alphas in CANDIDATES.items():
  for a in alphas:
   raw=candidate_probs(zg,zs,'val',family,a)
   for so in SO:
    for do in DO:
     v=scale(raw,so,do)
     score=val_metric(yv,v,ev)
     # Simple pre-defined complexity penalty, not selected from the outer labels.
     penalty=.0007*(int(family not in ('GATE','STATIC'))+a)+.0002*(abs(math.log(so))+abs(math.log(do)))
     row={'family':family,'alpha':float(a),'support_odds':float(so),'deny_odds':float(do),
          'inner_validation_score':float(score),'penalized_score':float(score-penalty)}
     rows.append(row)
     key=(row['penalized_score'],-abs(math.log(so))-abs(math.log(do)),-a)
     if best is None or key>best[0]: best=(key,row)
 assert best
 return best[1],rows

def paired_ci(pred,a,b,B=800,seed=38):
    """Paired event-cluster bootstrap with vectorized event confusion counts.

    Each bootstrap draw samples whole events with replacement. For the
    event-balanced metric, each sampled event contributes an equally weighted
    normalized confusion matrix, including repetitions.
    """
    aa=pred[pred.model==a];bb=pred[pred.model==b]
    m=aa.merge(bb,on=['post_id','seed'],validate='one_to_one',suffixes=('_a','_b'))
    assert len(m)==len(aa)==len(bb) and (m.gold_id_a==m.gold_id_b).all()
    rng=np.random.default_rng(seed)
    seeds=sorted(m.seed.unique())
    prepared={}
    for sd in seeds:
        sub=m[m.seed==sd]
        events=sorted(sub.event_group_a.unique())
        ca=[];cb=[];bal_a=[];bal_b=[]
        for ev in events:
            q=sub[sub.event_group_a==ev]
            x=confusion_matrix(q.gold_id_a,q.pred_id_a,labels=range(4)).astype(float)
            y=confusion_matrix(q.gold_id_b,q.pred_id_b,labels=range(4)).astype(float)
            ca.append(x); cb.append(y)
            bal_a.append(x/len(q)); bal_b.append(y/len(q))
        prepared[sd]=(sub,np.asarray(ca),np.asarray(cb),np.asarray(bal_a),np.asarray(bal_b))
    def scores(cm,metric):
        # (...,4,4) confusion tensor. Zero denominator is treated as F1=0.
        diagonal=np.diagonal(cm,axis1=-2,axis2=-1)
        true_sum=cm.sum(axis=-1)
        predicted_sum=cm.sum(axis=-2)
        denom=true_sum+predicted_sum
        f=np.divide(2*diagonal,denom,out=np.zeros_like(diagonal),where=denom>0)
        if metric=='support_f1':return f[...,0]
        if metric=='deny_f1':return f[...,1]
        return f.mean(axis=-1)
    output=[]
    for metric in ['macro_f1','deny_f1','support_f1','event_balanced_macro_f1']:
        observed=[];bootstrap_by_seed=[]
        for sd in seeds:
            sub,ca,cb,ba,bb=prepared[sd]
            ma=metrics(sub.gold_id_a,sub.pred_id_a,sub.event_group_a)
            mb=metrics(sub.gold_id_b,sub.pred_id_b,sub.event_group_b)
            observed.append(ma[metric]-mb[metric])
            n_events=len(ca)
            # Shape B x n_events; no item-level independent resampling.
            draws=rng.multinomial(n_events,[1/n_events]*n_events,size=B)
            left=ba if metric=='event_balanced_macro_f1' else ca
            right=bb if metric=='event_balanced_macro_f1' else cb
            mc_left=np.einsum('be,eij->bij',draws,left)
            mc_right=np.einsum('be,eij->bij',draws,right)
            bootstrap_by_seed.append(scores(mc_left,metric)-scores(mc_right,metric))
        boot=np.mean(bootstrap_by_seed,axis=0)
        output.append({'a':a,'b':b,'metric':metric,'delta':float(np.mean(observed)),
                       'ci95_low':float(np.quantile(boot,.025)),
                       'ci95_high':float(np.quantile(boot,.975)),
                       'events':49,'seeds':len(seeds),'B':B,
                       'status':'EXPLORATORY_NOT_CONFIRMATORY'})
    return output

def run(reference,out,B=800):
 out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
 dump(CONFIG|{'bootstraps':int(B)},out/'FROZEN_STAGE38_PROTOCOL.json')
 with zipfile.ZipFile(reference,'r') as z:
  required={'STAGE37_REQUIRED_OOF.csv','STAGE37_SUMMARY.json'}
  assert required<=set(z.namelist())
  ref=pd.read_csv(io.BytesIO(z.read('STAGE37_REQUIRED_OOF.csv')),dtype={'post_id':str,'root_id':str})
  need=['DUAL_GATE','DUAL_GATE_CAL','DUAL_STATIC_CAL','STAGE35_NEURAL_CAL','STAGE35_OWL_NO_STABILITY']
  assert set(need)<=set(ref.model.unique())
  cases=(ref[(ref.model=='DUAL_GATE')&(ref.seed==42)]
         [['post_id','root_id','event_group','platform','gold_id','fold']].copy()
         .sort_values('post_id').reset_index(drop=True))
  assert len(cases)==6636 and cases.post_id.nunique()==6636 and cases.event_group.nunique()==49
  cases['label']=cases.gold_id.map(dict(enumerate(LABELS)))
  folds=list(GroupKFold(n_splits=3).split(cases,cases.gold_id,cases.event_group))
  for f,(tr,te) in enumerate(folds):
   assert all(cases.iloc[te].fold.to_numpy()==f), 'STAGE37_FOLDS_CHANGED'
   assert not(set(cases.iloc[tr].event_group)&set(cases.iloc[te].event_group))
  selected=[];allcandidates=[];prediction_tables=[];audit=[]
  for fold,(tr_idx,te_idx) in enumerate(folds):
   outer_train=cases.iloc[tr_idx].reset_index(drop=True)
   # NOTE: outer test gold_id is not extracted or read inside this loop.
   test_meta=cases.iloc[te_idx][['post_id','root_id','event_group','platform','fold']].reset_index(drop=True)
   for seed in SEEDS:
    tr,val=inner_event_split(outer_train,seed,fold)
    assert not(set(val.event_group)&set(test_meta.event_group))
    with np.load(io.BytesIO(z.read(f'checkpoint_preds/fold{fold}_seed{seed}/GATED.npz'))) as data:
     zg={k:np.asarray(data[k],dtype=np.float64) for k in data.files}
    with np.load(io.BytesIO(z.read(f'checkpoint_preds/fold{fold}_seed{seed}/STATIC.npz'))) as data:
     zs={k:np.asarray(data[k],dtype=np.float64) for k in data.files}
    for key in ['val','val_reply','val_context']:
     check_probability(zg[key],len(val))
    for key in ['test','test_reply','test_context']:
     check_probability(zg[key],len(test_meta))
    for key in ['val','test']:
     check_probability(zs[key],len(val) if key=='val' else len(test_meta))
    # Check that checkpoint TEST-order matches Stage37 frozen OOF rows.
    original=ref[(ref.model=='DUAL_GATE')&(ref.seed==seed)&(ref.fold==fold)].set_index('post_id')
    expected=original.loc[test_meta.post_id][['p_support','p_deny','p_query','p_comment']].to_numpy()
    assert np.max(np.abs(expected-zg['test']))<1e-6,'FROZEN_TEST_ORDER_MISMATCH'
    pick,grid=choose_on_inner_val(zg,zs,val.gold_id.to_numpy(int),val.event_group.to_numpy(str))
    # ONLY AFTER freezing the val-selected specification, compute the outer test predictions.
    p=scale(candidate_probs(zg,zs,'test',pick['family'],pick['alpha']),
            pick['support_odds'],pick['deny_odds'])
    check_probability(p,len(test_meta))
    result=test_meta.copy();result['seed']=seed;result['model']='STAGE38_EVCM'
    for i,name in enumerate(LABELS):result['p_'+name]=p[:,i]
    result['pred_id']=p.argmax(1).astype(int)
    prediction_tables.append(result)
    selected.append({'fold':fold,'seed':seed,'train_n':len(tr),'validation_n':len(val),
                     'validation_events':val.event_group.nunique(),**pick})
    audit.append({'fold':fold,'seed':seed,'outer_test_rows':len(test_meta),
                  'held_out_test_labels_used_for_selection':False,
                  'test_checkpoint_alignment':'PASS'})
    for row in grid:allcandidates.append({'fold':fold,'seed':seed,**row})
    print('[STAGE38]', 'fold',fold,'seed',seed,'best',pick,flush=True)
  # The new method's predictions have now been fully frozen.
  new=pd.concat(prediction_tables,ignore_index=True)
  ref_cols=['post_id','root_id','event_group','platform','fold','seed','model','pred_id']+['p_'+x for x in LABELS]
  base=ref[ref.model.isin(['DUAL_GATE_CAL','DUAL_STATIC_CAL','STAGE35_NEURAL_CAL','STAGE35_OWL_NO_STABILITY'])][ref_cols].copy()
  full=pd.concat([new[ref_cols],base],ignore_index=True)
  assert not full.duplicated(['post_id','seed','model']).any()
  expected_models=['STAGE38_EVCM','DUAL_GATE_CAL','DUAL_STATIC_CAL','STAGE35_NEURAL_CAL','STAGE35_OWL_NO_STABILITY']
  for (model,seed),q in full.groupby(['model','seed']):
   assert len(q)==6636 and q.post_id.nunique()==6636,(model,seed,len(q))
  # Outer held-out gold labels are attached ONLY HERE, after all predictions are locked.
  full=full.merge(cases[['post_id','gold_id']],on='post_id',validate='many_to_one')
  metrics_rows=[];per_class=[];by_platform=[];conf=[]
  for (model,seed),q in full.groupby(['model','seed']):
   m=metrics(q.gold_id,q.pred_id,q.event_group)
   metrics_rows.append({'model':model,'seed':seed,'n':len(q),**m})
   for i,label in enumerate(LABELS):
    per_class.append({'model':model,'seed':seed,'label':label,'f1':m[label+'_f1'],
                      'support':int((q.gold_id==i).sum())})
   for platform,qp in q.groupby('platform'):
    by_platform.append({'model':model,'seed':seed,'platform':platform,'n':len(qp),
                        **metrics(qp.gold_id,qp.pred_id,qp.event_group)})
   mat=confusion_matrix(q.gold_id,q.pred_id,labels=range(4))
   for i,lab in enumerate(LABELS):
    for j,lab2 in enumerate(LABELS):conf.append({'model':model,'seed':seed,'gold':lab,'pred':lab2,'n':int(mat[i,j])})
  mdf=pd.DataFrame(metrics_rows)
  comp=mdf.groupby('model',as_index=False)[['macro_f1','support_f1','deny_f1','query_f1','comment_f1','weighted_f2','event_balanced_macro_f1','accuracy']].mean()
  ci=[]
  for i,baseline in enumerate(['DUAL_GATE_CAL','DUAL_STATIC_CAL','STAGE35_NEURAL_CAL','STAGE35_OWL_NO_STABILITY']):
   ci.extend(paired_ci(full,'STAGE38_EVCM',baseline,B=B,seed=3810+i))
  write(full,out/'STAGE38_OOF_PREDICTIONS_PRIVATE.csv')
  write(pd.DataFrame(selected),out/'STAGE38_INNER_VALIDATION_CHOICES.csv')
  write(pd.DataFrame(allcandidates),out/'STAGE38_INNER_VALIDATION_CANDIDATE_SCORES.csv')
  write(pd.DataFrame(audit),out/'STAGE38_NO_LEAKAGE_AUDIT.csv')
  write(mdf,out/'PAPER_TABLE_01_METRICS.csv')
  write(comp,out/'PAPER_TABLE_02_MEAN_SEEDS.csv')
  write(pd.DataFrame(per_class),out/'PAPER_TABLE_03_PER_CLASS.csv')
  write(pd.DataFrame(by_platform),out/'PAPER_TABLE_04_PLATFORM.csv')
  write(pd.DataFrame(conf),out/'PAPER_TABLE_05_CONFUSION.csv')
  write(pd.DataFrame(ci),out/'PAPER_TABLE_06_PAIRED_EVENT_CI.csv')
  summary={'status':'COMPLETE_EXPLORATORY_NO_GPU','n_posts':len(cases),'n_events':cases.event_group.nunique(),
           'mean_seed_metrics':comp.to_dict('records'),
           'paired_ci':ci,'held_out_gold_used_for_selection':False,
           'warning':'Method family was designed after repeated inspection of Stage 37 outcomes; CIs are retrospective. No external test; not SOTA proof.'}
  dump(summary,out/'STAGE38_SUMMARY.json')
  (out/'PAPER_READINESS_AND_LIMITATIONS.md').write_text(
    '# Stage 38 (EVCM) — paper gate\n\n'
    'This is an *exploratory*, compute-efficient analysis of frozen Stage 37 predictions, not a newly trained model. '
    'Fusion coefficients and class biases were selected using only inner event-held-out labels. '
    'Outer-test labels were joined only after the predictions were frozen. '
    'This code confirms no mechanical outer-label fitting.\n\n'
    'However, Stage 37 test outcomes were inspected before the Stage 38 method family was designed: '
    '**the procedure as a whole is not a prospective blind experiment**. '
    'Unadjusted bootstrapped confidence intervals are descriptive; avoid independent-confirmation/SOTA claims.\n\n'
    'Probabilistic ensemble/calibration is not an independent ontology contribution. '
    'The 2019 BUT-FIT score of 0.6167 was measured on the official test; Stage 38 CV differs and must not be directly compared. '
    'A fresh, event-disjoint independent test plus reimplemented same-protocol published baselines is required.\n',encoding='utf8')
  import matplotlib;matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  fig,ax=plt.subplots(figsize=(9,4.5))
  ordframe=comp.sort_values('macro_f1')
  ax.barh(ordframe.model,ordframe.macro_f1)
  ax.set_xlabel('Macro-F1 (exploratory event-disjoint OOF)');ax.set_xlim(0,.6)
  fig.tight_layout();fig.savefig(out/'FIG_01_MACRO_F1.png',dpi=130);plt.close(fig)
  return summary

def pack(out,target):
 out=pathlib.Path(out)
 with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for p in sorted(out.rglob('*')):
   if p.is_file():z.write(p,p.relative_to(out))

if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--reference',required=True);a.add_argument('--out',required=True)
 a.add_argument('--bootstrap',type=int,default=800);a.add_argument('--zip',default=None)
 args=a.parse_args()
 target=pathlib.Path(args.zip or str(pathlib.Path(args.out).parent/'IEEE_TCSS_STAGE38_ONE_RUN_RESULTS.zip'))
 try:
  result=run(args.reference,args.out,args.bootstrap)
 except Exception as e:
  import traceback
  pathlib.Path(args.out).mkdir(parents=True,exist_ok=True)
  dump({'status':'FAILED','error':str(e),'traceback':traceback.format_exc()},pathlib.Path(args.out)/'STAGE38_FAILURE.json')
  raise
 finally:
  pack(args.out,target)
  print('OUTPUT:',target, 'exists',target.exists(), 'bytes',target.stat().st_size if target.exists() else 0,flush=True)
