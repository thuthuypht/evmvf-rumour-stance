#!/usr/bin/env python3
"""Stage 41: deadline-friendly, retrospective, validation-selected multi-model blending.
All selection is within per-fold inner event-validation. Outer test gold is ONLY
attached after every prediction is computed. The shared historical benchmark has
already been repeatedly inspected: NEVER describe as independent confirmatory test.
"""
from __future__ import annotations
import io, zipfile, hashlib, json, pathlib, math, os, argparse, time
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.metrics import confusion_matrix, f1_score, fbeta_score, accuracy_score, precision_recall_fscore_support, log_loss

LABELS=['support','deny','query','comment']; C=[f'p_{a}' for a in LABELS]; SEEDS=[42,123]
FAMILIES=('BASE','BLEND_CONTEXT','BLEND_NLI','BLEND_GATE','BLEND_STATIC','BLEND_REPLY','LOGPOOL_CONTEXT','LOGPOOL_NLI')
ALPHAS=(.10,.25,.40)
SO=(.85,1.,1.15)
DO=(.8,1.,1.25,1.5)


def dump(v,p): pathlib.Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def csv(df,p):df.to_csv(p,index=False)
def data_integrity(z):
 m=json.loads(z.read('SHA256.json'))
 assert all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in m.items()),'EMBEDDED_SHA256_MISMATCH'
 return m

def load(z):
 cases=pd.read_csv(io.BytesIO(z.read('cases.csv')),dtype={'post_id':str,'root_id':str,'event_group':str})
 legacy=pd.read_csv(io.BytesIO(z.read('legacy_oof.csv')),dtype={'post_id':str,'root_id':str,'event_group':str})
 picks=pd.read_csv(io.BytesIO(z.read('stage38_choices.csv')))
 cals=json.loads(z.read('stage40_calibration.json'))
 return cases,legacy,picks,cals

def chk(p,n):
 p=np.asarray(p,float)
 assert p.shape==(n,4) and np.isfinite(p).all() and p.min()>=0 and np.allclose(p.sum(1),1,atol=1e-4),(p.shape,n)
 return p

def inner_event_split(outer,seed,fold):
 y=outer.gold_id.to_numpy(int); groups=outer.event_group.to_numpy(str)
 splitter=GroupShuffleSplit(n_splits=140,test_size=.22,random_state=seed+fold*97+76)
 pool=[]
 for tr,va in splitter.split(np.zeros(len(y)),y,groups):
  a=np.bincount(y[tr],minlength=4);b=np.bincount(y[va],minlength=4)
  if min(a)<8 or min(b)<3:continue
  delta=np.abs(b/b.sum()-a/a.sum()).sum()+abs(len(va)/len(y)-.22)
  pool.append((delta,tr,va))
 assert pool,'NO_INNER_VALIDATION'
 _,tr,va=min(pool,key=lambda e:e[0])
 assert not(set(groups[tr])&set(groups[va]))
 return outer.iloc[tr].reset_index(drop=True),outer.iloc[va].reset_index(drop=True)

def s38_candidate(g,s,which,family,alpha):
 if family=='GATE': return g[which]
 if family=='STATIC':return s[which]
 if family=='GATE_REPLY':return (1-alpha)*g[which]+alpha*g[which+'_reply']
 if family=='STATIC_REPLY':return (1-alpha)*s[which]+alpha*g[which+'_reply']
 if family=='GATE_STATIC':return (1-alpha)*g[which]+alpha*s[which]
 if family=='GATE_CONTEXT':return (1-alpha)*g[which]+alpha*g[which+'_context']
 raise KeyError(family)

def calibrated(p,so=1.,do=1.):
 x=np.array(p,dtype=np.float64,copy=True);x[:,0]*=float(so);x[:,1]*=float(do)
 return x/x.sum(1,keepdims=True)

def mix(base,alt,alpha,family):
 if family in ('LOGPOOL_CONTEXT','LOGPOOL_NLI'):
  q=np.exp((1-alpha)*np.log(np.maximum(base,1e-9))+alpha*np.log(np.maximum(alt,1e-9)))
  return q/q.sum(axis=1,keepdims=True)
 return (1-alpha)*base+alpha*alt

def source(family,g,s,t40,which):
 if family in ('BLEND_CONTEXT','LOGPOOL_CONTEXT'): return t40['CONTEXT_ONLY'][which]
 if family in ('BLEND_NLI','LOGPOOL_NLI'):return t40['CONTEXT_NLI_DC'][which]
 if family=='BLEND_GATE':return g[which]
 if family=='BLEND_STATIC':return s[which]
 if family=='BLEND_REPLY':return g[which+'_reply']
 raise KeyError(family)

def f1cm(cm):
 cm=np.asarray(cm,float);diag=np.diag(cm);den=cm.sum(0)+cm.sum(1)
 return np.divide(2*diag,den,out=np.zeros(4,float),where=den>0)

def score_fast(y,p,evcodes,n_ev):
 yp=p.argmax(1)
 cm=np.bincount(y*4+yp,minlength=16).reshape(4,4)
 f=f1cm(cm)
 w=1/np.bincount(evcodes,minlength=n_ev)[evcodes]
 wcm=np.bincount(y*4+yp,weights=w,minlength=16).reshape(4,4)
 ef=f1cm(wcm).mean()
 # Stage 38 objective, additionally reports D/C separately.
 return float(f.mean()+.12*(f[0]+f[1])+.08*ef),float(f.mean()),float(f[1]),float(ef)

def metrics(df):
 y=df.gold_id.to_numpy(int);p=df.pred_id.to_numpy(int)
 f=f1_score(y,p,labels=np.arange(4),average=None,zero_division=0)
 f2=fbeta_score(y,p,labels=np.arange(4),beta=2,average=None,zero_division=0)
 count=df.event_group.value_counts();w=(1/df.event_group.map(count)).to_numpy(float)
 precision,recall,_,_=precision_recall_fscore_support(y,p,labels=np.arange(4),zero_division=0)
 brier=np.nan; nll=np.nan; ece=np.nan
 if all(c in df.columns for c in C):
  probs=df[C].to_numpy(float);probs=np.maximum(probs,1e-12);probs=probs/probs.sum(1,keepdims=True);brier=float(np.mean(np.sum((probs-np.eye(4)[y])**2,axis=1)))
  nll=float(log_loss(y,probs,labels=[0,1,2,3]));conf=probs.max(1);acc=(p==y)
  ece=float(sum(abs(acc[(conf>=a)&(conf<(b if b<1 else 1+1e-8))].mean()-conf[(conf>=a)&(conf<(b if b<1 else 1+1e-8))].mean())*np.mean((conf>=a)&(conf<(b if b<1 else 1+1e-8))) for a,b in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]) if np.any((conf>=a)&(conf<(b if b<1 else 1+1e-8)))) )
 return {'macro_f1':float(np.mean(f)),'support_f1':float(f[0]),'deny_f1':float(f[1]),'query_f1':float(f[2]),'comment_f1':float(f[3]),
         'deny_precision':float(precision[1]),'deny_recall':float(recall[1]),'weighted_f2':float(f2 @ np.array([.4,.4,.15,.05])),
         'event_balanced_macro_f1':float(f1_score(y,p,labels=np.arange(4),average='macro',sample_weight=w,zero_division=0)),
         'accuracy':float(accuracy_score(y,p)),'brier':brier,'nll':nll,'ece_10bins':ece,'n':len(df)}

def pick_candidate(baseval,g,s,t40,y,events):
 ev,ids=np.unique(np.asarray(events,str),return_inverse=True)
 best=None; cand=[]
 # Prevent a large search exploiting val labels. Limited to a frozen candidate family.
 for family in FAMILIES:
  alphas=(0.,) if family=='BASE' else ALPHAS
  for alpha in alphas:
   raw=baseval if family=='BASE' else mix(baseval,source(family,g,s,t40,'val'),alpha,family)
   for so in SO:
    for do in DO:
     v=calibrated(raw,so,do)
     score,macro,deny,evf=score_fast(y,v,ids,len(ev))
     penalty=(.0015 if family!='BASE' else 0.)+.0005*alpha+.00025*(abs(math.log(so))+abs(math.log(do)))
     key=(score-penalty,-penalty)
     cand.append({'family':family,'alpha':alpha,'so':so,'do':do,'score':score,'macro_f1':macro,'deny_f1':deny,'event_balanced_f1':evf,'penalized_score':score-penalty})
     if best is None or key>best[0]: best=(key,cand[-1])
 return best[1],pd.DataFrame(cand)

def predict_spec(spec,base,g,s,t40,which):
 raw=base if spec['family']=='BASE' else mix(base,source(spec['family'],g,s,t40,which),spec['alpha'],spec['family'])
 return calibrated(raw,spec['so'],spec['do'])

def paired_ci(pred,a,b,B=1000,seed=41):
 aa=pred[pred.model==a];bb=pred[pred.model==b];m=aa.merge(bb,on=['post_id','seed'],suffixes=('_a','_b'),validate='one_to_one')
 assert len(m)==len(aa)==len(bb) and (m.gold_id_a==m.gold_id_b).all()
 rng=np.random.default_rng(seed); results=[]; common_draws=None
 for sd in SEEDS:
  q=m[m.seed==sd]; events=sorted(q.event_group_a.unique())
  A=np.stack([confusion_matrix(v.gold_id_a,v.pred_id_a,labels=range(4)).astype(float) for _,v in q.groupby('event_group_a')]);
  Bm=np.stack([confusion_matrix(v.gold_id_b,v.pred_id_b,labels=range(4)).astype(float) for _,v in q.groupby('event_group_a')]);
  assert len(A)==len(events)
  obsA=metrics(q.rename(columns={'gold_id_a':'gold_id','pred_id_a':'pred_id','event_group_a':'event_group'}))
  obsB=metrics(q.rename(columns={'gold_id_b':'gold_id','pred_id_b':'pred_id','event_group_b':'event_group'}))
  if common_draws is None:common_draws=rng.multinomial(len(events),[1/len(events)]*len(events),size=B)
  draws=common_draws
  for metric in ('macro_f1','deny_f1','support_f1','event_balanced_macro_f1'):
   X=A/A.sum((1,2),keepdims=True) if metric=='event_balanced_macro_f1' else A
   Y=Bm/Bm.sum((1,2),keepdims=True) if metric=='event_balanced_macro_f1' else Bm
   samples_a=np.einsum('be,eij->bij',draws,X);samples_b=np.einsum('be,eij->bij',draws,Y)
   def metric_score(cm):
    diag=np.diagonal(cm,axis1=-2,axis2=-1);den=cm.sum(-1)+cm.sum(-2)
    f=np.divide(2*diag,den,out=np.zeros_like(diag),where=den>0)
    return f.mean(-1) if metric in ('macro_f1','event_balanced_macro_f1') else f[...,1 if metric=='deny_f1' else 0]
   results.append({'seed':sd,'metric':metric,'delta':obsA[metric]-obsB[metric],'boot':metric_score(samples_a)-metric_score(samples_b)})
 out=[]
 for met in ('macro_f1','deny_f1','support_f1','event_balanced_macro_f1'):
  group=[r for r in results if r['metric']==met]
  bs=np.mean(np.stack([r['boot'] for r in group]),axis=0)
  out.append({'method':a,'reference':b,'metric':met,'delta':float(np.mean([r['delta'] for r in group])),
              'ci95_low':float(np.quantile(bs,.025)),'ci95_high':float(np.quantile(bs,.975)),
              'resampling_unit':'event','events':49,'seeds':2,'bootstrap_draws':B,'inference':'EXPLORATORY_REPEATED_REVIEW'})
 return out

def read_npz(z,name):
 with np.load(io.BytesIO(z.read(name)),allow_pickle=False) as a:return {k:a[k] for k in a.files}

def run(reference,output, B=1000):
 out=pathlib.Path(output);out.mkdir(parents=True,exist_ok=True)
 tic=time.monotonic()
 with zipfile.ZipFile(reference) as z:
  manifest=data_integrity(z)
  cases,legacy,picks,cals=load(z)
  assert len(cases)==6636 and cases.post_id.nunique()==6636 and cases.event_group.nunique()==49
  assert len(legacy)==6636*2*8 and not legacy.duplicated(['post_id','seed','model']).any()
  cases=cases.sort_values('post_id').reset_index(drop=True)
  folds=list(GroupKFold(n_splits=3).split(cases,cases.gold_id,cases.event_group))
  assert all(np.all(cases.iloc[te].fold.to_numpy(int)==f) for f,(_,te) in enumerate(folds))
  rows=[];audit=[];choices=[];gridrows=[];ablation=[]
  for f,(tr,te) in enumerate(folds):
   outer=cases.iloc[tr].reset_index(drop=True)
   test=cases.iloc[te].reset_index(drop=True)
   assert not(set(outer.event_group)&set(test.event_group))
   for seed in SEEDS:
    train,val=inner_event_split(outer,seed,f)
    assert not(set(val.event_group)&set(test.event_group))
    assert not(set(train.event_group)&set(val.event_group))
    g=read_npz(z,f's37_checkpoint_preds/fold{f}_seed{seed}/GATED.npz')
    s=read_npz(z,f's37_checkpoint_preds/fold{f}_seed{seed}/STATIC.npz')
    t40={arm:read_npz(z,f's40_checkpoint_preds/fold{f}_seed{seed}_{arm}/probabilities.npz') for arm in ('CONTEXT_ONLY','CONTEXT_NLI_DC')}
    d40={arm:{'val':t40[arm]['val_probs'].astype(float),'test':t40[arm]['test_probs'].astype(float)} for arm in t40}
    for split,n in [('val',len(val)),('test',len(test))]:
     for d in [g,s]:
      for k in [split,split+'_reply',split+'_context']:
       if k in d:chk(d[k],n)
     for arm in d40:chk(d40[arm][split],n)
    # Verify Stage40 checkpoint TEST ordering, undoing inner calibration using stored parameters.
    for arm in ('CONTEXT_ONLY','CONTEXT_NLI_DC'):
     config=next(c for c in cals if int(c['fold'])==f and int(c['seed'])==seed and c['arm']==arm)
     predcal=calibrated(d40[arm]['test'],config['support_odds'],config['deny_odds'])
     locked=legacy[(legacy.fold==f)&(legacy.seed==seed)&(legacy.model==arm)].set_index('post_id').loc[test.post_id]
     err=np.max(np.abs(predcal-locked[C].to_numpy(float)))
     assert err<2e-5,('STAGE40_ORDER_FAILED',f,seed,arm,err)
    stage38=next(r for r in picks.to_dict('records') if int(r['fold'])==f and int(r['seed'])==seed)
    def s38(which):
     return calibrated(s38_candidate(g,s,which,stage38['family'],stage38['alpha']),stage38['support_odds'],stage38['deny_odds'])
    # Critical: reproduce the exact locked Stage38 OOF outer predictions.
    baseval=s38('val');basetest=s38('test')
    locked38=legacy[(legacy.fold==f)&(legacy.seed==seed)&(legacy.model=='STAGE38_EVCM')].set_index('post_id').loc[test.post_id]
    err=np.max(np.abs(basetest-locked38[C].to_numpy(float)))
    assert err<3e-5,('STAGE38_FROZEN_REPRODUCTION_FAILURE',f,seed,err)
    selected,grid=pick_candidate(baseval,g,s,d40,val.gold_id.to_numpy(int),val.event_group.to_numpy(str))
    new=predict_spec(selected,basetest,g,s,d40,'test')
    # Controlled ablations selected from the SAME inner validation event groups.
    _,valgrid_all=selected,grid
    def best_restricted(valid_rows):
     best=valid_rows.sort_values(['penalized_score','score'],ascending=False).iloc[0]
     return best.to_dict()
    specs={
      'S41_CALIB_ONLY':best_restricted(grid[grid.family.eq('BASE')]),
      'S41_NO_STAGE40':best_restricted(grid[~grid.family.isin(('BLEND_CONTEXT','BLEND_NLI','LOGPOOL_CONTEXT','LOGPOOL_NLI'))]),
      'S41_NO_NLI':best_restricted(grid[~grid.family.isin(('BLEND_NLI','LOGPOOL_NLI'))]),
      'S41_NO_ODDS_CALIB':dict(selected,so=1.,do=1.)}
    for name,spec in specs.items():
     abpred=predict_spec(spec,basetest,g,s,d40,'test')
     abr=test[['post_id','root_id','event_group','platform','fold']].copy()
     abr['seed']=seed;abr['model']=name
     for jj,key in enumerate(C):abr[key]=abpred[:,jj]
     abr['pred_id']=abpred.argmax(1).astype(int)
     rows.append(abr)
     ablation.append({'fold':f,'seed':seed,'model':name,'family':spec['family'],'alpha':spec['alpha'],
                      'support_odds':spec['so'],'deny_odds':spec['do']})
    # Outer-test gold remains unused in candidate selection; attach labels only after freezing all predictions.
    for name,probs in [('S41_VALIDATED_MIX',new),('S41_BASE_NO_RECALI',basetest)]:
     temp=test[['post_id','root_id','event_group','platform','fold']].copy();temp['seed']=seed;temp['model']=name
     for j,key in enumerate(C):temp[key]=probs[:,j]
     temp['pred_id']=probs.argmax(1).astype(int)
     rows.append(temp)
    choices.append({'fold':f,'seed':seed,'inner_validation_events':val.event_group.nunique(),'inner_val_n':len(val),
                    'outer_test_n':len(test),**selected})
    grid['fold']=f;grid['seed']=seed;gridrows.append(grid)
    audit.append({'fold':f,'seed':seed,'train_events':train.event_group.nunique(),
                  'validation_events':val.event_group.nunique(),'test_events':test.event_group.nunique(),
                  'validation_test_event_overlap':0,'train_test_event_overlap':0,
                  'stage38_exact_reproduction_max_error':err,'stage40_order_check':'PASS',
                  'outer_gold_used_in_selection':False})
    print(f'[STAGE41] fold={f} seed={seed} chosen={selected["family"]} alpha={selected["alpha"]} '
          f'so={selected["so"]} do={selected["do"]}, val_macro={selected["macro_f1"]:.4f}',flush=True)
  fresh=pd.concat(rows,ignore_index=True)
  legacy=legacy.drop(columns=['gold_id'],errors='ignore')
  pred=pd.concat([fresh,legacy],ignore_index=True)
  pred=pred.merge(cases[['post_id','gold_id']],on='post_id',validate='many_to_one')
  assert not pred.duplicated(['post_id','seed','model']).any()
  for model,group in pred.groupby('model'):assert len(group)==6636*2,(model,len(group))
  csv(pred,out/'STAGE41_ALL_OOF_PRIVATE.csv')
  csv(pd.DataFrame(choices),out/'STAGE41_VALIDATION_SELECTION.csv')
  csv(pd.concat(gridrows,ignore_index=True),out/'STAGE41_VALIDATION_CANDIDATES.csv')
  csv(pd.DataFrame(audit),out/'STAGE41_LEAKAGE_AND_ALIGNMENT_AUDIT.csv')
  csv(pd.DataFrame(ablation),out/'STAGE41_ABLATION_SELECTIONS.csv')
  metr=[];classrows=[];platform=[];conf=[];evscores=[]
  for (model,seed),sub in pred.groupby(['model','seed']):
   m=metrics(sub);metr.append({'model':model,'seed':seed,**m})
   for i,label in enumerate(LABELS):
    classrows.append({'model':model,'seed':seed,'class':label,'f1':m[f'{label}_f1'],
                      'support':int((sub.gold_id==i).sum())})
   for plat,subplat in sub.groupby('platform'):platform.append({'model':model,'seed':seed,'platform':plat,**metrics(subplat)})
   cm=confusion_matrix(sub.gold_id,sub.pred_id,labels=range(4))
   for i,a in enumerate(LABELS):
    for j,b in enumerate(LABELS):conf.append({'model':model,'seed':seed,'gold':a,'pred':b,'count':int(cm[i,j])})
   for event,subev in sub.groupby('event_group'):
    metric=metrics(subev);evscores.append({'model':model,'seed':seed,'event_group':event,'platform':str(subev.platform.iloc[0]),**metric})
 mf=pd.DataFrame(metr);cols=['macro_f1','deny_f1','support_f1','query_f1','comment_f1','weighted_f2','event_balanced_macro_f1','accuracy','deny_precision','deny_recall','brier','nll','ece_10bins']
 means=mf.groupby('model',as_index=False)[cols].mean().sort_values('macro_f1',ascending=False)
 csv(mf,out/'PAPER_TABLE_01_PER_SEED.csv');csv(means,out/'PAPER_TABLE_02_MEAN_SEEDS.csv')
 csv(pd.DataFrame(classrows),out/'PAPER_TABLE_03_PER_CLASS.csv')
 csv(pd.DataFrame(platform),out/'PAPER_TABLE_04_PLATFORM.csv')
 csv(pd.DataFrame(conf),out/'PAPER_TABLE_05_CONFUSION.csv')
 csv(pd.DataFrame(evscores),out/'PAPER_TABLE_06_PER_EVENT.csv')
 selective=[];bins=[]
 for (model,seed),sub in pred.groupby(['model','seed']):
  if model not in ('S41_VALIDATED_MIX','STAGE38_EVCM','CONTEXT_ONLY','DUAL_GATE_CAL'):continue
  confp=sub[C].max(axis=1).to_numpy();correct=(sub.pred_id.to_numpy()==sub.gold_id.to_numpy())
  rank=np.argsort(-confp,kind='stable')
  for coverage in [.25,.5,.7,.8,.9,1.0]:
   sel=rank[:max(1,round(len(rank)*coverage))]
   selective.append({'model':model,'seed':seed,'coverage':coverage,'selective_error':float(1-correct[sel].mean()),
                     'covered_n':len(sel),'macro_f1_on_accepted':float(f1_score(sub.gold_id.to_numpy()[sel],sub.pred_id.to_numpy()[sel],labels=range(4),average='macro',zero_division=0))})
  for low,hi in zip(np.linspace(0,1,11)[:-1],np.linspace(0,1,11)[1:]):
   sel=(confp>=low)&(confp<(hi if hi<1 else 1+1e-6))
   if sel.any():bins.append({'model':model,'seed':seed,'bin_low':low,'bin_high':hi,'n':int(sel.sum()),
                             'mean_confidence':float(confp[sel].mean()),'empirical_accuracy':float(correct[sel].mean())})
 csv(pd.DataFrame(selective),out/'PAPER_TABLE_09_SELECTIVE_RISK.csv')
 csv(pd.DataFrame(bins),out/'PAPER_TABLE_10_CALIBRATION_BINS.csv')
 pairs=[('S41_VALIDATED_MIX','STAGE38_EVCM'),('S41_VALIDATED_MIX','S41_CALIB_ONLY'),('S41_VALIDATED_MIX','S41_NO_STAGE40'),('S41_VALIDATED_MIX','DUAL_GATE_CAL'),
        ('S41_VALIDATED_MIX','CONTEXT_ONLY'),('S41_VALIDATED_MIX','CONTEXT_NLI_DC')]
 ci=[]
 for a,b in pairs:ci.extend(paired_ci(pred,a,b,B=B))
 csv(pd.DataFrame(ci),out/'PAPER_TABLE_07_PAIRED_EVENT_BOOTSTRAP.csv')
 src=[
  {'paper':'Gorrell et al. SemEval-2019 RumourEval task', 'year':2019,'official_macro_f1':None,'evaluation':'Official task test', 'url':'https://aclanthology.org/S19-2147/','same_protocol':False},
  {'paper':'Fajcik et al. BUT-FIT', 'year':2019,'official_macro_f1':0.6167,'evaluation':'Official RumourEval 2019 held-out test', 'url':'https://aclanthology.org/S19-2192/','same_protocol':False},
  {'paper':'Li and Scarton Target-Argument Study', 'year':2024,'official_macro_f1':None,'evaluation':'Published study; scores not same-protocol', 'url':'https://aclanthology.org/2024.lrec-main.253/','same_protocol':False},
  {'paper':'Scarton et al. Measuring What Counts', 'year':2020,'official_macro_f1':None,'evaluation':'Metric study; not a like-for-like model', 'url':'https://aclanthology.org/2020.aacl-main.92/','same_protocol':False},
 ]
 csv(pd.DataFrame(src),out/'PAPER_TABLE_08_LITERATURE_CONTEXT_NOT_DIRECT_COMPARISON.csv')
 try:
  import matplotlib;matplotlib.use('Agg')
  import matplotlib.pyplot as plt
  order=['STAGE38_EVCM','S41_VALIDATED_MIX','DUAL_GATE_CAL','CONTEXT_ONLY','CONTEXT_NLI_DC','TFIDF_REPLY']
  sub=means.set_index('model').loc[order]
  fig,ax=plt.subplots(figsize=(9.4,4.5));x=np.arange(len(sub));ax.bar(x,sub.macro_f1.values)
  ax.set_xticks(x,order,rotation=25,ha='right');ax.set_ylabel('Macro-F1 (event-disjoint 3-fold CV)');ax.set_ylim(0,.65)
  for i,v in enumerate(sub.macro_f1):ax.text(i,v+.007,f'{v:.3f}',ha='center',fontsize=9)
  fig.tight_layout();fig.savefig(out/'FIG_01_SAME_PROTOCOL_MACRO_F1.png',dpi=170);plt.close(fig)
  fig,ax=plt.subplots(figsize=(9.4,4.5));ax.bar(x,sub.deny_f1.values)
  ax.set_xticks(x,order,rotation=25,ha='right');ax.set_ylabel('Deny F1');ax.set_ylim(0,.36)
  for i,v in enumerate(sub.deny_f1):ax.text(i,v+.005,f'{v:.3f}',ha='center',fontsize=9)
  fig.tight_layout();fig.savefig(out/'FIG_02_DENY_F1.png',dpi=170);plt.close(fig)
  fig,ax=plt.subplots(figsize=(6,4));qq=sub.loc[['STAGE38_EVCM','S41_VALIDATED_MIX']]
  ax.scatter(qq.deny_recall,qq.deny_precision,s=80)
  for nm,r in qq.iterrows():ax.annotate(nm,(r.deny_recall,r.deny_precision),xytext=(5,5),textcoords='offset points')
  ax.set_xlabel('Deny Recall');ax.set_ylabel('Deny Precision');ax.set_xlim(0,.6);ax.set_ylim(0,.45)
  fig.tight_layout();fig.savefig(out/'FIG_03_DENY_PRECISION_RECALL.png',dpi=170);plt.close(fig)
 except Exception as e:print('Nonfatal figure export issue:',repr(e))
 s41=means[means.model=='S41_VALIDATED_MIX'].iloc[0].to_dict();baseline=means[means.model=='STAGE38_EVCM'].iloc[0].to_dict()
 success=bool(s41['macro_f1']>baseline['macro_f1'] and s41['deny_f1']>=baseline['deny_f1'] and s41['event_balanced_macro_f1']>=baseline['event_balanced_macro_f1'])
 summary={'status':'ACTUAL_CPU_COMPLETED','total_posts':6636,'events':49,'seeds':SEEDS,'folds':3,
          'analysis':'RETROSPECTIVE_EXPLORATORY_NOT_INDEPENDENT_CONFIRMED',
          'stage41':s41,'stage38_locked':baseline,'beats_all_three_core_metrics':success,
          'note':'Historical methods and decision rules developed after prior examination of the same held-out groups. Do not assert prospective SOTA.',
          'elapsed_seconds':time.monotonic()-tic,'source_archive_members_verified':len(manifest)}
 dump(summary,out/'STAGE41_SUMMARY.json')
 readiness=(f'# Stage 41 summary\n\nRetrospective three-fold event-disjoint CV, 49 groups, 6,636 posts, 2 seeds.\n\n'
  f'- Stage 41 macro-F1: {s41["macro_f1"]:.4f}; Deny F1: {s41["deny_f1"]:.4f}; event-balanced F1: {s41["event_balanced_macro_f1"]:.4f}.\n'
  f'- Locked Stage 38 macro-F1: {baseline["macro_f1"]:.4f}; Deny F1: {baseline["deny_f1"]:.4f}; event-balanced F1: {baseline["event_balanced_macro_f1"]:.4f}.\n'
  f'- Improved on all three: {success}.\n\n'
  '## Methodological limits\n\n- This dataset and historical outer held-out predictions have been repeatedly inspected; bootstrap CIs are exploratory.\n'
  '- Predictions are formed ONLY with frozen base probabilities, with candidate selection limited to the inner validation event groups.\n'
  '- No new transformer training; this is probability-level ensemble/decision calibration, not evidence-grounded ontology reasoning.\n'
  '- Independent official challenge/test results and matched published system replications remain unverified.\n'
  '- The 0.6167 BUT-FIT figure is from a DIFFERENT official challenge test protocol; not directly comparable.\n')
 (out/'PAPER_READINESS_AND_LIMITATIONS.md').write_text(readiness,encoding='utf-8')
 archive=out.parent/'IEEE_TCSS_STAGE41_ONE_RUN_RESULTS.zip'
 with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for p in sorted(out.iterdir()):z.write(p,p.name)
 print('[STAGE41] COMPLETE',json.dumps({k:summary[k] for k in ('status','beats_all_three_core_metrics','elapsed_seconds')},indent=2))
 return summary,archive

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--reference',required=True);ap.add_argument('--output',default='/mnt/data/STAGE41_OUTPUT');ap.add_argument('--bootstrap',type=int,default=1000)
 args=ap.parse_args();run(args.reference,args.output,args.bootstrap)
