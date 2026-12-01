#!/usr/bin/env python3
"""Stage 34: NLI semantic-transfer ablation for rumour stance under event shift.

Primary outcome = event-disjoint outer cross-validation ONLY on released RumourEval
train/dev gold; never uses reused public HF derivative test labels for selection.
NLI pretraining is a published technique; an improved result would not itself
establish algorithmic novelty, nor ontology-specific causal/predictive value.
"""
from __future__ import annotations
import argparse, collections, datetime, hashlib, io, json, math, os, pathlib, random, re, shutil, sys, traceback, zipfile
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, fbeta_score, accuracy_score, confusion_matrix
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.linear_model import LogisticRegression
import stage32_complete as s32

LABELS=['support','deny','query','comment']; L2I={x:i for i,x in enumerate(LABELS)}
SEEDS=[42,123] # Third seed can be enabled for replication; no post-hoc seed exclusion.
ARMS=['BASE_REPLY','NLI_REPLY','NLI_ROOT_REPLY']
PINNED_MODEL_REVISIONS={}
PRETRAIN={
 'BASE_REPLY':'microsoft/deberta-v3-small',
 'NLI_REPLY':'cross-encoder/nli-deberta-v3-small',
 'NLI_ROOT_REPLY':'cross-encoder/nli-deberta-v3-small',
}
CONFIG=dict(stage=34,seeds=SEEDS,n_folds=3,epochs=3,batch_size=16,grad_accum=2,eval_batch=48,
            max_length=160,lr=2e-5,weight_decay=.01,class_exp=.25,event_exp=.15,focal_gamma=.7,
            odds_support=[.8,1.,1.4,2.0],odds_deny=[.8,1.,1.4,2.0],
            fusion_pair_weights=[0.,.25,.5,.75,1.],alpha_conformal=.1,
            bootstrap=750,
            status='EXPLORATORY_REPEATED_PUBLIC_TEST_PREVIOUSLY_VIEWED',
            primary='EVENT_DISJOINT_OUT_OF_FOLD_ONLY_RELEASD_TRAIN_DEV',
            pretrained_control='same DeBERTa-v3-small architecture: base-init vs NLI-init',
            blocked_claims=['new ontology accuracy gain','official test score','blind external confirmation','novel NLI transfer'])


def log(*a):print('[STAGE34]',*a,flush=True)
def writejson(o,p):pathlib.Path(p).write_text(json.dumps(o,indent=2,ensure_ascii=False,default=str),encoding='utf8')
def csv(df,p):df.to_csv(p,index=False,encoding='utf-8-sig')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def check_gpu():
 import torch
 if not torch.cuda.is_available():raise RuntimeError('GPU_T4_REQUIRED: Enable GPU T4 in Kaggle settings. No fake training fallback.')
 log('GPU',torch.cuda.get_device_name(0), 'CUDA',torch.version.cuda)
def seedall(seed):
 import torch
 seed=int(seed);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 # No claim of bitwise deterministic across CUDA kernels.

def split_event_group(cases):
 """Each event appears in exactly one outer fold; inner validation chosen from outer-train events."""
 gg=cases.event_group.astype(str).to_numpy(); yy=cases.label.map(L2I).to_numpy(int)
 folds=list(GroupKFold(n_splits=3).split(cases,yy,gg))
 rows=[]
 for fold,(t,v) in enumerate(folds):
  tgroup=set(gg[t]);vgroup=set(gg[v]);
  if tgroup&vgroup:raise RuntimeError('EVENT_LEAKAGE')
  roots_t=set(cases.iloc[t].root_id.astype(str));roots_v=set(cases.iloc[v].root_id.astype(str));
  if roots_t&roots_v:raise RuntimeError('ROOT_ID_LEAKAGE')
  cnt=np.bincount(yy[v],minlength=4)
  rows.append(dict(fold=fold,train_n=len(t),test_n=len(v),train_events=len(tgroup),test_events=len(vgroup),
                   root_overlap=0,event_overlap=0,**{'test_'+LABELS[i]:int(cnt[i]) for i in range(4)}))
 if sum(r['test_n'] for r in rows)!=len(cases):raise RuntimeError('BAD_CV_COVERAGE')
 return folds,pd.DataFrame(rows)

def inner_event_split(train,seed,fold):
 y=train.label.map(L2I).to_numpy(int);gg=train.event_group.astype(str).to_numpy()
 splitter=GroupShuffleSplit(n_splits=140,test_size=.22,random_state=int(seed)+int(fold)*97+76)
 pool=[]
 for tr,va in splitter.split(np.zeros(len(y)),y,gg):
  a=np.bincount(y[tr],minlength=4);b=np.bincount(y[va],minlength=4)
  if min(a)<8 or min(b)<3:continue
  delta=np.abs(b/b.sum()-a/a.sum()).sum()+abs(len(va)/len(y)-.22)
  pool.append((delta,tr,va))
 if not pool:raise RuntimeError('NO_RARE_CLASS_EVENT_DISJOINT_VALIDATION')
 _,tr,va=min(pool,key=lambda t:t[0]);
 if set(gg[tr])&set(gg[va]):raise RuntimeError('INNER_EVENT_LEAKAGE')
 return train.iloc[tr].reset_index(drop=True),train.iloc[va].reset_index(drop=True)

def mvals(y,p,group):
 y=np.asarray(y,int);p=np.asarray(p,int);group=np.asarray(group).astype(str)
 f=f1_score(y,p,labels=list(range(4)),average=None,zero_division=0)
 f2=fbeta_score(y,p,labels=list(range(4)),beta=2,average=None,zero_division=0)
 c=pd.Series(group).value_counts();weight=np.asarray([1./float(c[x]) for x in group])
 return dict(macro_f1=float(f.mean()),support_f1=float(f[0]),deny_f1=float(f[1]),query_f1=float(f[2]),
             comment_f1=float(f[3]),weighted_f2=float(f2@np.array([.4,.4,.15,.05])),
             event_balanced_macro_f1=float(f1_score(y,p,labels=list(range(4)),average='macro',
                                              sample_weight=weight,zero_division=0)),accuracy=float(accuracy_score(y,p)))

def norm(p):
 a=np.nan_to_num(np.asarray(p,float),nan=0.,posinf=0.,neginf=0.);a=np.maximum(a,1e-9);return a/a.sum(1,keepdims=True)
def odds(p,so,do):
 q=norm(p);q[:,0]*=float(so);q[:,1]*=float(do);return norm(q)
def val_score(y,p,g):
 v=mvals(y,p.argmax(1),g)
 return v['macro_f1']+.12*(v['support_f1']+v['deny_f1'])+.08*v['event_balanced_macro_f1']

def choose_bias(y,g,p):
 a=[]
 for so in CONFIG['odds_support']:
  for do in CONFIG['odds_deny']:
   q=odds(p,so,do)
   a.append(dict(so=so,do=do,score=val_score(y,q,g),**mvals(y,q.argmax(1),g)))
 # Bounded predeclared grid, tie break closer to neutral scaling.
 chosen=max(a,key=lambda d:(d['score'],-abs(math.log(d['so']))-abs(math.log(d['do']))))
 return chosen,a

def conformal_threshold(y,p,alpha=.1):
 """Conformal on inner validation; nominal coverage requires exchangeability, NOT assured under event shift."""
 n=len(y);scores=1.-norm(p)[np.arange(n),np.asarray(y,int)]
 rank=int(math.ceil((n+1)*(1-alpha)))
 return float(np.sort(np.r_[scores,np.inf])[min(rank-1,n)])

def semantic_disagreement(model_p,nli_p,threshold):
 """Diagnostic consistency screen; NLI relation != stance gold, so abstain only, never relabel."""
 q=norm(model_p);n=norm(nli_p);label=q.argmax(1)
 return ((label==0)&(n[:,1]>=threshold))|((label==1)&(n[:,0]>=threshold))

def selective_policy(y,g,probs,nli_val,nli_test,probs_test,test_y):
 """Tune semantic screening on inner-validation events; equal-coverage confidence control."""
 grid=[]
 for th in [0.55,0.65,0.75,0.85,1.01]:
  drop=semantic_disagreement(probs,nli_val,th);keep=~drop
  if keep.sum()<10:continue
  err=float(np.mean(probs.argmax(1)[keep]!=np.asarray(y)[keep]))
  base=mvals(np.asarray(y)[keep],probs.argmax(1)[keep],np.asarray(g)[keep])
  score=err+0.35*(1-float(keep.mean()))
  grid.append(dict(th=th,coverage=float(keep.mean()),selective_error=err,macro_f1=base['macro_f1'],score=score))
 valid=[r for r in grid if r['coverage']>=.80]
 chosen=min(valid or grid,key=lambda r:(r['score'],-r['coverage']))
 drop_test=semantic_disagreement(probs_test,nli_test,chosen['th']);keep=~drop_test
 # Control: use confidence threshold selected for same validation coverage, never test gold.
 threshold=float(np.quantile(probs.max(1),1-chosen['coverage']))
 conf_keep=probs_test.max(1)>=threshold
 z=[]
 for name,mask in [('NLI_SEMANTIC_ABSTENTION',keep),('CONFIDENCE_MATCHED_ABSTENTION',conf_keep)]:
  yp=probs_test.argmax(1)
  y0=np.asarray(test_y,int)
  score=mvals(y0[mask],yp[mask],np.arange(mask.sum()).astype(str)) if mask.any() else {}
  z.append(dict(policy=name,coverage=float(mask.mean()),accepted_n=int(mask.sum()),
   accepted_accuracy=float(np.mean(yp[mask]==y0[mask])) if mask.any() else np.nan,
   accepted_macro_f1=score.get('macro_f1',np.nan),
   accepted_support_f1=score.get('support_f1',np.nan),
   accepted_deny_f1=score.get('deny_f1',np.nan),
   validation_threshold=float(chosen['th']) if name=='NLI_SEMANTIC_ABSTENTION' else threshold))
 return chosen,grid,z

def sample_weights(train):
 yy=train.label.map(L2I).to_numpy(int);cc=np.bincount(yy,minlength=4)
 ev=train.event_group.astype(str).to_numpy();ec=pd.Series(ev).value_counts()
 a=np.asarray([(1/max(cc[z],1))**CONFIG['class_exp']*(1/max(int(ec[e]),1))**CONFIG['event_exp'] for z,e in zip(yy,ev)],float)
 return np.clip(a/a.mean(),.2,5.).astype('float64')

def model_fit_predict(train,val,test,seed,arm,fold,ckpt_dir):
 """No outer-test labels in this function. Models are fit on inner-train only."""
 import torch
 import torch.nn.functional as F
 from torch.utils.data import DataLoader,Dataset,WeightedRandomSampler
 from transformers import AutoTokenizer,AutoModelForSequenceClassification,get_linear_schedule_with_warmup
 if arm not in ARMS:raise ValueError(arm)
 seedall(seed)
 device='cuda';base=PRETRAIN[arm];view_pair=arm=='NLI_ROOT_REPLY'
 log('MODEL START',arm,'fold',fold,'seed',seed,'train',len(train),'val',len(val),'outer-test',len(test))
 tok=AutoTokenizer.from_pretrained(base,revision=PINNED_MODEL_REVISIONS.get(base,'main'),trust_remote_code=False,use_fast=False)
 model=AutoModelForSequenceClassification.from_pretrained(base,num_labels=4,ignore_mismatched_sizes=True,
                                                           revision=PINNED_MODEL_REVISIONS.get(base,'main'),trust_remote_code=False)
 model.config.id2label={i:lab for i,lab in enumerate(LABELS)}
 model.config.label2id={lab:i for i,lab in enumerate(LABELS)}
 model.to(device)
 def make_ds(frame,with_labels=False):
  root=frame.root_text.fillna('').astype(str).tolist() if view_pair else None
  reply=frame.post_text.fillna('').astype(str).tolist()
  if view_pair:enc=tok(root,reply,max_length=CONFIG['max_length'],truncation='longest_first',padding=False)
  else:enc=tok(reply,max_length=CONFIG['max_length'],truncation=True,padding=False)
  y=frame.label.map(L2I).to_numpy(int) if with_labels else None
  class DS(Dataset):
   def __len__(self):return len(reply)
   def __getitem__(self,i):
    o={k:v[i] for k,v in enc.items()}
    if y is not None:o['labels']=int(y[i])
    return o
  return DS()
 def collate(rows):
  y=[a['labels'] for a in rows] if 'labels' in rows[0] else None
  d=tok.pad([{k:v for k,v in a.items() if k!='labels'} for a in rows],padding=True,
            return_tensors='pt',pad_to_multiple_of=8)
  if y is not None:d['labels']=torch.as_tensor(y,dtype=torch.long)
  return d
 y=train.label.map(L2I).to_numpy(int)
 sw=sample_weights(train)
 gen=torch.Generator().manual_seed(int(seed)+101*int(fold)+17)
 samp=WeightedRandomSampler(torch.tensor(sw,dtype=torch.double),num_samples=len(sw),replacement=True,generator=gen)
 loader=DataLoader(make_ds(train,True),batch_size=CONFIG['batch_size'],sampler=samp,
                   num_workers=0,collate_fn=collate)
 alpha=np.clip((len(y)/(4*np.maximum(np.bincount(y,minlength=4),1)))**.20,.5,2.5)
 alpha=alpha/np.mean(alpha)
 alpha=torch.tensor(alpha,dtype=torch.float,device=device)
 opt=torch.optim.AdamW(model.parameters(),lr=CONFIG['lr'],weight_decay=CONFIG['weight_decay'])
 steps=math.ceil(len(loader)/CONFIG['grad_accum'])*CONFIG['epochs']
 sched=get_linear_schedule_with_warmup(opt,num_warmup_steps=max(1,math.ceil(.07*steps)),num_training_steps=steps)
 scaler=torch.amp.GradScaler('cuda',enabled=True)
 history=[];didstep=0
 for ep in range(CONFIG['epochs']):
  model.train();opt.zero_grad(set_to_none=True);total=0.;nseen=0
  for bidx,bt in enumerate(loader):
   bt={k:v.to(device) for k,v in bt.items()};gold=bt.pop('labels')
   with torch.autocast(device_type='cuda',dtype=torch.float16):z=model(**bt).logits.float()
   ce=F.cross_entropy(z,gold,weight=alpha,reduction='none')
   pt=torch.softmax(z,dim=1).gather(1,gold[:,None]).flatten()
   loss=(((1-pt).clamp(min=1e-5)**CONFIG['focal_gamma'])*ce).mean()
   scaler.scale(loss/CONFIG['grad_accum']).backward()
   if (bidx+1)%CONFIG['grad_accum']==0 or bidx+1==len(loader):
    scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
    scaler.step(opt);scaler.update();sched.step();opt.zero_grad(set_to_none=True);didstep+=1
   total+=float(loss.detach())*len(gold);nseen+=len(gold)
  history.append(dict(epoch=ep+1,loss=total/max(nseen,1),steps=didstep))
  log('EPOCH',arm,'fold',fold,'seed',seed,ep+1,round(history[-1]['loss'],5))
 @torch.inference_mode()
 def predict(frame):
  if frame is None:return None
  dl=DataLoader(make_ds(frame,False),batch_size=CONFIG['eval_batch'],shuffle=False,
                collate_fn=collate,num_workers=0)
  model.eval();out=[]
  for bt in dl:
   bt={k:v.to(device) for k,v in bt.items()}
   with torch.autocast(device_type='cuda',dtype=torch.float16):q=model(**bt).logits.float()
   out.append(torch.softmax(q,dim=-1).cpu().numpy())
  return np.concatenate(out).astype('float32')
 v=predict(val);t=predict(test)
 if len(v)!=len(val) or len(t)!=len(test):raise RuntimeError('PREDICTION_LENGTH_ERROR')
 del model,opt,loader,scaler
 torch.cuda.empty_cache()
 return v,t,history

def frozen_nli_scores(frame,out,force=False):
 """Unsupervised feature extractor: 3 NLI probabilities only; labels cannot enter inference."""
 file=out/'FROZEN_NLI_RELATION_SCORES.npy';finger=out/'FROZEN_NLI_RELATION_IDS.csv';meta=out/'FROZEN_NLI_RELATION_METADATA.json'
 revision=PINNED_MODEL_REVISIONS.get('cross-encoder/nli-deberta-v3-small','main')
 if file.exists() and finger.exists() and meta.exists() and not force:
  ids=pd.read_csv(finger,dtype={'post_id':str})
  record=json.loads(meta.read_text())
  if record.get('revision')==revision and list(ids.post_id.astype(str))==list(frame.post_id.astype(str)):
   arr=np.load(file,allow_pickle=False)
   if arr.shape==(len(frame),3):return arr
 import torch
 from transformers import AutoTokenizer,AutoModelForSequenceClassification
 base='cross-encoder/nli-deberta-v3-small'
 tok=AutoTokenizer.from_pretrained(base,use_fast=False,revision=PINNED_MODEL_REVISIONS.get(base,'main'),trust_remote_code=False)
 model=AutoModelForSequenceClassification.from_pretrained(base,revision=PINNED_MODEL_REVISIONS.get(base,'main'),trust_remote_code=False).cuda().eval()
 mp={v.lower():int(k) for k,v in model.config.id2label.items()}
 if set(mp)!={'entailment','contradiction','neutral'}:raise RuntimeError('NLI_LABEL_MAPPING_UNEXPECTED: '+repr(mp))
 a=frame.root_text.fillna('').astype(str).tolist();b=frame.post_text.fillna('').astype(str).tolist()
 probs=[]
 for beg in range(0,len(frame),CONFIG['eval_batch']):
  enc=tok(a[beg:beg+CONFIG['eval_batch']],b[beg:beg+CONFIG['eval_batch']],max_length=CONFIG['max_length'],
          truncation='longest_first',padding=True,return_tensors='pt')
  enc={k:v.cuda() for k,v in enc.items()}
  with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.float16):
   pr=torch.softmax(model(**enc).logits.float(),dim=1).cpu().numpy()
  probs.append(pr[:,[mp['entailment'],mp['contradiction'],mp['neutral']]])
 arr=np.concatenate(probs).astype('float32');np.save(file,arr,allow_pickle=False)
 csv(pd.DataFrame({'post_id':frame.post_id.astype(str)}),finger)
 writejson({'revision':revision,'rows':len(arr),'sha256':hashlib.sha256(arr.tobytes()).hexdigest()},meta)
 del model;torch.cuda.empty_cache()
 return arr

def linear_nli(tr_features,train_y,val_features,test_features,seed):
 """Logistic regression uses only gold from the inner training events."""
 from sklearn.pipeline import make_pipeline
 from sklearn.preprocessing import StandardScaler
 model=make_pipeline(StandardScaler(),LogisticRegression(C=.4,max_iter=3000,random_state=int(seed),
                                                         class_weight='balanced',solver='lbfgs'))
 model.fit(tr_features,train_y)
 def pred(q):
  v=model.predict_proba(q);o=np.zeros((len(q),4),float)
  for j,c in enumerate(model.classes_):o[:,int(c)]=v[:,j]
  return norm(o)
 return pred(val_features),pred(test_features)

def adapt_fusion(y,g,reply,pair):
 """Fusion selection is inner-event validation only; fallback is tuned reply model."""
 primary,biasgrid=choose_bias(y,g,reply)
 best=dict(w=0.,so=primary['so'],do=primary['do'],score=primary['score'])
 allrows=[]
 for w in CONFIG['fusion_pair_weights']:
  p=(1-float(w))*reply+float(w)*pair
  b,stats=choose_bias(y,g,p)
  allrows.append(dict(w=float(w),so=b['so'],do=b['do'],score=b['score'],**mvals(y,odds(p,b['so'],b['do']).argmax(1),g)))
  if b['score']>best['score']+.005:best=dict(w=float(w),so=b['so'],do=b['do'],score=b['score'])
 return best,allrows

def write_prediction(test,seed,fold,model,p):
 if len(test)!=len(p):raise ValueError('PRED_SHAPE')
 d=pd.DataFrame({'post_id':test.post_id.astype(str).to_numpy(),
  'root_id':test.root_id.astype(str).to_numpy(), 'event_group':test.event_group.astype(str).to_numpy(),
  'platform':test.platform.astype(str).to_numpy(), 'seed':int(seed),'fold':int(fold),
  'model':model,'pred_id':np.argmax(p,axis=1).astype(int)})
 for i,x in enumerate(LABELS):d['p_'+x]=np.asarray(p[:,i],dtype='float32')
 return d

def metrics_outputs(pred,out):
 agg=[];pc=[];plat=[]
 for (name,seed),g in pred.groupby(['model','seed'],sort=True):
  yy=g.gold_id.to_numpy(int);qq=g.pred_id.to_numpy(int)
  vals=mvals(yy,qq,g.event_group)
  agg.append(dict(model=name,seed=int(seed),n=len(g),events=g.event_group.nunique(),**vals))
  for i,name0 in enumerate(LABELS):
   ac=yy==i;pc.append(dict(model=name,seed=int(seed),label=name0,
                          f1=float(f1_score(yy,qq,labels=[i],average=None,zero_division=0)[0]),
                          recall=float((qq[ac]==i).mean()) if ac.any() else np.nan,
                          support=int(ac.sum())))
  for pl,grp in g.groupby('platform'):
   plat.append(dict(model=name,seed=int(seed),platform=pl,n=len(grp),**mvals(grp.gold_id,grp.pred_id,grp.event_group)))
 a=pd.DataFrame(agg);csv(a,out/'PAPER_TABLE_01_EVENT_OOF_METRICS.csv')
 csv(pd.DataFrame(pc),out/'PAPER_TABLE_02_PER_CLASS.csv')
 csv(pd.DataFrame(plat),out/'PAPER_TABLE_03_PLATFORM.csv')
 csv(a.groupby('model',as_index=False)[['macro_f1','support_f1','deny_f1','query_f1','weighted_f2','event_balanced_macro_f1','accuracy']].agg('mean'),out/'PAPER_TABLE_04_MEAN_SEEDS.csv')
 return a

def paired_bootstrap(pred,a,b,B=750,rngseed=34):
 aa=pred[pred.model==a].copy();bb=pred[pred.model==b].copy()
 if aa.empty or bb.empty:return None
 m=aa.merge(bb,on=['post_id','seed'],suffixes=('_a','_b'),validate='one_to_one')
 if len(m)!=len(aa) or len(m)!=len(bb):raise RuntimeError('MISSING_PAIRED_PREDICTIONS')
 if not (m.gold_id_a.to_numpy()==m.gold_id_b.to_numpy()).all():raise RuntimeError('GOLD_CHANGED')
 g,gi=np.unique(m.event_group_a.astype(str).to_numpy(),return_inverse=True)
 seeds,si=np.unique(m.seed.to_numpy(int),return_inverse=True)
 h=np.zeros((len(g),len(seeds),4,4),float);k=np.zeros_like(h)
 y=m.gold_id_a.to_numpy(int);pa=m.pred_id_a.to_numpy(int);pb=m.pred_id_b.to_numpy(int)
 np.add.at(h,(gi,si,y,pa),1.);np.add.at(k,(gi,si,y,pb),1.)
 def met(cm):
  tp=np.diag(cm);a=cm.sum(1);b=cm.sum(0)
  f1=np.divide(2*tp,a+b,out=np.zeros(4),where=(a+b)>0)
  return np.array([f1.mean(),f1[0],f1[1]])
 def d(i,j):return met(h[np.ix_(i,j)].sum((0,1)))-met(k[np.ix_(i,j)].sum((0,1)))
 base=d(np.arange(len(g)),np.arange(len(seeds)))
 rng=np.random.default_rng(int(rngseed));boot=np.empty((B,3))
 for k0 in range(B):boot[k0]=d(rng.integers(0,len(g),len(g)),rng.integers(0,len(seeds),len(seeds)))
 ci=np.quantile(boot,[.025,.975],axis=0)
 return [dict(a=a,b=b,metric=label,delta=float(base[j]),ci_low=float(ci[0,j]),ci_high=float(ci[1,j]),
              events=len(g),seeds=len(seeds),B=B,
              inferential_status='EXPLORATORY_EVENTS_SEED_CLUSTER_BOOTSTRAP_NOT_BLIND')
         for j,label in enumerate(['macro_f1','support_f1','deny_f1'])]

def provenance(pred,out):
 from rdflib import Graph,URIRef,Literal,RDF,Namespace
 from rdflib.namespace import XSD
 prov=Namespace('http://www.w3.org/ns/prov#');t=Namespace('https://example.org/stage34/')
 G=Graph();G.bind('prov',prov);G.bind('s34',t)
 sample=pred.sort_values(['seed','fold','post_id']).head(300)
 for row in sample.itertuples():
  eid=hashlib.sha256(str(row.post_id).encode()).hexdigest()[:20]
  u=t['prediction_'+str(row.seed)+'_'+str(row.fold)+'_'+eid+'_'+str(row.model)]
  run=t['run_'+str(row.seed)+'_'+str(row.fold)+'_'+str(row.model)]
  G.add((u,RDF.type,prov.Entity));G.add((run,RDF.type,prov.Activity))
  G.add((u,prov.wasGeneratedBy,run));G.add((u,t.predictedLabel,Literal(LABELS[row.pred_id])))
  G.add((u,t.model,Literal(row.model)))
  G.add((u,t.sourceEvent,Literal(hashlib.sha256(str(row.event_group).encode()).hexdigest())))
  G.add((u,t.confidence,Literal(float(max(getattr(row,'p_'+x) for x in LABELS)),datatype=XSD.decimal)))
 G.serialize(destination=str(out/'PROV_O_AUDIT_SAMPLE.ttl'),format='turtle')
 writejson({'entities':len(sample),'triples':len(G),'status':'PROVENANCE_ONLY_NO_ONTOLOGY_PREDICTIVE_GAIN'},out/'PROVENANCE_STATUS.json')

def plots(agg,ci,out):
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 a=agg.groupby('model').agg({'macro_f1':'mean','support_f1':'mean','deny_f1':'mean'}).sort_values('macro_f1')
 for metric,fname in [('macro_f1','FIG_01_MACRO_F1.png'),('support_f1','FIG_02_SUPPORT_F1.png'),('deny_f1','FIG_03_DENY_F1.png')]:
  fig,ax=plt.subplots(figsize=(10,5));ax.barh(a.index,a[metric]);ax.set_xlim(0,max(.1,a[metric].max()*1.2))
  ax.set_title(metric+' — event-disjoint OOF; exploratory');fig.tight_layout();fig.savefig(out/fname,dpi=160);plt.close(fig)
 if len(ci):
  d=ci[ci.metric=='macro_f1'].copy()
  fig,ax=plt.subplots(figsize=(8,3+len(d)*.35));xx=np.arange(len(d))
  ax.errorbar(d.delta,xx,xerr=np.array([d.delta-d.ci_low,d.ci_high-d.delta]),fmt='o')
  ax.set_yticks(xx,d.a+' – '+d.b);ax.axvline(0,ls='--',color='gray')
  ax.set_xlabel('Paired Δ Macro-F1 (event/seed bootstrap)');fig.tight_layout();fig.savefig(out/'FIG_04_PAIRED_CI.png',dpi=160);plt.close(fig)

def zipit(out):
 dest=out.parent/'IEEE_TCSS_STAGE34_ONE_RUN_RESULTS.zip'
 with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for f in sorted(out.rglob('*')):
   if f.is_file() and 'source_cache' not in f.parts and 'model_cache' not in f.parts:
    z.write(f,f.relative_to(out))
 return dest

def study(stage23,out,mode='all'):
 out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
 writejson(CONFIG,out/'FROZEN_STAGE34_PROTOCOL.json')
 stage23=pathlib.Path(stage23)
 if not zipfile.is_zipfile(stage23):raise ValueError('STAGE23_INPUT_IS_NOT_ZIP')
 if mode=='audit':
  # No internet or pretrained weights required for audit.
  writejson({'status':'AUDIT_ONLY','stage23_sha256':sha(stage23),'required_models':PRETRAIN,
             'note':'No accuracy claims in audit mode.'},out/'STAGE34_SUMMARY.json')
  return
 check_gpu()
 from huggingface_hub import model_info
 for repo in sorted(set(PRETRAIN.values())):
  item=model_info(repo)
  if not item.sha or len(item.sha)<20:raise RuntimeError('MODEL_REVISION_MISSING: '+repo)
  PINNED_MODEL_REVISIONS[repo]=item.sha
 writejson(PINNED_MODEL_REVISIONS,out/'PINNED_MODEL_REVISIONS.json')
 cases=s32.reconstruct(stage23,out).copy()
 cases['post_id']=cases.post_id.astype(str)
 if cases.post_id.duplicated().any():raise RuntimeError('POST_ID_DUPLICATE')
 if len(cases)!=6636 or cases.event_group.nunique()!=49:raise RuntimeError('STAGE23_COHORT_CHANGED')
 # Stable order for frozen feature caching.
 cases=cases.sort_values('post_id').reset_index(drop=True)
 folds,audit=split_event_group(cases);csv(audit,out/'EVENT_DISJOINT_OUTER_SPLITS.csv')
 if max(audit.test_n)/min(audit.test_n)>1.65:
  raise RuntimeError('UNBALANCED_OUTER_SPLIT; see EVENT_DISJOINT_OUTER_SPLITS.csv')
 nli=frozen_nli_scores(cases,out)
 if nli.shape!=(len(cases),3) or not np.isfinite(nli).all():raise RuntimeError('BAD_NLI_TEACHER_OUTPUT')
 nli_prob_checksum=hashlib.sha256(nli.tobytes()).hexdigest()
 preds=[];calibration=[];history_all=[];conformal=[];selective_audit=[]
 cache=out/'checkpoint_preds';cache.mkdir(exist_ok=True)
 fingerprint=hashlib.sha256((sha(stage23)+sha(__file__)+json.dumps(CONFIG,sort_keys=True)+json.dumps(PINNED_MODEL_REVISIONS,sort_keys=True)).encode()).hexdigest()
 writejson({'fingerprint':fingerprint,'nli_features_sha256':nli_prob_checksum},out/'CHECKPOINT_FINGERPRINT.json')
 for fold,(i_tr0,i_te) in enumerate(folds):
  outer_tr=cases.iloc[i_tr0].copy().reset_index(drop=True)
  outer_te=cases.iloc[i_te].copy().reset_index(drop=True)
  # Critical: test contains NO label in calls to fine tuning / prediction.
  te_x=outer_te[['post_id','root_text','post_text','root_id','event_group','platform']].copy()
  for seed in SEEDS:
   itrain,ival=inner_event_split(outer_tr,int(seed),int(fold))
   trsel=set(itrain.post_id);vasel=set(ival.post_id);tesel=set(outer_te.post_id)
   assert not (trsel&vasel or trsel&tesel or vasel&tesel)
   assert not(set(itrain.event_group)&set(ival.event_group))
   val_x=ival[['post_id','root_text','post_text','root_id','event_group','platform']].copy()
   yy=ival.label.map(L2I).to_numpy(int);gg=ival.event_group.astype(str).to_numpy()
   cache_sub=cache/f'fold{fold}_seed{seed}';cache_sub.mkdir(exist_ok=True)
   arrs={}
   for arm in ARMS:
    fn=cache_sub/f'{arm}.npz';meta=cache_sub/f'{arm}.json'
    if fn.exists() and meta.exists() and json.loads(meta.read_text()).get('fingerprint')==fingerprint:
     d=np.load(fn,allow_pickle=False);vv=d['val'];tt=d['test']
     if vv.shape!=(len(ival),4) or tt.shape!=(len(outer_te),4):raise RuntimeError('BAD_CACHE_SHAPE')
     h=json.loads(meta.read_text())['history'];log('RESTORED',fold,seed,arm)
    else:
     vv,tt,h=model_fit_predict(itrain,val_x,te_x,int(seed),arm,fold,cache_sub)
     temp=fn.with_suffix('.tmp.npz');np.savez_compressed(temp,val=vv,test=tt)
     os.replace(temp,fn)
     writejson({'fingerprint':fingerprint,'history':h,'train_n':len(itrain),'val_n':len(ival),'test_n':len(outer_te)},meta)
    arrs[arm]=(vv,tt);history_all.append(dict(fold=fold,seed=seed,arm=arm,history=h))
   # Frozen NLI relation score prior: linear probe trained only on inner-train labels.
   ids=dict(zip(cases.post_id,range(len(cases))))
   fi=lambda fr:nli[[ids[str(x)] for x in fr.post_id]]
   vv,tt=linear_nli(fi(itrain),itrain.label.map(L2I).to_numpy(int),fi(ival),fi(outer_te),int(seed))
   arrs['FROZEN_NLI_LINEAR']=(vv,tt)
   # Destructive control: shuffling NLI relations independently within training,
   # validation and test destroys observed claim-reply alignment without labels.
   rng=np.random.default_rng(int(seed)*1381+int(fold)*1679)
   tr_noise=fi(itrain)[rng.permutation(len(itrain))]
   va_noise=fi(ival)[rng.permutation(len(ival))]
   te_noise=fi(outer_te)[rng.permutation(len(outer_te))]
   sv,st=linear_nli(tr_noise,itrain.label.map(L2I).to_numpy(int),va_noise,te_noise,int(seed))
   arrs['FROZEN_NLI_SHUFFLED']=(sv,st)
   calibrated={}
   for arm,(v,t) in arrs.items():
    par,rows=choose_bias(yy,gg,v)
    calibrated[arm]=(odds(v,par['so'],par['do']),odds(t,par['so'],par['do']))
    calibration.append(dict(fold=fold,seed=int(seed),arm=arm,so=float(par['so']),do=float(par['do']),
                            val_score=float(par['score']),val_macro=float(par['macro_f1']),
                            val_events=ival.event_group.nunique(),train_events=itrain.event_group.nunique(),
                            val_support=int(np.sum(yy==0)),val_deny=int(np.sum(yy==1))))
    preds.append(write_prediction(te_x,int(seed),fold,arm+'_RAW',t))
    preds.append(write_prediction(te_x,int(seed),fold,arm+'_CAL',calibrated[arm][1]))
   fuse,grid=adapt_fusion(yy,gg,arrs['NLI_REPLY'][0],arrs['NLI_ROOT_REPLY'][0])
   mixed_val=odds((1-fuse['w'])*arrs['NLI_REPLY'][0]+fuse['w']*arrs['NLI_ROOT_REPLY'][0],fuse['so'],fuse['do'])
   mixed_test=odds((1-fuse['w'])*arrs['NLI_REPLY'][1]+fuse['w']*arrs['NLI_ROOT_REPLY'][1],fuse['so'],fuse['do'])
   preds.append(write_prediction(te_x,int(seed),fold,'NLI_FUSION_INNER_CAL',mixed_test))
   calibration.append(dict(fold=fold,seed=int(seed),arm='NLI_FUSION_INNER_CAL',w=float(fuse['w']),
                           so=float(fuse['so']),do=float(fuse['do']),val_score=float(fuse['score']),
                           train_events=itrain.event_group.nunique(),val_events=ival.event_group.nunique()))
   # Semantic relation versus stance agreement: label-free NLI audit, with a matched confidence-control.
   chosen_audit,grid_audit,audit_rows=selective_policy(yy,gg,calibrated['NLI_REPLY'][0],
       fi(ival),fi(outer_te),calibrated['NLI_REPLY'][1],outer_te.label.map(L2I).to_numpy(int))
   selective_audit.extend([dict(fold=fold,seed=int(seed),**r) for r in audit_rows])
   calibration.append(dict(fold=fold,seed=int(seed),arm='SEMANTIC_ABSTENTION',
      threshold=float(chosen_audit['th']),validation_coverage=float(chosen_audit['coverage']),
      validation_selective_error=float(chosen_audit['selective_error'])))
   threshold=conformal_threshold(yy,mixed_val,CONFIG['alpha_conformal'])
   sizes=np.sum((1-mixed_test)<=threshold,axis=1)
   covered=((1-mixed_test[np.arange(len(outer_te)),outer_te.label.map(L2I).to_numpy(int)])<=threshold)
   conformal.append(dict(fold=fold,seed=int(seed),alpha=CONFIG['alpha_conformal'],calibration_n=len(yy),
                         q=threshold,test_n=len(outer_te),empirical_coverage=float(covered.mean()),
                         mean_set_size=float(sizes.mean()),singleton_rate=float((sizes==1).mean()),
                         note='EXPLORATORY; event-disjoint shift violates unconditional exchangeability assumption'))
   # Save gold-free partial predictions for crash recovery; attach gold only after all folds.
   partial=pd.concat(preds,ignore_index=True)
   csv(partial,out/'PROGRESS_PREDICTIONS_NO_GOLD.csv')
   writejson(calibration,out/'INNER_EVENT_CALIBRATION_LOG.json')
   log('FOLD',fold,'SEED',seed,'DONE','calibration selected weight',fuse['w'])
 # GOLD JOIN is downstream of ALL training decisions.
 pp=pd.concat(preds,ignore_index=True)
 if pp.groupby(['model','seed']).post_id.nunique().min()!=len(cases):raise RuntimeError('OOF_COVERAGE_MISSING')
 gold=cases[['post_id','label']].copy();gold['gold_id']=gold.label.map(L2I).astype(int)
 pp=pp.merge(gold[['post_id','gold_id']],on='post_id',how='left',validate='many_to_one')
 if pp.gold_id.isna().any():raise RuntimeError('OOF_GOLD_JOIN_FAILED')
 csv(pp,out/'STAGE34_EVENT_DISJOINT_OOF_PREDICTIONS_PRIVATE.csv')
 metrics=metrics_outputs(pp,out)
 ci=[]
 comparisons=[('NLI_REPLY_CAL','BASE_REPLY_CAL'),('NLI_ROOT_REPLY_CAL','NLI_REPLY_CAL'),
              ('NLI_FUSION_INNER_CAL','NLI_REPLY_CAL'),('FROZEN_NLI_LINEAR_CAL','NLI_REPLY_CAL'),
              ('NLI_REPLY_CAL','NLI_REPLY_RAW'),('FROZEN_NLI_LINEAR_CAL','FROZEN_NLI_SHUFFLED_CAL')]
 for j,(a,b) in enumerate(comparisons):ci.extend(paired_bootstrap(pp,a,b,CONFIG['bootstrap'],34534+j))
 c=pd.DataFrame(ci);csv(c,out/'PAPER_TABLE_05_PAIRED_EVENT_CI.csv')
 csv(pd.DataFrame(conformal),out/'PAPER_TABLE_06_CONFORMAL_EXPLORATORY.csv')
 csv(pd.DataFrame(selective_audit),out/'PAPER_TABLE_07_SEMANTIC_SELECTIVE_RISK.csv')
 writejson(history_all,out/'TRAINING_LOGS.json')
 plots(metrics,c,out)
 provenance(pp,out)
 summary={'status':'COMPLETED_EXPLORATORY_NLI_TRANSFER_EVENT_CV',
          'n_cases':len(cases),'n_events':cases.event_group.nunique(),'seeds':SEEDS,'arms':ARMS,
          'n_fine_tunings':len(folds)*len(SEEDS)*len(ARMS),'nli_teacher_sha256':nli_prob_checksum,
          'metrics_by_model':metrics.groupby('model').macro_f1.mean().sort_values(ascending=False).to_dict(),
          'primary_contrasts':comparisons,'no_ontology_specific_gain':True,
          'publication_readiness':'NOT_AUTOMATICALLY_ESTABLISHED; NEED INDEPENDENT DATA AND STRONG PRIOR_WORK COMPARISON',
          'heldout_test_policy':'Hugging Face derivative test deliberately NOT evaluated: it has been repeatedly used in Stages31-33',
          'external_corpus':'ISLES/SCRum-9 need available actual text and permissible data; no synthetic hydration'}
 writejson(summary,out/'STAGE34_SUMMARY.json')
 report='''# Stage34 manuscript interpretation\n\n'''
 report+='- This protocol tests NLI semantic pretraining as an *existing* semantic-transfer prior, compared with the same DeBERTa architecture initialized from base pretraining.\n'
 report+='- Reply-only vs root–reply is a matched input ablation, not proof that claims are irrelevant.\n'
 report+='- NLI frozen relation (entailment/contradiction/neutral) is **not** the same construct as support/deny/query/comment. Mapping requires train-only supervised calibration.\n'
 report+='- Context fusion must improve over tuned NLI reply-only under event-cluster bootstrap to be an incremental contribution.\n'
 report+='- All outer folds are disjoint by event and root. Inner validation is disjoint from training and outer test.\n'
 report+='- Conformal sets are empirical risk/coverage measures only under event shift; formal exchangeability coverage not claimed.\n'
 report+='- No ontology-specific predictive advantage is tested or claimed. PROV-O is traceability, not causal reasoning.\n'
 report+='- Previously inspected HF derivative test is intentionally excluded from Stage34 model development and performance claims.\n'
 (out/'PAPER_READINESS_AND_LIMITATIONS.md').write_text(report,encoding='utf8')


def main():
 pa=argparse.ArgumentParser();pa.add_argument('--stage23',required=True)
 pa.add_argument('--out',default='/kaggle/working/IEEE_TCSS_STAGE34_OUTPUT');pa.add_argument('--mode',choices=['all','audit'],default='all')
 a=pa.parse_args();out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
 failed=False
 try:study(a.stage23,out,a.mode)
 except Exception:
  failed=True;writejson(dict(status='FAILED_DIAGNOSTICS_AVAILABLE',traceback=traceback.format_exc()),out/'STAGE34_FAILURE.json');log(traceback.format_exc())
 finally:
  manifest=[]
  for f in sorted(out.rglob('*')):
   if f.is_file() and 'source_cache' not in f.parts:
    manifest.append(dict(file=f.relative_to(out).as_posix(),bytes=f.stat().st_size,sha256=sha(f)))
  csv(pd.DataFrame(manifest),out/'OUTPUT_SHA256_MANIFEST.csv')
  dest=zipit(out);log('RESULT_ZIP',dest,'SIZE',dest.stat().st_size)
  print('STAGE34_OUTPUT_EXISTS',dest.is_file(),flush=True)
 if failed:raise SystemExit(1)
 print('FINAL STATUS', 'AUDIT_ONLY' if a.mode=='audit' else 'COMPLETED_EXPLORATORY',flush=True)

if __name__=='__main__':main()
