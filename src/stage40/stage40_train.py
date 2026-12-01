#!/usr/bin/env python3
"""Stage40: Frozen-NLI + calibrated Deny/Comment gated residual; exploratory event-disjoint CV.

No gold target annotations exist in this benchmark. A learned target distribution
receives weak regularization from text-only priors; it is NOT validated target resolution.
Only outer-train stance labels are used to fit each fold; inner-event validation is
used for checkpoint selection and class-bias calibration; outer held-out gold is
attached only to frozen predictions in evaluation.
"""
from __future__ import annotations
import os, sys, io, json, math, time, random, zipfile, argparse, hashlib, pathlib, traceback, gc
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold,GroupShuffleSplit
from sklearn.metrics import f1_score, fbeta_score, precision_recall_fscore_support, confusion_matrix
import stage39_evidence as ev
import stage40_auto_annotation as auto_ann

LABELS=ev.LABELS;L2I=ev.L2I
NLI_COLS=[f'nli_{which}_{rel}' for which in ('root','parent') for rel in ('contradiction','entailment','neutral')]
FEATURES=ev.FEATURES+NLI_COLS
ARMS_ALL=['REPLY_ONLY','CONTEXT_ONLY','CONTEXT_NLI_NO_DC','CONTEXT_NLI_DC','CONTEXT_NLI_NO_ROOT']
SEEDS=[42,123]
CFG={'model':'microsoft/deberta-v3-small',
     'nli_model':'cross-encoder/nli-deberta-v3-small',
     'epochs':3,'batch_size':4,'grad_accum':6,'max_length':256,
     'lr':2e-5,'weight_decay':0.01,'warmup_ratio':0.06,
     'aux_dc':0.28,'focal_gamma':1.05,
     'calib_support':[0.9,1.,1.2],'calib_deny':[0.75,0.9,1.,1.15,1.35],
     'arms':['CONTEXT_ONLY','CONTEXT_NLI_DC'],'seeds':SEEDS,
     'bootstrap':300,
     'protocol':'REPEATED_PUBLIC_EVENT_CV_EXPLORATORY_NOT_INDEPENDENT_SOTA',
     'primary_comparison':'CONTEXT_NLI_DC vs CONTEXT_ONLY',
     'published_comparison':'PUBLISHED_RESULTS_SHOWN_AS_SEPARATE_PROTOCOL_ONLY',
     'notes':'NLI text scores are frozen and label-free. Machine target annotations are not supervised gold; only original RumourEval train-fold stance labels are fitted.'}
for _field,_env in [('epochs','STAGE40_EPOCHS'),('batch_size','STAGE40_BATCH_SIZE'),('grad_accum','STAGE40_GRAD_ACCUM')]:
 if os.environ.get(_env):CFG[_field]=int(os.environ[_env])

def log(*msg):print('[STAGE40]',*msg,flush=True)
def dump(obj,path):
 path=pathlib.Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str),encoding='utf8')
def sha(path):
 h=hashlib.sha256();f=open(path,'rb')
 with f:
  for ch in iter(lambda:f.read(1<<20),b''):h.update(ch)
 return h.hexdigest()
def stable_seed(v):
 import torch
 v=int(v);random.seed(v);np.random.seed(v);torch.manual_seed(v)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(v)
def softmax_np(a):
 x=np.asarray(a,np.float64);x=x-np.max(x,axis=1,keepdims=True)
 x=np.exp(x);return x/np.clip(x.sum(1,keepdims=True),1e-12,None)

def build_tokens(tokenizer,row,max_length=256,arm='CONTEXT_ONLY'):
 """Explicit short token budgets; evidence is a local candidate, never verified fact."""
 if arm=='REPLY_ONLY':
  fields=[('Reply: ',row.get('post_text',''),220)]
 else:
  fields=[('Claim: ',row.get('root_text',''),70),
          ('Parent: ',row.get('parent_text','') if int(float(row.get('parent_known',0))) else '',44),
          ('Reply: ',row.get('post_text',''),104)]
  if arm not in ('CONTEXT_ONLY',):
   excerpt,_kind,*_=auto_ann.candidate_evidence(row.get('post_text',''))
   fields.append(('Evidence cue (unverified): ',excerpt,22))
 body=[]
 for prefix,text,budget in fields:
  body+=tokenizer.encode(prefix,add_special_tokens=False)
  body+=tokenizer.encode(ev.safe(text) if ev.safe(text) else '[not available]',add_special_tokens=False,
                         truncation=True,max_length=budget)
 ids=tokenizer.build_inputs_with_special_tokens(body)
 if len(ids)>max_length:ids=ids[:max_length-1]+[tokenizer.sep_token_id or ids[-1]]
 if len(ids)>max_length:raise RuntimeError('TOKEN_BUDGET_FAILURE')
 return {'input_ids':ids,'attention_mask':[1]*len(ids)}

def make_dataloader(tokenizer,df,with_labels,batch_size,shuffle=False,sampler=None,arm='CONTEXT_ONLY'):
 import torch
 from torch.utils.data import DataLoader,Dataset
 dat=df[['post_text','root_text','parent_text','parent_known']].to_dict('records')
 ids=[build_tokens(tokenizer,row,CFG['max_length'],arm=arm) for row in dat]
 f=df[FEATURES].to_numpy(dtype=np.float32)
 if not np.isfinite(f).all():raise RuntimeError('NONFINITE_FEATURES')
 gold=df.label.map(L2I).to_numpy(np.int64) if with_labels else None
 class DS(Dataset):
  def __len__(self):return len(ids)
  def __getitem__(self,i):
   r={'tok':ids[i],'feat':f[i]}
   if gold is not None:r['y']=int(gold[i])
   return r
 def collate(rows):
  obj={'tok':tokenizer.pad([r['tok'] for r in rows],padding=True,pad_to_multiple_of=8,return_tensors='pt'),
       'feat':torch.from_numpy(np.stack([r['feat'] for r in rows]).astype(np.float32))}
  if 'y' in rows[0]:obj['y']=torch.tensor([r['y'] for r in rows],dtype=torch.long)
  return obj
 return DataLoader(DS(),batch_size=batch_size,shuffle=shuffle,sampler=sampler,collate_fn=collate,num_workers=0)

def network(encoder,arm):
 import torch
 from torch import nn
 from torch.nn import functional as F
 hidden=encoder.config.hidden_size;nfeat=len(FEATURES)
 nli_ix=[FEATURES.index(z) for z in NLI_COLS]
 parent_ix=FEATURES.index('parent_available')
 root_ix=[FEATURES.index(z) for z in NLI_COLS[:3]]
 class NliDenyGate(nn.Module):
  def __init__(self):
   super().__init__();self.encoder=encoder
   self.cls=nn.Sequential(nn.Dropout(.12),nn.Linear(hidden,4))
   self.target=nn.Sequential(nn.Linear(hidden+nfeat,48),nn.GELU(),nn.Linear(48,3))
   self.gate=nn.Sequential(nn.Linear(hidden+nfeat+3,32),nn.GELU(),nn.Linear(32,1))
   self.residual=nn.Sequential(nn.Linear(hidden+nfeat+3,80),nn.GELU(),nn.Dropout(.12),nn.Linear(80,4))
   self.dc=nn.Sequential(nn.Linear(hidden+nfeat+3,64),nn.GELU(),nn.Linear(64,2))
   nn.init.constant_(self.gate[-1].bias,-1.8)
   nn.init.zeros_(self.residual[-1].weight);nn.init.zeros_(self.residual[-1].bias)
   self.register_buffer('mask',torch.ones(nfeat),persistent=False)
   if arm=='CONTEXT_NLI_NO_ROOT':self.mask[root_ix]=0
  def forward(self,tok,feat):
   h=self.encoder(**tok).last_hidden_state[:,0,:]
   logits=self.cls(h)
   if arm in ('REPLY_ONLY','CONTEXT_ONLY'):return logits,None,None
   z=feat*self.mask[None,:]
   tlog=self.target(torch.cat([h,z],dim=1))
   avail=feat[:,parent_ix]
   tlog=tlog.masked_fill((avail<.5)[:,None] & (torch.arange(3,device=h.device)[None,:]==1),-1e4)
   tp=torch.softmax(tlog.float(),dim=1).to(h.dtype)
   inp=torch.cat([h,z,tp],dim=1)
   gate=torch.sigmoid(self.gate(inp))
   logits=logits+gate*0.55*torch.tanh(self.residual(inp))
   dc=None
   if arm not in ('CONTEXT_NLI_NO_DC',):
    dc=self.dc(inp)
    margin=gate[:,0]*0.65*torch.tanh(dc[:,1]-dc[:,0])
    correction=torch.stack([torch.zeros_like(margin),margin,torch.zeros_like(margin),-margin],dim=1)
    logits=logits+correction
   return logits,tlog,dc
 return NliDenyGate()

def focal_loss(logits,y,classweights):
 import torch
 import torch.nn.functional as F
 z=logits.float();ce=F.cross_entropy(z,y,reduction='none')
 pt=torch.softmax(z,dim=1).gather(1,y[:,None]).squeeze(1).clamp(1e-5,1)
 return (ce*(1-pt).pow(CFG['focal_gamma'])*classweights[y]).mean()

def loss_fn(result,y,feat,classweights,arm):
 import torch
 import torch.nn.functional as F
 logits,tlog,dc=result
 loss=focal_loss(logits,y,classweights)
 # Do NOT supervise target from guessed pseudo target labels.
 if dc is not None:
  mask=(y==1)|(y==3)
  if bool(mask.any()):loss+=CFG['aux_dc']*F.cross_entropy(dc.float()[mask],(y[mask]==1).long())
 return loss

def metrics(df):
 y=df.gold_id.to_numpy(int);p=df.pred_id.to_numpy(int)
 f=f1_score(y,p,labels=range(4),average=None,zero_division=0)
 f2=fbeta_score(y,p,labels=range(4),beta=2,average=None,zero_division=0)
 counts=df.event_group.value_counts();weights=df.event_group.map(lambda z:1./counts[z]).to_numpy(float)
 prec,rec,_,_=precision_recall_fscore_support(y,p,labels=range(4),zero_division=0)
 return {'n':len(df),'macro_f1':float(np.mean(f)),'support_f1':float(f[0]),'deny_f1':float(f[1]),
         'deny_precision':float(prec[1]),'deny_recall':float(rec[1]),'query_f1':float(f[2]),
         'comment_f1':float(f[3]),'weighted_f2':float(f2@np.array([.4,.4,.15,.05])),
         'event_balanced_macro_f1':float(f1_score(y,p,labels=range(4),average='macro',zero_division=0,sample_weight=weights)),
         'accuracy':float((y==p).mean())}

def validation_metric(y,prob,group):
 frame=pd.DataFrame({'gold_id':np.asarray(y,int),'pred_id':prob.argmax(1),'event_group':np.asarray(group,str)})
 m=metrics(frame)
 return m['macro_f1']+.20*m['deny_f1']+.08*m['event_balanced_macro_f1']

def inner_split(outer,fold,seed):
 groups=outer.event_group.to_numpy(str);y=outer.label.map(L2I).to_numpy(int)
 splitter=GroupShuffleSplit(n_splits=120,test_size=.22,random_state=seed+fold*97+76)
 pool=[]
 for a,b in splitter.split(np.zeros(len(y)),y,groups):
  c1=np.bincount(y[a],minlength=4);c2=np.bincount(y[b],minlength=4)
  if min(c1)<8 or min(c2)<3:continue
  score=np.abs(c2/c2.sum()-c1/c1.sum()).sum()+abs(len(b)/len(y)-.22)
  pool.append((float(score),a,b))
 if not pool:raise RuntimeError('INNER_SPLIT_RARE_CLASS_BLOCKED')
 _,a,b=min(pool,key=lambda r:r[0]);assert not (set(groups[a]) & set(groups[b]))
 return outer.iloc[a].reset_index(drop=True),outer.iloc[b].reset_index(drop=True)

def calibrate(prob,support,deny):
 x=np.array(prob,float,copy=True);x[:,0]*=support;x[:,1]*=deny
 return x/np.clip(x.sum(1,keepdims=True),1e-12,None)

def select_calibration(y,p,events):
 best=None;grid=[]
 for s in CFG['calib_support']:
  for d in CFG['calib_deny']:
   q=calibrate(p,s,d)
   score=validation_metric(y,q,events)
   row={'support_odds':s,'deny_odds':d,'validation_score':score}
   grid.append(row)
   key=(round(score,8),-(abs(math.log(s))+abs(math.log(d))))
   if best is None or key>best[0]:best=(key,row)
 return best[1],grid

def extract_nli_features(data,out):
 """Frozen external NLI representations. Does not read label or gold_id.

 Parent/root empty or same text -> neutral prior [0,0,1]. Incrementally checkpoints every 256 rows.
 """
 import torch
 from transformers import AutoTokenizer,AutoModelForSequenceClassification
 out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
 path=out/'FROZEN_NLI_TEXT_FEATURES.csv'
 if path.exists():
  cached=pd.read_csv(path,dtype={'post_id':str})
  if len(cached)==len(data) and set(cached.post_id)==set(data.post_id) and set(NLI_COLS).issubset(cached.columns):
   if np.isfinite(cached[NLI_COLS].to_numpy(float)).all():
    log('FROZEN_NLI_CACHE_HIT',len(cached));return data.merge(cached,on='post_id',validate='one_to_one')
 if not torch.cuda.is_available():raise RuntimeError('NLI_EXTRACTION_NEEDS_GPU')
 log('NLI_DOWNLOAD',CFG['nli_model'])
 tok=AutoTokenizer.from_pretrained(CFG['nli_model'],use_fast=False,trust_remote_code=False)
 mod=AutoModelForSequenceClassification.from_pretrained(CFG['nli_model'],trust_remote_code=False).to('cuda').eval()
 idmap={str(v).lower():int(k) for k,v in mod.config.id2label.items()}
 if set(('contradiction','entailment','neutral'))-set(idmap):raise RuntimeError('NLI_CLASS_MAPPING_NOT_SUPPORTED')
 column_order=[idmap[k] for k in ('contradiction','entailment','neutral')]
 interim=out/'FROZEN_NLI_PROGRESS.csv'
 existing={}
 if interim.exists():
  old=pd.read_csv(interim,dtype={'post_id':str});existing={z['post_id']:z for z in old.to_dict('records')}
 rec=[]
 def normalize(t):return ev.safe(t).strip()[:1600]
 @torch.inference_mode()
 def nli(premises, replies):
  inputs=tok(premises,replies,return_tensors='pt',padding=True,truncation=True,max_length=216).to('cuda')
  with torch.autocast('cuda',dtype=torch.float16): logits=mod(**inputs).logits.float()
  return torch.softmax(logits,dim=1)[:,column_order].cpu().numpy()
 def infer_branch(rows,which):
  scores=np.tile(np.array([[0.,0.,1.]],np.float32),(len(rows),1))
  sel=[];prem=[];reply=[]
  for j,r in enumerate(rows):
   context=normalize(r.root_text if which=='root' else r.parent_text)
   answer=normalize(r.post_text)
   if which=='parent' and (not bool(int(r.parent_known)) or not context or context==normalize(r.root_text)):continue
   if which=='root' and str(r.post_id)==str(r.root_id):continue
   if context and answer:sel.append(j);prem.append(context);reply.append(answer)
  if sel:
   for i in range(0,len(sel),16):
    batch=nli(prem[i:i+16],reply[i:i+16]);scores[np.asarray(sel[i:i+16])]=batch
  return scores
 for first in range(0,len(data),256):
  subset=data.iloc[first:first+256].copy()
  remaining=subset[~subset.post_id.isin(existing)]
  if len(remaining):
   rows=list(remaining.itertuples(index=False))
   root=infer_branch(rows,'root');parent=infer_branch(rows,'parent')
   for j,r in enumerate(rows):
    values=list(root[j])+list(parent[j]);existing[str(r.post_id)]={'post_id':str(r.post_id),**dict(zip(NLI_COLS,map(float,values)))}
   pd.DataFrame(list(existing.values())).to_csv(interim,index=False)
  log('NLI_PROGRESS',min(first+len(subset),len(data)),'/',len(data))
 feature=pd.DataFrame(list(existing.values()))[['post_id']+NLI_COLS]
 if len(feature)!=len(data) or not np.isfinite(feature[NLI_COLS].to_numpy(float)).all():raise RuntimeError('NLI_BAD_COVERAGE')
 if not np.allclose(feature[NLI_COLS[:3]].sum(axis=1),1,atol=2e-3):raise RuntimeError('NLI_ROOT_PROB_SUM')
 if not np.allclose(feature[NLI_COLS[3:]].sum(axis=1),1,atol=2e-3):raise RuntimeError('NLI_PARENT_PROB_SUM')
 feature.to_csv(path,index=False)
 interim.unlink(missing_ok=True)
 del mod,tok;gc.collect();torch.cuda.empty_cache()
 return data.merge(feature,on='post_id',validate='one_to_one')

def train_arm(train,valid,test_unlab,fold,seed,arm,folder):
 import torch
 from torch.utils.data import WeightedRandomSampler
 from transformers import AutoModel,AutoTokenizer,get_linear_schedule_with_warmup
 if not torch.cuda.is_available():raise RuntimeError('KAGGLE_GPU_REQUIRED_FOR_FULL_TRAIN')
 seednum=seed+fold*1000;stable_seed(seednum)
 tok=AutoTokenizer.from_pretrained(CFG['model'],use_fast=False,trust_remote_code=False)
 enc=AutoModel.from_pretrained(CFG['model'],trust_remote_code=False)
 policy='non_reentrant'
 try:enc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
 except (AttributeError,TypeError,ValueError):
  if hasattr(enc,'gradient_checkpointing_disable'):enc.gradient_checkpointing_disable()
  policy='disabled_unsupported'
 net=network(enc,arm).to('cuda')
 y=train.label.map(L2I).to_numpy(int);cnt=np.bincount(y,minlength=4)
 if (cnt==0).any():raise RuntimeError('TRAIN_MISSING_CLASS')
 weights=(len(y)/(4*cnt))**.30;weights=np.clip(weights/weights.mean(),.55,2.8)
 classweights=torch.tensor(weights,dtype=torch.float32,device='cuda')
 classweights=classweights/classweights.mean()
 event_counts=train.event_group.value_counts()
 sampleweights=np.array([cnt[v]**(-.32)*event_counts[g]**(-.17) for v,g in zip(y,train.event_group)],float)
 sampleweights=np.minimum(sampleweights/sampleweights.mean(),6.)
 sampler=WeightedRandomSampler(torch.as_tensor(sampleweights,dtype=torch.double),len(y),replacement=True,
                               generator=torch.Generator().manual_seed(seednum+17))
 tr=make_dataloader(tok,train,True,CFG['batch_size'],sampler=sampler,arm=arm)
 va=make_dataloader(tok,valid,False,CFG['batch_size']*3,arm=arm)
 te=make_dataloader(tok,test_unlab,False,CFG['batch_size']*3,arm=arm)
 opt=torch.optim.AdamW(net.parameters(),lr=CFG['lr'],weight_decay=CFG['weight_decay'])
 steps_per_epoch=math.ceil(len(tr)/CFG['grad_accum']);total=steps_per_epoch*CFG['epochs']
 schedule=get_linear_schedule_with_warmup(opt,num_warmup_steps=max(1,round(total*CFG['warmup_ratio'])),num_training_steps=total)
 scaler=torch.amp.GradScaler('cuda',enabled=True,init_scale=1024.)
 def to_device(batch):
  tok={k:v.to('cuda') for k,v in batch['tok'].items()};f=batch['feat'].to('cuda')
  return tok,f,batch.get('y',None)
 @torch.no_grad()
 def predict(loader):
  net.eval();probs=[];targets=[]
  for batch in loader:
   tt,ff,_=to_device(batch)
   with torch.autocast('cuda',dtype=torch.float16):lg,tlog,dc=net(tt,ff)
   probs.append(torch.softmax(lg.float(),1).cpu().numpy())
   if tlog is None:targets.append(np.full((len(ff),3),np.nan))
   else:targets.append(torch.softmax(tlog.float(),1).cpu().numpy())
  return np.concatenate(probs),np.concatenate(targets)
 # Run TWO real fresh backward graphs before spending GPU hours.
 audit={'arm':arm,'fold':fold,'seed':seed,'checkpoint_policy':policy,'preflight_backward_passes':0}
 iterator=iter(tr)
 for k in range(2):
  try:b=next(iterator)
  except StopIteration:iterator=iter(tr);b=next(iterator)
  net.train();opt.zero_grad(set_to_none=True)
  tt,ff,yy=to_device(b);yy=yy.to('cuda')
  with torch.autocast('cuda',dtype=torch.float16):out=net(tt,ff)
  lo=loss_fn(out,yy,ff,classweights,arm)
  if not torch.isfinite(lo):raise RuntimeError('PREFLIGHT_NONFINITE_LOSS')
  scaler.scale(lo).backward()
  grads=[p.grad for p in enc.parameters() if p.grad is not None]
  if not grads or not any(bool(torch.any(g.detach()!=0)) for g in grads):raise RuntimeError('PREFLIGHT_MISSING_ENCODER_GRADIENT')
  if any(not bool(torch.isfinite(g).all()) for g in grads):raise RuntimeError('PREFLIGHT_NONFINITE_GRADIENT')
  audit['preflight_backward_passes']+=1
 opt.zero_grad(set_to_none=True)
 dump(audit,folder/'PREFLIGHT.json')
 stable_seed(seednum)
 best=-1e6;history=[];bestpath=folder/'best_checkpoint.pt'
 for epoch in range(CFG['epochs']):
  net.train();opt.zero_grad(set_to_none=True);losses=[]
  for step,b in enumerate(tr):
   tt,ff,yy=to_device(b);yy=yy.to('cuda')
   with torch.autocast('cuda',dtype=torch.float16):out=net(tt,ff)
   lo=loss_fn(out,yy,ff,classweights,arm)
   if not torch.isfinite(lo):raise RuntimeError('NONFINITE_TRAIN_LOSS')
   scaler.scale(lo/CFG['grad_accum']).backward()
   if (step+1)%CFG['grad_accum']==0 or step+1==len(tr):
    scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(net.parameters(),1.0)
    scaler.step(opt);scaler.update();schedule.step();opt.zero_grad(set_to_none=True)
   losses.append(float(lo.detach().cpu()))
  vp,_=predict(va);ys=valid.label.map(L2I).to_numpy(int)
  score=validation_metric(ys,vp,valid.event_group)
  rec={'fold':fold,'seed':seed,'arm':arm,'epoch':epoch+1,'train_loss':float(np.mean(losses)),'inner_val_score':score}
  history.append(rec);log('EPOCH',fold,seed,arm,epoch+1,rec['inner_val_score'])
  if score>best+1e-8:
   best=score;torch.save(net.state_dict(),bestpath)
 # The best checkpoint selected using inner VAL only, never outer TEST.
 try:state=torch.load(bestpath,map_location='cuda',weights_only=True)
 except TypeError:state=torch.load(bestpath,map_location='cuda')
 net.load_state_dict(state)
 vp,vt=predict(va);tp,tt=predict(te)
 checkpoint_sha=sha(bestpath)
 del net,enc,state,opt,scaler  # release model and optimizer resources
 gc.collect();torch.cuda.empty_cache()
 bestpath.unlink(missing_ok=True)
 return ({'val_probs':vp,'val_target':vt,'test_probs':tp,'test_target':tt},
         {'history':history,'best_score':best,'checkpoint_sha256':checkpoint_sha,'checkpoint_policy':policy,'preflight':audit,'training_class_counts':cnt.tolist()})

def make_rows(test_unlabeled,fold,seed,arm,probs,target_probs,param):
 if 'gold_id' in test_unlabeled or 'label' in test_unlabeled:raise RuntimeError('OUTER_TEST_GOLD_ENTERED_IN_PREDICTION')
 p=calibrate(probs,param['support_odds'],param['deny_odds'])
 rows=[]
 for i,r in enumerate(test_unlabeled.itertuples(index=False)):
  rec={'post_id':str(r.post_id),'event_group':str(r.event_group),'root_id':str(r.root_id),
       'platform':str(r.platform),'seed':seed,'fold':fold,'model':arm,'pred_id':int(p[i].argmax())}
  rec.update({f'p_{lab}':float(p[i,j]) for j,lab in enumerate(LABELS)})
  for j,k in enumerate(['root','parent','other']):rec['target_weak_model_'+k]=float(target_probs[i,j])
  rows.append(rec)
 return rows

def get_locked_baseline(stage38):
 p=ev.get_stage38_oof(stage38)
 # Stage38 predictions are historical. No use for model selection.
 return p

def compare_predictions(pred, locked, gold,out):
 """Only this reporting function sees outer-test labels, after all predictions are frozen."""
 lab=gold[['post_id','gold_id','label','event_group','fold']].copy()
 p=pred.merge(lab[['post_id','gold_id']],on='post_id',validate='many_to_one')
 cols=['post_id','root_id','event_group','platform','fold','seed','model','pred_id','gold_id']+[f'p_{x}' for x in LABELS]
 locked=locked[cols].copy()
 combined=pd.concat([p,locked],ignore_index=True)
 if combined.duplicated(['post_id','seed','model']).any():raise RuntimeError('DUPLICATE_PREDICTIONS')
 expected=len(gold)*len(CFG['seeds'])
 if any(len(x)!=expected for _,x in combined.groupby('model')):raise RuntimeError('PREDICTION_COVERAGE_MISMATCH')
 for model,sub in combined.groupby('model'):
  m=sub[['post_id','fold','gold_id','event_group']].drop_duplicates()
  if len(m)!=len(gold):raise RuntimeError('BAD_OOF_POST_COVERAGE')
 models=sorted(combined.model.unique())
 ms=[];pc=[];cm=[]
 for (model,seed),d in combined.groupby(['model','seed']):
  result=metrics(d);ms.append({'model':model,'seed':int(seed),**result})
  mat=confusion_matrix(d.gold_id,d.pred_id,labels=range(4))
  for i in range(4):
   for j in range(4):cm.append({'model':model,'seed':int(seed),'gold':LABELS[i],'pred':LABELS[j],'count':int(mat[i,j])})
  p1,r1,f1,n=precision_recall_fscore_support(d.gold_id,d.pred_id,labels=range(4),zero_division=0)
  for i,cls in enumerate(LABELS):pc.append({'model':model,'seed':int(seed),'label':cls,'precision':float(p1[i]),'recall':float(r1[i]),'f1':float(f1[i]),'n_gold':int(n[i])})
 pd.DataFrame(ms).to_csv(out/'PAPER_TABLE_01_PER_SEED.csv',index=False)
 pd.DataFrame(ms).groupby('model',as_index=False).mean(numeric_only=True).drop(columns='seed').to_csv(out/'PAPER_TABLE_02_MEAN_SEEDS.csv',index=False)
 pd.DataFrame(pc).to_csv(out/'PAPER_TABLE_03_PER_CLASS.csv',index=False)
 pd.DataFrame(cm).to_csv(out/'PAPER_TABLE_04_CONFUSION.csv',index=False)
 # Need independent events as resampling units: same events across seeds.
 def bootdiff(a,b,metric,B,seed=3901):
  da={s:g.set_index('post_id') for s,g in combined[combined.model.eq(a)].groupby('seed')}
  db={s:g.set_index('post_id') for s,g in combined[combined.model.eq(b)].groupby('seed')}
  if set(da)!=set(db):raise RuntimeError('UNEQUAL_SEED_COVERAGE')
  for s in da:
   if set(da[s].index)!=set(db[s].index):raise RuntimeError('UNPAIRED_OOF')
  events=sorted(set(combined.event_group)); rng=np.random.default_rng(seed)
  def one(sampled):
   av=[];bv=[]
   for s in da:
    xx=da[s];yy=db[s]
    xx=xx.loc[xx.event_group.isin(sampled)];yy=yy.loc[xx.index]
    # Duplicated sampled event groups must be repeated, not silently collapsed.
    counts=pd.Series(sampled).value_counts().to_dict()
    ix=np.repeat(np.arange(len(xx)),[counts[v] for v in xx.event_group])
    x=xx.iloc[ix].copy();y=yy.iloc[ix].copy()
    # Distinct bootstrap copies count as distinct sampled event clusters for event-balanced F1.
    if metric=='event_balanced_macro_f1':
     copy_ix=np.concatenate([np.arange(counts[v]) for v in xx.event_group])
     regroup=[f'{v}__draw{j}' for v,j in zip(xx.event_group.to_numpy()[ix],copy_ix)]
     x['event_group']=regroup; y['event_group']=regroup
    ma=metrics(x)[metric];mb=metrics(y)[metric]
    av.append(ma);bv.append(mb)
   return float(np.mean(av)-np.mean(bv))
  observed=one(events)
  draws=[one(rng.choice(events,len(events),replace=True)) for _ in range(B)]
  return {'A':a,'B':b,'metric':metric,'difference':observed,
          'ci95_low':float(np.quantile(draws,.025)),'ci95_high':float(np.quantile(draws,.975)),
          'events':len(events),'bootstrap_draws':B,
          'scope':'Retrospective within the repeatedly examined RumourEval cohort; CI is exploratory'}
 pairs=[]
 if 'CONTEXT_NLI_DC' in models and 'CONTEXT_ONLY' in models:pairs.append(('CONTEXT_NLI_DC','CONTEXT_ONLY'))
 if 'CONTEXT_NLI_DC' in models and 'STAGE38_EVCM' in models:pairs.append(('CONTEXT_NLI_DC','STAGE38_EVCM'))
 if 'CONTEXT_NLI_DC' in models and 'TFIDF_REPLY' in models:pairs.append(('CONTEXT_NLI_DC','TFIDF_REPLY'))
 for other in ('CONTEXT_NLI_NO_DC','CONTEXT_NLI_NO_ROOT','REPLY_ONLY'):
  if other in models and 'CONTEXT_NLI_DC' in models:pairs.append(('CONTEXT_NLI_DC',other))
 outrows=[]
 for a,b in pairs:
  for k in ['macro_f1','deny_f1','event_balanced_macro_f1']:
   outrows.append(bootdiff(a,b,k,int(CFG['bootstrap'])))
 pd.DataFrame(outrows).to_csv(out/'PAPER_TABLE_05_PAIRED_EVENT_CI.csv',index=False)
 combined.to_csv(out/'STAGE40_OOF_PREDICTIONS_PRIVATE.csv',index=False,encoding='utf-8-sig')
 result={'status':'EXPLORATORY_FINISHED_NOT_BLIND_SOTA_OR_PUBLISHED_METHOD_REPRODUCTION','models':models,
         'n_posts':len(gold),'n_events':int(gold.event_group.nunique()),'n_seeds':len(CFG['seeds']),
         'method_note':'Target/evidence are text-only machine signals with frozen pretrained NLI; no human target gold and no machine stance supervision',
         'external_test_status':'NOT_EVALUATED'
         ,'published_result_BUT_FIT_macro_f1_official_test':0.6167
         ,'published_result_directly_comparable':False,'baseline_used_for_training':False}
 dump(result,out/'STAGE40_SUMMARY.json');return result


def tfidf_same_protocol(data,cv,out):
 """Deterministic reply-only TF-IDF LR baseline on the same outer events.

  Inner event validation tunes penalty/class weight; final fit uses all outer training.
  Duplicated predictions for the two neural seeds are for paired alignment only,
  not independent TF-IDF replications.
 """
 from sklearn.feature_extraction.text import TfidfVectorizer
 from sklearn.linear_model import LogisticRegression
 from sklearn.multiclass import OneVsRestClassifier
 out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
 rows=[];selections=[]
 for fold,(train_idx,test_idx) in enumerate(cv):
  outer=data.iloc[train_idx].reset_index(drop=True)
  test=data.iloc[test_idx].drop(columns=['label','gold_id'],errors='ignore').reset_index(drop=True)
  tr,va=inner_split(outer,fold,42)
  best=(-1e9,None)
  v=TfidfVectorizer(ngram_range=(1,2),min_df=3,max_features=25000,sublinear_tf=True)
  xt=v.fit_transform(tr.post_text.astype(str));xv=v.transform(va.post_text.astype(str))
  for c in [0.5,1.5]:
   for cw in [None,'balanced']:
    model=OneVsRestClassifier(LogisticRegression(C=c,class_weight=cw,solver='liblinear',max_iter=180,random_state=42))
    model.fit(xt,tr.label.map(L2I).astype(int))
    prob=model.predict_proba(xv)
    prob=prob[:,np.argsort(model.classes_)]
    score=validation_metric(va.label.map(L2I).to_numpy(int),prob,va.event_group)
    key=(round(float(score),8),-abs(math.log(c)),-int(cw=='balanced'))
    if not isinstance(best[0],tuple) or key>best[0]:best=(key,{'C':c,'class_weight':cw,'inner_val_score':float(score)})
  chosen=best[1];selections.append({'fold':fold,**chosen})
  v=TfidfVectorizer(ngram_range=(1,2),min_df=3,max_features=25000,sublinear_tf=True)
  xtr=v.fit_transform(outer.post_text.astype(str));xte=v.transform(test.post_text.astype(str))
  m=OneVsRestClassifier(LogisticRegression(C=chosen['C'],class_weight=chosen['class_weight'],solver='liblinear',max_iter=180,random_state=42))
  m.fit(xtr,outer.label.map(L2I).astype(int))
  prob=m.predict_proba(xte)[:,np.argsort(m.classes_)]
  # Deterministic model; emit as common comparator for both seeds.
  for seed in CFG['seeds']:
   for j,r in enumerate(test.itertuples(index=False)):
    record={'post_id':str(r.post_id),'root_id':str(r.root_id),'event_group':str(r.event_group),
    'platform':str(r.platform),'fold':fold,'seed':seed,'model':'TFIDF_REPLY','pred_id':int(prob[j].argmax())}
    record.update({f'p_{z}':float(prob[j,k]) for k,z in enumerate(LABELS)})
    rows.append(record)
 pd.DataFrame(selections).to_csv(out/'TFIDF_INNER_EVENT_CHOICES.csv',index=False)
 log('TFIDF_BASELINE_COMPLETE',len(rows))
 return rows


def main_run(stage23,stage38,out,prepared=None):
 import torch
 if not torch.cuda.is_available():raise RuntimeError('ENABLE_GPU_T4_FOR_TRAINING')
 out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
 src=out/'source_cache'; src.mkdir(exist_ok=True)
 # Prefer verified Stage39 preparation file when attached to Kaggle; otherwise reconstruct.
 if prepared:
  with zipfile.ZipFile(prepared) as z:
   raw=z.read('STAGE39_CASES_WITH_WEAK_EVIDENCE_PRIVATE.csv')
   data=pd.read_csv(io.BytesIO(raw),dtype={'post_id':str,'root_id':str,'event_group':str},encoding='utf-8-sig',keep_default_na=False)
 else:
  prepdir=out/'prepared_data';prepdir.mkdir(exist_ok=True)
  ev.create_dataset(stage23,stage38,prepdir)
  data=pd.read_csv(prepdir/'STAGE39_CASES_WITH_WEAK_EVIDENCE_PRIVATE.csv',dtype={'post_id':str,'root_id':str,'event_group':str},keep_default_na=False)
 data=data.sort_values('post_id').reset_index(drop=True)
 data=extract_nli_features(data,out/'nli_cache')
 for k in FEATURES+['parent_known','depth','gold_id','fold']:
  data[k]=pd.to_numeric(data[k],errors='coerce')
 if data[FEATURES].isna().any().any():raise RuntimeError('INVALID_EVIDENCE_FEATURES')
 data['label']=data.label.str.lower().str.strip()
 if len(data)!=6636 or data.event_group.nunique()!=49 or data.post_id.duplicated().any():raise RuntimeError('REFERENCE_COHORT_MISMATCH')
 if not (data.label.map(L2I).to_numpy()==data.gold_id.to_numpy(int)).all():raise RuntimeError('GOLD_CONSISTENCY_FAILURE')
 cv=list(GroupKFold(n_splits=3).split(data,data.gold_id,data.event_group))
 if any(not(data.iloc[te].fold.to_numpy()==i).all() for i,(_,te) in enumerate(cv)):raise RuntimeError('FROZEN_FOLD_MISMATCH')
 # Baseline verification before any GPU training.
 lock=get_locked_baseline(stage38)
 lock=lock[lock.seed.isin(CFG['seeds'])].copy()
 merged=lock.merge(data[['post_id','gold_id','fold']],on='post_id',suffixes=('_baseline',''),validate='many_to_one')
 if not (merged.gold_id_baseline.eq(merged.gold_id)&merged.fold_baseline.eq(merged.fold)).all():raise RuntimeError('BASELINE_MISMATCH')
 dump({'seeds':CFG['seeds'],'arms':CFG['arms'],'folds':3,'n':len(data),'model':CFG['model']},out/'FROZEN_STAGE40_PROTOCOL.json')
 fit_cfg={k:v for k,v in CFG.items() if k not in ('arms','seeds','bootstrap')}
 fp=hashlib.sha256((sha(stage23)+sha(stage38)+sha(__file__)+json.dumps(fit_cfg,sort_keys=True)).encode()).hexdigest()
 cache=out/'checkpoint_preds';cache.mkdir(exist_ok=True)
 res=tfidf_same_protocol(data,cv,out);logs=[];val_logs=[]
 for f,(tridx,teidx) in enumerate(cv):
  outer=data.iloc[tridx].reset_index(drop=True)
  test_unlab=data.iloc[teidx].drop(columns=['label','gold_id'],errors='ignore').reset_index(drop=True)
  for seed in CFG['seeds']:
   tr,va=inner_split(outer,f,seed)
   if set(va.event_group)&set(test_unlab.event_group):raise RuntimeError('VALIDATION_EVENT_LEAKAGE')
   va_y=va.label.map(L2I).to_numpy(int)
   valid_group=va.event_group.to_numpy(str)
   for arm in CFG['arms']:
    folder=cache/f'fold{f}_seed{seed}_{arm}';folder.mkdir(parents=True,exist_ok=True)
    fpfile=folder/'metadata.json';arrays=folder/'probabilities.npz'
    if fpfile.exists() and arrays.exists() and json.loads(fpfile.read_text()).get('fingerprint')==fp:
     z=np.load(arrays);pred={k:z[k] for k in z.files};metadata=json.loads(fpfile.read_text())['training'];log('CACHE_HIT',f,seed,arm)
    else:
     pred,metadata=train_arm(tr,va,test_unlab,f,seed,arm,folder)
     temp=folder/'temp.npz';np.savez_compressed(temp,**pred);os.replace(temp,arrays)
     dump({'fingerprint':fp,'training':metadata,'n_val':len(va),'n_test':len(test_unlab)},fpfile)
    if pred['test_probs'].shape!=(len(test_unlab),4):raise RuntimeError('TEST_PROB_SHAPE_ERROR')
    if not np.allclose(pred['test_probs'].sum(1),1.,atol=1e-3):raise RuntimeError('TEST_PROB_SUM_ERROR')
    if pred['val_probs'].shape!=(len(va),4):raise RuntimeError('VAL_PROB_SHAPE_ERROR')
    param,grid=select_calibration(va_y,pred['val_probs'],valid_group)
    val_logs.append({'fold':f,'seed':seed,'arm':arm,**param,'grid':grid})
    res.extend(make_rows(test_unlab,f,seed,arm,pred['test_probs'],pred['test_target'],param))
    logs.extend(metadata.get('history',[]))
    pd.DataFrame(res).to_csv(out/'PROGRESS_PREDICTIONS_NO_GOLD.csv',index=False)
    log('DONE',f,seed,arm,'rows',len(res))
 pd.DataFrame(logs).to_csv(out/'TRAINING_LOGS.csv',index=False)
 dump(val_logs,out/'INNER_EVENT_CALIBRATION.json')
 result=compare_predictions(pd.DataFrame(res),lock,data,out)
 pd.DataFrame([{'publication':'Fajcik et al., SemEval 2019 BUT-FIT','venue':'SemEval 2019','reported_macro_f1':0.6167,'evaluation':'Official RumourEval 2019 test','same_protocol_as_stage40':False,'reference':'https://aclanthology.org/S19-2192/'},
 {'publication':'Li and Scarton, LREC-COLING 2024','venue':'LREC-COLING 2024','reported_macro_f1':np.nan,'evaluation':'Target-context study (not directly replicated)','same_protocol_as_stage40':False,'reference':'https://aclanthology.org/2024.lrec-main.253/'},
 {'publication':'Stage38 frozen OOF EVCM','venue':'Historical internal baseline','reported_macro_f1':np.nan,'evaluation':'Same 6636 event-disjoint rows and seeds, exploratory','same_protocol_as_stage40':True,'reference':'local Stage38 OOF'}]).to_csv(out/'PUBLISHED_METHOD_CONTEXT_NOT_DIRECT_SCORE_COMPARISON.csv',index=False)
 (out/'PAPER_READINESS_AND_LIMITATIONS.md').write_text(
  '# Stage 40 research status\n\n'+
  '- Stance improvement is assessed only on repeatedly used public RumourEval train/dev events.\n'+
  '- Estimated target probabilities have WEAK text-based supervision; target resolution accuracy is NOT established.\n'+
  '- Evidence spans reflect textual cues and are NOT externally fact-checked.\n'+
  '- Deny vs Comment improvement requires precision, recall, classwise F1, event-balanced tests.\n'+
  '- Published BUT-FIT 0.6167 is on official test and cannot be compared numerically as a same-protocol experiment.\n- Stage 38 is a locked retrospective comparator, not an independently replicated recent-paper SOTA.\n'+
  '- Need human-blind target annotations and genuinely independent evaluation for IEEE TCSS.\n',encoding='utf8')
 return result

def package(out,target):
 out=pathlib.Path(out);target=pathlib.Path(target)
 with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
  for f in sorted(out.rglob('*')):
   if f.is_file() and 'source_cache' not in f.parts and f.suffix not in ['.pt','.zip']:
    z.write(f,f.relative_to(out).as_posix())

def smoke(out):
 import torch
 from torch import nn
 from torch.utils.checkpoint import checkpoint
 class Tiny(nn.Module):
  def __init__(self):
   super().__init__();self.config=type('C',(),{'hidden_size':16})();self.emb=nn.Embedding(70,16);self.lin=nn.Linear(16,16)
  def forward(self,input_ids,attention_mask=None):
   z=self.emb(input_ids);z=checkpoint(lambda x:torch.tanh(self.lin(x)),z,use_reentrant=False)
   return type('EncoderOut',(),{'last_hidden_state':z})()
 toy_ids=torch.randint(0,70,(6,18));gold=torch.tensor([0,1,2,3,1,3]);feat=torch.rand((6,len(FEATURES)))
 feat[:,[FEATURES.index('weak_target_'+k) for k in ['root','parent','other']]]=torch.tensor([.4,.3,.3])
 feat[:,FEATURES.index('parent_available')]=1.
 reports=[]
 for arm in ARMS_ALL:
  model=network(Tiny(),arm);opt=torch.optim.AdamW(model.parameters(),lr=1e-3);w=torch.ones(4)
  for repeat in range(2):
   logits=model({'input_ids':toy_ids},feat)
   loss=loss_fn(logits,gold,feat,w,arm);loss.backward()
   if not torch.isfinite(loss):raise RuntimeError('SMOKE_NONFINITE_LOSS')
   if model.encoder.lin.weight.grad is None:raise RuntimeError('SMOKE_NO_BACKPROP_TO_ENCODER')
   opt.step();opt.zero_grad(set_to_none=True)
  reports.append({'arm':arm,'status':'TWO_BACKWARD_PASSES_OK','loss':float(loss.detach())})
 out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
 dump({'status':'PASS_SYNTHETIC_ONLY_NOT_A_REAL_GPU_RUN','arms':reports},out/'STAGE40_SYNTHETIC_SMOKE.json')
 return reports

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--stage23',required=True);parser.add_argument('--stage38',required=True)
 parser.add_argument('--out',required=True);parser.add_argument('--prepared',default='')
 parser.add_argument('--mode',choices=['run','selftest'],default='run');parser.add_argument('--arms',default='CONTEXT_ONLY,CONTEXT_NLI_DC');parser.add_argument('--seeds',default='42,123')
 a=parser.parse_args();CFG['arms']=a.arms.split(',');CFG['seeds']=[int(x) for x in a.seeds.split(',')]
 if any(z not in ARMS_ALL for z in CFG['arms']):raise ValueError('BAD_ARM')
 out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
 # prevent stale success from preceding interrupted runs
 (out/'STAGE40_SUMMARY.json').unlink(missing_ok=True);(out/'STAGE40_FAILURE.json').unlink(missing_ok=True)
 rc=0
 try:
  smoke(out)
  if a.mode=='run':main_run(a.stage23,a.stage38,out,a.prepared or None)
  else:dump({'status':'SELFTEST_ONLY_NO_REAL_TRAINING'},out/'STAGE40_SUMMARY.json')
 except Exception as e:
  rc=1;dump({'status':'FAILED','error':str(e),'traceback':traceback.format_exc()},out/'STAGE40_FAILURE.json')
  log('FATAL',traceback.format_exc())
 finally:
  package(out,out.parent/'IEEE_TCSS_STAGE40_ONE_RUN_RESULTS.zip')
  log('RESULTS_ZIP',out.parent/'IEEE_TCSS_STAGE40_ONE_RUN_RESULTS.zip')
 sys.exit(rc)
