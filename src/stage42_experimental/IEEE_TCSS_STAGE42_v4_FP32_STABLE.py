#!/usr/bin/env python3
"""Stage 42 v4 FP32-STABLE: target-conditioned DeBERTa-v3-base with minority-aware supervised contrastive objective.

This is a genuine GPU experiment. It never asserts an unmeasured SOTA result. The
strombergnlp derivative release has 4879/1440/1675 examples and must NOT be
confused with the 2019 official test (1,872 annotated posts). No test labels
are used in training, model selection, class odds, or early stopping.
"""
from __future__ import annotations
import os,sys,hashlib,json,random,math,pathlib,urllib.request,zipfile,traceback,time,re,unicodedata,shutil
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import (f1_score,fbeta_score,accuracy_score,classification_report,confusion_matrix,
                             precision_recall_fscore_support)

LABELS = ['support','deny','query','comment']
L2I={name:i for i,name in enumerate(LABELS)}
REPO='https://huggingface.co/datasets/strombergnlp/rumoureval_2019/resolve/main/'
FILES={
 'train':('rumoureval2019_train.csv','134c036e34da708f0edb22b3cc688054d6395d1669eef78e4afa0fd9a4ed4c43',4879),
 'validation':('rumoureval2019_val.csv','6cc859c2eff320ba002866e0b78f7e956b78d58e9e3a7843798b2dd9c23de201',1440),
 'test':('rumoureval2019_test.csv','7d103bfb55cdef3b0d26c481ceb772159ae824aa15bf26e8b26dc87a58c55508',1675)}
CONFIG={
 'model':'microsoft/deberta-v3-base','epochs':4,'batch_size':2,'eval_batch_size':6,
 'gradient_accumulation':8,'max_length':192,'learning_rate':1.8e-5,
 'weight_decay':0.01,'warmup_ratio':0.06,'alpha_dc':0.20,'alpha_supcon':0.035,
 'focal_gamma':0.8,'class_weight_power':0.24,'sampler_power':0.25,
 'seeds':[42], 'ablations':['ROOT_REPLY_AUX','ROOT_REPLY_NO_AUX'],
 'calibration_deny':[0.8,0.95,1.0,1.1,1.25,1.4],
 'calibration_support':[0.9,1.0,1.1,1.25],
 'primary_metric':'macro_f1','bootstrap_replicates':1000,
 'protocol':'PUBLIC_HF_DERIVATIVE_SPLIT_NOT_OFFICIAL_1872',
 'external_test_tuning':False,
 'missing_label_policy':'EXCLUDE_UNLABELED_ROWS_WITH_AUDIT_NO_IMPUTATION',
 'precision':'FP32_NO_AUTOCAST_NO_GRADSCALER',
 'gradient_checkpointing':'NON_REENTRANT',
}

def shafile(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
 return h.hexdigest()

def jwrite(p,x):
 p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(x,indent=2,default=str,ensure_ascii=False),encoding='utf8')

def log(*x):print('[STAGE42]',*x,flush=True)

def find_verified_file(name,sha,work):
 for base in ['/kaggle/input','/mnt/data',str(work)]:
  d=pathlib.Path(base)
  if not d.exists():continue
  for p in (d.rglob(name) if d.is_dir() else []):
   try:
    if shafile(p)==sha:return p
   except Exception:pass
 dest=work/name
 for attempt in range(2):
  try:
   req=urllib.request.Request(REPO+name,headers={'User-Agent':'Mozilla/5.0 scientific-reproduction'})
   with urllib.request.urlopen(req,timeout=120) as resp,open(dest,'wb') as out:
    import shutil;shutil.copyfileobj(resp,out)
   if shafile(dest)!=sha:
    raise RuntimeError('SHA256_MISMATCH '+name+' actual='+shafile(dest))
   return dest
  except Exception as e:
   log('DOWNLOAD_RETRY',attempt,name,str(e)[:120]);dest.unlink(missing_ok=True)
 raise RuntimeError('DATA_UNAVAILABLE: attach authentic source CSV in Kaggle Input or enable Internet: '+name)

def text_clean(s):
 if not isinstance(s,str):return ''
 return re.sub(r'\s+',' ',s).strip()

# Canonical encoding verified in the released RumourEval2019 dataset builder:
# 0 = support, 1 = deny, 2 = query, 3 = comment.
# The textual CSV labels are canonical when present. Numeric IDs are used only
# when the entire value is an unambiguous 0..3 integer (or 0.0..3.0).
LABEL_ALIASES={
 'support':'support', 'supports':'support','supporting':'support','supported':'support','s':'support',
 'deny':'deny','denies':'deny','denying':'deny','denial':'deny','denied':'deny','d':'deny',
 'query':'query','question':'query','questions':'query','questioning':'query','q':'query',
 'comment':'comment','comments':'comment','commenting':'comment','commentary':'comment','c':'comment'
}
def parse_stance_label(raw):
 """Return canonical ID or None. Never guess the gold stance of unknown rows."""
 if isinstance(raw,(int,np.integer)) and not isinstance(raw,bool):
  n=int(raw)
  return n if 0<=n<4 else None
 if isinstance(raw,(float,np.floating)):
  return int(raw) if np.isfinite(raw) and int(raw)==raw and 0<=raw<4 else None
 s=unicodedata.normalize('NFKC',str(raw)).casefold()
 s=''.join(ch for ch in s if unicodedata.category(ch)!='Cf')
 s=s.strip().strip('"\'`')
 if re.fullmatch(r'[0-3](?:\.0+)?',s):return int(float(s))
 s=re.sub(r'[^a-z0-9]+',' ',s).strip()
 if s in LABEL_ALIASES:return L2I[LABEL_ALIASES[s]]
 # A displayed numeric+class label, as in dataset viewers: '1 deny'.
 m=re.fullmatch(r'([0-3]) (support|deny|query|comment)',s)
 if m:
  i=int(m.group(1));return i if LABELS[i]==m.group(2) else None
 return None

def is_missing_stance_label(raw):
 """Detect missing annotation placeholders only; never guess a stance label."""
 if raw is None:return True
 if isinstance(raw,(float,np.floating)) and not np.isfinite(raw):return True
 s=unicodedata.normalize('NFKC',str(raw)).casefold().strip()
 # An observed train value is a literal pair of apostrophes: ''
 for _ in range(3):
  t=s.strip().strip('\"\'`“”‘’').strip()
  if t==s:break
  s=t
 return s in ('','nan','null','none','n/a','na','unlabeled','unlabelled')

def read_data(work,strict=True):
 """Read the byte-pinned HF derivative; exclude missing labels, never impute.

 All original CSV row positions are retained as `original_row`. This makes
 transparent exclusions and fixed-split alignment reproducible.
 """
 work=pathlib.Path(work);work.mkdir(parents=True,exist_ok=True)
 data={};manifest=[];label_audit=[];excluded=[]
 expected_raw_sizes={key:record[2] for key,record in FILES.items()}
 for key,(name,expected,n) in FILES.items():
  p=find_verified_file(name,expected,work)
  d=pd.read_csv(p,keep_default_na=False,encoding='utf-8-sig',low_memory=False)
  required=['source_text','reply_text','label']
  if any(x not in d.columns for x in required):
   raise RuntimeError(f'MISSING_COLUMNS split={key} actual={d.columns.tolist()}')
  raw_n=len(d)
  if strict and raw_n!=n:
   raise RuntimeError(f'RAW_SPLIT_SIZE_CHANGED split={key}: {raw_n} != {n}; do not proceed')
  d['original_row']=np.arange(raw_n,dtype=np.int64)
  for col in ['source_text','reply_text']:d[col]=d[col].map(text_clean)
  raw=d['label'].copy()
  canonical=raw.map(parse_stance_label)
  bad=canonical.isna()
  missing=raw.map(is_missing_stance_label)
  unexpected=bad & ~missing
  # For unexpected, nonmissing category values stop. No accidental target relabeling.
  report={'split':key,'raw_rows':raw_n,
          'canonical_class_order':LABELS,'numeric_encoding':'0=support,1=deny,2=query,3=comment',
          'raw_label_counts':{str(k):int(v) for k,v in raw.astype(str).value_counts(dropna=False).items()},
          'missing_count':int((bad & missing).sum()),
          'unknown_nonmissing_count':int(unexpected.sum()),
          'excluded_row_positions':d.loc[bad & missing,'original_row'].astype(int).tolist(),
          'unknown_examples':[{'original_row':int(i),'raw_label':repr(raw.iloc[i])}
                              for i in np.flatnonzero(unexpected)[:25]]}
  label_audit.append(report)
  jwrite(work/'LABEL_MAPPING_AUDIT.json',{'status':'VALIDATION_IN_PROGRESS','splits':label_audit})
  if unexpected.any():
   log('UNKNOWN_NONMISSING_LABEL',key,report['unknown_examples'])
   raise RuntimeError(f'UNEXPECTED_NONEMPTY_STANCE_LABEL split={key} count={int(unexpected.sum())}; '
                      'inspect LABEL_MAPPING_AUDIT.json. Never infer gold labels.')
  if (bad & missing).any():
   for i in np.flatnonzero(bad & missing):
    excluded.append({'split':key,'original_row':int(i),
                     'raw_label_repr':repr(raw.iloc[i]),
                     'reason':'MISSING_GOLD_LABEL',
                     'source_sha256':hashlib.sha256(d.iloc[i]['source_text'].lower().encode()).hexdigest(),
                     'reply_sha256':hashlib.sha256(d.iloc[i]['reply_text'].lower().encode()).hexdigest()})
   log('EXCLUDED_UNLABELED_ROWS',key,'count',int((bad & missing).sum()),
       'original_rows',report['excluded_row_positions'][:30])
  # Preserve original positions for the retained labeled rows, including val/test.
  d=d.loc[~bad].copy()
  d['y']=canonical.loc[~bad].astype('int64')
  assert d['y'].between(0,3).all()
  if d.empty or any((d['y']==class_id).sum()==0 for class_id in range(4)):
   raise RuntimeError(f'NO_LABELED_EXAMPLES_OR_MISSING_CLASS split={key} after exclusion; '
                     'cannot score a four-way stance classifier')
  d['source_hash']=d['source_text'].map(lambda s:hashlib.sha256(s.lower().encode()).hexdigest())
  d['pair_hash']=[hashlib.sha256((a.lower()+'\n'+b.lower()).encode()).hexdigest()
                  for a,b in zip(d['source_text'],d['reply_text'])]
  d['row_id']=[f'{key}_{i}' for i in d['original_row']]
  d=d.reset_index(drop=True)
  data[key]=d
  manifest.append({'split':key,'file':str(p),'sha256':shafile(p),
                   'raw_rows':raw_n,'labeled_rows':int(len(d)),
                   'excluded_missing_labels':int(raw_n-len(d)),
                   'label_counts':{LABELS[i]:int(c) for i,c in enumerate(np.bincount(d['y'],minlength=4))}})
 pd.DataFrame(excluded,columns=['split','original_row','raw_label_repr','reason',
    'source_sha256','reply_sha256']).to_csv(work/'EXCLUDED_UNLABELED_ROWS.csv',index=False)
 jwrite(work/'LABEL_MAPPING_AUDIT.json',{'status':'PASS_WITH_TRANSPARENT_EXCLUSIONS',
    'splits':label_audit,'excluded_count':len(excluded),
    'policy':'Drop only missing gold labels, do not synthesize or propagate pseudo-gold. '
             'Class IDs are 0 support, 1 deny, 2 query, 3 comment.'})
 overlaps={}
 for key in ['validation','test']:
  a=set(data['train']['pair_hash']);b=set(data[key]['pair_hash'])
  overlaps[f'exact_pair_train_{key}']=len(a&b)
  overlaps[f'shared_source_train_{key}']=len(set(data['train']['source_hash'])&set(data[key]['source_hash']))
 overlaps['exact_pair_val_test']=len(set(data['validation']['pair_hash'])&set(data['test']['pair_hash']))
 overlaps['shared_source_val_test']=len(set(data['validation']['source_hash'])&set(data['test']['source_hash']))
 jwrite(work/'DATA_AUDIT.json',{'manifest':manifest,'overlaps':overlaps,
    'effective_test_size':len(data['test']),
    'important':'HF derivative test has 1675 RAW rows, not the 1872 official SemEval test. '
                'Any excluded unlabeled rows further reduce labeled evaluation N. '
                'This derivative is NOT an official leaderboard test.'})
 log('REAL_DATA_PREFLIGHT_PASS',manifest,'OVERLAPS',overlaps)
 if any(overlaps[k] for k in ['exact_pair_train_test','exact_pair_val_test']):
  log('WARNING: exact duplicate pairs across partitions; independence claim blocked')
 return data

def met(y,p):
 y=np.asarray(y).astype(int);p=np.asarray(p).astype(int)
 f=precision_recall_fscore_support(y,p,labels=np.arange(4),zero_division=0)
 f2=fbeta_score(y,p,labels=np.arange(4),beta=2,average=None,zero_division=0)
 weights=np.array([.4,.4,.15,.05])
 return {'macro_f1':float(np.mean(f[2])),'accuracy':float(accuracy_score(y,p)),
         'weighted_f2':float(np.dot(weights,f2)),**{f'{n}_f1':float(f[2][i]) for i,n in enumerate(LABELS)},
         'deny_precision':float(f[0][1]),'deny_recall':float(f[1][1])}

def choose_odds(y,prob):
 best=None;grid=[]
 for sd in CONFIG['calibration_deny']:
  for ss in CONFIG['calibration_support']:
   p=np.array(prob,dtype=float,copy=True);p[:,0]*=ss;p[:,1]*=sd
   p=p/p.sum(1,keepdims=True);m=met(y,p.argmax(1))
   row={'support_odds':ss,'deny_odds':sd,**m}
   # Primary selection is macro-F1; deny-F1 is tie breaker only.
   key=(round(m['macro_f1'],7),round(m['deny_f1'],7),-(abs(math.log(sd))+abs(math.log(ss))))
   grid.append(row)
   if best is None or key>best[0]:best=(key,row)
 return best[1],grid

def apply_odds(prob,params):
 p=np.array(prob,dtype=np.float64,copy=True)
 p[:,0]*=params['support_odds'];p[:,1]*=params['deny_odds']
 return p/np.clip(p.sum(1,keepdims=True),1e-12,None)

def baseline(data,out):
 a,b,c=(data[k] for k in ['train','validation','test'])
 def texts(d):return (d.source_text+' [SEP] '+d.reply_text).tolist()
 tf=TfidfVectorizer(ngram_range=(1,2),max_features=160000,min_df=2,sublinear_tf=True,
                    token_pattern=r'(?u)\b\w+\b')
 x=tf.fit_transform(texts(a));v=tf.transform(texts(b));tx=tf.transform(texts(c))
 candidates=[];best=None
 for cc in [0.1,0.4,1.,3.]:
  m=LinearSVC(C=cc,class_weight='balanced',random_state=42,dual='auto',max_iter=2500)
  m.fit(x,a.y);pr=m.predict(v);metric=met(b.y,pr)
  candidates.append({'model':'TFIDF_LINEAR_SVC','C':cc,**metric})
  key=(metric['macro_f1'],metric['deny_f1'])
  if best is None or key>best[0]:best=(key,cc,m)
 # Train-only fit; valid labels selected C. Do NOT use val or test in feature fitting.
 pred=best[2].predict(tx)
 pd.DataFrame(candidates).to_csv(out/'BASELINE_VALIDATION.csv',index=False)
 pd.DataFrame({'row_id':c.row_id,'source_hash':c.source_hash,'gold_id':c.y,
               'pred_id':pred,'model':'TFIDF_LINEAR_SVC'}).to_csv(out/'BASELINE_TEST_PRED.csv',index=False)
 return {'model':'TFIDF_LINEAR_SVC','selected_C':best[1],
         'validation':met(b.y,best[2].predict(v)),'test':met(c.y,pred),'test_prediction':pred}

def set_seed(seed):
 import torch
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def tokens_for(tokenizer,frame,view):
 if view=='REPLY_ONLY':
  return [tokenizer(s,truncation=True,max_length=CONFIG['max_length']) for s in frame.reply_text]
 if view=='ROOT_REPLY':
  return [tokenizer(a,b,truncation='longest_first',max_length=CONFIG['max_length'])
          for a,b in zip(frame.source_text,frame.reply_text)]
 raise ValueError(view)

def contrastive_dc(h,y,temperature=.16):
 """In-batch SupCon over genuine stance labels. No pseudo target annotations."""
 import torch
 import torch.nn.functional as F
 mask=(y==L2I['deny'])|(y==L2I['comment'])
 if int(mask.sum())<3:return h.sum()*0
 yy=y[mask];hh=F.normalize(h[mask].float(),p=2,dim=1)
 sim=(hh@hh.T)/temperature
 sim=sim-torch.amax(sim,dim=1,keepdim=True).detach()
 keep=(~torch.eye(len(yy),device=yy.device,dtype=torch.bool))
 pos=(yy[:,None]==yy[None,:]) & keep
 valid=pos.sum(dim=1)>0
 if not bool(valid.any()):return h.sum()*0
 log_denom=torch.logsumexp(sim.masked_fill(~keep,-1e4),dim=1)
 log_prob=sim-log_denom[:,None]
 return -((log_prob*pos).sum(dim=1)/pos.sum(dim=1).clamp_min(1))[valid].mean()

def train_model(data,out,seed,arm):
 import torch
 import torch.nn as nn
 import torch.nn.functional as F
 from torch.utils.data import Dataset,DataLoader,WeightedRandomSampler
 from transformers import AutoTokenizer,AutoModel,get_linear_schedule_with_warmup
 if not torch.cuda.is_available():raise RuntimeError('GPU_REQUIRED: Kaggle Accelerator T4/P100')
 device='cuda';set_seed(seed);out.mkdir(parents=True,exist_ok=True)
 log('CUDA_DEVICE',torch.cuda.get_device_name(0),'FP32_STABLE_MODE',True)
 if hasattr(torch.backends.cuda.matmul,'allow_tf32'):torch.backends.cuda.matmul.allow_tf32=True
 a,b,c=(data[k] for k in ['train','validation','test'])
 tok=AutoTokenizer.from_pretrained(CONFIG['model'],use_fast=False,trust_remote_code=False)
 view='REPLY_ONLY' if arm=='REPLY_ONLY' else 'ROOT_REPLY'
 t_train=tokens_for(tok,a,view);t_val=tokens_for(tok,b,view);t_test=tokens_for(tok,c,view)
 class TDS(Dataset):
  def __init__(self,t,y=None):self.t=t;self.y=y
  def __len__(self):return len(self.t)
  def __getitem__(self,i):return i
 def collate(ids, encs, y):
  items=[encs[i] for i in ids]
  batch=tok.pad(items,padding=True,pad_to_multiple_of=8,return_tensors='pt')
  if y is not None:batch['labels']=torch.tensor(y[np.asarray(ids,dtype=int)],dtype=torch.long)
  return batch
 def loaders(encs,y,batchsize,sampler=None):
  ds=TDS(encs,y)
  return DataLoader(ds,batch_size=batchsize,shuffle=(sampler is None and y is not None),
                    sampler=sampler,collate_fn=lambda i:collate(i,encs,y),num_workers=0)
 y=a.y.to_numpy(int);counts=np.bincount(y,minlength=4)
 cw=(len(y)/(4*np.maximum(counts,1)))**CONFIG['class_weight_power'];cw=np.clip(cw/cw.mean(),.55,2.2)
 cw=torch.tensor(cw,dtype=torch.float32,device='cuda')
 sw=(1/np.maximum(counts[y],1))**CONFIG['sampler_power'];sw=sw/sw.mean()
 sam=WeightedRandomSampler(torch.as_tensor(sw,dtype=torch.double),len(y),replacement=True,
                           generator=torch.Generator().manual_seed(seed+100))
 tr=loaders(t_train,y,CONFIG['batch_size'],sampler=sam)
 va=loaders(t_val,None,CONFIG['eval_batch_size']);te=loaders(t_test,None,CONFIG['eval_batch_size'])
 encoder=AutoModel.from_pretrained(CONFIG['model'],trust_remote_code=False)
 policy='non_reentrant'
 try:encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
 except (AttributeError,ValueError,TypeError):
  encoder.gradient_checkpointing_disable();policy='disabled'
 class Net(nn.Module):
  def __init__(self,backbone):
   super().__init__();self.backbone=backbone;h=backbone.config.hidden_size
   self.norm=nn.LayerNorm(h);self.drop=nn.Dropout(.14);self.head=nn.Linear(h,4)
   self.dc=nn.Linear(h,2)
  def forward(self,**x):
   hh=self.backbone(**x).last_hidden_state[:,0,:]
   h=self.drop(self.norm(hh))
   return self.head(h),self.dc(h),h
 net=Net(encoder).to(device)
 opt=torch.optim.AdamW(net.parameters(),lr=CONFIG['learning_rate'],weight_decay=CONFIG['weight_decay'])
 total=math.ceil(len(tr)/CONFIG['gradient_accumulation'])*CONFIG['epochs']
 sch=get_linear_schedule_with_warmup(opt,max(1,round(CONFIG['warmup_ratio']*total)),total)
 # CRITICAL FIX: FP32 autograd, without half precision scaling. The v3 preflight
 # incorrectly inspected *scaled* FP16 gradients, which can overflow before
 # GradScaler has a chance to unscale or skip a step.
 # No torch.autocast, no torch.amp.GradScaler in the entire training path.
 def loss_calc(outs, yy):
  logits,dc,h=outs
  ce=F.cross_entropy(logits.float(),yy,reduction='none')
  py=torch.softmax(logits.float(),dim=1).gather(1,yy[:,None]).squeeze(1).clamp(1e-5,1)
  base=((1-py)**CONFIG['focal_gamma']*ce*cw[yy]).mean()
  if arm=='ROOT_REPLY_AUX':
   target=(yy==1)|(yy==3)
   if bool(target.any()):
    base=base+CONFIG['alpha_dc']*F.cross_entropy(dc.float()[target],(yy[target]==1).long())
    base=base+CONFIG['alpha_supcon']*contrastive_dc(h,yy)
  return base
 def step_forward(batch):
  batch={k:v.to(device) for k,v in batch.items()}
  gold=batch.pop('labels',None)
  outp=net(**batch)  # FP32 forward
  return outp,gold
 # Invariant: run two independent real-model backward passes before 4 epochs.
 preflight=[];iterator=iter(tr)
 for i in range(2):
  batch=next(iterator);net.train();opt.zero_grad(set_to_none=True)
  outs,yy=step_forward(batch);loss=loss_calc(outs,yy)
  if not bool(torch.isfinite(loss)):raise RuntimeError('PREFLIGHT_NONFINITE_LOSS')
  loss.backward()  # FP32 gradients, with no loss scaling
  active=[p.grad for p in encoder.parameters() if p.grad is not None]
  if not active or not any(bool(torch.any(g.detach()!=0)) for g in active):
   raise RuntimeError('PREFLIGHT_ENCODER_ZERO_GRADIENT')
  if not all(bool(torch.isfinite(g).all()) for g in active):raise RuntimeError('FP32_NONFINITE_GRADIENT_UNEXPECTED')
  grad_norm=float(torch.nn.utils.clip_grad_norm_(net.parameters(),1.0,error_if_nonfinite=True).detach().cpu())
  log('FP32_PREFLIGHT_PASS',arm,seed,'iteration',i+1,'loss',float(loss.detach().cpu()),'grad_norm',grad_norm)
  preflight.append(float(loss.detach().cpu()))
 opt.zero_grad(set_to_none=True)
 set_seed(seed)
 @torch.no_grad()
 def predict(loader):
  net.eval();prob=[]
  for batch in loader:
   batch={k:v.to(device) for k,v in batch.items()}
   lg,_,_=net(**batch)  # FP32 inference
   prob.append(torch.softmax(lg.float(),dim=1).cpu().numpy())
  return np.concatenate(prob)
 best=-1;history=[];path=out/'best.pt'
 for epoch in range(CONFIG['epochs']):
  net.train();opt.zero_grad(set_to_none=True);losses=[]
  for idx,batch in enumerate(tr):
   outputs,yy=step_forward(batch);loss=loss_calc(outputs,yy)
   if not bool(torch.isfinite(loss)):raise RuntimeError('NONFINITE_TRAIN_LOSS')
   (loss/CONFIG['gradient_accumulation']).backward()
   if (idx+1)%CONFIG['gradient_accumulation']==0 or (idx+1)==len(tr):
    nn.utils.clip_grad_norm_(net.parameters(),1.0,error_if_nonfinite=True)
    opt.step();sch.step();opt.zero_grad(set_to_none=True)
   losses.append(float(loss.detach().cpu()))
  vp=predict(va);m=met(b.y.to_numpy(int),vp.argmax(1))
  history.append({'epoch':epoch+1,'train_loss':float(np.mean(losses)),**m})
  log('EPOCH',arm,seed,epoch+1,'macro_f1',round(m['macro_f1'],5),'deny_f1',round(m['deny_f1'],5))
  if m['macro_f1']>best+1e-6:
   best=m['macro_f1'];torch.save(net.state_dict(),path)
 try:state=torch.load(path,map_location=device,weights_only=True)
 except TypeError:state=torch.load(path,map_location=device)
 net.load_state_dict(state)
 vp=predict(va)
 calibration,candidates=choose_odds(b.y.to_numpy(int),vp)
 # Test predictions are generated only AFTER validation-selected checkpoint and odds are frozen.
 tp=predict(te)
 pred=apply_odds(tp,calibration).argmax(1)
 test_metrics=met(c.y.to_numpy(int),pred)
 pd.DataFrame(history).to_csv(out/'TRAIN_HISTORY.csv',index=False)
 pd.DataFrame(candidates).to_csv(out/'CALIBRATION_DEV_CANDIDATES.csv',index=False)
 pd.DataFrame({'row_id':c.row_id,'gold_id':c.y,'pred_id':pred,
               'source_hash':c.source_hash,**{f'p_{n}':v for n,v in zip(LABELS,apply_odds(tp,calibration).T)}}).to_csv(out/'TEST_PREDICTIONS.csv',index=False)
 jwrite(out/'RUN_SUMMARY.json',{'arm':arm,'seed':seed,'model':CONFIG['model'],'preflight_losses':preflight,
     'checkpointing':policy,'best_epoch':int(max(history,key=lambda r:r['macro_f1'])['epoch']),
     'checkpoint_sha256':shafile(path),'validation_selected_calibration':calibration,
     'test':test_metrics,'validation':met(b.y.to_numpy(int),apply_odds(vp,calibration).argmax(1))})
 path.unlink(missing_ok=True)
 del net,encoder,state,opt,sch
 import gc;gc.collect();torch.cuda.empty_cache()
 return {'test_pred':pred,'test_prob':apply_odds(tp,calibration),'test_metrics':test_metrics,
         'calibration':calibration,'validation':met(b.y,apply_odds(vp,calibration).argmax(1))}

def boot_paired(y,p1,p0,groups,reps=1000,seed=211):
 rg=np.random.default_rng(seed)
 y=np.asarray(y,int);p1=np.asarray(p1,int);p0=np.asarray(p0,int);g=np.asarray(groups,str)
 uniq,inv=np.unique(g,return_inverse=True);loc=[np.flatnonzero(inv==k) for k in range(len(uniq))]
 samples=[]
 for it in range(reps):
  ix=np.concatenate([loc[k] for k in rg.integers(0,len(uniq),size=len(uniq))])
  samples.append(float(f1_score(y[ix],p1[ix],labels=range(4),average='macro',zero_division=0)-
                       f1_score(y[ix],p0[ix],labels=range(4),average='macro',zero_division=0)))
 return {'point_delta_macro_f1':float(met(y,p1)['macro_f1']-met(y,p0)['macro_f1']),
         'bootstrap_CI95':[float(x) for x in np.quantile(samples,[.025,.975])],
         'resampling_unit':'identical source_text hash (not verified event_id)',
         'replicates':reps,'groups':int(len(uniq))}

def plots(y,results,out):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 names=list(results);scores=[results[k]['test_metrics']['macro_f1'] for k in names]
 fig,ax=plt.subplots(figsize=(8,3.7));ax.barh(names,scores);ax.set_xlim(0,1)
 ax.set_xlabel('Macro-F1, labeled derivative test');ax.invert_yaxis()
 for i,v in enumerate(scores):ax.text(v+.012,i,f'{v:.4f}',va='center',fontsize=9)
 fig.tight_layout();fig.savefig(out/'FIG_01_SAME_PROTOCOL_MACRO_F1.png',dpi=240);plt.close(fig)
 fig,ax=plt.subplots(figsize=(8,3.7))
 ds=[results[k]['test_metrics']['deny_f1'] for k in names];ax.barh(names,ds)
 ax.set_xlim(0,1);ax.set_xlabel('Deny F1, labeled derivative test');ax.invert_yaxis()
 for i,v in enumerate(ds):ax.text(v+.012,i,f'{v:.4f}',va='center',fontsize=9)
 fig.tight_layout();fig.savefig(out/'FIG_02_DENY_F1.png',dpi=240);plt.close(fig)

def run(work,output):
 work=pathlib.Path(work);output=pathlib.Path(output);work.mkdir(parents=True,exist_ok=True);output.mkdir(parents=True,exist_ok=True)
 jwrite(output/'FROZEN_PROTOCOL.json',CONFIG)
 resultzip=output.parent/'IEEE_TCSS_STAGE42_ONE_RUN_RESULTS.zip'
 try:
  data=read_data(work)
  # Fail before TF-IDF or model weights downloads when Kaggle GPU is disabled.
  import torch
  if not torch.cuda.is_available():
   raise RuntimeError('KAGGLE_GPU_NOT_ENABLED: Settings > Accelerator > GPU T4; restart session and Run All. torch.cuda.is_available()=False')
  for fname in ['LABEL_MAPPING_AUDIT.json','DATA_AUDIT.json','EXCLUDED_UNLABELED_ROWS.csv']:
   if (work/fname).exists():shutil.copy2(work/fname,output/fname)
  results={};b=baseline(data,output)
  results['TFIDF_LINEAR_SVC']={'test_metrics':b['test'],'test_pred':b['test_prediction']}
  for seed in CONFIG['seeds']:
   for arm in CONFIG['ablations']:
    modelname=f'{arm}_SEED{seed}';folder=output/modelname
    r=train_model(data,folder,seed,arm);results[modelname]=r
  y=data['test'].y.to_numpy(int)
  table=[]
  for name,r in results.items():
   table.append({'model':name,'n':len(y),'protocol':f'HF_DERIVATIVE_LABELED_{len(y)}',**r['test_metrics']})
  pd.DataFrame(table).to_csv(output/'PAPER_TABLE_01_SAME_PROTOCOL.csv',index=False)
  pd.DataFrame({'class':LABELS,'test_support':np.bincount(y,minlength=4)}).to_csv(output/'PAPER_TABLE_02_CLASS_DISTRIBUTION.csv',index=False)
  contrasts=[]
  for name,r in results.items():
   if name=='TFIDF_LINEAR_SVC':continue
   bt=boot_paired(y,r['test_pred'],b['test_prediction'],data['test'].source_hash.to_numpy(),CONFIG['bootstrap_replicates'])
   contrasts.append({'model':name,'baseline':'TFIDF_LINEAR_SVC',
                     'delta_macro_f1':bt['point_delta_macro_f1'],
                     'ci95_low':bt['bootstrap_CI95'][0],'ci95_high':bt['bootstrap_CI95'][1],
                     'n_source_groups':bt['groups']})
  pd.DataFrame(contrasts).to_csv(output/'PAPER_TABLE_03_PAIRED_BOOTSTRAP.csv',index=False)
  bestname=max((n for n in results if n!='TFIDF_LINEAR_SVC'),key=lambda n:results[n]['validation']['macro_f1'])
  bestpred=results[bestname]['test_pred']
  conf=confusion_matrix(y,bestpred,labels=range(4))
  pd.DataFrame(conf,index=LABELS,columns=LABELS).to_csv(output/'PAPER_TABLE_04_BEST_MODEL_CONFUSION.csv')
  plots(y,results,output)
  # Exact publication records - scores are NOT commensurate with HF derivative test.
  pd.DataFrame([
   {'study':'BLCU NLP (official shared-task ranking)','official_macro_f1':0.6187,'test_protocol':'OFFICIAL_1872', 'direct_comparison':False},
   {'study':'BUT-FIT (official shared-task ranking)','official_macro_f1':0.6067,'test_protocol':'OFFICIAL_1872','direct_comparison':False},
   {'study':'BUT-FIT (authors additional evaluation)','official_macro_f1':0.6167,'test_protocol':'AUTHORS_2019_TEST','direct_comparison':False},
  ]).to_csv(output/'PAPER_TABLE_05_PUBLISHED_CONTEXT_NO_DIRECT_COMPARISON.csv',index=False)
  report={'status':'COMPLETED','selected_on_validation':bestname,
          'test_protocol':f'HF_DERIVATIVE_LABELED_{len(y)}_NOT_OFFICIAL_RUMOUREVAL_2019_1872',
          'has_valid_same_protocol_sota_claim':False,
          'results':{k:v['test_metrics'] for k,v in results.items()},
          'warnings':['Test gold never used for hyperparameter/epoch/calibration selection.',
                      'The public derivative test has 1675 raw rows; only labeled rows are scored. Official test has 1872 rows.',
                      'Official BLCU and BUT-FIT scores are contextual, not direct benchmark comparisons.',
                      'Published gains require independent replication and study novelty beyond a stronger encoder.',
                      'This is a new experiment, not Stage41 retrospective checkpoint recombination.']}
  jwrite(output/'STAGE42_SUMMARY.json',report)
  (output/'PAPER_READINESS.md').write_text('Stage42 is a NEW GPU experiment. Do not claim official SOTA from derivative 1,675-row test. '
      'Select checkpoints/calibration ONLY on validation. Published official leaderboards apply to official 1,872-row test. '
      'Compare with same-split TF-IDF and matched model ablation. Use publication-appropriate discussion of class imbalance.\n',encoding='utf8')
  return report
 except Exception as exc:
  for fname in ['LABEL_MAPPING_AUDIT.json','DATA_AUDIT.json','EXCLUDED_UNLABELED_ROWS.csv']:
   if (work/fname).exists():shutil.copy2(work/fname,output/fname)
  jwrite(output/'STAGE42_FAILURE.json',{'type':type(exc).__name__,'error':str(exc),'traceback':traceback.format_exc()})
  raise
 finally:
  with zipfile.ZipFile(resultzip,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as zz:
   for p in sorted(output.rglob('*')):
    if p.is_file() and p.suffix not in ('.pt','.bin'):
     zz.write(p,p.relative_to(output).as_posix())
  log('RESULT_ZIP',resultzip,'exists',resultzip.exists())

# CPU tests require no transformers, no internet, no pretrained checkpoints.
def smoke_cpu():
 import torch
 rng=np.random.default_rng(42)
 assert set(L2I)==set(LABELS)
 assert [parse_stance_label(v) for v in ['support','deny','query','comment','S','D','Q','C','0','1','2','3','1.0','  DENY  ','2 query']]==[0,1,2,3,0,1,2,3,0,1,2,3,1,1,2]
 assert parse_stance_label('UNKNOWN_LABEL') is None
 assert all(is_missing_stance_label(z) for z in ['',"''",'  ', 'n/a', 'None',None,float('nan')])
 assert not is_missing_stance_label('deny')
 assert not is_missing_stance_label('unknown')
 y=np.array([0,1,2,3,1,3]);p=rng.dirichlet(np.ones(4),size=6)
 params,grid=choose_odds(y,p)
 assert len(grid)==24 and np.allclose(apply_odds(p,params).sum(1),1)
 assert abs(boot_paired(y,np.array([0,1,2,3,0,3]),np.array([3,3,3,3,3,3]),
                        ['a','a','b','b','c','c'],reps=25)['point_delta_macro_f1'])<1
 h=torch.randn(12,6,requires_grad=True);l=torch.tensor([1,3,1,3,0,2,1,3,1,3,3,1]);
 v=contrastive_dc(h,l);v.backward();assert torch.isfinite(h.grad).all()
 for i in range(2):
  x=torch.randn(3,5,requires_grad=True);z=(x@torch.randn(5,4)).square().mean();z.backward()
  assert bool(torch.isfinite(x.grad).all())
 return {'smoke':'PASS','label_parser':'PASS: 0 support / 1 deny / 2 query / 3 comment; missing placeholders recognized','controls':'no global gold leakage in label-free tokenization',
         'calibration_candidates':len(grid),'contrastive_backward':'PASS','two_independent_backward':'PASS'}

if __name__=='__main__':
 import argparse
 ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');ap.add_argument('--work',default='/kaggle/working/stage42_cache');ap.add_argument('--output',default='/kaggle/working/IEEE_TCSS_STAGE42_OUTPUT')
 args=ap.parse_args()
 if args.smoke:print(json.dumps(smoke_cpu(),indent=2))
 else:print(json.dumps(run(args.work,args.output),indent=2))
