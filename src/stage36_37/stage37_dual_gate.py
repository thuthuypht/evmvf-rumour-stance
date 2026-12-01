#!/usr/bin/env python3
"""Stage37 exploratory rumour-stance system: dual-view, event-held-out adaptive gating.

Inputs: replies and their own observed root/parent texts, never gold-derived cues.
Evaluation: fixed 3 outer event-disjoint folds; inner-event validation chooses
checkpoints and class-bias calibration; locked Stage35 OOF is reporting-only.
No claims of improvement are made prior to training and independent verification.
"""
from __future__ import annotations
import argparse, copy, hashlib, io, json, math, os, pathlib, random, sys, traceback, zipfile
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, confusion_matrix, classification_report
import stage32_complete as s32
import stage34_nli_eventcv as s34
import stage35_ontology_reliability as s35
import stage36_target_scoped as s36

LABELS=s34.LABELS
L2I=s34.L2I
SEEDS=[42,123]
CONFIG={
 'stage':37,'method':'Dialogue-Adaptive Dual-View Gating (DADVG)',
 'hypothesis':'A learned context-use gate improves SDQC minority-class generalization vs fixed fusion',
 'status':'EXPLORATORY_NOT_PROSPECTIVE_BLIND',
 'encoder':'microsoft/deberta-v3-small',
 'encoder_option_higher_capacity':'microsoft/deberta-v3-base (requires separate matched ablation and more GPU)',
 'n_folds':3,'seeds':SEEDS,'epochs':3,'batch_size':4,'grad_accum':6,'max_context_tokens':224,
 'max_reply_tokens':112,'learning_rate':2e-5,'weight_decay':.01,'warmup_ratio':.06,
 'class_balance_exponent':.25,'focal_gamma':1.25,'aux_loss_weight':.12,
 'gate_hidden':64,'gate_dropout':.10,'val_metric':'existing stage34 event-aware validation metric',
 'support_odds':[.8,1.,1.25], 'deny_odds':[.8,1.,1.4,1.8,2.4],
 'query_odds':[1.], 'bootstrap':800,
 'autograd_fix':'v2_nonreentrant_ckpt_and_preflight',
 'gradient_checkpointing':'non_reentrant', 'preflight_repetitions':2,
 'amp_init_scale':1024.0,
 'primary_comparisons':[['DUAL_GATE_CAL','DUAL_STATIC_CAL'],
                        ['DUAL_GATE_CAL','STAGE35_NEURAL_CAL'],
                        ['DUAL_GATE_CAL','STAGE35_OWL_NO_STABILITY']],
 'external_dataset_status':'NOT_EVALUATED',
 'reference_papers':[
 'https://aclanthology.org/S19-2192/',
 'https://aclanthology.org/2020.rdsm-1.4/',
 'https://aclanthology.org/2020.aacl-main.92/',
 'https://aclanthology.org/2024.lrec-main.253/']
}

CONFIG['encoder']=os.getenv('TCSS_ENCODER',CONFIG['encoder'])
if CONFIG['encoder']=='microsoft/deberta-v3-base':
 CONFIG['batch_size']=2;CONFIG['grad_accum']=12
# Optional smaller micro-batch for Kaggle T4: preserves the original effective batch (24).
_user_bs=os.getenv('TCSS_MICRO_BATCH_SIZE','').strip()
if _user_bs:
 _bs=int(_user_bs)
 if not 1 <= _bs <= CONFIG['batch_size']:raise ValueError('TCSS_MICRO_BATCH_SIZE must be between 1 and default microbatch')
 CONFIG['batch_size']=_bs; CONFIG['grad_accum']=int(math.ceil(24/_bs))


def log(*args):print('[STAGE37]',*args,flush=True)
def dump(obj,path):
 p=pathlib.Path(path);p.parent.mkdir(parents=True,exist_ok=True)
 p.write_text(json.dumps(obj,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
def csv(df,path):df.to_csv(path,index=False,encoding='utf-8-sig')
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()

def text_or_empty(v):
 if v is None or (not isinstance(v,(str,list)) and pd.isna(v)):return ''
 return str(v).strip() if isinstance(v,str) else ''

def input_views(df):
 contexts=[];replies=[];available=[]
 for r in df.itertuples(index=False):
  root=text_or_empty(getattr(r,'root_text',''))[:470]
  parent=text_or_empty(getattr(r,'parent_text',''))[:230]
  rep=text_or_empty(getattr(r,'post_text',''))
  parent_ok=bool(getattr(r,'parent_known',False)) and bool(parent) and parent!=root
  ctxt='Original rumour statement: '+root if root else ''
  if parent_ok:ctxt+='\nDirect parent message: '+parent
  contexts.append(ctxt if ctxt.strip() else 'No original post is available.')
  replies.append(rep if rep else '[empty reply]')
  available.append(float(bool(root)))
 return contexts,replies,np.asarray(available,dtype=np.float32)

def setup_gradient_checkpointing(encoder):
 """Non-reentrant activation checkpointing is required for the shared encoder's two views.

 Do NOT use retain_graph=True: it masks the error and keeps stale activations in memory.
 See https://docs.pytorch.org/docs/stable/checkpoint.html
 """
 policy=os.environ.get('TCSS_CHECKPOINTING','non_reentrant').strip().lower()
 if policy not in ('non_reentrant','off'):
  raise ValueError('TCSS_CHECKPOINTING must be non_reentrant or off')
 if policy=='off':
  if hasattr(encoder,'gradient_checkpointing_disable'):encoder.gradient_checkpointing_disable()
  log('ACTIVATION_CHECKPOINTING_DISABLED_BY_USER')
  return 'off'
 if not hasattr(encoder,'gradient_checkpointing_enable'):
  log('CHECKPOINTING_NOT_AVAILABLE; using no activation checkpointing')
  return 'unsupported_disabled'
 try:
  encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
 except (TypeError,ValueError,AttributeError) as e:
  # A supported runtime may expose older models; never silently fall back to reentrant=True.
  if hasattr(encoder,'gradient_checkpointing_disable'):encoder.gradient_checkpointing_disable()
  log('NON_REENTRANT_CHECKPOINTING_UNSUPPORTED; DISABLED',type(e).__name__,str(e)[:200])
  return 'unsupported_disabled'
 log('GRADIENT_CHECKPOINTING', 'use_reentrant=False')
 return 'non_reentrant'

def build_network(encoder,hidden,mode):
 import torch
 from torch import nn
 import torch.nn.functional as F
 class GateNet(nn.Module):
  def __init__(self):
   super().__init__()
   self.enc=encoder
   self.context_cls=nn.Linear(hidden,4)
   self.reply_cls=nn.Linear(hidden,4)
   self.dropout=nn.Dropout(.12)
   self.gate=nn.Sequential(nn.Linear(hidden*3+1,CONFIG['gate_hidden']),nn.GELU(),
                           nn.Dropout(CONFIG['gate_dropout']),nn.Linear(CONFIG['gate_hidden'],1))
  def forward(self,ctx,reply,available):
   hctx=self.enc(**ctx).last_hidden_state[:,0,:]
   hrep=self.enc(**reply).last_hidden_state[:,0,:]
   c=self.context_cls(self.dropout(hctx));r=self.reply_cls(self.dropout(hrep))
   if mode=='STATIC':
    gate=torch.full((len(c),1),.5,device=c.device,dtype=c.dtype)
   elif mode=='GATED':
    v=torch.cat([hctx.float(),hrep.float(),(hctx-hrep).abs().float(),available[:,None].float()],dim=1)
    gate=torch.sigmoid(self.gate(v)).to(c.dtype)
   else:raise ValueError(mode)
   gate=gate*available[:,None]
   fused=gate*c+(1-gate)*r
   return fused,c,r,gate
 return GateNet()

def focal_loss(logits,y,weights):
 import torch
 import torch.nn.functional as F
 ce=F.cross_entropy(logits.float(),y,reduction='none')
 pt=torch.softmax(logits.float(),dim=1).gather(1,y[:,None]).squeeze(1).clamp(1e-5,1.)
 return (((1-pt)**CONFIG['focal_gamma'])*ce*weights[y]).mean()

def encode_frame(tok,frame,with_labels):
 from torch.utils.data import Dataset
 contexts,replies,available=input_views(frame)
 ctx=tok(contexts,replies,max_length=CONFIG['max_context_tokens'],truncation='longest_first',padding=False)
 rep=tok(replies,max_length=CONFIG['max_reply_tokens'],truncation=True,padding=False)
 y=frame.label.map(L2I).to_numpy(dtype=np.int64) if with_labels else None
 class DS(Dataset):
  def __len__(self):return len(replies)
  def __getitem__(self,i):
   z={'ctx':{k:vv[i] for k,vv in ctx.items()},'rep':{k:vv[i] for k,vv in rep.items()},'available':float(available[i])}
   if y is not None:z['label']=int(y[i])
   return z
 return DS()

def train_model(train,valid_unlabeled,valid_y,valid_events,test_unlabeled,fold,seed,mode,cache_dir):
 import torch
 from torch.utils.data import DataLoader,WeightedRandomSampler
 from transformers import AutoModel,AutoTokenizer,get_linear_schedule_with_warmup
 if mode not in ('STATIC','GATED'):raise ValueError('BAD_MODE')
 s34.seedall(seed+fold*2000);s34.check_gpu()
 revision=s34.PINNED_MODEL_REVISIONS.get(CONFIG['encoder'],'main')
 tok=AutoTokenizer.from_pretrained(CONFIG['encoder'],revision=revision,use_fast=False,trust_remote_code=False)
 enc=AutoModel.from_pretrained(CONFIG['encoder'],revision=revision,trust_remote_code=False)
 checkpoint_policy=setup_gradient_checkpointing(enc)
 net=build_network(enc,int(enc.config.hidden_size),mode).to('cuda')
 y=train.label.map(L2I).to_numpy(dtype=int)
 counts=np.bincount(y,minlength=4)
 if np.any(counts==0):raise RuntimeError('MISSING_CLASS_IN_TRAIN')
 weights=(len(y)/(4*counts))**CONFIG['class_balance_exponent']
 weights=np.clip(weights/weights.mean(),.55,2.8)
 weights=torch.tensor(weights,dtype=torch.float32,device='cuda')
 sw=s34.sample_weights(train)
 sampler=WeightedRandomSampler(torch.as_tensor(sw,dtype=torch.double),num_samples=len(y),replacement=True,
           generator=torch.Generator().manual_seed(seed+fold*100+79))
 def collate(batch):
  x={'ctx':tok.pad([a['ctx'] for a in batch],padding=True,return_tensors='pt',pad_to_multiple_of=8),
     'rep':tok.pad([a['rep'] for a in batch],padding=True,return_tensors='pt',pad_to_multiple_of=8),
     'available':torch.tensor([a['available'] for a in batch],dtype=torch.float32)}
  if 'label' in batch[0]:x['y']=torch.tensor([a['label'] for a in batch],dtype=torch.long)
  return x
 ds=encode_frame(tok,train,True)
 dl=DataLoader(ds,sampler=sampler,batch_size=CONFIG['batch_size'],collate_fn=collate,num_workers=0)
 va=DataLoader(encode_frame(tok,valid_unlabeled,False),batch_size=CONFIG['batch_size']*3,collate_fn=collate,shuffle=False)
 te=DataLoader(encode_frame(tok,test_unlabeled,False),batch_size=CONFIG['batch_size']*3,collate_fn=collate,shuffle=False)
 optimizer=torch.optim.AdamW(net.parameters(),lr=CONFIG['learning_rate'],weight_decay=CONFIG['weight_decay'])
 steps_per_epoch=math.ceil(len(dl)/CONFIG['grad_accum'])
 steps=steps_per_epoch*CONFIG['epochs']
 sched=get_linear_schedule_with_warmup(optimizer,max(1,round(steps*CONFIG['warmup_ratio'])),steps)
 scaler=torch.amp.GradScaler('cuda',enabled=True,init_scale=CONFIG['amp_init_scale'])
 @torch.no_grad()
 def predict(loader):
  net.eval();pred=[];cx=[];rp=[];gs=[]
  for x in loader:
   ctxt={k:v.to('cuda') for k,v in x['ctx'].items()}
   reply={k:v.to('cuda') for k,v in x['rep'].items()}
   av=x['available'].to('cuda')
   with torch.autocast('cuda',dtype=torch.float16):f,c,r,g=net(ctxt,reply,av)
   pred.append(torch.softmax(f.float(),dim=-1).cpu().numpy())
   cx.append(torch.softmax(c.float(),dim=-1).cpu().numpy())
   rp.append(torch.softmax(r.float(),dim=-1).cpu().numpy())
   gs.append(g.float().cpu().numpy())
  return [np.concatenate(z).astype('float32') for z in (pred,cx,rp,gs)]
 # Two REAL forward/backward cycles on the actual shared DeBERTa encoder before the epoch loop.
 # The previous selftest used an embedding toy with no activation checkpointing, and missed the bug.
 def real_autograd_preflight():
  import torch
  preflight_file=pathlib.Path(cache_dir)/f'AUTOGRAD_PREFLIGHT_{mode}.json'
  audit={'fold':fold,'seed':seed,'arm':mode,'checkpoint_policy':checkpoint_policy,
         'torch':torch.__version__,'repetitions':CONFIG['preflight_repetitions'],
         'status':'RUNNING','micro_batch_size':CONFIG['batch_size']}
  dump(audit,preflight_file)
  net.train();optimizer.zero_grad(set_to_none=True)
  # Select samples with root context where possible, to exercise the gate gradients.
  idx=[i for i in range(min(len(ds),60)) if ds[i]['available']>.5][:2]
  if len(idx)<2:idx=list(range(min(2,len(ds))))
  batch=collate([ds[i] for i in idx])
  try:
   for repeat in range(CONFIG['preflight_repetitions']):
    ctxt={k:v.to('cuda') for k,v in batch['ctx'].items()}
    reply={k:v.to('cuda') for k,v in batch['rep'].items()}
    av=batch['available'].to('cuda');target=batch['y'].to('cuda')
    with torch.autocast('cuda',dtype=torch.float16):
     f,c,r,g=net(ctxt,reply,av)
    loss=focal_loss(f,target,weights)+CONFIG['aux_loss_weight']*(
       focal_loss(c,target,weights)+focal_loss(r,target,weights))
    if not bool(torch.isfinite(loss)):raise RuntimeError('PREFLIGHT_NON_FINITE_LOSS')
    scaler.scale(loss).backward()
    torch.cuda.synchronize()
    grads=[p.grad for p in net.enc.parameters() if p.grad is not None]
    if not grads:raise RuntimeError('PREFLIGHT_ENCODER_HAS_NO_GRADIENT')
    if not any(bool(torch.any(x.detach()!=0)) for x in grads):
     raise RuntimeError('PREFLIGHT_ENCODER_ALL_ZERO_GRADIENT')
    if any(not bool(torch.isfinite(x).all()) for x in grads):
     raise RuntimeError('PREFLIGHT_ENCODER_NON_FINITE_GRADIENT')
    if mode=='GATED' and bool(torch.any(av>0)):
     gate_grad=net.gate[0].weight.grad
     if gate_grad is None or not bool(torch.isfinite(gate_grad).all()):
      raise RuntimeError('PREFLIGHT_GATE_MISSING_OR_NONFINITE_GRADIENT')
    optimizer.zero_grad(set_to_none=True)
    audit['passes_completed']=repeat+1
   audit['status']='PASS_TWO_BACKWARDS'
   dump(audit,preflight_file)
   log('AUTOGRAD_PREFLIGHT_PASS',fold,seed,mode,checkpoint_policy)
   # Retain zero gradients and re-seed for actual experiment reproducibility.
   s34.seedall(seed+fold*2000)
   return audit
  except BaseException as e:
   audit['status']='FAILED';audit['error']=repr(e)
   dump(audit,preflight_file)
   raise
  finally:
   optimizer.zero_grad(set_to_none=True)
   del batch

 try:
  preflight_audit=real_autograd_preflight()
 except RuntimeError as e:
  # Automatic safe fallback only for the exact graph-lifetime/checkpointing failure.
  message=str(e).lower()
  graph_failure=('backward through the graph a second time' in message or
                 'reentrant' in message or 'checkpointerror' in message)
  if checkpoint_policy!='non_reentrant' or not graph_failure:
   raise
  log('AUTOGRAD_PREFLIGHT_FALLBACK_DISABLE_CHECKPOINTING',repr(e))
  dump({'previous_checkpoint_policy':checkpoint_policy,'failure':str(e)},
       pathlib.Path(cache_dir)/f'AUTOGRAD_PREFLIGHT_{mode}_FALLBACK_REASON.json')
  enc.gradient_checkpointing_disable()
  checkpoint_policy='disabled_after_preflight_graph_error'
  preflight_audit=real_autograd_preflight()
 best_score=-1e12;best_epoch=0;history=[]
 best_path=pathlib.Path(cache_dir)/f'best_{mode}_fold{fold}_seed{seed}.pt'
 for epoch in range(CONFIG['epochs']):
  net.train();optimizer.zero_grad(set_to_none=True);tot=0.;i=0
  for step,bt in enumerate(dl):
   ctx={k:v.to('cuda') for k,v in bt['ctx'].items()}
   rp={k:v.to('cuda') for k,v in bt['rep'].items()}
   av=bt['available'].to('cuda');target=bt['y'].to('cuda')
   with torch.autocast('cuda',dtype=torch.float16):f,c,r,g=net(ctx,rp,av)
   loss=focal_loss(f,target,weights) + CONFIG['aux_loss_weight']*(
           focal_loss(c,target,weights)+focal_loss(r,target,weights))
   scaler.scale(loss/CONFIG['grad_accum']).backward()
   if (step+1)%CONFIG['grad_accum']==0 or step+1==len(dl):
    scaler.unscale_(optimizer);torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
    scaler.step(optimizer);scaler.update();sched.step();optimizer.zero_grad(set_to_none=True)
   tot+=float(loss.detach().cpu());i+=1
  v=predict(va)[0]
  score=float(s34.val_score(np.asarray(valid_y,dtype=int),v,np.asarray(valid_events,dtype=str)))
  history.append({'epoch':epoch+1,'loss':tot/max(i,1),'inner_validation_score':score})
  log(mode,'fold',fold,'seed',seed,'epoch',epoch+1,'validation',score)
  # No test prediction is made until best checkpoint is locked based on inner validation.
  if score>best_score+1e-9:
   best_score=score;best_epoch=epoch+1
   torch.save(net.state_dict(),best_path)
 net.load_state_dict(torch.load(best_path,map_location='cuda',weights_only=True))
 val=predict(va);test=predict(te)
 checkpoint_sha=sha(best_path)
 del net,enc,optimizer,scaler,dl,va,te
 torch.cuda.empty_cache()
 best_path.unlink(missing_ok=True)
 return {'val':val[0],'test':test[0], 'val_context':val[1],'test_context':test[1],
         'val_reply':val[2],'test_reply':test[2],'val_gate':val[3],'test_gate':test[3]}, {'mode':mode,'history':history,'best_epoch':best_epoch,'checkpoint_sha256':checkpoint_sha,'train_class_counts':counts.tolist(),
         'checkpoint_policy':checkpoint_policy,'real_model_autograd_preflight':preflight_audit}

def choose_calibration(p,y,group):
 best=None;allrows=[]
 for so in CONFIG['support_odds']:
  for do in CONFIG['deny_odds']:
   pp=s35.calibrate(s34.norm(p),so,do)
   score=float(s34.val_score(y,pp,group))
   complexity=abs(math.log(so))+abs(math.log(do))
   record={'support_odds':float(so),'deny_odds':float(do),'validation_score':score,
           'validation_macro_f1':float(f1_score(y,pp.argmax(1),labels=range(4),average='macro',zero_division=0))}
   allrows.append(record)
   key=(round(score,9),-complexity)
   if best is None or key>best[0]:best=(key,record)
 return best[1],allrows

def apply_calibration(p,param):return s35.calibrate(s34.norm(p),param['support_odds'],param['deny_odds'])

def probability_rows(frame,fold,seed,model,p):
 return s36.pred_rows(frame,seed,fold,model,p)

def input_audit(cases,stage34_splits,out):
 if cases.post_id.duplicated().any():raise RuntimeError('DUPLICATE_POST_ID')
 if len(cases)!=6636 or cases.event_group.nunique()!=49:raise RuntimeError('REFERENCE_COHORT_CHANGED')
 folds,audit=s34.split_event_group(cases)
 if not np.array_equal(audit.test_n.to_numpy(),stage34_splits.test_n.to_numpy()):
  raise RuntimeError('STAGE34_TEST_FOLD_CHANGED')
 for tr,te in folds:
  if set(cases.iloc[tr].root_id)&set(cases.iloc[te].root_id):raise RuntimeError('ROOT_LEAKAGE')
  if set(cases.iloc[tr].event_group)&set(cases.iloc[te].event_group):raise RuntimeError('EVENT_LEAKAGE')
 csv(audit,pathlib.Path(out)/'EVENT_SPLIT_AUDIT.csv')
 return folds

def research(stage23,ref34,ref35,out,mode='all'):
 out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
 dump(CONFIG,out/'FROZEN_STAGE37_PROTOCOL.json')
 for p in (stage23,ref34,ref35):
  if not zipfile.is_zipfile(p):raise RuntimeError('NOT_ZIP:'+str(p))
 if mode=='selftest':return selftest(out)
 ids,nli,checkpoints,locked,stage34_splits=s35.read_frozen_reference(ref34)
 s34.PINNED_MODEL_REVISIONS.update(checkpoints)
 cases=s32.reconstruct(stage23,out).sort_values('post_id').reset_index(drop=True)
 if set(ids.post_id.astype(str))!=set(cases.post_id.astype(str)):
  raise RuntimeError('ID_COHORT_MISMATCH')
 folds=input_audit(cases,stage34_splits,out)
 contexts,replies,present=input_views(cases)
 audit={'post_count':len(cases),'event_count':int(cases.event_group.nunique()),
        'reply_non_empty':int(sum(bool(s and s!='[empty reply]') for s in replies)),
        'root_context_available':int(np.sum(present)),
        'note':'No post labels used to construct input text or targets.'}
 dump(audit,out/'INPUT_CONTEXT_AUDIT.json')
 if mode=='audit':
  dump({'status':'INPUT_AUDIT_ONLY_NO_GPU_RESULTS',**audit},out/'STAGE37_SUMMARY.json');return
 s34.check_gpu()
 import torch,transformers
 dump({'cuda':torch.version.cuda,'torch':torch.__version__,'transformers':transformers.__version__},out/'ENVIRONMENT.json')
 foldmap={str(cases.iloc[k].post_id):i for i,(_,te) in enumerate(folds) for k in te}
 fingerprint=hashlib.sha256((sha(stage23)+sha(ref34)+sha(ref35)+sha(__file__)+json.dumps(CONFIG,sort_keys=True)).encode()).hexdigest()
 dump({'fingerprint':fingerprint},out/'CHECKPOINT_FINGERPRINT.json')
 cache=out/'checkpoint_preds';cache.mkdir(exist_ok=True)
 rows=[];logs=[];trainlogs=[];gateaudit=[]
 for fold,(tri,tei) in enumerate(folds):
  outer=cases.iloc[tri].reset_index(drop=True)
  test=cases.iloc[tei].reset_index(drop=True)
  test_unlabeled=test.drop(columns=['label','gold_id'],errors='ignore')
  for seed in SEEDS:
   tr,va=s34.inner_event_split(outer,seed,fold)
   if set(tr.event_group)&set(va.event_group):raise RuntimeError('INNER_SPLIT_LEAKAGE')
   if set(va.event_group)&set(test.event_group):raise RuntimeError('VAL_OUTER_LEAKAGE')
   va_unlabeled=va.drop(columns=['label','gold_id'],errors='ignore')
   yva=va.label.map(L2I).to_numpy(int)
   gva=va.event_group.astype(str).to_numpy()
   foldcache=cache/f'fold{fold}_seed{seed}';foldcache.mkdir(parents=True,exist_ok=True)
   predictions={}
   for arm in ('STATIC','GATED'):
    arrfile=foldcache/(arm+'.npz');metafile=foldcache/(arm+'.json')
    if arrfile.exists() and metafile.exists() and json.loads(metafile.read_text()).get('fingerprint')==fingerprint:
     zz=np.load(arrfile,allow_pickle=False);data={k:zz[k] for k in zz.files}
     logdata=json.loads(metafile.read_text())['training'];log('CACHE_HIT',fold,seed,arm)
    else:
     data,logdata=train_model(tr,va_unlabeled,yva,gva,test_unlabeled,fold,seed,arm,foldcache)
     temp=foldcache/(arm+'.tmp.npz');np.savez_compressed(temp,**data);os.replace(temp,arrfile)
     dump({'fingerprint':fingerprint,'training':logdata,'train_n':len(tr),'val_n':len(va),'test_n':len(test)},metafile)
    for k in ('val','test','val_context','test_context','val_reply','test_reply'):
     if data[k].shape!=(len(va) if k.startswith('val') else len(test),4):raise RuntimeError('BAD_PROB_SHAPE:'+k)
     if not np.allclose(data[k].sum(axis=1),1.,atol=1e-4):raise RuntimeError('INVALID_PROBABILITY:'+k)
    predictions[arm]=data
    trainlogs.append({'fold':fold,'seed':seed,'arm':arm,**logdata})
    name='DUAL_GATE' if arm=='GATED' else 'DUAL_STATIC'
    rows.append(probability_rows(test_unlabeled,fold,seed,name,data['test']))
    gateaudit.append({'fold':fold,'seed':seed,'arm':arm,'gate_mean':float(data['test_gate'].mean()),
       'gate_std':float(data['test_gate'].std()),'gate_q05':float(np.quantile(data['test_gate'],.05)),
       'gate_q95':float(np.quantile(data['test_gate'],.95))})
    param,grid=choose_calibration(data['val'],yva,gva)
    rows.append(probability_rows(test_unlabeled,fold,seed,name+'_CAL',apply_calibration(data['test'],param)))
    logs.append({'fold':fold,'seed':seed,'model':name+'_CAL','chosen':param,'grid':grid,
         'validation_events':int(va.event_group.nunique()),'validation_n':len(va)})
    if arm=='GATED':
     for suffix in ('REPLY_ONLY','CONTEXT_ONLY'):
      k='test_reply' if suffix=='REPLY_ONLY' else 'test_context'
      rows.append(probability_rows(test_unlabeled,fold,seed,'DUAL_GATE_'+suffix,data[k]))
   csv(pd.concat(rows,ignore_index=True),out/'PROGRESS_PREDICTIONS_NO_GOLD.csv')
   dump(logs,out/'INNER_EVENT_CALIBRATION_LOG.json')
   log('FOLD_DONE',fold,seed)
 predictions=pd.concat(rows,ignore_index=True)
 refs=s36.matched_reference(ref35,cases,foldmap)
 if set(refs.columns)!=set(predictions.columns):refs=refs[predictions.columns]
 pred=pd.concat([predictions,refs],ignore_index=True)
 # Outer gold is joined only after all model fitting/calibration and predictions complete.
 gold=cases[['post_id','label']].copy();gold['gold_id']=gold.label.map(L2I).astype(int)
 pred=pred.merge(gold[['post_id','gold_id']],on='post_id',how='left',validate='many_to_one')
 if pred.gold_id.isna().any():raise RuntimeError('MISSING_GOLD')
 for (name,seed),g in pred.groupby(['model','seed']):
  if len(g)!=len(cases) or g.post_id.nunique()!=len(cases):raise RuntimeError('OOF_INCOMPLETE:'+name)
 csv(pred,out/'STAGE37_EVENT_DISJOINT_OOF_PREDICTIONS_PRIVATE.csv')
 met=[];per=[];platform=[];cm=[]
 for (name,seed),g in pred.groupby(['model','seed']):
  met.append({'model':name,'seed':int(seed),'n':len(g),**s35.group_metrics(g.gold_id,g.pred_id,g.event_group)})
  ff=f1_score(g.gold_id,g.pred_id,labels=[0,1,2,3],average=None,zero_division=0)
  for k,label in enumerate(LABELS):per.append({'model':name,'seed':seed,'label':label,'f1':float(ff[k]),'n':int((g.gold_id==k).sum())})
  for platform_name,g2 in g.groupby('platform'):
   platform.append({'model':name,'seed':int(seed),'platform':platform_name,'n':len(g2),
                    **s35.group_metrics(g2.gold_id,g2.pred_id,g2.event_group)})
  c=confusion_matrix(g.gold_id,g.pred_id,labels=range(4))
  for i,l1 in enumerate(LABELS):
   for j,l2 in enumerate(LABELS):cm.append({'model':name,'seed':int(seed),'gold':l1,'pred':l2,'n':int(c[i,j])})
 met=pd.DataFrame(met);per=pd.DataFrame(per);platform=pd.DataFrame(platform)
 csv(met,out/'PAPER_TABLE_01_MODEL_METRICS.csv');csv(per,out/'PAPER_TABLE_02_PER_CLASS.csv')
 csv(platform,out/'PAPER_TABLE_03_PLATFORM.csv');csv(pd.DataFrame(cm),out/'PAPER_TABLE_04_CONFUSION.csv')
 mean=met.groupby('model',as_index=False)[['macro_f1','support_f1','deny_f1','event_balanced_macro_f1','weighted_f2']].mean()
 csv(mean,out/'PAPER_TABLE_05_MEAN_SEEDS.csv')
 ci=[]
 for j,(a,b) in enumerate(CONFIG['primary_comparisons']):ci.extend(s35.paired_ci(pred,a,b,B=CONFIG['bootstrap'],seed=3742+j))
 ci=pd.DataFrame(ci);csv(ci,out/'PAPER_TABLE_06_PAIRED_EVENT_CI.csv')
 csv(pd.DataFrame(gateaudit),out/'CONTEXT_GATE_DIAGNOSTICS.csv')
 dump(logs,out/'INNER_EVENT_CALIBRATION_LOG.json');dump(trainlogs,out/'TRAINING_LOGS.json')
 summary={'status':'COMPLETED_EXPLORATORY_DUAL_VIEW_EVENT_CV','n':int(len(cases)),
          'n_events':int(cases.event_group.nunique()),'seeds':SEEDS,
          'n_neural_fine_tunings':len(SEEDS)*len(folds)*2,
          'mean_macro_f1':dict(zip(mean.model,mean.macro_f1)),
          'primary_paired_macro_f1':ci[ci.metric=='macro_f1'].to_dict('records'),
          'external_holdout':'NOT_RUN','source_protocol':'Same three event-disjoint folds as Stage35',
          'publication_gate':'NEED_NEW_INDEPENDENT_TEST_AND_SAME_PROTOCOL_REIMPLEMENTATION_OF_PUBLISHED_BASELINES',
          'warning':'Stage37 cannot prove SOTA on the historical held-out SemEval-2019 test from these CV results.'}
 dump(summary,out/'STAGE37_SUMMARY.json')
 (out/'PAPER_READINESS_AND_LIMITATIONS.md').write_text(
  '# Stage37 manuscript gate\n\nThe core test is DUAL_GATE_CAL versus DUAL_STATIC_CAL '
  'under identical encoder, input views, training budget, outer event folds, and seed.\n\n'
  'Stages 30-37 repeatedly explored the same cohort. All confidence intervals are retrospective/exploratory, not independent.\n'
  'Stage35 predictions are **locked reporting-only controls**, never fit inputs.\n'
  'The separate reply-only and context-only predictions come from a trained gated model; '
  'they are mechanistic probes and are not independently retrained baselines.\n'
  'A result on official RumourEval 2019 must be measured on the same official test before comparing with BUT-FIT 0.6167.\n'
  'This alternative does not claim symbolic OWL reasoning improves predictive accuracy.\n',encoding='utf-8')
 return summary

def selftest(out):
 import torch
 from torch import nn
 from torch.utils.checkpoint import checkpoint
 class Toy(nn.Module):
  def __init__(self):super().__init__();self.emb=nn.Embedding(10,16);self.weight=nn.Parameter(torch.eye(16));self.config=type('C',(),{'hidden_size':16})()
  def forward(self,input_ids,attention_mask=None):
   hidden=self.emb(input_ids)
   # Mirrors non-reentrant checkpointing on the encoder reused twice in one forward.
   hidden=checkpoint(lambda t: torch.tanh(t @ self.weight),hidden,use_reentrant=False)
   return type('R',(),{'last_hidden_state':hidden})()
 torch.manual_seed(37);cx={'input_ids':torch.randint(0,10,(5,12))}
 rp={'input_ids':torch.randint(0,10,(5,8))}
 y=torch.tensor([0,1,2,3,0]);w=torch.tensor([1.,2.,1.,1.])
 z=[]
 for arm in ('STATIC','GATED'):
  model=build_network(Toy(),16,arm)
  mixed,c,r,g=model(cx,rp,torch.ones(5))
  assert mixed.shape==(5,4) and g.shape==(5,1)
  assert bool(torch.isfinite(mixed).all())
  optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3)
  loss=focal_loss(mixed,y,w)
  loss.backward()
  assert any(p.grad is not None for p in model.enc.parameters())
  optimizer.step();optimizer.zero_grad(set_to_none=True)
  # Crucial: a fresh second forward/backward must also succeed with shared checkpointed encoder.
  mixed2,c2,r2,g2=model(cx,rp,torch.ones(5))
  loss2=focal_loss(mixed2,y,w)
  loss2.backward()
  assert any(p.grad is not None for p in model.enc.parameters())
  optimizer.step();optimizer.zero_grad(set_to_none=True)
  if arm=='STATIC':assert torch.allclose(g,torch.full_like(g,.5))
  else:assert bool(torch.isfinite(g).all())
  z.append({'arm':arm,'loss':float(loss.detach()),'gate_mean':float(g.mean().detach())})
 rng=np.random.default_rng(37)
 p=rng.random((100,4));p=p/p.sum(1,keepdims=True)
 labels=rng.integers(0,4,100);groups=np.asarray([f'ev{i//10}' for i in range(100)])
 p0,grid=choose_calibration(p,labels,groups)
 pp=apply_calibration(p,p0)
 assert np.isfinite(pp).all() and np.allclose(pp.sum(1),1.)
 dump({'status':'PASS_SYNTHETIC_NON_REENTRANT_TWO_BACKWARDS','arms':z,'calibration_grid':len(grid)},pathlib.Path(out)/'STAGE37_SELFTEST.json')
 return z

def pack(out,target):
 out=pathlib.Path(out)
 with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for f in sorted(out.rglob('*')):
   if f.is_file() and 'source_cache' not in f.parts and f.suffix!='.pt':z.write(f,f.relative_to(out))

def main():
 p=argparse.ArgumentParser()
 p.add_argument('--stage23',required=True);p.add_argument('--ref34',required=True)
 p.add_argument('--ref35',required=True);p.add_argument('--out',required=True)
 p.add_argument('--mode',choices=['all','audit','selftest'],default='all')
 a=p.parse_args();out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
 status=0
 # Prevent stale summaries / failure flags from previous interrupted Kaggle sessions.
 for stale in ('STAGE37_FAILURE.json','STAGE37_SUMMARY.json'):
  (out/stale).unlink(missing_ok=True)
 try:research(a.stage23,a.ref34,a.ref35,out,a.mode)
 except Exception as e:
  status=1;log('FATAL',traceback.format_exc());dump({'status':'FAILED_NOT_COMPLETED','error':str(e),
                 'traceback':traceback.format_exc()},out/'STAGE37_FAILURE.json')
 finally:
  archive=out.parent/'IEEE_TCSS_STAGE37_ONE_RUN_RESULTS.zip';pack(out,archive)
  log('ARCHIVE',archive,archive.stat().st_size)
 return status
if __name__=='__main__':sys.exit(main())
