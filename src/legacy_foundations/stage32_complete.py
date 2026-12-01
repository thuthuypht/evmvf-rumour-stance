#!/usr/bin/env python3
"""IEEE TCSS Stage32: complementary-loss pair classifiers and held-out test audit.

SCIENTIFIC STATUS: Exploratory after Stages 25-30. This does not establish
ontology-specific prediction gains. The public Hugging Face TEST CSV is a
DERIVATIVE RELEASE, not guaranteed identical to the official RumourEval 2019
scoring key. No test labels are used for training, model choice or calibration.
"""
from __future__ import annotations
import os,sys,io,zipfile,hashlib,json,re,pathlib,random,time,traceback,collections,argparse,shutil
import numpy as np,pandas as pd
import stage25_common as common
from sklearn.metrics import f1_score,confusion_matrix,accuracy_score
from sklearn.model_selection import GroupShuffleSplit

LABELS=['support','deny','query','comment']; L2I={x:i for i,x in enumerate(LABELS)}
SEEDS=[42,123,2025]
TEST_URL='https://huggingface.co/datasets/strombergnlp/rumoureval_2019/resolve/c9c0c7279d591d2fa4d692501d85f4e46d4b0572/rumoureval2019_test.csv'
TEST_SHA='7d103bfb55cdef3b0d26c481ceb772159ae824aa15bf26e8b26dc87a58c55508'
CONFIG=dict(stage='32',seeds=SEEDS,model='microsoft/MiniLM-L12-H384-uncased',epochs=3,learning_rate=2e-5,
 batch_size=24,infer_batch_size=64,max_length=192,weight_decay=.01,inner_fraction=.20,
 inner_candidates=120,blend_weights=[0.,.25,.50,.75,1.],deny_odds=[.8,1.,1.35,1.8,2.4],
 selection_metric='macro_f1 + 0.25*deny_f1 + 0.10*event_balanced_macro_f1',
 bootstrap=750,arms=['UNIFORM_CE','MILD_EVENT_CLASS_FOCAL'],
 status='EXPLORATORY_AFTER_PREVIOUS_STAGES_NOT_A_BLIND_PROSPECTIVE_STUDY',
 source='RumourEval 2019 published train/dev; HF public derivative test; no historical CatBoost external test')

def log(*xs):print('[STAGE32]',*xs,flush=True)
def dump(o,path):pathlib.Path(path).write_text(json.dumps(o,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for c in iter(lambda:f.read(1<<20),b''):h.update(c)
 return h.hexdigest()
def outzip(out,dest):
 with zipfile.ZipFile(dest,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for p in sorted(pathlib.Path(out).rglob('*')):
   if p.is_file() and p.resolve()!=pathlib.Path(dest).resolve() and 'source_cache' not in p.parts:
    z.write(p,p.relative_to(out).as_posix())
def safe_csv(df,path):df.to_csv(path,index=False,encoding='utf-8-sig')
def normalized(s):return re.sub(r'\s+',' ',re.sub(r'https?://\S+','',str(s).lower())).strip()
def digest(s):return hashlib.sha256(normalized(s).encode()).hexdigest()

def metrics(y,p,groups=None):
 y=np.asarray(y,dtype=int);p=np.asarray(p,dtype=int)
 f=f1_score(y,p,labels=[0,1,2,3],average=None,zero_division=0)
 d={'macro_f1':float(f.mean()),'deny_f1':float(f[1]),'query_f1':float(f[2]),'accuracy':float((y==p).mean())}
 if groups is not None:
  groups=pd.Series(np.asarray(groups).astype(str)); cnt=groups.value_counts()
  w=groups.map(lambda v:1/float(cnt[v])).to_numpy(float)
  d['event_balanced_macro_f1']=float(f1_score(y,p,labels=[0,1,2,3],average='macro',sample_weight=w,zero_division=0))
 return d

def calibrate_probs(a,b,weight_b,deny_odds):
 p=(1-weight_b)*np.asarray(a,float)+weight_b*np.asarray(b,float)
 p=np.maximum(p,1e-8);p/=p.sum(1,keepdims=True)
 p[:,1]*=deny_odds;p/=p.sum(1,keepdims=True)
 return p

def choose_params(y,grp,a,b):
 base=metrics(y,a.argmax(1),grp)
 rows=[]
 for w in CONFIG['blend_weights']:
  for odds in CONFIG['deny_odds']:
   p=calibrate_probs(a,b,w,odds);m=metrics(y,p.argmax(1),grp)
   # Guard against sacrificing overall quality to an aggressive denial threshold.
   allowed=(m['macro_f1']>=base['macro_f1']-.012 and
            m['event_balanced_macro_f1']>=base['event_balanced_macro_f1']-.020)
   val=m['macro_f1']+.25*m['deny_f1']+.1*m['event_balanced_macro_f1']
   rows.append(dict(w=float(w),odds=float(odds),eligible=bool(allowed),utility=float(val),**m))
 valid=[r for r in rows if r['eligible']]
 chosen=max(valid or rows,key=lambda x:(x['utility'],-abs(x['odds']-1.0),-x['w']))
 return chosen,rows,base

def select_inner(cases,seed):
 y=cases.label.map(L2I).to_numpy(int);g=cases.event_group.astype(str).to_numpy()
 spl=GroupShuffleSplit(n_splits=CONFIG['inner_candidates'],test_size=CONFIG['inner_fraction'],random_state=int(seed)+212)
 candidates=[]
 for tr,va in spl.split(np.zeros(len(cases)),y,g):
  c1=np.bincount(y[tr],minlength=4);c2=np.bincount(y[va],minlength=4)
  if min(c1)<10 or min(c2)<5:continue
  p1=c1/c1.sum();p2=c2/c2.sum()
  score=abs(len(va)/len(y)-.20)*2+float(np.abs(p2-p1).sum())
  candidates.append((score,tr,va))
 if not candidates:raise RuntimeError('NO_VALID_EVENT_DISJOINT_INNER_SPLIT')
 tr,va=min(candidates,key=lambda x:x[0])[1:]
 assert not(set(g[tr])&set(g[va]))
 return cases.iloc[tr].reset_index(drop=True),cases.iloc[va].reset_index(drop=True)

def read_references(ref26,ref27,out):
 with zipfile.ZipFile(ref26) as z: a=pd.read_csv(io.BytesIO(z.read('OOF_REFERENCE.csv')),dtype={'post_id':str,'event_group':str})
 with zipfile.ZipFile(ref27) as z: b=pd.read_csv(io.BytesIO(z.read('STAGE27_NEW_OOF.csv')),dtype={'post_id':str,'event_group':str})
 a=a[a.model=='B8_CONTEXT_CALIB'].copy();b=b[b.model=='S27_NO_PARENT'].copy()
 x=a.merge(b,on=['post_id','seed'],suffixes=('_b8','_s27'),validate='one_to_one')
 assert len(x)==6636*3
 for c in ['event_group','label','gold_id','fold']:
  assert (x[f'{c}_b8'].astype(str)==x[f'{c}_s27'].astype(str)).all(),f'REFERENCE_MISMATCH_{c}'
 rows=[]; probs=['p_'+z for z in LABELS]
 pa=x[[p+'_b8' for p in probs]].to_numpy(float)
 pb=x[[p+'_s27' for p in probs]].to_numpy(float)
 y=x.gold_id_b8.to_numpy(int)
 for mix in [0.,.25,.5,.75,1.]:
  m=metrics(y,calibrate_probs(pb,pa,mix,1).argmax(1),x.event_group_b8)
  rows.append({'weight_stage26':mix,**m,'status':'POST_HOC_DIAGNOSTIC_NOT_INDEPENDENT_CONFIRMATION'})
 safe_csv(pd.DataFrame(rows),out/'STAGE26_27_POSTHOC_BLEND_EXPLORATORY.csv')
 return {'reference_rows':int(len(x)),'seeds':sorted(x.seed.astype(int).unique().tolist()),
         'status':'VERIFIED_LOCKED_OOF_POSTHOC_ONLY'}

def reconstruct(stage23,out):
 labs,meta=common.unpack_stage23(stage23)
 archives={};dl=[]
 for name,conf in common.EXPECTED.items():
  p,r=common.acquire(name,conf,out/'source_cache');dl.append(r)
  if p is not None:archives[name]=zipfile.ZipFile(p)
 safe_csv(pd.DataFrame(dl),out/'SOURCE_ARCHIVE_ACQUISITION.csv')
 if len(archives)!=len(common.EXPECTED):raise RuntimeError('VERIFIED_RUMOUREVAL_ARCHIVES_UNAVAILABLE')
 try: posts,err,reddit,methods=common.reconstruct_posts(archives,meta)
 finally:
  for z in archives.values():z.close()
 safe_csv(err if not err.empty else pd.DataFrame(columns=['error']),out/'POST_PARSE_ERRORS.csv')
 safe_csv(reddit,out/'REDDIT_RECOVERY.csv')
 cases=common.make_cases(labs,posts)
 cases=cases[cases.eligible].copy().reset_index(drop=True)
 if len(cases)!=6636 or cases.event_group.nunique()!=49:
  raise RuntimeError(f'FROZEN_COHORT_CHANGED n={len(cases)},events={cases.event_group.nunique()}')
 return cases

def load_test(out):
 """Exact-SHA pinned derivative CSV. No 'all texts nonempty' assertion.

 Only nonempty root/reply pairs are eligible for paired stance inference. Any
 restoration of a missing root must come from the SAME explicit source/root ID
 and a nonempty text in another released row; otherwise the row is excluded.
 Test gold is used solely for descriptive counts and final evaluation, not
 threshold selection, training, or model selection.
 """
 source=None; candidates=[]
 for d in ['/kaggle/input','/mnt/data',str(out/'source_cache')]:
  r=pathlib.Path(d)
  if r.is_dir():
   candidates.extend(list(r.rglob('rumoureval2019_test.csv'))[:30])
 for p in candidates:
  if sha(p)==TEST_SHA:source=p;break
 if source is None:
  from urllib.request import urlopen,Request
  p=out/'source_cache'/'rumoureval2019_test.csv';p.parent.mkdir(parents=True,exist_ok=True)
  req=Request(TEST_URL,headers={'User-Agent':'Mozilla/5.0 Stage32-science/1.0'})
  try:
   with urlopen(req,timeout=120) as r,open(p,'wb') as f:shutil.copyfileobj(r,f)
   if sha(p)!=TEST_SHA:raise RuntimeError('TEST_CSV_SHA256_MISMATCH')
   source=p
  except Exception:
   p.unlink(missing_ok=True);raise
 d=pd.read_csv(source,keep_default_na=False,dtype=str)
 needed=['source_text','reply_text','label']
 if any(s not in d for s in needed):
  raise RuntimeError(f'TEST_COLUMNS_INCOMPATIBLE: need={needed}, got={list(d.columns)}')
 if not 1000<=len(d)<=5000:raise RuntimeError(f'UNEXPECTED_TEST_DATA_SIZE={len(d)}')
 d['test_row_id']=np.arange(len(d),dtype=int)
 d['label']=d.label.astype(str).str.lower().str.strip()
 d['root_text']=d.source_text.map(common.clean_text)
 d['post_text']=d.reply_text.map(common.clean_text)
 raw_missing_root=(d.root_text.str.len()==0).copy()
 # Strict root recovery: only explicit source_id/root_id group, never row id or fuzzy similarity.
 recovered=[]; grp_col=next((s for s in ['source_id','root_id','source_post_id','root_post_id'] if s in d),None)
 if grp_col:
  key=d[grp_col].astype(str).str.strip()
  nonempty=d[(key!='') & (d.root_text.str.len()>0)]
  for k,g in nonempty.groupby(grp_col,sort=False):
   tx=sorted(set(g.root_text.tolist()))
   if len(tx)!=1:continue
   ii=d.index[(key==str(k)) & (d.root_text.str.len()==0)]
   for j in ii:
    d.at[j,'root_text']=tx[0];recovered.append(int(j))
 d['gold_label_known']=d.label.isin(LABELS)
 d['root_available']=d.root_text.str.len()>0
 d['reply_available']=d.post_text.str.len()>0
 d['eligible']=d.gold_label_known & d.root_available & d.reply_available
 d['exclusion_reason']=np.select([
  ~d.gold_label_known,
  ~d.root_available & ~d.reply_available,
  ~d.root_available,
  ~d.reply_available],
  ['UNKNOWN_STANCE_LABEL','MISSING_BOTH_TEXTS','MISSING_ROOT_TEXT','MISSING_REPLY_TEXT'],default='ELIGIBLE')
 quality=d[['test_row_id','label','gold_label_known','root_available','reply_available','eligible','exclusion_reason']].copy()
 quality['root_len']=d.root_text.str.len().to_numpy()
 quality['reply_len']=d.post_text.str.len().to_numpy()
 quality['root_sha256']=d.root_text.map(lambda v: hashlib.sha256(str(v).encode()).hexdigest() if v else '').to_numpy()
 quality['reply_sha256']=d.post_text.map(lambda v: hashlib.sha256(str(v).encode()).hexdigest() if v else '').to_numpy()
 quality['root_recovered_from_explicit_source_id']=d.test_row_id.isin(recovered).to_numpy()
 safe_csv(quality,out/'TEST_ROW_QUALITY_AUDIT.csv')
 safe_csv(quality.loc[~quality.eligible],out/'TEST_EXCLUDED_ROWS.csv')
 class_tab=d.groupby(['label','exclusion_reason'],dropna=False).size().reset_index(name='n')
 safe_csv(class_tab,out/'TEST_EXCLUSION_BY_LABEL.csv')
 n_all=len(d);n_ok=int(d.eligible.sum());n_bad=n_all-n_ok
 log('TEST_PREFLIGHT','total',n_all,'eligible',n_ok,'excluded',n_bad,
     'root_missing_initial',int(raw_missing_root.sum()),'root_recovered',len(recovered))
 # Set a conservative, explicit minimum; do not silently report heavily
 # filtered test data as if it were the complete official held-out set.
 if n_ok<max(300,int(.60*n_all)):
  dump({'status':'BLOCKED_LOW_TEST_TEXT_COVERAGE','rows_total':n_all,'rows_eligible':n_ok,
        'eligible_fraction':round(n_ok/n_all,6),
        'requirement':'at least 60% and >=300 complete pairs; research gate, not official benchmark rule'},
       out/'TEST_QUALITY_BLOCKER.json')
  raise RuntimeError('BLOCKED_LOW_TEST_TEXT_COVERAGE; see TEST_ROW_QUALITY_AUDIT.csv')
 d=d[d.eligible].copy().reset_index(drop=True)
 d['root_hash']=d.root_text.map(digest)
 d['pair_hash']=[digest(a+'<SEP>'+b) for a,b in zip(d.root_text,d.post_text)]
 manifest={'source':str(source),'sha256':sha(source),'original_rows':n_all,
  'retained_rows_before_overlap':n_ok,'excluded_missing_or_invalid':n_bad,
  'retention_fraction':float(n_ok/n_all),
  'missing_root_initial':int(raw_missing_root.sum()),'roots_recovered_same_explicit_id':len(recovered),
  'n_source_groups_pre_overlap':int(d.root_hash.nunique()),
  'release':'Public Hugging Face DERIVATIVE CSV. NOT authenticated official RumourEval test key.',
  'scientific_limit':'Performance applies to the retained complete-text cohort, not all original test rows.'}
 dump(manifest,out/'TEST_TEXT_QUALITY_SUMMARY.json')
 return d,manifest

def leakage_audit(train,test,out):
 tr_root={digest(s) for s in train.root_text}; te_root=set(test.root_hash)
 tr_pairs={digest(a+'<SEP>'+b) for a,b in zip(train.root_text,train.post_text)}
 both_root=tr_root&te_root
 pair_overlap=tr_pairs&set(test.pair_hash)
 stats=dict(train_unique_roots=len(tr_root),test_unique_roots=len(te_root),
           overlapping_root_text_groups=len(both_root),exact_duplicate_pairs=len(pair_overlap),
           test_rows_in_train_root=int(test.root_hash.isin(both_root).sum()),
           test_rows_exact_pair=int(test.pair_hash.isin(pair_overlap).sum()),
           confirmatory_status='BLOCKED_OVERLAP' if both_root or pair_overlap else 'EXACT_TEXT_OVERLAP_NOT_FOUND_STILL_NOT_PROSPECTIVE_BLIND')
 # Unsupervised near-duplicate SCREENING, not event-identity ground truth.
 from sklearn.feature_extraction.text import TfidfVectorizer
 tr_text=list(dict.fromkeys(normalized(x) for x in train.root_text if normalized(x)))
 te_text=list(dict.fromkeys(normalized(x) for x in test.root_text if normalized(x)))
 if tr_text and te_text:
  v=TfidfVectorizer(analyzer='char',ngram_range=(3,5),max_features=60000,dtype=np.float32)
  X=v.fit_transform(tr_text+te_text)
  sims=X[len(tr_text):] @ X[:len(tr_text)].T
  # 1-dimensional maximum similarity for each distinct test source.
  nearest=np.asarray(sims.max(axis=1).toarray()).ravel()
  stats['near_duplicate_source_groups_cosine_ge_095']=int((nearest>=.95).sum())
  stats['near_duplicate_source_groups_cosine_ge_090']=int((nearest>=.90).sum())
  stats['near_duplicate_source_groups_cosine_ge_080']=int((nearest>=.80).sum())
  stats['largest_root_cosine_similarity']=float(nearest.max())
  safe_csv(pd.DataFrame({'test_source_sha256':[digest(x) for x in te_text],
                         'max_train_root_char_tfidf_cosine':nearest}),out/'TRAIN_TEST_NEAR_DUPLICATE_SOURCE_SCREEN.csv')
  if stats['near_duplicate_source_groups_cosine_ge_095']:
   stats['confirmatory_status']='BLOCKED_POSSIBLE_SOURCE_OVERLAP_NEAR_DUPLICATE'
 dump(stats,out/'TRAIN_TEST_CONTAMINATION_AUDIT.json')
 return stats

def init_seed(seed):
 import torch
 seed=int(seed);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def text_pairs(df):
 return df.root_text.fillna('').astype(str).tolist(),df.post_text.fillna('').astype(str).tolist()

def train_predict(train,valid,test,seed,arm,run_label,out,smoke=False):
 """Fit exclusively on train; gold in test NEVER reaches this function."""
 import torch
 import torch.nn.functional as F
 from torch.utils.data import Dataset,DataLoader,WeightedRandomSampler
 from transformers import AutoTokenizer,AutoModelForSequenceClassification,get_linear_schedule_with_warmup
 if not torch.cuda.is_available() and not smoke:raise RuntimeError('GPU_T4_REQUIRED_FOR_TRAINING')
 device='cuda' if torch.cuda.is_available() else 'cpu'
 init_seed(seed)
 cache_dir=os.environ.get('HF_HOME','/kaggle/working/hf_cache')
 tok=AutoTokenizer.from_pretrained(CONFIG['model'],cache_dir=cache_dir,trust_remote_code=False)
 model=AutoModelForSequenceClassification.from_pretrained(CONFIG['model'],num_labels=4,
        ignore_mismatched_sizes=True,cache_dir=cache_dir,trust_remote_code=False).to(device)
 def tokds(frame,y=None):
  a,b=text_pairs(frame)
  texts=tok(a,text_pair=b,truncation='longest_first',max_length=CONFIG['max_length'],padding=False)
  class D(Dataset):
   def __len__(self):return len(a)
   def __getitem__(self,i):
    x={k:v[i] for k,v in texts.items()}
    if y is not None:x['labels']=int(y[i])
    return x
  return D()
 def collate(rows):
  yy=[r['labels'] for r in rows] if 'labels' in rows[0] else None
  d=tok.pad([{k:v for k,v in r.items() if k!='labels'} for r in rows],return_tensors='pt',padding=True,pad_to_multiple_of=8)
  if yy is not None:d['labels']=torch.tensor(yy,dtype=torch.long)
  return d
 y=train.label.map(L2I).to_numpy(int)
 n=np.bincount(y,minlength=4)
 if min(n)<5:raise RuntimeError('NOT_ALL_TRAIN_CLASSES_AVAILABLE')
 if arm=='MILD_EVENT_CLASS_FOCAL':
  c=train.event_group.value_counts().to_dict()
  sw=np.array([(1/max(n[yi],1))**.45*(1/max(c[ev],1))**.2 for yi,ev in zip(y,train.event_group)],float)
  sw=np.minimum(sw/max(sw.mean(),1e-12),8.0)
  gen=torch.Generator();gen.manual_seed(int(seed)+len(y)*17)
  sampler=WeightedRandomSampler(torch.from_numpy(sw).double(),num_samples=len(y),replacement=True,generator=gen)
  weights=np.minimum((len(y)/(4*np.maximum(n,1)))**.35,3.0).astype(float)
  weights=weights/weights.mean()
  alpha=torch.tensor(weights,dtype=torch.float32,device=device)
 else:
  sampler=None;alpha=None
 trainloader=DataLoader(tokds(train,y),batch_size=CONFIG['batch_size'],shuffle=(sampler is None),sampler=sampler,collate_fn=collate,num_workers=0)
 opt=torch.optim.AdamW(model.parameters(),lr=CONFIG['learning_rate'],weight_decay=CONFIG['weight_decay'])
 total=len(trainloader)*CONFIG['epochs']
 schedule=get_linear_schedule_with_warmup(opt,num_warmup_steps=max(1,int(.07*total)),num_training_steps=total)
 amp=device=='cuda';scaler=torch.amp.GradScaler('cuda',enabled=amp)
 losses=[]
 for epoch in range(CONFIG['epochs']):
  model.train();total_loss=0;seen=0
  for bt in trainloader:
   bt={k:v.to(device) for k,v in bt.items()};gold=bt.pop('labels')
   opt.zero_grad(set_to_none=True)
   with torch.autocast('cuda',dtype=torch.float16,enabled=amp):
    logits=model(**bt).logits.float()
    ce=F.cross_entropy(logits,gold,weight=alpha,reduction='none')
    if arm=='MILD_EVENT_CLASS_FOCAL':
     pt=torch.softmax(logits,1).gather(1,gold[:,None]).squeeze(1)
     loss=(((1-pt)**.8)*ce).mean()
    else:loss=ce.mean()
   scaler.scale(loss).backward();scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
   scaler.step(opt);scaler.update();schedule.step()
   seen+=len(gold);total_loss+=loss.item()*len(gold)
  losses.append(round(total_loss/max(seen,1),6));log('TRAIN',run_label,arm,'epoch',epoch+1,'loss',losses[-1])
 @torch.inference_mode()
 def infer(frame):
  model.eval();dl=DataLoader(tokds(frame),batch_size=CONFIG['infer_batch_size'],shuffle=False,collate_fn=collate,num_workers=0)
  output=[]
  for bt in dl:
   bt={k:v.to(device) for k,v in bt.items()}
   with torch.autocast('cuda',dtype=torch.float16,enabled=amp):ll=model(**bt).logits.float()
   output.append(torch.softmax(ll,dim=-1).cpu().numpy())
  return np.concatenate(output)
 v=infer(valid) if valid is not None else None
 t=infer(test)
 del model,opt,trainloader
 if torch.cuda.is_available():torch.cuda.empty_cache()
 return v,t,losses

def test_metrics_aggregate(pred,out):
 metrics_rows=[]; classrows=[]
 for (model,seed),g in pred.groupby(['model','seed']):
  y=g.gold_id.to_numpy(int);q=g.pred_id.to_numpy(int)
  m=metrics(y,q,g.source_hash)
  metrics_rows.append(dict(model=model,seed=seed,n=len(g),groups=g.source_hash.nunique(),**m))
  fs=f1_score(y,q,labels=[0,1,2,3],average=None,zero_division=0)
  for k,c in enumerate(LABELS):
   actual=y==k;classrows.append(dict(model=model,seed=seed,label=c,f1=float(fs[k]),recall=float((q[actual]==k).mean()),support=int(actual.sum())))
 metrics_df=pd.DataFrame(metrics_rows);class_df=pd.DataFrame(classrows)
 safe_csv(metrics_df,out/'PAPER_TABLE_01_HELDOUT_METRICS.csv')
 safe_csv(class_df,out/'PAPER_TABLE_02_PER_CLASS.csv')
 return metrics_df,class_df

def bootstrap_effects(pred,B=750):
 rng=np.random.default_rng(314159)
 models=['S31_UNIFORM_CE','S31_MILD_EVENT_CLASS_FOCAL','S31_INNER_CALIBRATED_BLEND']
 results=[]
 for a,b in [(models[2],models[0]),(models[2],models[1]),(models[1],models[0])]:
  pa=pred[pred.model==a];pb=pred[pred.model==b]
  j=pa.merge(pb,on=['test_row_id','seed'],suffixes=('_a','_b'),validate='one_to_one')
  assert (j.gold_id_a==j.gold_id_b).all()
  groups=j.source_hash_a.unique();seeds=sorted(j.seed.unique())
  idx={(g,s):j.index[(j.source_hash_a==g)&(j.seed==s)].to_numpy(int) for g in groups for s in seeds}
  index_values=j.index.to_numpy(); assert len(index_values)==len(j)
  # Turn labeled indices into position indices (pandas merge index is range).
  def effect(which,indices):
   y=j.gold_id_a.to_numpy(int)[indices]
   x=j.pred_id_a.to_numpy(int)[indices];z=j.pred_id_b.to_numpy(int)[indices]
   if which=='macro_f1':
    return float(f1_score(y,x,labels=[0,1,2,3],average='macro',zero_division=0)-f1_score(y,z,labels=[0,1,2,3],average='macro',zero_division=0))
   if which=='deny_f1':
    return float(f1_score(y,x,labels=[1],average='macro',zero_division=0)-f1_score(y,z,labels=[1],average='macro',zero_division=0))
  base=np.arange(len(j))
  for endpoint in ['macro_f1','deny_f1']:
   delta=effect(endpoint,base); draws=[]
   for _ in range(B):
    sampled_g=rng.choice(groups,size=len(groups),replace=True)
    sampled_s=rng.choice(seeds,size=len(seeds),replace=True)
    ii=np.concatenate([idx[(g,s)] for g in sampled_g for s in sampled_s])
    draws.append(effect(endpoint,ii))
   low,high=np.quantile(draws,[.025,.975])
   results.append(dict(a=a,b=b,endpoint=endpoint,delta=float(delta),ci_low=float(low),ci_high=float(high),
                       n_source_groups=len(groups),n_seeds=len(seeds),B=B,
                       status='EXPLORATORY_PUBLIC_DERIVATIVE_TEST_NOT_OFFICIAL_OR_PROSPECTIVE_BLIND'))
 return pd.DataFrame(results)

def figures(mm,cc,ci,out):
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 agg=mm.groupby('model',as_index=False)[['macro_f1','deny_f1','event_balanced_macro_f1']].mean()
 for fname,col,title in [('FIG_01_MACRO_F1.png','macro_f1','Held-out stance Macro-F1'),('FIG_02_DENY_F1.png','deny_f1','Held-out Deny F1'),('FIG_03_SOURCE_BALANCED_F1.png','event_balanced_macro_f1','Source-balanced Macro-F1')]:
  fig,ax=plt.subplots(figsize=(9,4));ax.barh(agg.model,agg[col]);ax.set_xlabel(col);ax.set_title(title);ax.set_xlim(0,max(.08,agg[col].max()*1.2));fig.tight_layout();fig.savefig(out/fname,dpi=160);plt.close(fig)
 if len(ci):
  h=ci[ci.endpoint=='macro_f1'];fig,ax=plt.subplots(figsize=(9,3.5))
  y=np.arange(len(h)); ax.errorbar(h.delta,y,xerr=[h.delta-h.ci_low,h.ci_high-h.delta],fmt='o');ax.set_yticks(y,[f'{a} – {b}' for a,b in zip(h.a,h.b)]);ax.axvline(0,ls='--',color='black');ax.set_xlabel('Paired delta Macro-F1');fig.tight_layout();fig.savefig(out/'FIG_04_PAIRED_CI.png',dpi=160);plt.close(fig)

def study(stage23,ref26,ref27,out,mode='all',smoke=False):
 out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
 hashes={p.name:sha(p) for p in map(pathlib.Path,[stage23,ref26,ref27])}
 dump(dict(config=CONFIG,input_sha256=hashes),out/'FROZEN_PROTOCOL_AND_MANIFEST.json')
 ref=read_references(ref26,ref27,out)
 dump(ref,out/'LOCKED_REFERENCE_VALIDATION.json')
 if mode=='audit':
  dump({'status':'AUDIT_ONLY_NO_NEW_GPU_TRAINING','reference':ref},out/'STAGE32_SUMMARY.json')
  return
 cases=reconstruct(stage23,out)
 dump({'n':len(cases),'events':int(cases.event_group.nunique()),'platform':cases.platform.value_counts().to_dict(),
       'class_counts':cases.label.value_counts().to_dict()},out/'TRAIN_COHORT_AUDIT.json')
 try:test,tmanifest=load_test(out)
 except Exception as e:
  dump({'status':'BLOCKED_TEST_DATASET_UNAVAILABLE','detail':str(e),'url':TEST_URL,'expected_sha256':TEST_SHA},out/'TEST_DATA_ACQUISITION_ERROR.json')
  raise RuntimeError('Cannot evaluate held-out test without verified CSV') from e
 dump(tmanifest,out/'TEST_DERIVATIVE_PROVENANCE.json')
 cont=leakage_audit(cases,test,out)
 # Main evaluable cohort must not reuse exact source text or pair present in released train/dev.
 tr_roots={digest(s) for s in cases.root_text}
 tr_pairs={digest(a+'<SEP>'+b) for a,b in zip(cases.root_text,cases.post_text)}
 contaminated=test.root_hash.isin(tr_roots)|test.pair_hash.isin(tr_pairs)
 safe_csv(test.loc[contaminated,['test_row_id','label','root_hash','pair_hash']],out/'TEST_EXCLUDED_EXACT_TRAIN_OVERLAP.csv')
 n_exact=int(contaminated.sum())
 if n_exact:
  log('TEST_OVERLAP',n_exact,'rows excluded before held-out evaluation')
 test=test.loc[~contaminated].copy().reset_index(drop=True)
 if len(test)<300 or test.root_hash.nunique()<5:
  dump({'status':'BLOCKED_TEST_AFTER_OVERLAP_FILTER','n_rows':len(test),'groups':int(test.root_hash.nunique())},
       out/'TEST_QUALITY_BLOCKER.json')
  raise RuntimeError('Too few independent source-text groups/rows after exclusion')
 tmanifest['n_after_exact_overlap_filter']=int(len(test))
 tmanifest['n_excluded_exact_train_overlap']=n_exact
 tmanifest['n_source_groups_after_filter']=int(test.root_hash.nunique())
 dump(tmanifest,out/'TEST_DERIVATIVE_PROVENANCE.json')
 # No test labels are passed to training/calibration/inference.
 test_inputs=test[['test_row_id','root_text','post_text','root_hash','pair_hash']].copy()
 pred=[];inner_audits=[]; train_logs=[]
 for seed in CONFIG['seeds']:
  tr,va=select_inner(cases,seed)
  assert not(set(tr.event_group)&set(va.event_group))
  info=dict(seed=int(seed),train_n=len(tr),val_n=len(va),train_events=int(tr.event_group.nunique()),val_events=int(va.event_group.nunique()))
  outdir=out/'probability_cache';outdir.mkdir(exist_ok=True)
  cache=outdir/f'seed_{seed}.npz'
  calibration=outdir/f'seed_{seed}_calibration.json'
  if cache.is_file() and calibration.is_file():
   data=np.load(cache)
   a_test=data['a_test'];b_test=data['b_test'];params=json.loads(calibration.read_text());log('RESTORED',seed)
  else:
   val_probs={};test_probs={}
   for arm in CONFIG['arms']:
    # Train on inner training for calibration, never on outer/derivative-test labels.
    v,_,lg=train_predict(tr,va,test_inputs.iloc[:1],seed,arm,f'inner_{seed}',out,smoke=smoke)
    # Refit on full released train+dev, with fixed architecture / epochs.
    _,p,lg2=train_predict(cases,None,test_inputs,seed,arm,f'final_{seed}',out,smoke=smoke)
    val_probs[arm]=v;test_probs[arm]=p
    train_logs.extend([dict(seed=seed,arm=arm,phase='inner',epoch_loss=lg),dict(seed=seed,arm=arm,phase='final',epoch_loss=lg2)])
   chosen,rows,basem=choose_params(va.label.map(L2I).to_numpy(int),va.event_group,val_probs['UNIFORM_CE'],val_probs['MILD_EVENT_CLASS_FOCAL'])
   params={'chosen':chosen,'candidates':rows,'baseline_inner':basem,**info}
   a_test=test_probs['UNIFORM_CE'];b_test=test_probs['MILD_EVENT_CLASS_FOCAL']
   np.savez_compressed(cache,a_test=a_test,b_test=b_test)
   dump(params,calibration)
  inner_audits.append(params)
  out_proba={
   'S31_UNIFORM_CE':a_test,
   'S31_MILD_EVENT_CLASS_FOCAL':b_test,
   'S31_INNER_CALIBRATED_BLEND':calibrate_probs(a_test,b_test,params['chosen']['w'],params['chosen']['odds'])}
  for name,p in out_proba.items():
   frame=pd.DataFrame({'test_row_id':test_inputs.test_row_id,'source_hash':test_inputs.root_hash,
                      'seed':int(seed),'model':name,'pred_id':p.argmax(1)})
   for i,lab in enumerate(LABELS):frame['p_'+lab]=p[:,i]
   pred.append(frame)
  safe_csv(pd.concat(pred,ignore_index=True),out/'PROGRESS_TEST_PREDICTIONS_NO_GOLD.csv')
 dump(inner_audits,out/'INNER_EVENT_DISJOINT_CALIBRATION.json')
 dump(train_logs,out/'TRAINING_LOSS_LOGS.json')
 # Gold labels are first attached AFTER training/calibration/inference for all seeds.
 df=pd.concat(pred,ignore_index=True)
 gold=test[['test_row_id','label']].copy();gold['gold_id']=gold.label.map(L2I).astype(int)
 df=df.merge(gold,on='test_row_id',how='left',validate='many_to_one')
 assert df.gold_id.notna().all()
 safe_csv(df,out/'PAPER_HELDOUT_DERIVATIVE_PREDICTIONS_PRIVATE.csv')
 mm,cc=test_metrics_aggregate(df,out)
 ci=bootstrap_effects(df,CONFIG['bootstrap']);safe_csv(ci,out/'PAPER_TABLE_03_PAIRED_SOURCE_CI.csv')
 figures(mm,cc,ci,out)
 agg=mm.groupby('model',as_index=False)[['macro_f1','deny_f1','event_balanced_macro_f1','accuracy']].mean()
 safe_csv(agg,out/'PAPER_TABLE_04_AGGREGATE.csv')
 summary={'status':'COMPLETED_EXPLORATORY_PUBLIC_DERIVATIVE_TEST','n_train':len(cases),'n_train_events':int(cases.event_group.nunique()),
          'test':tmanifest,'leakage':cont,'seeds':SEEDS,'comparisons':ci.to_dict('records'),
          'no_ontology_specific_claim':True,'historical_Twitter15_Twitter16_binary_task_not_tested':True,
          'study_is_not_official_2019_leaderboard_submission':True,
          'not_prospective_blind_after_30_prior_experiments':True}
 dump(summary,out/'STAGE32_SUMMARY.json')
 notes='''# Stage 32 Results – Research Interpretation\n\nThis is a post-hoc-designed, exploratory comparison after Stages 25–30.\nThe held-out file comes from a publicly available Hugging Face DERIVATIVE of RumourEval 2019; its labels and source-text group IDs are NOT the authenticated official CodaLab test key.\nNo test labels were used for model training, inner event validation, calibration, or model selection, but repeated prior dataset work limits claims of blind confirmation.\nThe principal contrast is a train-only calibrated fusion of uniform CE vs mild event/class focal loss, evaluated on a separate derivative test.\nA source-text group is a proxy for a conversation source, not verified event identity across all sources. Test groups overlapping training roots mean independent-event confirmation is blocked.\nThis experiment does not supply new OWL/SHACL inference, expert provenance evidence, or an ontology-specific improvement.\nResults must be reported with Deny F1, event-balanced Macro-F1, paired group bootstrap and failures; no SOTA claim.\n'''
 (out/'PAPER_INTERPRETATION_EN.md').write_text(notes,encoding='utf-8')
 readiness=f'''# Manuscript Readiness — Stage 32

Result status: **EXPLORATORY_DERIVATIVE_TEST**, not an official leaderboard submission.

- Published derivative rows: {tmanifest['original_rows']}; complete-text rows before overlap: {tmanifest['retained_rows_before_overlap']}; usable after exact-overlap filtering: {len(test)}.
- Exact train-root/pair overlap rows removed: {n_exact}.
- Near-duplicate screen: {cont.get('near_duplicate_source_groups_cosine_ge_090','NA')} distinct source groups >=0.90; requires human/event-level audit.
- Outcome of main comparison: see PAPER_TABLE_03_PAIRED_SOURCE_CI.csv and Deny F1.
- Relative to Python-equivalent rules, no new ontology-specific validation was performed.
- Cohort is a public derivative, possible event overlap and post-hoc repeated model exploration preclude confirmatory/SOTA claims.
'''
 (out/'PAPER_READINESS_AND_LIMITATIONS.md').write_text(readiness,encoding='utf-8')

def main():
 p=argparse.ArgumentParser();p.add_argument('--stage23',required=True);p.add_argument('--ref26',required=True);p.add_argument('--ref27',required=True);p.add_argument('--out',default='/kaggle/working/IEEE_TCSS_STAGE32_OUTPUT')
 p.add_argument('--mode',choices=['audit','all'],default='all');p.add_argument('--smoke',action='store_true');a=p.parse_args()
 out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
 failed=False
 try:study(a.stage23,a.ref26,a.ref27,out,a.mode,a.smoke)
 except Exception:
  failed=True
  info={'status':'FAILED_WITH_DIAGNOSTICS','traceback':traceback.format_exc()}
  dump(info,out/'STAGE32_FAILURE.json');log(info['traceback'])
 finally:
  mf=[]
  for f in out.rglob('*'):
   if f.is_file() and not f.name.endswith('.zip'):mf.append(dict(file=f.relative_to(out).as_posix(),sha256=sha(f),bytes=f.stat().st_size))
  safe_csv(pd.DataFrame(mf),out/'OUTPUT_SHA256_MANIFEST.csv')
  path=out.parent/'IEEE_TCSS_STAGE32_ONE_RUN_RESULTS.zip';outzip(out,path)
  log('ZIP',path,'bytes',path.stat().st_size)
  print('STAGE32_OUTPUT_EXISTS',path.exists(),flush=True)
 if failed:raise SystemExit(1)

if __name__=='__main__':main()
