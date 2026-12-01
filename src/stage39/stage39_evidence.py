#!/usr/bin/env python3
"""Stage39 CPU: reproducible Deny/Comment audit + target/evidence weak signals.

A text cue is NOT external fact-check evidence. Target priors are NOT gold annotations.
All inferred features must depend only on observed text/structure, never stance gold.
"""
from __future__ import annotations
import os, re, io, json, hashlib, pathlib, zipfile, argparse
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold
import stage32_complete as s32

LABELS=['support','deny','query','comment']
L2I={k:i for i,k in enumerate(LABELS)}
STOP=set('a an and are as at be been by do for from has have he her hers him his i in is it its me my of on or our she that the their them there they this to us was we were what when where who why will with you your would can could should not no just really is'.split())
PATTERNS={
 'deny':r'\b(?:false|fake|hoax|debunk(?:ed|ing)?|misleading|inaccurate|incorrect|fabricat(?:ed|ion)|untrue|not true|isn.t true|is not true|no proof|no evidence|never happened|didn.t happen|that.s wrong|this is wrong|refute|disprove|unsubstantiated)\b',
 'query':r'\?|\b(?:source\??|citation\??|proof\??|is this true|are you sure|can you verify|any evidence|really\??|who said|how do you know|where.s the proof)\b',
 'support':r'\b(?:agree|confirmed|confirming|corroborat(?:e|ed|ion)|verified|indeed|absolutely|true story|it is true|this is true|correct|exactly)\b',
 'hedge':r'\b(?:possibly|perhaps|allegedly|apparently|unverified|uncertain|seems|maybe|might|rumou?r|not sure|unsure)\b',
 'negation':r'\b(?:no|not|never|nobody|nothing|none|can.t|won.t|isn.t|wasn.t|didn.t|doesn.t|don.t|without)\b',
 'cite':r'https?://\S+|\b(?:according to|source|evidence|study|report|investigation|fact.check|link|document|article|research|official)\b',
 'parent_address':r'@\w+|\b(?:you|your|you.re|you.ve|you said|your comment|the comment|your reply|as you said|you think)\b',
 'root_reference':r'\b(?:this claim|that claim|the claim|the rumou?r|the story|this headline|that headline|this report|the original post|the news|the article)\b',
 'sarcasm':r'\b(?:lol|lmao|haha|hahaha|sarcasm|satire|joke|funny|yeah right|sure jan)\b',
 'correction':r'\b(?:actually|in fact|to clarify|correction|rather|instead|but|however|wrong|opposite)\b'
}
COMPILED={k:re.compile(p,re.I) for k,p in PATTERNS.items()}
CUE_KEYS=list(PATTERNS)
FEATURES=[
 'root_overlap','parent_overlap','overlap_gap','root_char_log','parent_char_log','reply_char_log',
 'parent_available','depth_norm', 'cue_deny','cue_query','cue_support','cue_hedge',
 'cue_negation','cue_cite','cue_parent_address','cue_root_reference','cue_sarcasm','cue_correction',
 'n_cues','evidence_visible','weak_target_root','weak_target_parent','weak_target_other'
]
TARGET_FEATS={'root_overlap','parent_overlap','overlap_gap','parent_available','depth_norm','cue_parent_address','cue_root_reference','weak_target_root','weak_target_parent','weak_target_other'}
EVIDENCE_FEATS=set(FEATURES)-TARGET_FEATS

def safe(s):
 if s is None or (isinstance(s,float) and not np.isfinite(s)):return ''
 return re.sub(r'\s+',' ',str(s)).strip()[:12000]

def tokens(s):
 return set(x for x in re.findall(r"[a-z]{2,}",safe(s).lower()) if x not in STOP)

def overlap(reply,target):
 a=tokens(reply);b=tokens(target)
 if not a or not b:return 0.
 return len(a & b)/max(1,np.sqrt(len(a)*len(b)))

def stable_sha(s):return hashlib.sha256(safe(s).encode('utf8')).hexdigest()

def extract(row):
 """Only text, never label; cue span is observed excerpt, NOT adjudicated evidence."""
 rep=safe(row.get('post_text',''));root=safe(row.get('root_text',''));parent=safe(row.get('parent_text',''))
 parent_available=bool(row.get('parent_known',False)) and bool(parent) and parent!=root
 evidence=[]; cues={}
 for k,pat in COMPILED.items():
  matches=list(pat.finditer(rep)); cues[k]=int(bool(matches))
  for m in matches[:3]:
   lo=max(0,m.start()-45);hi=min(len(rep),m.end()+65)
   evidence.append((m.start(), k, rep[lo:hi], m.group(0),lo,hi))
 # Conservative: a cue can be selected as a highlight; no claim of factual support.
 evidence.sort(key=lambda z:z[0]);span=evidence[0][2] if evidence else ''
 cue_type='|'.join(sorted({e[1] for e in evidence})) if evidence else 'NO_EXPLICIT_CUE'
 cue_start=evidence[0][4] if evidence else -1
 cue_end=evidence[0][5] if evidence else -1
 sr=overlap(rep,root);sp=overlap(rep,parent) if parent_available else 0.
 d=float(np.clip(row.get('depth',0) if pd.notna(row.get('depth',0)) else 0,0,30))/30
 # Human-readable HEURISTIC prior, not ground truth. No stance labels used.
 root_score=.30+1.5*sr+1.0*cues['root_reference']+.12*cues['cite']
 parent_score=1.5*sp+.95*cues['parent_address']+.22*cues['correction'] if parent_available else -20.
 other_score=.35+.5*cues['sarcasm']+.3*(sr<.05 and sp<.05)
 t=np.array([root_score,parent_score,other_score]);t=np.exp(t-t.max());t/=t.sum()
 n_cues=sum(cues.values())
 result=dict(root_overlap=sr,parent_overlap=sp,overlap_gap=sr-sp,
  root_char_log=np.log1p(len(root))/10,parent_char_log=np.log1p(len(parent))/10,
  reply_char_log=np.log1p(len(rep))/10,parent_available=float(parent_available),depth_norm=d,
  n_cues=float(min(n_cues,5))/5,evidence_visible=float(bool(evidence)),
  weak_target_root=float(t[0]),weak_target_parent=float(t[1]),weak_target_other=float(t[2]),
  evidence_span=span,evidence_type=cue_type,evidence_span_start=cue_start,evidence_span_end=cue_end,
  evidence_is_fact_checked=False,evidence_method='LOCAL_CUE_HEURISTIC_NOT_ENTAILMENT',
  text_sha256=stable_sha(rep),root_sha256=stable_sha(root))
 result.update({f'cue_{k}':float(cues[k]) for k in CUE_KEYS})
 assert all(f in result for f in FEATURES)
 return result

def features_only(df):
 """Pure row-wise implementation; test label must never influence representation."""
 cols=['post_text','root_text','parent_text','parent_known','depth']
 return pd.DataFrame([extract(d) for d in df[cols].to_dict('records')],index=df.index)

def get_stage38_oof(zip_path):
 with zipfile.ZipFile(zip_path) as z:
  p=pd.read_csv(io.BytesIO(z.read('STAGE38_OOF_PREDICTIONS_PRIVATE.csv')),
        dtype={'post_id':str,'root_id':str,'event_group':str},encoding='utf-8-sig')
 p=p[p.model.eq('STAGE38_EVCM')].copy()
 assert len(p)==6636*2 and not p.duplicated(['post_id','seed']).any()
 return p

def create_dataset(stage23,stage38,out):
 out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
 cases=s32.reconstruct(stage23,out).sort_values('post_id').reset_index(drop=True)
 assert len(cases)==6636 and cases.event_group.nunique()==49
 if cases.post_id.duplicated().any():raise RuntimeError('DUPLICATE_POST_ID')
 feats=features_only(cases)
 # Avoid duplicate 'text_sha256' already provided by source reconstruction.
 collision=set(feats.columns)&set(cases.columns)
 ds=pd.concat([cases.reset_index(drop=True),feats.drop(columns=list(collision))],axis=1)
 ds['gold_id']=ds.label.map(L2I)
 if ds.gold_id.isna().any():raise RuntimeError('BAD_GOLD_LABEL')
 # Exact GroupKFold reproducibility from Stage34/37/38.
 cv=list(GroupKFold(n_splits=3).split(ds,ds.gold_id,ds.event_group))
 foldmap={str(ds.iloc[j].post_id):f for f,(_,te) in enumerate(cv) for j in te}
 ds['fold']=ds.post_id.map(foldmap).astype(int)
 assert set(ds.fold)=={0,1,2}
 assert all(not(set(ds.iloc[tr].event_group)&set(ds.iloc[te].event_group)) for tr,te in cv)
 p=get_stage38_oof(stage38)
 merged=p.merge(ds[['post_id','gold_id','fold','event_group','root_id']],on='post_id',suffixes=('_ref',''),validate='many_to_one')
 for k in ['gold_id','fold','event_group','root_id']:
  assert (merged[k].astype(str)==merged[k+'_ref'].astype(str)).all(),f'STAGE38_{k}_MISMATCH'
 conf=[];err=[]
 for seed,sub in merged.groupby('seed'):
  cm=confusion_matrix(sub.gold_id,sub.pred_id,labels=range(4))
  for i in range(4):
   for j in range(4):conf.append({'seed':int(seed),'gold':LABELS[i],'pred':LABELS[j],'count':int(cm[i,j])})
  x=sub[['post_id','seed','pred_id','gold_id','p_support','p_deny','p_query','p_comment']].copy()
  x['is_error']=(x.gold_id!=x.pred_id)
  x['deny_comment_confusion']=((x.gold_id==1)&(x.pred_id==3))|((x.gold_id==3)&(x.pred_id==1))
  x['deny_comment_margin']=abs(x.p_deny-x.p_comment)
  err.append(x)
 errors=pd.concat(err,ignore_index=True).merge(ds[['post_id','root_id','event_group','platform','post_text','root_text','parent_text','evidence_span','evidence_type','weak_target_root','weak_target_parent','weak_target_other','text_sha256']],on='post_id',validate='many_to_one')
 # Annotation subset balanced by error types, and blind to gold/model predictions.
 rng=np.random.default_rng(3901);selected=[]
 for seed in [42]:
  x=errors[errors.seed.eq(seed)].copy()
  for cohort,cond,n in [
    ('TRUE_DENY_PRED_COMMENT',(x.gold_id==1)&(x.pred_id==3),65),
    ('TRUE_COMMENT_PRED_DENY',(x.gold_id==3)&(x.pred_id==1),65),
    ('CORRECT_DENY',(x.gold_id==1)&(x.pred_id==1),40),
    ('CORRECT_COMMENT',(x.gold_id==3)&(x.pred_id==3),40),
    ('OTHER_ERROR',x.is_error & ~x.deny_comment_confusion,50)]:
   pool=x[cond];sel=pool.sample(n=min(n,len(pool)),random_state=3901)
   sel=sel.copy();sel['sampling_stratum_private']=cohort;selected.append(sel)
 audit=pd.concat(selected,ignore_index=True).drop_duplicates('post_id').reset_index(drop=True)
 audit.insert(0,'review_id',['S39-%04d'%i for i in range(1,len(audit)+1)])
 blind=audit[['review_id','post_id','root_text','parent_text','post_text','evidence_span','evidence_type','weak_target_root','weak_target_parent','weak_target_other']].copy()
 blind.insert(len(blind.columns),'annotated_target','')
 blind.insert(len(blind.columns),'annotated_evidence_validity','')
 blind.insert(len(blind.columns),'annotated_evidence_span','')
 blind.insert(len(blind.columns),'annotated_stance','')
 blind.insert(len(blind.columns),'annotator_id','')
 blind.insert(len(blind.columns),'notes','')
 # Never send gold/pred to annotators.
 bl_path=out/'STAGE39_HUMAN_BLIND_TARGET_EVIDENCE_TASKS.csv';blind.to_csv(bl_path,index=False,encoding='utf-8-sig')
 audit[['review_id','post_id','sampling_stratum_private','gold_id','pred_id','seed']].to_csv(out/'STAGE39_HUMAN_BLIND_LOOKUP_PRIVATE.csv',index=False)
 # Privacy and storage: no labels are used in the engineered features.
 keep=['post_id','root_id','event_group','platform','fold','label','gold_id','post_text','root_text','parent_text','parent_known','depth','evidence_span','evidence_type','evidence_span_start','evidence_span_end','evidence_is_fact_checked','evidence_method','text_sha256','root_sha256']+FEATURES
 ds[keep].to_csv(out/'STAGE39_CASES_WITH_WEAK_EVIDENCE_PRIVATE.csv',index=False,encoding='utf-8-sig')
 pd.DataFrame(conf).to_csv(out/'STAGE39_STAGE38_CONFUSION.csv',index=False)
 errors.to_csv(out/'STAGE39_ERROR_DIAGNOSTICS_PRIVATE.csv',index=False)
 demo={
  'status':'PREPARED_WITH_WEAK_TARGET_SIGNALS_NOT_HUMAN_TARGET_GOLD',
  'n_posts':len(ds),'n_events':int(ds.event_group.nunique()),'n_audit_tasks':len(blind),
  'labels':ds.label.value_counts().to_dict(),
  'cue_coverage':{k:float(feats['cue_'+k].mean()) for k in CUE_KEYS},
  'evidence_visible_fraction':float(feats.evidence_visible.mean()),
  'post_ids_sha256':hashlib.sha256('\n'.join(ds.post_id).encode()).hexdigest(),
  'limitations':['Heuristic target probabilities are not gold target annotations',
                 'Textual cues are not independently verified factual evidence',
                 'The sample is repeatedly examined public train/dev and cannot support blind SOTA claims']}
 (out/'STAGE39_DATA_AUDIT.json').write_text(json.dumps(demo,indent=2,ensure_ascii=False),encoding='utf-8')
 return demo

def validate_source_independence():
 base={'post_text':'This is fake, you are wrong. Source?', 'root_text':'An event occurred yesterday.', 'parent_text':'I agree with this story.','parent_known':True,'depth':1}
 x=extract(base)
 assert x['cue_deny']==1 and x['cue_query']==1
 assert x['weak_target_root']+x['weak_target_parent']+x['weak_target_other']>0.999
 assert x['evidence_span'] in base['post_text']
 assert set(FEATURES).issubset(x)
 y=extract(dict(base,label='support',gold_id=0,split='test'))
 for k in FEATURES+['evidence_span','evidence_type']:
  assert x[k]==y[k], 'GOLD_LABEL_CONTAMINATED_FEATURE:'+k
 x2=extract(dict(base,parent_known=False,parent_text=''))
 assert x2['weak_target_parent']<1e-5
 return {'status':'PASS','gold_invariance':True,'n_features':len(FEATURES)}

def package(out,target):
 out=pathlib.Path(out)
 with zipfile.ZipFile(target,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
  for f in sorted(out.rglob('*')):
   if f.is_file() and 'source_cache' not in f.parts and f!=pathlib.Path(target):z.write(f,f.relative_to(out))

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--stage23',required=True);ap.add_argument('--stage38',required=True)
 ap.add_argument('--out',required=True);a=ap.parse_args()
 print('SELFTEST',validate_source_independence())
 info=create_dataset(a.stage23,a.stage38,a.out)
 print('STAGE39_PREP',info)
 package(a.out,pathlib.Path(a.out).parent/'IEEE_TCSS_STAGE39_PREP_RESULTS.zip')
