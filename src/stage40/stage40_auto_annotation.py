#!/usr/bin/env python3
"""Stage40 machine-only suggestions for 260 audit cases. No expert labels are fabricated.

Input: blinded cases; frozen Stage38 event-disjoint OOF predictions; Stage39 text-only weak metadata.
Output: machine proposals, abstentions, explicit provenance and separated post-hoc audit.
Never use these Stage38 model predictions as ground-truth training labels or evaluation labels.
"""
from __future__ import annotations
import os, io, re, json, argparse, pathlib, zipfile, hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, accuracy_score
LABELS=['support','deny','query','comment']
CUES={
 'deny':r'\b(?:no way|not true|untrue|this is false|that is false|fake|hoax|bullshit|misleading|debunk(?:ed|ing)?|incorrect|wrong|isn.t true|not correct|false claim|didn.t happen)\b',
 'query':r'\b(?:is this true|is it true|any source|sources?|proof|evidence|really\?|are you sure|can you confirm|how do you know|what.s the source|verification|anyone confirm)\b|\?',
 'support':r'\b(?:confirmed|yes indeed|exactly right|i agree|this is true|that.s true|absolutely true|indeed|correct)\b',
 'correction':r'\b(?:actually|in fact|instead|correction|clarification|rather than|it was not|they were not|no it wasn.t)\b',
}
RX_URL=re.compile(r'https?://\S+|www\.\S+',re.I)
RX_MENTION=re.compile(r'(?:(?:^|\s)@[-_A-Za-z0-9]+)+',re.I)
RX_LEAD=re.compile(r'^\s*(?:\.?\s*@[-_A-Za-z0-9]+\s*)+',re.I)

def norm(x):
 if x is None or (isinstance(x,float) and np.isnan(x)):return ''
 return str(x)

def candidate_evidence(raw):
 """Return exact substring, not an entailment/validity claim."""
 orig=norm(raw)
 if not orig.strip():return '', 'NO_TEXT', '',0,0
 # Keep offsets anchored to the original post: strip only leading @mentions.
 start=RX_LEAD.match(orig).end() if RX_LEAD.match(orig) else 0
 s=orig[start:]
 # Ignore URLs/mentions in cue detection, but keep true quotes unaltered.
 clean=RX_URL.sub(' ',s)
 clean=RX_MENTION.sub(' ',clean)
 if not re.search(r'[A-Za-z]{3}',clean):return '', 'MENTIONS_OR_LINKS_ONLY','',0,0
 candidates=[]
 for typ,pattern in CUES.items():
  for m in re.finditer(pattern,clean,re.I):
   if typ=='query' and m.group()=='?' and len(clean.strip())<7:continue
   priority={'deny':5,'correction':4,'query':3,'support':2}[typ]
   candidates.append((priority,m.start(),typ))
 if not candidates:return '', 'NO_EXPLICIT_STANCE_CUE','',0,0
 candidates.sort(key=lambda x:(-x[0],x[1]));_,pos,typ=candidates[0]
 # Use bounded exact span around the indicative cue.
 left=max(0,pos-78);right=min(len(s),pos+128)
 if left>0:
  x=re.search(r'[.!?]\s+',s[max(0,left-35):left])
  if x:left=max(0,left-35)+x.end()
 quote=s[left:right].strip()
 if not quote:return '', 'NO_EVIDENCE','',0,0
 offset=orig.find(quote,start)
 if offset<0:raise AssertionError('EVIDENCE_NOT_EXACT_SUBSTRING')
 return quote,typ,'HEURISTIC_CUE_NOT_VERIFIED',offset,offset+len(quote)

def pick_target(r):
 pid=norm(r['post_id']); rootid=norm(r.get('root_id',''))
 if rootid and pid==rootid:return 'NO_REPLY_ROOT','NO_REPLY_ROOT',1.0
 pp=norm(r.get('parent_text','')).strip(); rt=norm(r.get('root_text','')).strip()
 avail=(pp!='') and (pp!=rt) and (str(r.get('parent_known','0')).lower() in ('1','true','1.0'))
 # When parent post exists but is text-identical to root, it is not an independent target.
 keys=['weak_target_root','weak_target_parent','weak_target_other']
 prior=np.array([float(r.get(k,0)) for k in keys]);prior=np.nan_to_num(prior,0);prior=np.clip(prior,0,None)
 if prior.sum()<1e-5:prior[:]=1/3
 else:prior/=prior.sum()
 if not avail:prior[1]=0;prior/=prior.sum()
 raw_target=['ROOT','PARENT','OTHER'][int(prior.argmax())]
 ordered=np.sort(prior)
 margin=ordered[-1]-ordered[-2] if len(ordered)>1 else 0
 # Structural/lexical heuristics are especially uncertain for conversational replies.
 confident=prior.max()>=.63 and margin>=.23
 return (raw_target if confident else 'UNCERTAIN'),raw_target,float(prior.max())

def label_260(blind, cases, frozen, out):
 out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
 b=pd.read_csv(blind,dtype={'post_id':str,'review_id':str},keep_default_na=False,encoding='utf-8-sig')
 d=pd.read_csv(io.BytesIO(zipfile.ZipFile(cases).read('STAGE39_CASES_WITH_WEAK_EVIDENCE_PRIVATE.csv')),
              dtype={'post_id':str,'root_id':str},keep_default_na=False,encoding='utf-8-sig')
 p=pd.read_csv(io.BytesIO(zipfile.ZipFile(frozen).read('STAGE38_OOF_PREDICTIONS_PRIVATE.csv')),
              dtype={'post_id':str},encoding='utf-8-sig')
 p=p[p['model'].eq('STAGE38_EVCM')].copy()
 if len(b)!=260 or b.post_id.duplicated().any():raise RuntimeError('BLIND_260_MISMATCH')
 if len(d)!=6636 or d.post_id.duplicated().any():raise RuntimeError('REFERENCE_6636_MISMATCH')
 if p.duplicated(['post_id','seed']).any() or set(p.seed.unique())!={42,123}:raise RuntimeError('BAD_STAGE38_OOF')
 # Use only prediction fields, not gold or model selection values.
 probs=p.pivot(index='post_id',columns='seed',values=[f'p_{k}' for k in LABELS])
 base=d.drop(columns=['label','gold_id'],errors='ignore')
 cols=['post_id','root_id','parent_known','weak_target_root','weak_target_parent','weak_target_other','fold']
 info=base[cols]
 x=b.merge(info,on='post_id',validate='one_to_one',how='left')
 if x.root_id.isna().any():raise RuntimeError('MISSING_RECONSTRUCTED_ID')
 if 'expert_target' in x and x['expert_target'].astype(str).str.strip().ne('').any():raise RuntimeError('INPUT_CONTAINS_HUMAN_GOLD')
 rows=[]
 for r in x.to_dict('records'):
  pid=r['post_id']
  q=np.stack([np.array([float(probs.loc[pid,(f'p_{k}',seed)]) for k in LABELS]) for seed in [42,123]])
  if not np.isfinite(q).all() or not np.allclose(q.sum(1),1,atol=1e-4):raise RuntimeError('BAD_FROZEN_PROBS')
  mean=q.mean(0);inds=q.argmax(1); winner=int(mean.argmax()); top=np.sort(mean)
  agree=int(inds[0]==inds[1]); margin=float(top[-1]-top[-2]); score=float(mean.max())
  stance=LABELS[winner] if agree and score>=.48 and margin>=.09 else 'UNCERTAIN'
  target,rawtarget,target_strength=pick_target(r)
  quote,typ,validity,st,en=candidate_evidence(r['post_text'])
  rows.append({'review_id':r['review_id'],'post_id':pid,'root_text':r['root_text'],
  'parent_text':r['parent_text'],'post_text':r['post_text'],'machine_stance':stance,
  'machine_stance_unfiltered':LABELS[winner],'machine_stance_score_UNCALIBRATED':score,
  'machine_stance_margin':margin,'seed_agreement':agree,
  'machine_target':target,'machine_target_unfiltered':rawtarget,
  'machine_target_score_HEURISTIC':target_strength,'machine_evidence_quote':quote,
  'machine_evidence_type':typ,'machine_evidence_validity':'NOT_FACT_CHECKED' if quote else 'NO_STANCE_CUE',
  'evidence_start':st,'evidence_end':en,
  'annotation_source':'STAGE38_FROZEN_OOF_SEED_MEAN_PLUS_TEXT_RULES',
  'annotation_status':'MACHINE_WEAK_NOT_HUMAN',
  'ready_for_gold_training':False})
 a=pd.DataFrame(rows)
 # Source stance is an existing RumourEval annotation, not a fresh expert judgment.
 # Keep it in a distinct provenance column; do not write to expert_stance.
 a=a.merge(d[['post_id','label']].rename(columns={'label':'source_rumoureval_stance'}),
           on='post_id',validate='one_to_one')
 a['source_stance_provenance']='EXISTING_RUMOUREVAL_GOLD_NOT_NEW_EXPERT'
 assert len(a)==260 and a.post_id.is_unique and a.review_id.is_unique
 for r in a.itertuples(index=False):
  assert str(r.post_text)[int(r.evidence_start):int(r.evidence_end)]==str(r.machine_evidence_quote)
 a.to_csv(out/'STAGE40_260_MACHINE_ANNOTATIONS.csv',index=False,encoding='utf-8-sig')
 # An audit may inspect gold AFTER pseudo-labels are frozen, but never write gold into annotation CSV.
 g=a[['post_id','machine_stance','machine_stance_unfiltered']].merge(d[['post_id','label']],on='post_id',validate='one_to_one')
 selected=g[g.machine_stance!='UNCERTAIN']
 report={'status':'MACHINE_WEAK_LABELS_ONLY_NOT_HUMAN_ANNOTATIONS',
 'n':260,'n_existing_source_stance_labels':int(a.source_rumoureval_stance.isin(LABELS).sum()),'n_stance_nonabstain':int(len(selected)),
 'stance_nonabstain_fraction':float(len(selected)/260),
 'target_distribution':a.machine_target.value_counts().to_dict(),
 'stance_distribution':a.machine_stance.value_counts().to_dict(),
 'evidence_quote_fraction':float(a.machine_evidence_quote.ne('').mean()),
 'posthoc_selective_stance_accuracy_ON_ERROR_ENRICHED_SAMPLE_ONLY':float((selected.machine_stance==selected.label).mean()) if len(selected) else None,
 'warning':'The 260 cases are purposefully sampled by Stage38 errors; these metrics are neither representative nor independent. OOF predictions are not human gold. NEVER train from machine_stance as verified labels.',
 'provenance_files':{'blind_file_sha256':hashlib.sha256(open(blind,'rb').read()).hexdigest(),
 'cases_zip_sha256':hashlib.sha256(open(cases,'rb').read()).hexdigest(),
 'stage38_zip_sha256':hashlib.sha256(open(frozen,'rb').read()).hexdigest()}}
 (out/'STAGE40_ANNOTATION_AUDIT.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
 print(json.dumps(report,ensure_ascii=False,indent=2))
 return a,report

if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--blind',required=True);ap.add_argument('--cases',required=True);ap.add_argument('--frozen',required=True);ap.add_argument('--out',required=True)
 a=ap.parse_args();label_260(a.blind,a.cases,a.frozen,a.out)
