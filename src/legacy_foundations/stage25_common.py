#!/usr/bin/env python3
"""IEEE TCSS Stage25 – EVENT-DISJOINT RumourEval stance experiment.

Publication safeguards:
* Gold = RumourEval 2019 released STANCE annotations, not truth or rumor/non-rumor labels.
* Internal event-disjoint cross-validation, NOT a new external test or historic 72-D replay.
* No gold labels or post-resolution evidence used to calculate feature values.
* Same fitted encoder and head family for matched lexical/relational/RDF comparisons.
* Python-equivalent semantic features are a necessary control; RDF representation ≠
  causal proof that ontology improves prediction.
"""
import os, sys, re, json, io, time, math, base64, hashlib, zipfile, pathlib, shutil, warnings, random, traceback
from collections import defaultdict, Counter
from datetime import datetime, timezone
from urllib.request import Request, urlopen
import numpy as np
import pandas as pd

STANCES=['support','deny','query','comment']
LABEL2ID={v:i for i,v in enumerate(STANCES)}
EXPECTED={
 'rumoureval-2019-training-data.zip':{'sha256':'3e33f1b2c725936cdb1f466905e6f9536da2eead3b493c6cf0c86d1949d9fd6f',
   'urls':['https://raw.githubusercontent.com/rohiteval2019/RumourEval2019-Part2/master/rumoureval-2019-training-data.zip',
     'https://github.com/rohiteval2019/RumourEval2019-Part2/raw/refs/heads/master/rumoureval-2019-training-data.zip']},
 'rumoureval-2019-test-data.zip':{'sha256':'83d873f2c81af638d475d52faa8663b0f2606d69f4897283fe7e90a499cc27c6',
   'urls':['https://raw.githubusercontent.com/rohiteval2019/RumourEval2019-Part2/master/rumoureval-2019-test-data.zip',
     'https://github.com/rohiteval2019/RumourEval2019-Part2/raw/refs/heads/master/rumoureval-2019-test-data.zip']}}
CUE_PATTERNS={
 'query':r'\?|\b(?:anyone know|is it true|can anyone confirm|source\??|proof\??|are you sure|really\?)\b',
 'deny':r'\b(?:not true|false|fake|hoax|debunk|misleading|incorrect|no evidence)\b',
 'support':r'\b(?:confirmed|agree|indeed|correct|true story|absolutely|i can confirm)\b',
 'uncertainty':r'\b(?:unverified|unconfirmed|allegedly|rumou?r|might|maybe|perhaps|unsure|unclear)\b',
 'evidence':r'\b(?:according to|reported by|source|evidence|link|research|document|official|fact.?check)\b',
 'neutral':r'\b(?:thanks|thank you|interesting|wow|lol|ok|okay|nice)\b'}
CUES={n:re.compile(p,re.I) for n,p in CUE_PATTERNS.items()}
LEX_COLS=['lex_'+x for x in CUES]
SEM_COLS=['sem_parent_query','sem_parent_deny','sem_parent_support','sem_root_evidence','sem_ancestor_query','sem_reply_corrects_parent','sem_provenance_known','sem_temporal_observed']
GRAPH_COLS=['is_root','parent_known','depth_norm','hours_log','time_missing','root_has_text']
MODELS=['ENCODER_DIRECT','ENCODER_EMB','ENCODER_GRAPH','ENCODER_GRAPH_LEX','ENCODER_GRAPH_PYSEM','ENCODER_GRAPH_RDF','ENCODER_GRAPH_RDF_SHUFFLED']


def now():return datetime.now(timezone.utc).isoformat()
def shab(b):return hashlib.sha256(b).hexdigest()
def sha(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def log(*args):print('['+now()+']',*args,flush=True)
def dump_json(o,p):
 pathlib.Path(p).parent.mkdir(parents=True,exist_ok=True)
 with open(p,'w',encoding='utf-8') as f:json.dump(o,f,ensure_ascii=False,indent=2,default=str)
def savecsv(df,path):
 pathlib.Path(path).parent.mkdir(parents=True,exist_ok=True)
 df.to_csv(path,index=False,encoding='utf-8-sig')
def as_id(v):
 if v is None:return ''
 if isinstance(v,float) and np.isnan(v):return ''
 s=str(v).strip();return re.sub(r'^t[13]_', '',s)
def clean_text(s):
 if s is None:return ''
 if isinstance(s,list):s=' '.join(str(x) for x in s)
 s=re.sub(r'\s+',' ',str(s)).strip()
 return '' if s.lower() in ('','none','nan','[removed]','[deleted]') else s[:12000]
def text_of(d):
 if not isinstance(d,dict):return ''
 ext=d.get('extended_tweet') or {};ext=ext if isinstance(ext,dict) else {}
 s=ext.get('full_text') or d.get('full_text') or d.get('text') or ''
 if not s:
  s=(' '.join([str(d.get('title') or ''),str(d.get('selftext') or '')])).strip() or d.get('body') or ''
 return clean_text(s)
def timestamp(d):
 if not isinstance(d,dict):return np.nan
 v=d.get('created_utc') or d.get('created_at') or d.get('created')
 try:
  if v is None:return np.nan
  if isinstance(v,(int,float)) or (isinstance(v,str) and v.isdigit()):return float(v)
  return float(pd.to_datetime(v,utc=True,errors='coerce').timestamp())
 except Exception:return np.nan


def find_objects(json_obj):
 """Recursively traverse native Reddit Listing.children/data/replies and Twitter JSON.
    Never propagate a root text to an unmatched comment ID."""
 seen=set();todo=[json_obj]
 while todo:
  x=todo.pop()
  if isinstance(x,dict):
   xid=id(x)
   if xid in seen:continue
   seen.add(xid)
   oid=as_id(x.get('id_str') or x.get('id') or x.get('name'))
   if oid and any(k in x for k in ('body','selftext','title','text','full_text')):yield oid,x
   for v in x.values():
    if isinstance(v,(dict,list)):todo.append(v)
  elif isinstance(x,list):todo.extend(x)

def read_json(z,name):
 try:return json.loads(z.read(name).decode('utf-8-sig'))
 except Exception:return {}

def unpack_stage23(stage23_path):
 with zipfile.ZipFile(stage23_path) as z:
  labs=pd.read_csv(io.BytesIO(z.read('09_RUMOUREVAL_LABELS_RELEASED.csv')),dtype=str,keep_default_na=False)
  meta=pd.read_csv(io.BytesIO(z.read('10_RUMOUREVAL_POST_METADATA.csv')),dtype=str,keep_default_na=False)
 labs['post_id']=labs.post_id.map(as_id)
 meta['post_id']=meta.post_id.map(as_id);meta['parent_id']=meta.parent_id.map(as_id)
 labs=labs[labs.task.eq('stance')&labs.split.isin(['train','dev'])&labs.label.isin(STANCES)].copy()
 return labs,meta

def acquire(name,config,cache):
 pathlib.Path(cache).mkdir(parents=True,exist_ok=True)
 report={'name':name,'expected_sha256':config['sha256'],'status':'BLOCKED','source':'','sha256':''}
 candidates=[]
 for base in ['/kaggle/input', '/mnt/data', str(cache)]:
  p=pathlib.Path(base)
  if not p.exists():continue
  if p.is_file() and p.name==name:candidates.append(p)
  elif p.is_dir():candidates.extend(list(p.rglob(name))[:30])
 for p in candidates:
  try:
   if sha(p)==config['sha256']:
    target=pathlib.Path(cache)/name
    if p.resolve()!=target.resolve():shutil.copy2(p,target)
    report.update(status='VERIFIED',source=str(p),sha256=sha(target),bytes=target.stat().st_size)
    return target,report
  except Exception:continue
 for url in config['urls']:
  dest=pathlib.Path(cache)/name
  try:
   log('Downloading verified archive',name,url)
   req=Request(url,headers={'User-Agent':'IEEE-TCSS-Stage25-research/1.0'})
   with urlopen(req,timeout=70) as r,open(dest,'wb') as f:shutil.copyfileobj(r,f)
   got=sha(dest)
   if got!=config['sha256']:
    report['last_error']='checksum mismatch: '+got;dest.unlink(missing_ok=True);continue
   report.update(status='VERIFIED',source=url,sha256=got,bytes=dest.stat().st_size)
   return dest,report
  except Exception as e:
   report['last_error']=str(e)[:400];dest.unlink(missing_ok=True)
 return None,report

def source_info(p):
 a=p.split('/')
 for j,t in enumerate(a):
  if t in ('twitter-english','twitter-en-test-data') and j+2<len(a):
   return a[j+2],'twitter:'+a[j+1],'twitter'
  if t.startswith('reddit-') and t.endswith('-data') and j+1<len(a):
   return a[j+1],'reddit:'+a[j+1],'reddit'
 return '','','unknown'


def reconstruct_posts(zips,meta):
 """Use correct Reddit ID-level extraction; original raw.json is nested and shared by all comments.
    If text cannot be located for the exact post_id, leave blank and mark missing.
 """
 meta=meta.copy();meta['path_prefix']=meta.doc_path.map(lambda x:x.split('/')[0]+'.zip')
 per_archive=defaultdict(list)
 for tup in meta.itertuples(index=False):per_archive[tup.path_prefix].append(tup)
 rows=[];errors=[];method_counts=Counter();reddit_diag=[]
 for name,tups in per_archive.items():
  z=zips.get(name)
  if z is None:continue
  members=set(z.namelist());by_raw=defaultdict(list)
  for t in tups:
   if '/raw.json' in t.doc_path:by_raw[t.doc_path].append(t)
  index_raw={}
  for rawpath,rel in by_raw.items():
   if rawpath not in members:
    errors.append({'archive':name,'member':rawpath,'error':'MISSING_RAW_JSON'});continue
   x=read_json(z,rawpath)
   nodes={}
   for pid,d in find_objects(x):
    if pid not in nodes or (len(text_of(d))>len(text_of(nodes[pid]))):nodes[pid]=d
   index_raw[rawpath]=nodes
   reddit_diag.append({'root_id':source_info(rawpath)[0],'raw_path':rawpath,
       'label_metadata_ids':len(rel),'raw_nodes_found':len(nodes),
       'raw_nodes_with_text':sum(bool(text_of(v)) for v in nodes.values()),
       'raw_id_matches':sum(t.post_id in nodes for t in rel)})
  for t in tups:
   pid=as_id(t.post_id);root,event,platform=source_info(t.doc_path)
   doc=t.doc_path;file_path=doc;d={};method='MISSING'
   if '/raw.json' in doc:
    d=index_raw.get(doc,{}).get(pid,{})
    if d:method='REDDIT_RAW_ID_MATCH'
    # Some releases additionally provide separated source/reply JSON.
    if not d:
     base=doc.rsplit('/',1)[0]
     alternatives=[base+'/source-tweet/'+pid+'.json',base+'/replies/'+pid+'.json',base+'/source-post/'+pid+'.json']
     for opt in alternatives:
      if opt in members:
       obj=read_json(z,opt)
       cand=list(find_objects(obj));matched=[v for nid,v in cand if nid==pid]
       d=matched[0] if matched else (obj if isinstance(obj,dict) and as_id(obj.get('id'))==pid else {})
       if d:file_path=opt;method='REDDIT_SEPARATE_ID_MATCH';break
   else:
    if doc in members:
     obj=read_json(z,doc);cand=list(find_objects(obj));matched=[v for nid,v in cand if nid==pid]
     d=matched[0] if matched else (obj if isinstance(obj,dict) and as_id(obj.get('id_str') or obj.get('id'))==pid else {})
     if d:method='TWITTER_FILE_ID_MATCH'
   txt=text_of(d)
   par=as_id(t.parent_id) or as_id(d.get('parent_id') or d.get('in_reply_to_status_id_str') or d.get('in_reply_to_status_id'))
   if par==pid:par=''
   val={'post_id':pid,'root_id':root,'event_group':event,'platform':platform,'doc_path':doc,
        'source_path':file_path,'parse_method':method,'parent_id':par,'text':txt,'has_text':int(bool(txt)),
        't_epoch':timestamp(d),'is_root':int(pid==root),
        'text_sha256':shab(txt.encode('utf-8')) if txt else ''}
   rows.append(val);method_counts[method]+=1
 # Some original source posts do not have a row in Stage23's metadata index.
 # Recover only exact root IDs from verified archive JSON, without using labels.
 seen={v['post_id'] for v in rows}
 for name,z in zips.items():
  for path in z.namelist():
   if '/source-tweet/' not in path or not path.endswith('.json'):continue
   root,event,platform=source_info(path)
   pid=as_id(path.rsplit('/',1)[-1][:-5])
   if not root or pid!=root or pid in seen:continue
   raw=read_json(z,path)
   found=[d for rid,d in find_objects(raw) if rid==pid]
   obj=found[0] if found else raw if isinstance(raw,dict) and as_id(raw.get('id_str') or raw.get('id'))==pid else {}
   txt=text_of(obj)
   rows.append({'post_id':pid,'root_id':root,'event_group':event,'platform':platform,
     'doc_path':path,'source_path':path,'parse_method':'SOURCE_ROOT_RECOVERED_EXACT_ID',
     'parent_id':'','text':txt,'has_text':int(bool(txt)),'t_epoch':timestamp(obj),
     'is_root':1,'text_sha256':shab(txt.encode()) if txt else ''})
   method_counts['SOURCE_ROOT_RECOVERED_EXACT_ID']+=1
   seen.add(pid)
 posts=pd.DataFrame(rows).sort_values(['has_text','parse_method'],ascending=[False,True]).drop_duplicates('post_id',keep='first')
 return posts,pd.DataFrame(errors),pd.DataFrame(reddit_diag),dict(method_counts)

def make_cases(labels,posts):
 # Join label with exact post ID. No label ever enters rule or graph computation.
 cases=labels.merge(posts,on='post_id',how='left',validate='many_to_one')
 txtmap=dict(zip(posts.post_id,posts.text));parents=dict(zip(posts.post_id,posts.parent_id))
 times=dict(zip(posts.post_id,posts.t_epoch))
 def trail(pid,rid):
  cur=pid;vis={pid};chain=[]
  for i in range(100):
   pa=as_id(parents.get(cur,''))
   if not pa or pa in vis:break
   chain.append(pa)
   if pa==rid:break
   vis.add(pa);cur=pa
  return chain
 features=[]
 for row in cases.itertuples(index=False):
  pid=row.post_id;rid=as_id(getattr(row,'root_id',''));pa=as_id(getattr(row,'parent_id',''))
  tx=clean_text(getattr(row,'text',''));rt=clean_text(txtmap.get(rid,''));pt=clean_text(txtmap.get(pa,''))
  tt=times.get(pid,np.nan);rp=times.get(pa,np.nan);rr=times.get(rid,np.nan)
  parent_ok=bool(pa and pa in txtmap and (pd.isna(rp) or pd.isna(tt) or rp<=tt))
  if not parent_ok:pt=''
  chain=trail(pid,rid) if rid else []
  secs=(float(tt)-float(rr)) if pd.notna(tt) and pd.notna(rr) else np.nan
  features.append({'root_text':rt,'parent_text':pt,'parent_known':int(parent_ok),'depth':len(chain) if (rid in chain or rid==pid) else -1,
                   'hours_since_root':secs/3600 if pd.notna(secs) else np.nan,
                   'ancestor_ids':chain,'time_consistent':int(pd.notna(secs) and secs>=0),
                   'post_text':tx})
 ext=pd.DataFrame(features,index=cases.index)
 for c in ext.columns:cases[c]=ext[c]
 cases['platform']=cases.platform.fillna('unknown')
 cases['event_group']=cases.event_group.fillna('')
 cases['root_id']=cases.root_id.fillna('')
 cases['text']=cases.text.fillna('')
 cases['is_root']=cases.is_root.fillna(0).astype(int)
 cases['has_text']=cases.has_text.fillna(0).astype(int)
 cases['root_has_text']=cases.root_text.ne('').astype(int)
 cases['eligible']=cases.has_text.eq(1) & cases.root_has_text.eq(1)&cases.root_id.ne('')&cases.event_group.ne('')
 return cases

def make_features(cases,posts):
 # Same deterministic pre-annotation features for ALL methods.
 textmap=dict(zip(posts.post_id,posts.text.fillna('').astype(str)))
 parentmap=dict(zip(posts.post_id,posts.parent_id.fillna('').astype(str)))
 records=[];traces=[]
 for r in cases.itertuples(index=False):
  txt=clean_text(r.text);pa=as_id(r.parent_id);rid=as_id(r.root_id)
  pt=clean_text(r.parent_text);rt=clean_text(r.root_text)
  lex={c:float(bool(CUES[c.replace('lex_','')].search(txt))) for c in LEX_COLS}
  ancestor_ids=r.ancestor_ids if isinstance(r.ancestor_ids,list) else []
  ancestor_query=any(bool(CUES['query'].search(clean_text(textmap.get(p,'')))) for p in ancestor_ids)
  sem={
    'sem_parent_query':int(bool(pa and pt and CUES['query'].search(pt))),
    'sem_parent_deny':int(bool(pa and pt and CUES['deny'].search(pt))),
    'sem_parent_support':int(bool(pa and pt and CUES['support'].search(pt))),
    'sem_root_evidence':int(bool(rt and CUES['evidence'].search(rt))),
    'sem_ancestor_query':int(bool(ancestor_query)),
    'sem_reply_corrects_parent':int(bool(pt and CUES['query'].search(pt) and CUES['deny'].search(txt))),
    'sem_provenance_known':int(bool(r.source_path and r.text_sha256 and len(txt))),
    'sem_temporal_observed':int(pd.notna(r.t_epoch) and pd.notna(r.hours_since_root) and r.time_consistent==1)}
  hrs=r.hours_since_root
  gr={'is_root':float(r.is_root),'parent_known':float(r.parent_known),
      'depth_norm':float(np.clip(r.depth,-1,40))/40,
      'hours_log':float(np.log1p(np.clip(hrs,0,1000))/np.log1p(1000)) if pd.notna(hrs) else 0.,
      'time_missing':float(pd.isna(hrs)),'root_has_text':float(bool(rt))}
  records.append({**lex,**sem,**gr})
  for name,val in {**lex,**sem}.items():
   if val:
    traces.append({'post_id':r.post_id,'root_id':rid,'event_group':r.event_group,'rule_id':name,
       'feature_value':int(val),'evidence_sha256':r.text_sha256,
       'source_member':r.source_path,'evidence_type':'OBSERVED_TEXT_OR_STRUCTURE_NOT_FACTCHECK'})
 return pd.DataFrame(records,index=cases.index),pd.DataFrame(traces)


def rdf_pipeline(posts,cases,pyfeat,traces,out,limit_reason=300):
 """RDF ground facts (no gold), RDF query-derived semantic features, PROV-O, formal audit.
 Full per-row semantic values use RDF facts; OWL-RL sample validates actual entailments.
 """
 from rdflib import Graph, Namespace, URIRef, Literal, RDF, RDFS, OWL, XSD
 from rdflib.namespace import PROV
 EX=Namespace('https://example.org/ieee-tcss-stage25#')
 G=Graph();G.bind('ex',EX);G.bind('prov',PROV);G.bind('owl',OWL)
 def posturi(pid):return URIRef('urn:tcss25:post:'+str(pid))
 def srcuri(path):return URIRef('urn:tcss25:source:'+shab(str(path).encode()))
 valid_post=set(posts.post_id.astype(str))
 cue_map={}
 time_map={}
 for r in posts.itertuples(index=False):
  u=posturi(r.post_id);txt=clean_text(r.text)
  G.add((u,RDF.type,EX.Post));G.add((u,EX.postID,Literal(str(r.post_id))))
  if txt:
   G.add((u,EX.sha256,Literal(str(r.text_sha256))))
   G.add((u,PROV.wasDerivedFrom,srcuri(r.source_path)))
  if pd.notna(r.t_epoch):G.add((u,EX.timestamp,Literal(float(r.t_epoch),datatype=XSD.double)))
  cue_map[str(r.post_id)]={k:bool(rx.search(txt)) for k,rx in CUES.items()}
  for cue,flag in cue_map[str(r.post_id)].items():
   if flag:G.add((u,EX.hasCue,EX['Cue_'+cue]))
  time_map[str(r.post_id)]=r.t_epoch
  pa=as_id(r.parent_id)
  if pa and pa in valid_post and pa!=r.post_id:
   # Exclude causally inconsistent direct edges. Unknown timestamp is not a violation.
   a=time_map.get(pa,np.nan) if pa in time_map else np.nan
   if pd.notna(a) and pd.notna(r.t_epoch) and a>r.t_epoch:continue
   G.add((u,EX.replyTo,posturi(pa)))
  if r.is_root:G.add((u,RDF.type,EX.SourcePost))
 # Ensure timestamps are checked regardless of iteration order
 for r in posts.itertuples(index=False):
  pa=as_id(r.parent_id)
  if pa and pa in valid_post and pa!=r.post_id:
   tspar=time_map.get(pa,np.nan);tsr=time_map.get(str(r.post_id),np.nan)
   if pd.notna(tspar) and pd.notna(tsr) and tspar>tsr:
    G.remove((posturi(r.post_id),EX.replyTo,posturi(pa)))

 rdf_feats=[]
 for r in cases.itertuples(index=False):
  uid=posturi(r.post_id);pa=as_id(r.parent_id);root=as_id(r.root_id)
  pc=G.value(uid,EX.replyTo)
  valid_parent=bool(pc and pa and pc==posturi(pa) and r.parent_known)
  getcue=lambda u,name:bool(u and (u,EX.hasCue,EX['Cue_'+name]) in G)
  pcq=int(valid_parent and getcue(pc,'query'))
  ancestor_query=0
  if r.ancestor_ids:
   ancestor_query=int(any(getcue(posturi(a),'query') for a in r.ancestor_ids))
  rdf_feats.append({
   'sem_parent_query':pcq,
   'sem_parent_deny':int(valid_parent and getcue(pc,'deny')),
   'sem_parent_support':int(valid_parent and getcue(pc,'support')),
   'sem_root_evidence':int(getcue(posturi(root),'evidence')),
   'sem_ancestor_query':ancestor_query,
   'sem_reply_corrects_parent':int(bool(pcq and getcue(uid,'deny'))),
   'sem_provenance_known':int((uid,PROV.wasDerivedFrom,None) in G and (uid,EX.sha256,None) in G),
   'sem_temporal_observed':int(bool((uid,EX.timestamp,None) in G and pd.notna(r.hours_since_root) and r.time_consistent==1))})
 rdfdf=pd.DataFrame(rdf_feats,index=cases.index)[SEM_COLS].astype(np.float32)
 pyarr=pyfeat[SEM_COLS].astype(np.float32)
 failures=[]
 for i in range(len(cases)):
  for c in SEM_COLS:
   if rdfdf.iat[i,rdfdf.columns.get_loc(c)]!=pyarr.iat[i,pyarr.columns.get_loc(c)]:
    failures.append({'post_id':cases.iloc[i].post_id,'feature':c,'python':float(pyarr.loc[cases.index[i],c]),'rdf':float(rdfdf.loc[cases.index[i],c])})
 savecsv(pd.DataFrame(failures,columns=['post_id','feature','python','rdf']),out/'RDF_PYTHON_FEATURE_PARITY_EXCEPTIONS.csv')
 status={'all_post_triples':len(G),'cases':len(cases),'feature_mismatches':len(failures),
         'ontology_specific_predictive_gain_identifiable':False,'owlrl':'NOT_RUN','shacl':'NOT_RUN',
         'notice':'Matched Python and RDF predicates are deliberately identical; semantic feature utility is not an ontology-specific causal effect.'}
 # Formal OWL-RL test on subset: demonstrable non-explicit entailments, not claims of truth.
 chosen=posts[posts.has_text.eq(1)].head(limit_reason)
 g0=Graph();g0.bind('ex',EX);g0.bind('prov',PROV)
 g0.add((EX.QueryCuePost,RDFS.subClassOf,EX.LexicallyMarkedPost))
 g0.add((EX.LexicallyMarkedPost,RDFS.subClassOf,EX.Post))
 g0.add((EX.replyTo,RDFS.subPropertyOf,EX.ancestorOf))
 g0.add((EX.ancestorOf,RDF.type,OWL.TransitiveProperty))
 for r in chosen.itertuples(index=False):
  p=posturi(r.post_id);g0.add((p,RDF.type,EX.Post));
  if cue_map.get(str(r.post_id),{}).get('query'):
   g0.add((p,RDF.type,EX.QueryCuePost))
  if r.source_path:
   g0.add((p,PROV.wasDerivedFrom,srcuri(r.source_path)))
 explicit=set(g0)
 try:
  from owlrl import DeductiveClosure, OWLRL_Semantics
  DeductiveClosure(OWLRL_Semantics).expand(g0)
  inferred=[(p,RDF.type,EX.LexicallyMarkedPost) for p in g0.subjects(RDF.type,EX.QueryCuePost) if
              (p,RDF.type,EX.LexicallyMarkedPost) in g0 and (p,RDF.type,EX.LexicallyMarkedPost) not in explicit]
  status.update(owlrl='PASS',owlrl_nonexplicit_entailed=len(set(inferred)),
                owlrl_new_triples=len(g0)-len(explicit))
 except Exception as e:status.update(owlrl='BLOCKED:'+str(e)[:160])
 try:
  from pyshacl import validate
  shapes=Graph();shapes.bind('sh','http://www.w3.org/ns/shacl#')
  SH=Namespace('http://www.w3.org/ns/shacl#')
  shape=EX.SourceProvenanceShape
  shapes.add((shape,RDF.type,SH.NodeShape));shapes.add((shape,SH.targetClass,EX.Post))
  prop=EX.ProvenanceRequired;shapes.add((shape,SH.property,prop))
  shapes.add((prop,SH.path,PROV.wasDerivedFrom));shapes.add((prop,SH.minCount,Literal(1)))
  ok,rep,txt=validate(g0,shacl_graph=shapes,inference='rdfs',abort_on_first=False)
  status.update(shacl='PASS' if ok else 'VIOLATIONS_OBSERVED',shacl_conforms=bool(ok),
                shacl_report_excerpt=str(txt)[:700])
  (out/'ONTOLOGY_SHACL_SHAPES.ttl').write_text(shapes.serialize(format='turtle'),encoding='utf-8')
 except Exception as e:status.update(shacl='BLOCKED:'+str(e)[:160])
 (out/'OWL_RL_SAMPLE_CLOSURE.ttl').write_text(g0.serialize(format='turtle'),encoding='utf-8')
 # Small sampled source graph; complete user text intentionally not distributed as results.
 Gsub=Graph();Gsub.bind('ex',EX);Gsub.bind('prov',PROV)
 for r in chosen.itertuples(index=False):
  for triple in G.triples((posturi(r.post_id),None,None)):Gsub.add(triple)
 (out/'RDF_PROVENANCE_SAMPLE.ttl').write_text(Gsub.serialize(format='turtle'),encoding='utf-8')
 dump_json(status,out/'RDF_OWL_SHACL_STATUS.json')
 return rdfdf,status


def texts_for_model(df):
 def trim(x,lim):return clean_text(x)[:lim]
 return [f"[ROOT] {trim(r.root_text,450)} [PARENT] {trim(r.parent_text,360)} [REPLY] {trim(r.text,650)}"
   for r in df.itertuples(index=False)]


def set_seed(seed):
 random.seed(seed);np.random.seed(seed)
 import torch
 torch.manual_seed(seed)
 if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def finetune_and_embed(train,valid,seed,config):
 """Fresh tokenizer + model per fold/seed: no encoder sees other held-out event gold.
 Training purely uses train labels; no validation-based model/epoch selection.
 """
 import torch
 from torch import nn
 from torch.utils.data import Dataset, DataLoader
 from transformers import AutoTokenizer, AutoModelForSequenceClassification
 device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
 if device.type!='cuda':raise RuntimeError('GPU_REQUIRED: select Kaggle GPU T4 (not CPU).')
 set_seed(seed)
 model_id=config['model_id']
 tok=AutoTokenizer.from_pretrained(model_id,use_fast=True)
 model=AutoModelForSequenceClassification.from_pretrained(model_id,num_labels=len(STANCES),
       ignore_mismatched_sizes=True).to(device)
 train_text=texts_for_model(train);val_text=texts_for_model(valid)
 trtok=tok(train_text,padding=False,truncation=True,max_length=config['max_length'])
 vatok=tok(val_text,padding=False,truncation=True,max_length=config['max_length'])
 class TextDS(Dataset):
  def __init__(self,enc,labels=None):self.enc=enc;self.labels=labels
  def __len__(self):return len(self.enc['input_ids'])
  def __getitem__(self,i):
   d={k:self.enc[k][i] for k in ('input_ids','attention_mask')}
   if self.labels is not None:d['labels']=int(self.labels[i])
   return d
 def collate(batch):
  haslab='labels' in batch[0]
  enc=tok.pad([{k:x[k] for k in ('input_ids','attention_mask')} for x in batch],
       return_tensors='pt',padding=True,pad_to_multiple_of=8)
  if haslab:enc['labels']=torch.tensor([x['labels'] for x in batch],dtype=torch.long)
  return enc
 ytr=train.label.map(LABEL2ID).to_numpy();yval=valid.label.map(LABEL2ID).to_numpy()
 trloader=DataLoader(TextDS(trtok,ytr),batch_size=config['batch_size'],shuffle=True,collate_fn=collate,num_workers=0)
 vlo=DataLoader(TextDS(vatok),batch_size=config['eval_batch_size'],shuffle=False,collate_fn=collate,num_workers=0)
 tlo=DataLoader(TextDS(trtok),batch_size=config['eval_batch_size'],shuffle=False,collate_fn=collate,num_workers=0)
 freq=np.bincount(ytr,minlength=len(STANCES))
 weights=len(ytr)/(len(STANCES)*np.maximum(freq,1));weights=np.clip(weights,0.2,config['max_class_weight'])
 weights=weights/np.mean(weights)
 cw=torch.tensor(weights,dtype=torch.float32,device=device)
 loss_fn=nn.CrossEntropyLoss(weight=cw)
 opt=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=0.01)
 from torch.optim.lr_scheduler import LambdaLR
 total_steps=max(1,len(trloader)*config['epochs']);warm=max(1,int(total_steps*0.08))
 scheduler=LambdaLR(opt,lambda step:step/warm if step<warm else max(0.,(total_steps-step)/max(1,total_steps-warm)))
 scaler=torch.amp.GradScaler('cuda',enabled=True)
 epoch_log=[];start=time.time();globalstep=0
 for ep in range(config['epochs']):
  model.train();running=0.;count=0
  for batch in trloader:
   batch={k:v.to(device) for k,v in batch.items()}
   y=batch.pop('labels')
   opt.zero_grad(set_to_none=True)
   with torch.autocast(device_type='cuda',dtype=torch.float16):
    out=model(**batch);loss=loss_fn(out.logits.float(),y)
   scaler.scale(loss).backward()
   scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
   scaler.step(opt);scaler.update();scheduler.step()
   running+=float(loss.item())*len(y);count+=len(y);globalstep+=1
  epoch_log.append({'epoch':ep+1,'train_loss':running/max(count,1),'steps':globalstep,'seconds':time.time()-start})
 @torch.inference_mode()
 def encode(loader):
  model.eval();emb=[];logit=[]
  for batch in loader:
   batch={k:v.to(device) for k,v in batch.items()}
   with torch.autocast(device_type='cuda',dtype=torch.float16):
    z=model(**batch,output_hidden_states=True,return_dict=True)
   h=z.hidden_states[-1].float()
   mask=batch['attention_mask'].unsqueeze(-1).float()
   pooled=(h*mask).sum(1)/mask.sum(1).clamp(min=1)
   emb.append(pooled.cpu().numpy());logit.append(z.logits.float().cpu().numpy())
  return np.concatenate(emb).astype(np.float32),np.concatenate(logit).astype(np.float32)
 et,zt=encode(tlo);ev,zv=encode(vlo)
 model_info={'model_id':model_id,'seed':seed,'train_size':len(train),'heldout_size':len(valid),
      'epochs':config['epochs'],'train_class_counts':dict(zip(STANCES,freq.tolist())),
      'class_weights':weights.tolist(),'steps':globalstep,'seconds':round(time.time()-start,1),
      'epoch_log':epoch_log,'hidden_size':et.shape[1],
      'model_revision':getattr(model.config,'_commit_hash',None) or 'NOT_REPORTED'}
 del model,opt,trloader,tlo,vlo
 torch.cuda.empty_cache()
 return et,ev,zt,zv,model_info


def fit_heads(tr,va,et,ev,zt,zv,ftr,fva,frtr,frva,seed):
 from sklearn.linear_model import LogisticRegression
 from sklearn.preprocessing import StandardScaler
 from sklearn.metrics import f1_score,accuracy_score,precision_recall_fscore_support
 from scipy.special import softmax
 y=tr.label.map(LABEL2ID).to_numpy();truth=va.label.map(LABEL2ID).to_numpy()
 if len(np.unique(y))<4:
  # No class can be invented. Proceed but report missing-class constraint.
  pass
 def make(*arrays):return np.column_stack(arrays).astype(np.float32)
 def norm_and_train(x,yx):
  sc=StandardScaler();xx=sc.fit_transform(x);yy=sc.transform(yx)
  clf=LogisticRegression(C=1.0,class_weight='balanced',max_iter=350,random_state=seed)
  clf.fit(xx,y)
  proba=np.zeros((len(yy),4),dtype=np.float64)
  pp=clf.predict_proba(yy)
  for i,cl in enumerate(clf.classes_):proba[:,int(cl)]=pp[:,i]
  return proba
 rng=np.random.default_rng(seed+701)
 dg=ftr[GRAPH_COLS].to_numpy();vg=fva[GRAPH_COLS].to_numpy()
 dl=ftr[LEX_COLS].to_numpy();vl=fva[LEX_COLS].to_numpy()
 ds=ftr[SEM_COLS].to_numpy();vs=fva[SEM_COLS].to_numpy()
 rs=frtr[SEM_COLS].to_numpy();rv=frva[SEM_COLS].to_numpy()
 # Strict parity; otherwise ontology and Python comparisons have different information.
 if not (np.array_equal(ds,rs) and np.array_equal(vs,rv)):
  raise ValueError('RDF/Python feature parity mismatch: refuse unfair ablation')
 rs_train_shuf=rs[rng.permutation(len(rs))]
 rs_valid_shuf=rv[rng.permutation(len(rv))]
 variants={
  'ENCODER_EMB':(et,ev),
  'ENCODER_GRAPH':(make(et,dg),make(ev,vg)),
  'ENCODER_GRAPH_LEX':(make(et,dg,dl),make(ev,vg,vl)),
  'ENCODER_GRAPH_PYSEM':(make(et,dg,dl,ds),make(ev,vg,vl,vs)),
  'ENCODER_GRAPH_RDF':(make(et,dg,dl,rs),make(ev,vg,vl,rv)),
  'ENCODER_GRAPH_RDF_SHUFFLED':(make(et,dg,dl,rs_train_shuf),make(ev,vg,vl,rs_valid_shuf)),
  'ENCODER_DIRECT':(None,None)}
 rows=[];pred=[]
 for name,(xt,xv) in variants.items():
  probabilities=softmax(zv,axis=1) if name=='ENCODER_DIRECT' else norm_and_train(xt,xv)
  yp=probabilities.argmax(1)
  p,r,f,s=precision_recall_fscore_support(truth,yp,labels=list(range(4)),zero_division=0)
  metrics={'model':name,'seed':seed,'n_train':len(tr),'n_eval':len(va),
    'macro_f1':float(f.mean()),'accuracy':accuracy_score(truth,yp),
    'denial_f1':float(f[LABEL2ID['deny']]),'denial_recall':float(r[LABEL2ID['deny']])}
  for i,lab in enumerate(STANCES):metrics[f'f1_{lab}']=float(f[i]);metrics[f'recall_{lab}']=float(r[i]);metrics[f'support_{lab}']=int(s[i])
  rows.append(metrics)
  for j,row in enumerate(va.itertuples(index=False)):
   rec={'post_id':row.post_id,'root_id':row.root_id,'event_group':row.event_group,
       'platform':row.platform,'official_split':row.split,'gold':row.label,'gold_id':int(truth[j]),
       'predicted':STANCES[int(yp[j])],'predicted_id':int(yp[j]),'model':name,'seed':seed,
       'source_text_sha256':row.text_sha256}
   rec.update({f'p_{lab}':float(probabilities[j,i]) for i,lab in enumerate(STANCES)})
   pred.append(rec)
 return pd.DataFrame(rows),pd.DataFrame(pred)


def make_event_folds(cases,n_folds=3):
 from sklearn.model_selection import StratifiedGroupKFold,GroupKFold
 yi=cases.label.map(LABEL2ID).to_numpy()
 groups=cases.event_group.astype(str).to_numpy()
 if len(set(groups))<n_folds:raise ValueError('Insufficient independent event groups for event CV')
 try:
  sp=StratifiedGroupKFold(n_splits=n_folds,shuffle=True,random_state=713)
  splits=list(sp.split(np.zeros(len(cases)),yi,groups=groups));method='StratifiedGroupKFold'
 except Exception:
  sp=GroupKFold(n_splits=n_folds);splits=list(sp.split(np.zeros(len(cases)),yi,groups=groups));method='GroupKFold'
 audit=[]
 for fold,(i,j) in enumerate(splits):
  gt=set(groups[i]);gv=set(groups[j]);inter=gt&gv
  audit.append({'fold':fold,'method':method,'train_n':len(i),'eval_n':len(j),'train_events':len(gt),
      'eval_events':len(gv),'overlap_event_groups':len(inter),
      'train_root_ids':int(cases.iloc[i].root_id.nunique()),'eval_root_ids':int(cases.iloc[j].root_id.nunique()),
      'overlap_root_ids':len(set(cases.iloc[i].root_id)&set(cases.iloc[j].root_id)),
      'train_class_counts':str(Counter(cases.iloc[i].label)),
      'eval_class_counts':str(Counter(cases.iloc[j].label))})
  if inter or (set(cases.iloc[i].root_id)&set(cases.iloc[j].root_id)):
   raise RuntimeError('Split leakage (event or root) in fold '+str(fold))
 return splits,pd.DataFrame(audit)


def aggregate_oof(oof):
 from sklearn.metrics import f1_score
 summary=[];per_class=[]
 for (model,seed),part in oof.groupby(['model','seed'],sort=True):
  truth=part.gold_id.astype(int).to_numpy();pred=part.predicted_id.astype(int).to_numpy()
  score=f1_score(truth,pred,labels=list(range(4)),average='macro',zero_division=0)
  metrics={'model':model,'seed':int(seed),'n':len(part),'n_events':part.event_group.nunique(),
           'macro_f1':score,'accuracy':float((truth==pred).mean())}
  for cl,lab in enumerate(STANCES):
   f=f1_score(truth==cl,pred==cl,zero_division=0)
   metrics['f1_'+lab]=f
   support=int((truth==cl).sum())
   per_class.append({'model':model,'seed':seed,'class':lab,'f1':f,'n_support':support,
                     'recall':float(((truth==cl)&(pred==cl)).sum()/max(support,1))})
  summary.append(metrics)
 return pd.DataFrame(summary),pd.DataFrame(per_class)

def paired_event_bootstrap(oof,model_a,model_b,B=1200,bootstrap_seed=891):
 """Preserve row pairing and same sampled event clusters across 3 seed replicates.
 Report mean delta over seeds; event bootstrap uncertainty conditional on selected seeds.
 """
 from sklearn.metrics import f1_score
 a=oof[oof.model.eq(model_a)].copy()
 b=oof[oof.model.eq(model_b)].copy()
 if a.empty or b.empty:return {'contrast':model_a+' − '+model_b,'status':'NO_PREDICTIONS'}
 keys=['seed','post_id','event_group']
 m=a.merge(b,on=keys,suffixes=('_a','_b'),validate='one_to_one')
 if len(m)!=len(a) or len(m)!=len(b):raise RuntimeError('Pairing mismatch in bootstrap')
 if not (m.gold_id_a==m.gold_id_b).all():raise RuntimeError('Gold mismatch in pairing')
 seeds=sorted(m.seed.unique());events=sorted(m.event_group.unique());K=len(events)
 if K<6:return {'status':'INSUFFICIENT_EVENT_GROUPS','event_groups':K,'contrast':model_a+' − '+model_b}
 # Individual seeded scores calculated on all OOF rows; bootstrapped events drawn with replacement.
 per={}
 for seed in seeds:
  d=m[m.seed.eq(seed)].reset_index(drop=True)
  idmap={ev:np.flatnonzero(d.event_group.to_numpy()==ev) for ev in events}
  per[seed]=(d.gold_id_a.to_numpy().astype(int),d.predicted_id_a.to_numpy().astype(int),
             d.predicted_id_b.to_numpy().astype(int),idmap)
 def get_delta(indices_by_seed):
  diffs=[]
  for seed,idx in indices_by_seed.items():
   y,aa,bb,_=per[seed]
   fa=f1_score(y[idx],aa[idx],labels=list(range(4)),average='macro',zero_division=0)
   fb=f1_score(y[idx],bb[idx],labels=list(range(4)),average='macro',zero_division=0)
   diffs.append(fa-fb)
  return float(np.mean(diffs))
 observed=get_delta({s:np.arange(len(per[s][0])) for s in seeds})
 rng=np.random.default_rng(bootstrap_seed);boot=[]
 for _ in range(B):
  sampled=rng.choice(events,size=K,replace=True)
  byseed={s:np.concatenate([per[s][3][ev] for ev in sampled]) for s in seeds}
  boot.append(get_delta(byseed))
 lo,hi=np.quantile(boot,[0.025,0.975]);
 return {'contrast':model_a+' − '+model_b,'status':'OK','delta_mean_across_encoder_seeds':observed,
         'ci95_low':float(lo),'ci95_high':float(hi),'events':K,'seeds':seeds,
         'bootstrap_iterations':B,'scope':'Retrospective within-RumourEval event-held-out; not independent external test.',
         'inference_note':'Bootstrap over event groups with paired test instances and same sampled events across seeds. Encoder-seed uncertainty not modeled as a random population.'}


def make_figures(oof,agg,perclass,contrast,out):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 # No palette hardcoding; matplotlib default cycle.
 plot=agg.groupby('model',as_index=False).macro_f1.agg(['mean','std']).reset_index()
 plot['model']=pd.Categorical(plot['model'],categories=MODELS,ordered=True)
 plot=plot.sort_values('model')
 fig,ax=plt.subplots(figsize=(11,4.7))
 ax.bar(range(len(plot)),plot['mean'].values,yerr=plot['std'].fillna(0).values,capsize=3)
 ax.set_ylabel('Event-disjoint OOF Macro-F1');ax.set_xticks(range(len(plot)))
 ax.set_xticklabels([s.replace('ENCODER_','').replace('_','\n') for s in plot.model.astype(str)],fontsize=8)
 ax.set_title('MiniLM encoder + matched feature ablation (mean ± SD over seeds)')
 ax.set_ylim(0,min(1,max(0.1,plot['mean'].max()*1.20)))
 fig.tight_layout();fig.savefig(out/'FIG_01_EVENT_DISJOINT_ABLATION.png',dpi=170);plt.close(fig)
 df=perclass.groupby(['model','class'],as_index=False).f1.mean()
 compare=['ENCODER_GRAPH','ENCODER_GRAPH_LEX','ENCODER_GRAPH_PYSEM','ENCODER_GRAPH_RDF']
 fig,ax=plt.subplots(figsize=(9,5));width=.18
 x=np.arange(4)
 for idx,model in enumerate(compare):
  d=df[df.model.eq(model)].set_index('class').reindex(STANCES).f1.fillna(0).values
  ax.bar(x+(idx-1.5)*width,d,width,label=model.replace('ENCODER_',''))
 ax.set_xticks(x,STANCES);ax.set_ylabel('Per-class F1');ax.legend(loc='best',fontsize=8)
 ax.set_ylim(0,1);ax.set_title('Minority stance classes (event-disjoint)')
 fig.tight_layout();fig.savefig(out/'FIG_02_PER_CLASS_F1.png',dpi=170);plt.close(fig)
 fig,ax=plt.subplots(figsize=(10,3.7))
 c=contrast[contrast.status.eq('OK')].copy();x=np.arange(len(c));v=c.delta_mean_across_encoder_seeds.values
 err=np.array([v-c.ci95_low.values,c.ci95_high.values-v]) if len(c) else np.zeros((2,0))
 ax.errorbar(x,v,yerr=err,fmt='o',capsize=4)
 ax.axhline(0,linestyle='--',linewidth=1)
 ax.set_xticks(x,[s.replace('ENCODER_','').replace(' − ','\nvs ') for s in c.contrast],fontsize=8)
 ax.set_ylabel('Paired Macro-F1 difference');ax.set_title('Event-cluster bootstrap 95% intervals')
 fig.tight_layout();fig.savefig(out/'FIG_03_PAIRED_CI.png',dpi=170);plt.close(fig)


def technical_decision(summary,contrasts,parity):
 # Technical/parity gate is not equivalent to ontology success.
 get=lambda c:next((x for x in contrasts if x.get('contrast')==c and x.get('status')=='OK'),None)
 gain=get('ENCODER_GRAPH_PYSEM − ENCODER_GRAPH_LEX')
 onto=get('ENCODER_GRAPH_RDF − ENCODER_GRAPH_PYSEM')
 summary['scientific_decision']={
   'event_disjoint_protocol':'PASS' if summary.get('total_event_overlap',1)==0 else 'FAIL',
   'reddit_replies_recovered_coverage':summary.get('reddit_label_text_coverage'),
   'matched_ontology_python_features':'PASS' if parity.get('feature_mismatches')==0 else 'FAIL',
   'relative_semantic_relations_ci':gain,
   'rdf_over_python_predictive_ci':onto,
   'ontology_unique_predictive_gain':'NOT_ESTABLISHED' if parity.get('feature_mismatches')==0 else 'UNDETERMINED',
   'formal_consistency':'TECHNICAL' if parity.get('owlrl')=='PASS' else 'INCOMPLETE',
   'historical_72D_binary_rumor_external_validation':'NOT_PERFORMED',
   'claim_ontology_superiority':'NOT_SUPPORTED_BY_SAME_RULE_PARITY',
   'sota':'NOT_ASSESSED',
   'test_independence':'NO_PUBLICATION_CLAIM_EXTERNAL_INDEPENDENCE' }
 return summary


def output_manifest(out):
 files=[p for p in out.rglob('*') if p.is_file() and 'cache' not in p.relative_to(out).parts and p.name!='OUTPUT_SHA256_MANIFEST.csv']
 savecsv(pd.DataFrame([{'file':str(p.relative_to(out)),'bytes':p.stat().st_size,'sha256':sha(p)} for p in files]),out/'OUTPUT_SHA256_MANIFEST.csv')

def package(out,zpath):
 output_manifest(out)
 with zipfile.ZipFile(zpath,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for p in out.rglob('*'):
   if p.is_file() and 'cache' not in p.relative_to(out).parts:
    z.write(p,str(p.relative_to(out)))

def study(stage23_path,out,config):
 import torch,sklearn,rdflib
 t0=time.time();out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
 summary={'stage':'25.0','started':now(),'status':'STARTED',
   'study':'RumourEval stance (SDQC), event-disjoint internal evaluation; not binary rumor detection',
   'data_source':'RumourEval2019 public released human annotation keys',
   'stage23_input_sha256':sha(stage23_path), 'config':config,
   'no_fake_gold':True,'no_expert_surrogate':True,
   'versions':{'python':sys.version,'torch':torch.__version__,'sklearn':sklearn.__version__,
               'rdflib':rdflib.__version__},
   'gpu':{'available':torch.cuda.is_available(),'name':torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NO_GPU'}}
 dump_json(summary,out/'STAGE25_SUMMARY.json')
 if not torch.cuda.is_available():
  summary.update(status='BLOCKED_GPU_NOT_ENABLED',reason='Select GPU T4 in Kaggle Settings; no silent CPU approximation')
  dump_json(summary,out/'STAGE25_SUMMARY.json');return summary
 labels,meta=unpack_stage23(stage23_path)
 summary.update(released_stance_n=len(labels),input_metadata_n=len(meta))
 savecsv(labels[['post_id','task','label','split','label_source','annotation_key']],out/'RELEASED_GOLD_PROVENANCE.csv')
 files=[];zips={}
 for name,ent in EXPECTED.items():
  fn,rep=acquire(name,ent,out/'cache');files.append(rep)
  if fn:zips[name]=zipfile.ZipFile(fn)
 savecsv(pd.DataFrame(files),out/'SOURCE_ARCHIVE_INTEGRITY.csv')
 if len(zips)!=len(EXPECTED):
  summary.update(status='BLOCKED_SOURCE_ARCHIVES_NOT_SHA_VERIFIED',source_audit=files)
  dump_json(summary,out/'STAGE25_SUMMARY.json');return summary
 try:
  posts,errs,reddit_diag,methods=reconstruct_posts(zips,meta)
 finally:
  for z in zips.values():z.close()
 savecsv(errs,out/'PARSE_ERRORS.csv');savecsv(reddit_diag,out/'REDDIT_RAW_NODE_RECOVERY_AUDIT.csv')
 savecsv(posts[['post_id','root_id','event_group','platform','doc_path','source_path','parse_method','has_text','parent_id','t_epoch','text_sha256']],out/'POSTS_PROVENANCE_NO_TEXT.csv')
 cases=make_cases(labels,posts)
 # 'eligible' is a visibility gate, not use of label for feature selection.
 audit=cases[['post_id','label','split','root_id','event_group','platform','has_text','root_has_text',
              'eligible','depth','parent_known','source_path','text_sha256']].copy()
 savecsv(audit,out/'ELIGIBILITY_FLOW.csv')
 reddit=cases.platform.eq('reddit')
 reddit_reply=reddit&cases.post_id.ne(cases.root_id)
 summary.update(parsed_posts=len(posts),parse_methods=methods,labels_joined=len(cases),
   eligible_n=int(cases.eligible.sum()),eligible_label_distribution=dict(cases[cases.eligible].label.value_counts()),
   reddit_label_count=int(reddit.sum()),reddit_reply_gold_n=int(reddit_reply.sum()),
   reddit_reply_text_n=int((reddit_reply&cases.has_text.eq(1)).sum()),
   reddit_label_text_coverage=float(cases.loc[reddit,'has_text'].mean()) if reddit.any() else None,
   reddit_reply_coverage=float(cases.loc[reddit_reply,'has_text'].mean()) if reddit_reply.any() else None)
 if len(cases[cases.eligible])<1000:
  summary.update(status='BLOCKED_DATA_COVERAGE_TOO_LOW')
  dump_json(summary,out/'STAGE25_SUMMARY.json');return summary
 subset=cases[cases.eligible].copy().reset_index(drop=True)
 # Do not silently discard degenerate class conditions.
 if subset.label.nunique()<4:raise RuntimeError('Gold classes missing after eligible filter')
 xpy,traces=make_features(subset,posts)
 savecsv(traces,out/'EVIDENCE_RULE_TRACES_NO_VERACITY_GOLD.csv')
 xrdf,rdf_status=rdf_pipeline(posts,subset,xpy,traces,out)
 if rdf_status['feature_mismatches']:
  summary.update(status='BLOCKED_RDF_PYTHON_PARITY_FAILURE',mismatches=rdf_status['feature_mismatches'])
  dump_json(summary,out/'STAGE25_SUMMARY.json');return summary
 splits,leak=make_event_folds(subset,n_folds=config['n_folds'])
 savecsv(leak,out/'EVENT_SPLIT_AUDIT.csv')
 summary['total_event_overlap']=int(leak.overlap_event_groups.sum())
 summary['event_group_count']=int(subset.event_group.nunique())
 summary['eligible_by_platform']=subset.platform.value_counts().to_dict()
 if summary['total_event_overlap']>0:raise RuntimeError('Event split overlap')
 # Keep fold membership explicit and identical over all encoder seeds.
 folds=[]
 for j,(_,va) in enumerate(splits):
  q=subset.iloc[va][['post_id','root_id','event_group','label','platform']].copy();q['fold']=j;folds.append(q)
 savecsv(pd.concat(folds,ignore_index=True),out/'FOLD_MEMBERSHIP_OOF.csv')
 preds=[];train_logs=[];perfold=[]
 for fold,(tridx,validx) in enumerate(splits):
  train=subset.iloc[tridx].copy();valid=subset.iloc[validx].copy()
  ftr=xpy.iloc[tridx].copy();fva=xpy.iloc[validx].copy()
  rtr=xrdf.iloc[tridx].copy();rva=xrdf.iloc[validx].copy()
  for seed in config['seeds']:
   log('GPU train fold',fold,'seed',seed,'train',len(train),'heldout',len(valid))
   et,ev,zt,zv,train_log=finetune_and_embed(train,valid,seed,config)
   train_log.update({'fold':fold,'n_train_events':train.event_group.nunique(),
                     'n_eval_events':valid.event_group.nunique()})
   train_logs.append(train_log)
   dfm,dfp=fit_heads(train,valid,et,ev,zt,zv,ftr,fva,rtr,rva,seed)
   dfm['fold']=fold;dfp['fold']=fold
   preds.append(dfp);perfold.append(dfm)
   savecsv(pd.concat(preds,ignore_index=True),out/'OOF_PREDICTIONS_PRIVATE.csv')
   savecsv(pd.concat(perfold,ignore_index=True),out/'FOLD_LEVEL_METRICS.csv')
   dump_json(train_logs,out/'ENCODER_TRAINING_LOGS.json')
   del et,ev,zt,zv
 oof=pd.concat(preds,ignore_index=True)
 agg,perclass=aggregate_oof(oof)
 savecsv(agg,out/'PAPER_TABLE_01_EVENT_DISJOINT_MACRO_F1.csv')
 savecsv(perclass,out/'PAPER_TABLE_02_PER_CLASS_F1.csv')
 comparisons=[('ENCODER_GRAPH','ENCODER_EMB'),
              ('ENCODER_GRAPH_LEX','ENCODER_GRAPH'),
              ('ENCODER_GRAPH_PYSEM','ENCODER_GRAPH_LEX'),
              ('ENCODER_GRAPH_RDF','ENCODER_GRAPH_PYSEM'),
              ('ENCODER_GRAPH_RDF','ENCODER_GRAPH_RDF_SHUFFLED')]
 ci=[]
 for a,b in comparisons:
  log('Bootstrapping',a,'versus',b)
  ci.append(paired_event_bootstrap(oof,a,b,B=config['bootstrap_iterations']))
 cdf=pd.DataFrame(ci)
 savecsv(cdf,out/'PAPER_TABLE_03_PAIRED_EVENT_CI.csv')
 make_figures(oof,agg,perclass,cdf,out)
 # Explicit predictions parity audit: same inputs and model family mean exactly identical outcomes.
 ab=oof[oof.model.eq('ENCODER_GRAPH_PYSEM')][['seed','post_id','predicted_id']].merge(
    oof[oof.model.eq('ENCODER_GRAPH_RDF')][['seed','post_id','predicted_id']],on=['seed','post_id'],
    suffixes=('_py','_rdf'),validate='one_to_one')
 parity={'cases':len(ab),'predicted_disagreements':int((ab.predicted_id_py!=ab.predicted_id_rdf).sum()),
         'same_information_rules':True}
 dump_json(parity,out/'PREDICTION_PARITY_STATUS.json')
 summary.update(status='COMPLETED_WITH_SCIENTIFIC_LIMITS',total_seconds=time.time()-t0,
   oof_prediction_rows=len(oof),epochs_per_encoder_run=config['epochs'],
   encoder_runs=len(splits)*len(config['seeds']),
   event_disjoint_oof_rows_per_model_seed=len(subset),
   rdf_status=rdf_status,matched_rule_parity=parity)
 summary=technical_decision(summary,ci,rdf_status)
 dump_json(summary,out/'STAGE25_SUMMARY.json')
 paper='''# Stage 25 – Scientifically bounded interpretation (auto-generated)\n\n'''
 paper+=f"- Event-disjoint stance examples: {len(subset)}, groups: {summary['event_group_count']}, folds: {config['n_folds']}, encoder seeds: {config['seeds']}.\n"
 paper+=f"- Reddit labeled reply text coverage: {summary['reddit_reply_coverage']}. Examine `REDDIT_RAW_NODE_RECOVERY_AUDIT.csv`; do not treat missing text as a zero vector.\n"
 paper+='- All predictions are out-of-fold relative to event groups. The data are still RumourEval 2019 (internal benchmark), not a new external corpus.\n'
 paper+='- M2/M3/M4 use exactly the same pretrained/fine-tuned encoder, fitting and hyperparameters per fold. Python and RDF semantic cues share identical rules.\n'
 paper+='- OWL-RL entailment tests only logical correctness. No independently measured gain in rumor truth classification or CatBoost-72 exists here.\n'
 paper+='- SPARQL/RDF can improve auditability/standardization in principle, but no user evaluation or ontology-unique predictive effect is established from matched-rule parity.\n'
 paper+='- Stage 24 official dev had event overlap; do not pool its numbers with event-disjoint CV as if matched protocols.\n'
 paper+='- All lexical patterns were designed before this Stage 25 CV run, but the research program has prior Stage24 exposure to dev; regard this as retrospective rather than pristine preregistration.\n'
 paper+='- Gold stance is not rumor/non-rumor. No fair SOTA claim against in-domain test papers without identical splits.\n'
 for x in ci:
  paper+=f"- {x.get('contrast')}: delta={x.get('delta_mean_across_encoder_seeds')}, CI={x.get('ci95_low')}–{x.get('ci95_high')} ({x.get('status')}).\n"
 paper+='\n## Decision gates\n\n'
 for k,v in summary['scientific_decision'].items():paper+=f'- **{k}**: {v}\n'
 (out/'PAPER_RESULTS_INTERPRETATION_EN.md').write_text(paper,encoding='utf-8')
 return summary


def main():
 out=pathlib.Path(os.getenv('STAGE25_OUTPUT','/kaggle/working/IEEE_TCSS_STAGE25_OUTPUT'))
 out.mkdir(parents=True,exist_ok=True)
 zpath=pathlib.Path(os.getenv('STAGE25_ZIP','/kaggle/working/IEEE_TCSS_STAGE25_ONE_RUN_RESULTS.zip'))
 cfg={'model_id':os.getenv('STAGE25_MODEL','microsoft/MiniLM-L12-H384-uncased'),
      'n_folds':int(os.getenv('STAGE25_FOLDS','3')),
      'seeds':[42,123,2025],
      'epochs':int(os.getenv('STAGE25_EPOCHS','2')),
      'max_length':160,'batch_size':24,'eval_batch_size':48,
      'lr':2.5e-5,'max_class_weight':5.0,
      'bootstrap_iterations':int(os.getenv('STAGE25_BOOTSTRAPS','1000'))}
 stage23=pathlib.Path(os.getenv('STAGE25_STAGE23','/kaggle/working/IEEE_TCSS_STAGE23_ONE_RUN_RESULTS.zip'))
 try:
  if not stage23.is_file():raise FileNotFoundError('Stage23 source ZIP missing: '+str(stage23))
  s=study(stage23,out,cfg)
  log('FINAL STATUS',s.get('status'))
 except Exception as e:
  log('ERROR',repr(e))
  traceback.print_exc()
  dump_json({'stage':'25.0','status':'FAILED_WITH_DIAGNOSTIC','error':repr(e),
             'traceback':traceback.format_exc()[-14000:], 'started_at':now(), 'config':cfg},
            out/'STAGE25_FAILURE_DIAGNOSTIC.json')
 finally:
  package(out,zpath)
  log('FINAL ZIP:',zpath,'bytes:',zpath.stat().st_size)

if __name__=='__main__':main()
