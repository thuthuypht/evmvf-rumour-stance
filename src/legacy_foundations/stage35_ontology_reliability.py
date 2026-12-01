#!/usr/bin/env python3
"""Stage 35 — Ontology-Typed Reliability Calibration (OTRC).

One-run, GPU-T4, event-disjoint research protocol for RumourEval 2019.
Scientific contract:
* Neural supervised parameters fit ONLY on inner-training events.
* Rule reliability estimates fit ONLY on those training events.
* Hyperparameters fit ONLY on inner-validation events.
* Outer-test gold is accessed ONLY for end-of-fold metric computation.
* RDF/OWL and equivalent Python semantics MUST have identical predictions.
* OWL ontology is not assumed to improve prediction; benefit over typed-knowledge
  ablations is an empirical, falsifiable hypothesis.
* Previously inspected public test is NOT an independent hold-out.
* New data or human knowledge annotation is still needed to claim a new journal contribution.
"""
from __future__ import annotations
import os,sys,re,json,math,io,zipfile,hashlib,traceback,random,collections,shutil, argparse, pathlib, tempfile
os.environ.setdefault('USE_TF','0');os.environ.setdefault('USE_FLAX','0')
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score,fbeta_score,accuracy_score
import stage34_nli_eventcv as s34
import stage32_complete as s32

LABELS=s34.LABELS;L2I=s34.L2I
CONFIG=dict(stage=35,method='Ontology-Typed Reliability Calibration (OTRC)',seeds=[42,123],
 n_folds=3,neural='microsoft/deberta-v3-small',neural_epochs=3,
 alpha_grid=[0.,.15,.30,.55,1.0],deny_odds=[.8,1.,1.4,2.0],support_odds=[.8,1.,1.4],
 reliability_dirichlet=12.,max_log_evidence=.95,min_cue_events=3,
 bootstrap=600,protocol='pre-registered-after-Stage34 exploratory, NEVER independent confirmation',
 primary_contrasts=[['OWL_TYPED','NEURAL_CAL'],['OWL_TYPED','FLAT_CUES'],
                    ['OWL_TYPED','OWL_UNARY_ONLY'],['OWL_TYPED','OWL_INTERACTION_SHUFFLED'],
                    ['OWL_TYPED','OWL_SHUFFLED']],
 control_contract='OWL_RL vs equivalent Python typed features must have exactly equal probabilities',
 limits=['No new independently adjudicated ontology evidence','Previously repeatedly inspected same cohort',
         'NLI probabilities are relatedness signals, NOT ground truth of stance',
         'No official blind test used','Rules and a Bayesian-style reliability prior are not necessarily novel individually'])

FLAT=['refute','affirm','question','citation','hedge','negation','target_linked','nli_contradiction','nli_entailment']
# Typed evidence, including OWL-RL inferred class intersections. Every class name
# here is grounded in the published schema; no test labels define schema axioms.
INFERRED=['RefutationCue','AffirmationCue','QuestionCue','CitationCue','HedgeCue',
          'TargetLinkedCue','ContradictionSignal','EntailmentSignal','NegationCue',
          'ScopedRefutationEvidence','ScopedAgreementEvidence','ScopedQuestionEvidence',
          'CorroboratedRefutationEvidence','CorroboratedAgreementEvidence','ConflictingCues']
EX='https://example.org/tcss/stage35#'


def log(*x):print('[STAGE35]',*x,flush=True)
def dump(obj,path):pathlib.Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str),encoding='utf8')
def savecsv(x,path):x.to_csv(path,index=False,encoding='utf-8-sig')
def sha(path):return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
def stable_rng(s):return np.random.default_rng(int(s))

def normalize(a):
 a=np.asarray(a,float);a=np.nan_to_num(a,nan=0.,posinf=0.,neginf=0.)
 a=np.maximum(a,1e-8);return a/a.sum(axis=1,keepdims=True)

def calibrate(p,so=1.,do=1.):
 x=normalize(p).copy();x[:,0]*=float(so);x[:,1]*=float(do)
 return normalize(x)

# Deliberately conservative surface rules; these are weak cues, not gold truth.
RE_REFUTE=re.compile(r'\b(?:hoax|fake news|fabricated|debunked|completely false|not true|not real|didn.t happen|never happened|made up|misinformation|false claim|false rumou?r)\b',re.I)
RE_AFFIRM=re.compile(r'\b(?:confirmed|it is true|that.s true|exactly right|indeed|legitimate|this happened|yes it did|correct|absolutely true)\b',re.I)
RE_QUESTION=re.compile(r'\?|\b(?:how do (?:you|we) know|any proof|any source|where.s the proof|is this true|can anyone confirm|source\?|really\?)\b',re.I)
RE_HEDGE=re.compile(r'\b(?:maybe|perhaps|possibly|apparently|allegedly|i think|unsure|uncertain|supposedly|rumou?r(?:ed)?)\b',re.I)
RE_NEG=re.compile(r'\b(?:not|no|never|nothing|n.t|cannot|can.t|isn.t|aren.t|didn.t|doesn.t)\b',re.I)
RE_CITE=re.compile(r'https?://|\b(?:according to|report(?:ed)? by|official statement|press release)\b',re.I)
RE_CORE=re.compile(r"\b[a-z][a-z']{2,}\b",re.I)
STOP={'the','and','for','that','with','from','this','they','have','what','were','been','there','their',
      'your','about','will','would','could','should','into','also','just','really','some','only','when',
      'then','than','them','these','those','does','did','are','was','you','how','why','its','out','not'}

def target_score(root,reply):
 a=set(RE_CORE.findall(str(root).lower()))-STOP
 b=set(RE_CORE.findall(str(reply).lower()))-STOP
 if not a or not b:return 0.
 return len(a&b)/max(1,min(len(a),len(b)))

def raw_features(cases,nli):
 """Features ONLY depend on input text and frozen external pretrained NLI.

 No stance label, split ID, gold-derived rule or model prediction is accessed.
 NLI relation is treated as a noisy semantic signal, NOT an evidence gold label.
 """
 if len(cases)!=len(nli):raise ValueError('NLI_ALIGNMENT')
 raw=np.zeros((len(cases),len(FLAT)),dtype='int8');overlap=[]
 for i,(root,reply) in enumerate(zip(cases.root_text.fillna(''),cases.post_text.fillna(''))):
  root=str(root);reply=str(reply);linked=target_score(root,reply)
  f=[bool(RE_REFUTE.search(reply)),bool(RE_AFFIRM.search(reply)),bool(RE_QUESTION.search(reply)),
     bool(RE_CITE.search(reply)),bool(RE_HEDGE.search(reply)),bool(RE_NEG.search(reply)),
     linked>=.12,bool(nli[i,1]>=.80),bool(nli[i,0]>=.80)]
  raw[i]=np.asarray(f,dtype='int8');overlap.append(linked)
 return raw,np.asarray(overlap,dtype=np.float32)


def ontology_schema():
 """Small executable OWL 2 RL schema with actual intersection inferences.

 By design, no causal/stance entailment is claimed for NLI contradictions.
 """
 from rdflib import Graph,Namespace,RDF,RDFS,OWL,BNode
 from rdflib.collection import Collection
 from owlrl import DeductiveClosure, OWLRL_Semantics
 ns=Namespace(EX);g=Graph();g.bind('ex',ns);g.bind('owl',OWL)
 primitives=['ExplicitRefutationCue','ExplicitAffirmationCue','ExplicitQuestionCue',
             'ExplicitCitationCue','ExplicitHedgeCue','ExplicitNegationCue',
             'TargetLinkedCue','ContradictionSignal','EntailmentSignal']
 for cls in primitives+INFERRED:g.add((ns[cls],RDF.type,OWL.Class))
 hierarchy={'ExplicitRefutationCue':'RefutationCue','ExplicitAffirmationCue':'AffirmationCue',
  'ExplicitQuestionCue':'QuestionCue','ExplicitCitationCue':'CitationCue',
  'ExplicitHedgeCue':'HedgeCue','ExplicitNegationCue':'NegationCue'}
 for sub,superc in hierarchy.items():g.add((ns[sub],RDFS.subClassOf,ns[superc]))
 conjunctions={
  'ScopedRefutationEvidence':['RefutationCue','TargetLinkedCue'],
  'ScopedAgreementEvidence':['AffirmationCue','TargetLinkedCue'],
  'ScopedQuestionEvidence':['QuestionCue','TargetLinkedCue'],
  'CorroboratedRefutationEvidence':['RefutationCue','TargetLinkedCue','ContradictionSignal'],
  'CorroboratedAgreementEvidence':['AffirmationCue','TargetLinkedCue','EntailmentSignal'],
  'ConflictingCues':['RefutationCue','AffirmationCue']}
 for derived,parts in conjunctions.items():
  node=BNode();g.add((ns[derived],OWL.equivalentClass,node));g.add((node,RDF.type,OWL.Class))
  container=BNode();g.add((node,OWL.intersectionOf,container))
  Collection(g,container,[ns[p] for p in parts])
 # Put unique feature signatures on prototype instances, not thousands of posts;
 # OWL-RL closure over these prototypes has same unary-intersection entailments.
 DeductiveClosure(OWLRL_Semantics).expand(g)
 return g,primitives,conjunctions

PRIM_MAPPING={'refute':'ExplicitRefutationCue','affirm':'ExplicitAffirmationCue',
 'question':'ExplicitQuestionCue','citation':'ExplicitCitationCue','hedge':'ExplicitHedgeCue',
 'negation':'ExplicitNegationCue','target_linked':'TargetLinkedCue',
 'nli_contradiction':'ContradictionSignal','nli_entailment':'EntailmentSignal'}

def generate_inferences(raw,output_path=None):
 """Compute real OWL-RL inferences on unique cue signatures; materialize per post.

 Model-facing features are allowed only after the OWL reasoner has actually
 produced derived rdf:type assertions. This is tested against an independent
 Boolean implementation, not mistaken for greater predictive accuracy.
 """
 from rdflib import RDF,Namespace,URIRef
 from owlrl import DeductiveClosure, OWLRL_Semantics
 ns=Namespace(EX);schema,primitives,conjunctions=ontology_schema()
 signatures=np.unique(raw,axis=0)
 if len(signatures)>512:raise RuntimeError('IMPOSSIBLE_BINARY_SIGNATURES')
 # Run actual reasoner with one prototype per distinct signature.
 inferred={};G=schema
 for row in signatures:
  key=tuple(int(t) for t in row)
  hid=hashlib.sha256(bytes(key)).hexdigest()[:18];uri=ns['bundle_'+hid]
  for i,b in enumerate(key):
   if b:G.add((uri,RDF.type,ns[PRIM_MAPPING[FLAT[i]]]))
  inferred[key]=uri
 DeductiveClosure(OWLRL_Semantics).expand(G)
 lookup={}
 for key,uri in inferred.items():
  types={str(x).rsplit('#',1)[-1] for x in G.objects(uri,RDF.type)}
  lookup[key]=np.asarray([int(c in types) for c in INFERRED],dtype='int8')
  # Critical: both subclass and conjunctive inference are actually required.
  if key[FLAT.index('refute')] and 'RefutationCue' not in types:raise RuntimeError('MISSING_SUBCLASS_INFERENCE')
  if key[FLAT.index('refute')] and key[FLAT.index('target_linked')] and 'ScopedRefutationEvidence' not in types:
   raise RuntimeError('MISSING_OWL_INTERSECTION_INFERENCE')
 out=np.vstack([lookup[tuple(int(v) for v in r)] for r in raw]).astype('int8')
 if output_path:G.serialize(destination=str(output_path),format='turtle')
 parity=python_equivalent_inference(raw)
 if not np.array_equal(out,parity):
  where=np.argwhere(out!=parity)
  raise RuntimeError(f'OWL_PYTHON_PARITY_FAIL: {len(where)} mismatches first={where[:5].tolist()}')
 return out,{'unique_signatures':len(signatures),'asserted_schema_and_prototype_triples':len(G),
             'types':INFERRED,'parity_mismatches':0,'class_intersections':conjunctions}


def python_equivalent_inference(raw):
 """Independent hand-translated Boolean control; exact RDF parity is expected."""
 f={k:raw[:,j].astype(bool) for j,k in enumerate(FLAT)}
 r=f['refute'];a=f['affirm'];q=f['question'];c=f['citation'];h=f['hedge'];
 link=f['target_linked'];contra=f['nli_contradiction'];ent=f['nli_entailment'];neg=f['negation']
 cols=[r,a,q,c,h,link,contra,ent,neg,r&link,a&link,q&link,r&link&contra,a&link&ent,r&a]
 return np.asarray(cols,dtype=np.int8).T


def reliability_table(trX,trY,trGroup,columns,concentration=12.,min_events=3,stability=True):
 """Group-balanced Dirichlet shrinkage, fitted exclusively from INNER TRAIN.

 Normalized log probability ratios are cue evidence, not proof of stance. An
 event-support gate suppresses rules seen in fewer than min_events distinct
 training events. No outer/validation labels are used here.
 """
 y=np.asarray(trY,int);x=np.asarray(trX,dtype=int);grp=np.asarray(trGroup).astype(str)
 if x.shape[1]!=len(columns):raise RuntimeError('CUE_COLUMN_MISMATCH')
 event_sizes=pd.Series(grp).value_counts().to_dict();w=np.asarray([1./event_sizes[g] for g in grp])
 w*=len(grp)/w.sum()
 baseline=np.bincount(y,weights=w,minlength=4);pi=(baseline+2.)/(baseline.sum()+8.)
 strengths=[];rows=[]
 for j,name in enumerate(columns):
  flag=x[:,j].astype(bool);events=np.unique(grp[flag]);n_events=len(events)
  cnt=np.bincount(y[flag],weights=w[flag],minlength=4)
  den=cnt.sum();posterior=(cnt+concentration*pi)/(den+concentration)
  delta=np.log(np.maximum(posterior,1e-9)/np.maximum(pi,1e-9))
  event_factor=min(1.,n_events/max(min_events,1)) if n_events>=min_events else 0.
  support_factor=min(1.,math.sqrt(den/30.))
  # Optional leave-event-out stability penalty, estimated ONLY from inner-train events.
  # It downweights an evidence type whose label association reverses between events.
  event_offsets=[]
  for event in events:
   subs=flag & (grp==event)
   evcount=np.bincount(y[subs],weights=w[subs],minlength=4)
   evpost=(evcount+4.*pi)/(evcount.sum()+4.)
   event_offsets.append(np.log(np.maximum(evpost,1e-9)/np.maximum(pi,1e-9)))
  variation=float(np.mean(np.square(np.asarray(event_offsets)-delta))) if len(event_offsets)>1 else 0.
  stability_factor=(1./(1.+2.*variation)) if stability else 1.
  trust=event_factor*support_factor*stability_factor
  delta=np.clip(delta,-CONFIG['max_log_evidence'],CONFIG['max_log_evidence'])*trust
  strengths.append(delta)
  rows.append({'cue':name,'event_support':int(n_events),'train_posts':int(flag.sum()),
              'effective_weighted_count':float(den),'reliability':float(trust),'cross_event_variation':variation,'stability_factor':float(stability_factor),
              **{f'log_lr_{lab}':float(delta[i]) for i,lab in enumerate(LABELS)}})
 return np.asarray(strengths,float),pd.DataFrame(rows)


def apply_prior(p,evidence,table,alpha):
 p=normalize(p);e=np.asarray(evidence,float)
 if e.shape[1]!=table.shape[0]:raise RuntimeError('RELIABILITY_DIM_MISMATCH')
 # Average active evidence to avoid spurious boost from long posts.
 ev=e@table;den=np.maximum(1.,np.sqrt(np.maximum(1.,e.sum(axis=1))))
 ev=ev/den[:,None]
 z=np.log(p)+float(alpha)*ev
 z=z-z.max(axis=1,keepdims=True);v=np.exp(z)
 return normalize(v)


def group_metrics(y,p,groups):
 y=np.asarray(y,int);p=np.asarray(p,int);groups=np.asarray(groups).astype(str)
 per=f1_score(y,p,labels=[0,1,2,3],average=None,zero_division=0)
 vals=s34.mvals(y,p,groups)
 return {**vals,'minority_mean_f1':float((per[0]+per[1])/2)}


def select_calibration(y,groups,prob,rawval,typedval,flat_table,typed_table,shufval=None,shuf_table=None,unstable_table=None,unary_table=None,interaction_val=None,interaction_table=None):
 """Hyperparameters fitted ONLY to inner validation labels. Locked candidates."""
 variants={'NEURAL_CAL':(None,None),
           'FLAT_CUES':(rawval,flat_table),
           'OWL_TYPED':(typedval,typed_table),
           'PYTHON_PARITY':(typedval,typed_table)}
 if shufval is not None:variants['OWL_SHUFFLED']=(shufval,shuf_table)
 if unstable_table is not None:variants['OWL_NO_STABILITY']=(typedval,unstable_table)
 if unary_table is not None:variants['OWL_UNARY_ONLY']=(typedval[:,:9],unary_table)
 if interaction_val is not None:
  if interaction_table is None:raise RuntimeError('MISSING_INTERACTION_SHUFFLE_TABLE')
  variants['OWL_INTERACTION_SHUFFLED']=(interaction_val,interaction_table)
 chosen={};logs=[]
 for name,(cue,table) in variants.items():
  candidates=[]
  for alpha in ([0.] if cue is None else CONFIG['alpha_grid']):
   p=prob if cue is None else apply_prior(prob,cue,table,alpha)
   for so in CONFIG['support_odds']:
    for do in CONFIG['deny_odds']:
     z=calibrate(p,so,do);m=group_metrics(y,z.argmax(axis=1),groups)
     # Utility chosen before the test (not maximum minority F1 alone).
     util=m['macro_f1']+.15*m['minority_mean_f1']+.08*m['event_balanced_macro_f1']
     candidates.append({'arm':name,'alpha':float(alpha),'so':float(so),'do':float(do),
                        'utility':float(util),**m})
  # Tie-breaking always favours less symbolic intervention (alpha=0) and neutral odds.
  best=max(candidates,key=lambda x:(round(x['utility'],9),-x['alpha'],
                                       -abs(math.log(x['so']))-abs(math.log(x['do']))))
  chosen[name]=best;logs.append(best)
 return chosen,logs


def predict_arm(p,features,table,param):
 x=p if features is None else apply_prior(p,features,table,param['alpha'])
 return calibrate(x,param['so'],param['do'])


def select_abstention(valp,validation_groups,quality_val,testp,quality_test):
 """Nonconformity quality = low neural confidence + ontology evidence conflict.

 Neither test labels nor target test coverage select any thresholds. This
 returns validation-derived coverage thresholds and outer-test acceptance masks.
 """
 def risk_scores(p,q):
  return 1.-np.max(p,axis=1)+.12*np.asarray(q,float).reshape(-1)
 vs=risk_scores(valp,quality_val);ts=risk_scores(testp,quality_test)
 # Coverage targets are fixed, actual held-out coverage is reported separately.
 outputs={}
 for target in [.8,.9]:
  cutoff=float(np.quantile(vs,target))
  outputs[target]={'threshold':cutoff,'accepted':ts<=cutoff,
                   'val_coverage':float((vs<=cutoff).mean())}
 return outputs


def validate_graph_and_provenance(cases,raw,typed,out,limit=250):
 """Create executable provenance/SHACL audit without gold labels.

 A SHACL pass means data graph structural validity, not truth of cues.
 """
 from rdflib import Graph,Namespace,RDF,Literal,URIRef
 from rdflib.namespace import XSD
 from rdflib import BNode
 ns=Namespace(EX);prov=Namespace('http://www.w3.org/ns/prov#')
 g=Graph();g.bind('s35',ns);g.bind('prov',prov)
 for j,row in cases.head(limit).reset_index(drop=True).iterrows():
  pkey=hashlib.sha256(str(row.post_id).encode()).hexdigest()[:24]
  rkey=hashlib.sha256(str(row.root_id).encode()).hexdigest()[:24]
  p=ns['post_'+pkey];root=ns['root_'+rkey];ev=ns['cuebundle_'+pkey]
  g.add((p,RDF.type,ns.Post));g.add((root,RDF.type,ns.Root))
  g.add((p,ns.targetRoot,root));g.add((p,prov.wasDerivedFrom,Literal(str(row.source_path))))
  g.add((p,ns.hasCueBundle,ev));g.add((ev,RDF.type,ns.CueBundle))
  g.add((ev,prov.wasDerivedFrom,p));g.add((ev,ns.aboutRoot,root))
  for k,flag in enumerate(raw[j]):
   if flag:g.add((ev,ns.hasRawCue,Literal(FLAT[k])))
  for k,flag in enumerate(typed[j]):
   if flag:g.add((ev,RDF.type,ns[INFERRED[k]]))
  g.add((ev,ns.inferenceAlgorithm,Literal('OWL 2 RL class intersection closure')))
 path=out/'PROV_O_EVIDENCE_TRACE_SAMPLE.ttl';g.serialize(destination=str(path),format='turtle')
 shacl='''@prefix sh: <http://www.w3.org/ns/shacl#> .
 @prefix s35: <https://example.org/tcss/stage35#> .
 @prefix prov: <http://www.w3.org/ns/prov#> .
 s35:PostShape a sh:NodeShape ; sh:targetClass s35:Post ;
  sh:property [ sh:path s35:targetRoot ; sh:minCount 1 ; sh:maxCount 1 ; sh:class s35:Root ] ;
  sh:property [ sh:path prov:wasDerivedFrom ; sh:minCount 1 ; sh:maxCount 1 ] ;
  sh:property [ sh:path s35:hasCueBundle ; sh:minCount 1 ; sh:maxCount 1 ; sh:class s35:CueBundle ] .
 s35:CueShape a sh:NodeShape ; sh:targetClass s35:CueBundle ;
  sh:property [ sh:path s35:aboutRoot ; sh:minCount 1 ; sh:maxCount 1 ; sh:class s35:Root ] ;
  sh:property [ sh:path prov:wasDerivedFrom ; sh:minCount 1 ; sh:maxCount 1 ] .
 '''
 (out/'SHACL_EVIDENCE_SHAPES.ttl').write_text(shacl,encoding='utf8')
 try:
  from pyshacl import validate
  shapes=Graph().parse(data=shacl,format='turtle')
  conforms,report_graph,report_text=validate(data_graph=g,shacl_graph=shapes,
                                               inference='none',abort_on_first=False)
  (out/'SHACL_REPORT.txt').write_text(str(report_text),encoding='utf8')
  if not conforms:raise RuntimeError('SHACL_STRUCTURAL_VALIDATION_FAILED')
  status='VALIDATED_PYSHACL'
 except ImportError:
  # For local software-only self test; actual research mode requires pySHACL.
  if os.getenv('STAGE35_ALLOW_NO_SHACL')=='1':status='NOT_VERIFIED_SOFTWARE_ONLY'
  else:raise RuntimeError('PYSHACL_REQUIRED_FOR_REAL_RESEARCH_RUN')
 return {'sample_posts':min(limit,len(cases)),'triples':len(g),'shacl_status':status,
         'ontology_gain_claim':'NOT_ESTABLISHED_BY_SCHEMA_VALIDITY'}


def paired_ci(pred,a,b,B=600,seed=3550):
 aa=pred[pred.model==a];bb=pred[pred.model==b]
 if aa.empty or bb.empty:return []
 m=aa.merge(bb,on=['post_id','seed'],suffixes=('_a','_b'),validate='one_to_one')
 if len(m)!=len(aa) or len(m)!=len(bb) or (m.gold_id_a!=m.gold_id_b).any():
  raise RuntimeError('PAIRED_PREDICTION_ALIGNMENT_FAILED')
 # Bootstrap at event level, within each seed. Treat all items of one event
 # as one cluster; average statistic across seeds, rather than pooling seeds as
 # if they were independent observed threads.
 rng=stable_rng(seed);out=[]
 for metric in ['macro_f1','deny_f1','support_f1','event_balanced_macro_f1']:
  seeds=sorted(m.seed.unique());eventmap={}
  vals=[]
  for sd in seeds:
   d=m[m.seed==sd].reset_index(drop=True)
   ev=d.event_group_a.astype(str).to_numpy();events=sorted(np.unique(ev))
   eventmap[sd]=(d,{evv:np.where(ev==evv)[0] for evv in events},events)
   ya=d.gold_id_a.to_numpy(int);pa=d.pred_id_a.to_numpy(int);pb=d.pred_id_b.to_numpy(int)
   vals.append(group_metrics(ya,pa,ev)[metric]-group_metrics(ya,pb,ev)[metric])
  boot=[]
  for k in range(B):
   effects=[]
   for sd in seeds:
    d,ix,ev=eventmap[sd]
    sampled=rng.choice(ev,size=len(ev),replace=True)
    idx=np.concatenate([ix[v] for v in sampled]);sub=d.iloc[idx]
    yy=sub.gold_id_a.to_numpy(int)
    effects.append(group_metrics(yy,sub.pred_id_a.to_numpy(int),sub.event_group_a)[metric]
                   -group_metrics(yy,sub.pred_id_b.to_numpy(int),sub.event_group_a)[metric])
   boot.append(np.mean(effects))
  out.append(dict(a=a,b=b,metric=metric,delta=float(np.mean(vals)),ci_low=float(np.percentile(boot,2.5)),
                  ci_high=float(np.percentile(boot,97.5)),seeds=len(seeds),event_clusters=len(eventmap[seeds[0]][2]),
                  B=B,status='EXPLORATORY_MULTIPLE_REPEATED_DATASET_SEARCHES_NOT_BLIND'))
 return out


def masked_metrics(frame,accepted):
 accepted=np.asarray(accepted,bool);y=frame.gold_id.to_numpy(int);p=frame.pred_id.to_numpy(int)
 if accepted.sum()<4:return dict(coverage=float(accepted.mean()),risk=float('nan'),selective_macro_f1=float('nan'))
 mm=group_metrics(y[accepted],p[accepted],frame.event_group.astype(str).to_numpy()[accepted])
 return dict(coverage=float(accepted.mean()),risk=float((p[accepted]!=y[accepted]).mean()),
             selective_macro_f1=mm['macro_f1'],selective_deny_f1=mm['deny_f1'])


def write_model_predictions(test,seed,fold,arm,p):
 d=s34.write_prediction(test[['post_id','root_id','event_group','platform']],seed,fold,arm,p)
 return d


def plot_results(agg,comparisons,out):
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 means=agg.groupby('model',as_index=False)[['macro_f1','support_f1','deny_f1','event_balanced_macro_f1']].mean()
 for metric,fn in [('macro_f1','FIG_01_MACRO_F1.png'),('deny_f1','FIG_02_DENY_F1.png'),
                   ('event_balanced_macro_f1','FIG_03_EVENT_BALANCED_F1.png')]:
  means0=means.sort_values(metric)
  fig,ax=plt.subplots(figsize=(10,5));ax.barh(means0.model,means0[metric])
  ax.set_xlim(0,max(.1,float(means0[metric].max())*1.16));ax.set_xlabel(metric)
  ax.set_title('Stage35 exploratory event-disjoint CV (no blind test)')
  fig.tight_layout();fig.savefig(out/fn,dpi=150);plt.close(fig)
 d=comparisons[comparisons.metric=='macro_f1'].copy() if len(comparisons) else pd.DataFrame()
 if len(d):
  fig,ax=plt.subplots(figsize=(9,max(3,0.6*len(d)+2)));y=np.arange(len(d))
  ax.errorbar(d.delta,y,xerr=[d.delta-d.ci_low,d.ci_high-d.delta],fmt='o');ax.axvline(0,color='gray',ls='--')
  ax.set_yticks(y,d.a+' − '+d.b);ax.set_xlabel('Paired Δ macro-F1, event-cluster bootstrap')
  fig.tight_layout();fig.savefig(out/'FIG_04_PAIRED_CI.png',dpi=150);plt.close(fig)
 return means


def blind_human_audit_tasks(cases,raw,typed,out):
 """UNLABELED annotation workload. DO NOT auto-generate expert judgements."""
 rng=stable_rng(3543);chosen=set()
 for col in range(len(INFERRED)):
  idx=np.where(typed[:,col]!=0)[0]
  if len(idx):chosen.update(int(v) for v in rng.choice(idx,min(8,len(idx)),replace=False))
 if len(chosen)<120:
  others=np.asarray(sorted(set(range(len(cases)))-chosen),int)
  if len(others):chosen.update(int(v) for v in rng.choice(others,min(120-len(chosen),len(others)),replace=False))
 rows=[]
 for i in sorted(chosen):
  r=cases.iloc[i]
  rows.append(dict(post_hash=hashlib.sha256(str(r.post_id).encode()).hexdigest()[:20],
                   root_text=str(r.root_text)[:500],reply_text=str(r.post_text)[:500],
                   predicted_cue_types=';'.join([INFERRED[j] for j,v in enumerate(typed[i]) if v]),
                   human_refutation_valid='',human_support_valid='',human_query_valid='',
                   human_target_link_valid='',annotator_id='',notes=''))
 savecsv(pd.DataFrame(rows),out/'HUMAN_BLIND_EVIDENCE_AUDIT_TASKS.csv')
 return len(rows)


def read_frozen_reference(path):
 with zipfile.ZipFile(path) as z:
  ids=pd.read_csv(io.BytesIO(z.read('FROZEN_NLI_RELATION_IDS.csv')),dtype={'post_id':str})
  arr=np.load(io.BytesIO(z.read('FROZEN_NLI_RELATION_SCORES.npy')),allow_pickle=False)
  meta=json.loads(z.read('FROZEN_NLI_RELATION_METADATA.json'))
  checkpoints=json.loads(z.read('PINNED_MODEL_REVISIONS.json'))
  preds=pd.read_csv(io.BytesIO(z.read('STAGE34_LOCKED_PREDICTIONS.csv')),dtype={'post_id':str})
  prev=json.loads(z.read('STAGE34_SUMMARY.json'))
  splits=pd.read_csv(io.BytesIO(z.read('EVENT_DISJOINT_OUTER_SPLITS.csv')))
 if ids.post_id.duplicated().any() or arr.shape!=(len(ids),3):raise RuntimeError('FROZEN_NLI_ID_SHAPE_BAD')
 if hashlib.sha256(arr.tobytes()).hexdigest()!=meta['sha256']:
  raise RuntimeError('STAGE34_NLI_FEATURE_CHECKSUM_CHANGED')
 if set(preds.model)!=set(['BASE_REPLY_CAL','BASE_REPLY_RAW','NLI_ROOT_REPLY_CAL']):
  raise RuntimeError('STAGE34_LOCKED_MODEL_SET_CHANGED')
 if preds.groupby(['model','seed']).post_id.nunique().min()!=6636:raise RuntimeError('REFERENCE_MISSING_ROWS')
 if prev['n_cases']!=6636 or prev['n_events']!=49:raise RuntimeError('REFERENCE_METADATA_CHANGED')
 return ids,arr,checkpoints,preds,splits


def run(stage23,ref,out,mode='all'):
 out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
 dump(CONFIG,out/'FROZEN_STAGE35_PROTOCOL.json')
 if not zipfile.is_zipfile(stage23) or not zipfile.is_zipfile(ref):raise RuntimeError('INVALID_INPUT_ARCHIVE')
 ids,nli,checkpoints,locked,stage34_splits=read_frozen_reference(ref)
 dump({'stage23_sha256':sha(stage23),'stage34_reference_sha256':sha(ref),
       'checkpoint_revisions':checkpoints,'nli_scores_sha256':hashlib.sha256(nli.tobytes()).hexdigest()},
      out/'INPUT_INTEGRITY.json')
 if mode=='audit':
  # No GPU/network needed; verify all supplied previous data; actual OWL inference
  # will be executed in full mode after dependency installation.
  dump({'status':'PREFLIGHT_ONLY_NO_NEW_RESEARCH_RESULT',
        'reference_models':sorted(locked.model.unique()),'reference_rows':len(locked),
        'unique_ids':len(ids),'nli_shape':list(nli.shape)},out/'STAGE35_SUMMARY.json')
  return
 if mode=='selftest':
  synthetic_selftest(out);return
 # Research mode: all semantic and validation dependencies must exist.
 s34.check_gpu()
 import owlrl,pyshacl
 import torch,sklearn,transformers,rdflib
 dump({'python':sys.version,'torch':torch.__version__,'cuda':str(torch.version.cuda),
       'device':torch.cuda.get_device_name(0),'transformers':transformers.__version__,
       'sklearn':sklearn.__version__,'rdflib':rdflib.__version__,
       'owlrl':getattr(owlrl,'__version__','unknown'),
       'pyshacl':getattr(pyshacl,'__version__','unknown')},out/'ENVIRONMENT.json')
 # These are immutable revisions obtained by Stage34, NOT resolved anew each run.
 s34.PINNED_MODEL_REVISIONS.update(checkpoints)
 s34.SEEDS=CONFIG['seeds'];s34.CONFIG['epochs']=CONFIG['neural_epochs']
 cases=s32.reconstruct(stage23,out).sort_values('post_id').reset_index(drop=True)
 if len(cases)!=6636 or cases.event_group.nunique()!=49:raise RuntimeError('FROZEN_COHORT_CHANGED')
 if list(cases.post_id.astype(str))!=list(ids.post_id.astype(str)):
  # All alignment must be by IDs; no accidental row order zip join.
  index=dict(zip(ids.post_id.astype(str),range(len(ids))))
  if set(cases.post_id.astype(str))!=set(index):raise RuntimeError('NLI_COHORT_NOT_IDENTICAL')
  nli=nli[[index[str(k)] for k in cases.post_id]]
 if cases.post_id.duplicated().any():raise RuntimeError('POST_ID_DUPLICATE')
 folds,foldinfo=s34.split_event_group(cases)
 if not np.array_equal(foldinfo.test_n.to_numpy(),stage34_splits.test_n.to_numpy()):
  raise RuntimeError('STAGE34_FROZEN_SPLIT_CHANGED')
 observed_fold=locked[locked.model=='BASE_REPLY_CAL'][['post_id','fold']].drop_duplicates()
 if observed_fold.post_id.duplicated().any():raise RuntimeError('STAGE34_REF_FOLD_UNIQUE_FAILED')
 foldmap=dict(zip(observed_fold.post_id,observed_fold.fold))
 for fold,(_,te) in enumerate(folds):
  if any(int(foldmap[str(v)])!=fold for v in cases.iloc[te].post_id):
   raise RuntimeError('OUTER_SPLIT_NOT_IDENTICAL_TO_STAGE34')
 savecsv(foldinfo,out/'FROZEN_EVENT_SPLIT_AUDIT.csv')
 raw,overlap=raw_features(cases,nli)
 typed,reasoner_audit=generate_inferences(raw,out/'OWL_RL_INFERENCE_TEMPLATES.ttl')
 dump(reasoner_audit,out/'OWL_RL_PROOF_AUDIT.json')
 prov=validate_graph_and_provenance(cases,raw,typed,out,limit=300)
 dump(prov,out/'PROVENANCE_SHACL_AUDIT.json')
 rawdf=pd.DataFrame(raw,columns=['raw_'+x for x in FLAT]);rawdf.insert(0,'post_id',cases.post_id.astype(str))
 typeddf=pd.DataFrame(typed,columns=['owl_'+x for x in INFERRED]);typeddf.insert(0,'post_id',cases.post_id.astype(str))
 savecsv(rawdf,out/'CUE_ASSERTIONS_NO_GOLD.csv');savecsv(typeddf,out/'OWL_INFERRED_EVIDENCE_NO_GOLD.csv')
 blind_count=blind_human_audit_tasks(cases,raw,typed,out)
 # Each label enters only when fitting reliability or selecting validation params.
 idix={k:j for j,k in enumerate(cases.post_id.astype(str))}
 rows=[];calibrations=[];reliabilities=[];selective=[];training_history=[]
 cache=out/'checkpoint_preds';cache.mkdir(exist_ok=True)
 fingerprint=hashlib.sha256((sha(stage23)+sha(ref)+sha(__file__)+json.dumps(CONFIG,sort_keys=True)+json.dumps(checkpoints,sort_keys=True)).encode()).hexdigest()
 dump({'fingerprint':fingerprint},out/'CHECKPOINT_FINGERPRINT.json')
 for fold,(tr_indices,te_indices) in enumerate(folds):
  outer_train=cases.iloc[tr_indices].reset_index(drop=True);outer_test=cases.iloc[te_indices].reset_index(drop=True)
  te_x=outer_test[['post_id','root_id','root_text','post_text','event_group','platform']].copy()
  ix_test=np.asarray([idix[k] for k in outer_test.post_id.astype(str)],int)
  for seed in CONFIG['seeds']:
   itrain,ival=s34.inner_event_split(outer_train,int(seed),int(fold))
   va_x=ival[['post_id','root_id','root_text','post_text','event_group','platform']].copy()
   ix_train=np.asarray([idix[k] for k in itrain.post_id.astype(str)],int)
   ix_val=np.asarray([idix[k] for k in ival.post_id.astype(str)],int)
   assert not(set(itrain.event_group)&set(ival.event_group))
   assert not(set(itrain.event_group)&set(outer_test.event_group))
   assert not(set(ival.event_group)&set(outer_test.event_group))
   # Neural checkpoint results saved after each seed/fold. Failures preserve ZIP.
   fold_cache=cache/f'fold{fold}_seed{int(seed)}';fold_cache.mkdir(exist_ok=True)
   fn=fold_cache/'BASE_REPLY.npz';mfn=fold_cache/'BASE_REPLY.json'
   if fn.exists() and mfn.exists() and json.loads(mfn.read_text()).get('fingerprint')==fingerprint:
    z=np.load(fn,allow_pickle=False);vp=z['val'];tp=z['test'];hist=json.loads(mfn.read_text()).get('history',[])
    if vp.shape!=(len(ival),4) or tp.shape!=(len(outer_test),4):raise RuntimeError('BAD_RESTORED_CHECKPOINT')
    log('RESTORED',fold,seed)
   else:
    vp,tp,hist=s34.model_fit_predict(itrain,va_x,te_x,int(seed),'BASE_REPLY',fold,fold_cache)
    tmp=fold_cache/'BASE_REPLY.tmp.npz';np.savez_compressed(tmp,val=vp,test=tp)
    os.replace(tmp,fn)
    dump({'fingerprint':fingerprint,'history':hist,'train_n':len(itrain),
          'valid_n':len(ival),'test_n':len(outer_test)},mfn)
   training_history.append(dict(fold=fold,seed=int(seed),history=hist))
   ytr=itrain.label.map(L2I).to_numpy(int);yva=ival.label.map(L2I).to_numpy(int)
   gv=ival.event_group.astype(str).to_numpy();gtr=itrain.event_group.astype(str).to_numpy()
   ff,flatlog=reliability_table(raw[ix_train],ytr,gtr,FLAT,
                                 CONFIG['reliability_dirichlet'],CONFIG['min_cue_events'])
   ot,olog=reliability_table(typed[ix_train],ytr,gtr,INFERRED,
                             CONFIG['reliability_dirichlet'],CONFIG['min_cue_events'])
   flatlog.insert(0,'fold',fold);flatlog.insert(1,'seed',int(seed));flatlog.insert(2,'arm','FLAT')
   olog.insert(0,'fold',fold);olog.insert(1,'seed',int(seed));olog.insert(2,'arm','OWL')
   reliabilities.extend([flatlog,olog])
   # Shuffled negative control: permutation within train/val/test separately,
   # independent of ALL stance labels and all event identities.
   rng=stable_rng(3535+fold*1000+int(seed))
   trshuffle=typed[ix_train][rng.permutation(len(ix_train))]
   vashuffle=typed[ix_val][rng.permutation(len(ix_val))]
   teshuffle=typed[ix_test][rng.permutation(len(ix_test))]
   # Exact functional equivalence of the 9 primitive typed cues to raw cues:
   # the only difference between these and OWL_TYPED is higher-order composition.
   unary,unarylog=reliability_table(typed[ix_train,:9],ytr,gtr,INFERRED[:9],
                             CONFIG['reliability_dirichlet'],CONFIG['min_cue_events'])
   unarylog.insert(0,'fold',fold);unarylog.insert(1,'seed',int(seed));unarylog.insert(2,'arm','OWL_UNARY')
   reliabilities.append(unarylog)
   # Negative-control corruption: preserve each sample's *primitive cues* while
   # randomizing the joint, higher-order conjunction features by split. This
   # isolates compositional structure from the simple presence of cues.
   itrsh=typed[ix_train].copy();itrsh[:,9:]=itrsh[rng.permutation(len(ix_train)),9:]
   ivash=typed[ix_val].copy();ivash[:,9:]=ivash[rng.permutation(len(ix_val)),9:]
   itesh=typed[ix_test].copy();itesh[:,9:]=itesh[rng.permutation(len(ix_test)),9:]
   st_inter,log_inter=reliability_table(itrsh,ytr,gtr,INFERRED,
                             CONFIG['reliability_dirichlet'],CONFIG['min_cue_events'])
   log_inter.insert(0,'fold',fold);log_inter.insert(1,'seed',int(seed));log_inter.insert(2,'arm','OWL_INTERACTION_SHUFFLED')
   reliabilities.append(log_inter)
   unst,unstlog=reliability_table(typed[ix_train],ytr,gtr,INFERRED,
                             CONFIG['reliability_dirichlet'],CONFIG['min_cue_events'],stability=False)
   unstlog.insert(0,'fold',fold);unstlog.insert(1,'seed',int(seed));unstlog.insert(2,'arm','NO_STABILITY')
   reliabilities.append(unstlog)
   st,slog=reliability_table(trshuffle,ytr,gtr,INFERRED,
                             CONFIG['reliability_dirichlet'],CONFIG['min_cue_events'])
   slog.insert(0,'fold',fold);slog.insert(1,'seed',int(seed));slog.insert(2,'arm','SHUFFLED')
   reliabilities.append(slog)
   chosen,logs=select_calibration(yva,gv,vp,raw[ix_val],typed[ix_val],ff,ot,vashuffle,st,unst,unary,ivash,st_inter)
   # Exact OWL-Python parity is enforced beyond feature matching.
   pp=python_equivalent_inference(raw[ix_test])
   if not np.array_equal(pp,typed[ix_test]):raise RuntimeError('ONTOLOGY_FEATURE_PARITY_FAILED')
   chosen['PYTHON_PARITY']=chosen['OWL_TYPED'].copy()
   for item in logs:calibrations.append(dict(fold=fold,seed=int(seed),**item))
   configs={'NEURAL_RAW':(None,None,{'alpha':0.,'so':1.,'do':1.}),
            'NEURAL_CAL':(None,None,chosen['NEURAL_CAL']),
            'FLAT_CUES':(raw[ix_test],ff,chosen['FLAT_CUES']),
            'OWL_TYPED':(typed[ix_test],ot,chosen['OWL_TYPED']),
            'PYTHON_PARITY':(pp,ot,chosen['PYTHON_PARITY']),
            'OWL_SHUFFLED':(teshuffle,st,chosen['OWL_SHUFFLED']),
            'OWL_NO_STABILITY':(typed[ix_test],unst,chosen['OWL_NO_STABILITY']),
            'OWL_UNARY_ONLY':(typed[ix_test,:9],unary,chosen['OWL_UNARY_ONLY']),
            'OWL_INTERACTION_SHUFFLED':(itesh,st_inter,chosen['OWL_INTERACTION_SHUFFLED'])}
   test_probs={};val_probs={}
   for name,(f,table,par) in configs.items():
    pr=predict_arm(tp,f,table,par);test_probs[name]=pr
    rows.append(write_model_predictions(te_x,int(seed),int(fold),name,pr))
   # This ablation is required to be *mathematically equivalent* to FLAT_CUES
   # (only column order differs); any discrepancy signals feature misalignment.
   if not np.allclose(test_probs['FLAT_CUES'],test_probs['OWL_UNARY_ONLY'],rtol=1e-11,atol=1e-11):
    raise RuntimeError('FLAT_UNARY_PARITY_FAILED')
   if not np.array_equal(test_probs['OWL_TYPED'],test_probs['PYTHON_PARITY']):
    raise RuntimeError('OWL_PYTHON_PREDICTION_PARITY_FAILED')
   # Selective audit: threshold tuned only on validation, no test gold.
   val_owl=predict_arm(vp,typed[ix_val],ot,chosen['OWL_TYPED'])
   test_owl=test_probs['OWL_TYPED']
   conflict_idx=INFERRED.index('ConflictingCues')
   abst=select_abstention(val_owl,gv,typed[ix_val,conflict_idx],test_owl,typed[ix_test,conflict_idx])
   for target,d in abst.items():
    tepred=write_model_predictions(te_x,int(seed),int(fold),'OWL_TYPED',test_owl)
    tepred['gold_id']=outer_test.label.map(L2I).to_numpy(int)
    q=masked_metrics(tepred,d['accepted'])
    selective.append(dict(fold=fold,seed=int(seed),target_coverage=target,
                          val_coverage=d['val_coverage'],threshold=d['threshold'],**q,
                          note='EXPLORATORY_NO_EXCHANGEABILITY_GUARANTEE'))
   savecsv(pd.concat(rows,ignore_index=True),out/'PROGRESS_PREDICTIONS_NO_GOLD.csv')
   dump(calibrations,out/'INNER_EVENT_CALIBRATION_LOG.json')
   log('FOLD',fold,'SEED',seed,'DONE','OWL chosen alpha',chosen['OWL_TYPED']['alpha'],
       'SHUFFLE alpha',chosen['OWL_SHUFFLED']['alpha'])
 # Gold attached only AFTER all training/decisions complete.
 pred=pd.concat(rows,ignore_index=True)
 gold=cases[['post_id','label']].copy();gold['gold_id']=gold.label.map(L2I).astype(int)
 pred=pred.merge(gold[['post_id','gold_id']],on='post_id',validate='many_to_one')
 expected=len(cases)*len(CONFIG['seeds'])
 if pred.groupby('model').size().min()!=expected or pred.groupby('model').size().max()!=expected:
  raise RuntimeError('OOF_COVERAGE_MISMATCH')
 savecsv(pred,out/'STAGE35_EVENT_DISJOINT_OOF_PREDICTIONS_PRIVATE.csv')
 agg=[];pc=[];platform=[]
 for (model,seed),fr in pred.groupby(['model','seed'],sort=True):
  v=group_metrics(fr.gold_id,fr.pred_id,fr.event_group)
  agg.append(dict(model=model,seed=int(seed),n=len(fr),events=fr.event_group.nunique(),**v))
  per=f1_score(fr.gold_id,fr.pred_id,labels=[0,1,2,3],average=None,zero_division=0)
  for j,l in enumerate(LABELS):pc.append(dict(model=model,seed=int(seed),label=l,support=int((fr.gold_id==j).sum()),f1=float(per[j])))
  for name,g in fr.groupby('platform'):
   platform.append(dict(model=model,seed=int(seed),platform=name,n=len(g),**group_metrics(g.gold_id,g.pred_id,g.event_group)))
 agg=pd.DataFrame(agg);savecsv(agg,out/'PAPER_TABLE_01_MODEL_METRICS.csv')
 savecsv(pd.DataFrame(pc),out/'PAPER_TABLE_02_PER_CLASS.csv')
 savecsv(pd.DataFrame(platform),out/'PAPER_TABLE_03_PLATFORM.csv')
 ci=[]
 for k,(a,b) in enumerate(CONFIG['primary_contrasts']+[ ['OWL_TYPED','PYTHON_PARITY'],['OWL_TYPED','OWL_NO_STABILITY'] ]):
  ci+=paired_ci(pred,a,b,CONFIG['bootstrap'],seed=351+k)
 ci=pd.DataFrame(ci);savecsv(ci,out/'PAPER_TABLE_04_PAIRED_EVENT_CI.csv')
 means=plot_results(agg,ci,out)
 savecsv(means,out/'PAPER_TABLE_05_MEAN_SEEDS.csv')
 savecsv(pd.concat(reliabilities,ignore_index=True),out/'TRAIN_ONLY_CUE_RELIABILITY.csv')
 savecsv(pd.DataFrame(selective),out/'PAPER_TABLE_06_SELECTIVE_RISK.csv')
 dump(training_history,out/'TRAINING_LOGS.json')
 # Stage34 results are reference only. Do not learn post hoc ensemble weights.
 summary={'status':'COMPLETED_EXPLORATORY_OWL_RELIABILITY_EVENT_CV',
          'n':len(cases),'n_events':int(cases.event_group.nunique()),'seeds':CONFIG['seeds'],
          'neural_fine_tunings':len(CONFIG['seeds'])*CONFIG['n_folds'],
          'model_means':dict(zip(means.model,means.macro_f1)),
          'owl_inference':reasoner_audit,'provenance_shacl':prov,'human_cue_tasks_unlabeled':blind_count,
          'paired_gain_primary':ci[ci.metric=='macro_f1'].to_dict('records'),
          'ontology_vs_identical_python_parity':True,
          'composition_specific_controls':['OWL_UNARY_ONLY','OWL_INTERACTION_SHUFFLED'],
          'warning':'Do not select the best of numerous stages as an independent experiment.',
          'publication_gate':'NO_CLAIM_UNTIL_HUMAN_CUE_AUDIT_AND_INDEPENDENT_EXTERNAL_TEST',
          'negative_result_is_VALID':'Yes; no automatic ontology benefit claim'}
 dump(summary,out/'STAGE35_SUMMARY.json')
 report='''# IEEE TCSS manuscript readiness: Stage35

'''
 report+='- Stage34 NLI transfer failed; Stage35 uses fixed baseline DeBERTa-v3-small for matched decision-layer tests.\n'
 report+='- **Typed OWL inference** composes RDF/OWL class intersections to derive explicit evidence classes.\n'
 report+='- Reliability is estimated from INNER-TRAIN events with group balancing and Dirichlet shrinkage.\n'
 report+='- Calibration is INNER-VALIDATION-only; the outer event test is untouched before evaluation.\n'
 report+='- The ontology-derived feature vector is proven identical to equivalent Boolean Python inference. This **does not** prove RDF itself improves predictive performance.\n'
 report+='- Positive gains over calibrated neural, flat/unary cues and *interaction-only shuffling* are required to support compositional value.\n'
 report+='- Rule extraction remains heuristically grounded and **has no independent expert evidence annotations yet**; human audit tasks are exported blank.\n'
 report+='- These repeated train/dev folds are exploratory; official hidden and reused HF derivative test are not evaluated.\n'
 report+='- A convincing journal contribution additionally needs independent data and strong recent baselines.\n'
 (out/'PAPER_READINESS_AND_LIMITATIONS.md').write_text(report,encoding='utf8')


def synthetic_selftest(out):
 """Software-only mathematical/unit tests. NO publication results."""
 from types import SimpleNamespace
 rng=stable_rng(3550);n=180
 roots=['The official report says a fire occurred near the bridge']*n
 texts=[]
 for i in range(n):
  texts.append(['This is fake news and completely false, there is no evidence',
                'This happened and is confirmed','Is this true? any evidence?','Interesting story maybe'][i%4])
 f=pd.DataFrame(dict(post_id=[str(i) for i in range(n)],root_id=[str(i//3) for i in range(n)],
                     root_text=roots,post_text=texts,event_group=['e'+str(i//12) for i in range(n)],
                     platform=['twitter']*n,source_path=['synthetic']*n))
 nli=np.asarray([rng.dirichlet([1,1,1]) for i in range(n)])
 raw,ov=raw_features(f,nli)
 # When owlrl is installed, run the SAME ontology reasoner used in full research
 # mode before any expensive GPU training; this is a true operational preflight.
 try:
  import owlrl
  typed,proof=generate_inferences(raw,out/'SOFTWARE_TEST_OWL_PROOFS.ttl')
  audit=validate_graph_and_provenance(f,raw,typed,out,limit=20)
  assert audit['shacl_status']=='VALIDATED_PYSHACL'
  owl_status='REAL_OWL_RL_AND_SHACL_SMOKE_VERIFIED'
 except ImportError:
  typed=python_equivalent_inference(raw)
  owl_status='OWL_NOT_INSTALLED_LOCAL; full Kaggle mode requires OWL-RL'
 yy=np.arange(n)%4;tr=np.arange(120);va=np.arange(120,150);te=np.arange(150,180)
 g=f.event_group.to_numpy();probs=rng.dirichlet([2,2,2,4],size=n)
 flat,ft=reliability_table(raw[tr],yy[tr],g[tr],FLAT)
 onto,ot=reliability_table(typed[tr],yy[tr],g[tr],INFERRED)
 unstable,ut=reliability_table(typed[tr],yy[tr],g[tr],INFERRED,stability=False)
 unary,un=reliability_table(typed[tr,:9],yy[tr],g[tr],INFERRED[:9])
 chosen,logrows=select_calibration(yy[va],g[va],probs[va],raw[va],typed[va],flat,onto,
                                 unstable_table=unstable,unary_table=unary)
 assert 'OWL_NO_STABILITY' in chosen and 'OWL_UNARY_ONLY' in chosen
 assert np.allclose(predict_arm(probs[te],raw[te],flat,chosen['FLAT_CUES']),
                    predict_arm(probs[te],typed[te,:9],unary,chosen['OWL_UNARY_ONLY']))
 pf=predict_arm(probs[te],raw[te],flat,chosen['FLAT_CUES'])
 po=predict_arm(probs[te],typed[te],onto,chosen['OWL_TYPED'])
 assert np.isfinite(pf).all() and np.isfinite(po).all()
 assert np.allclose(po.sum(1),1.)
 ans=select_abstention(probs[va],g[va],typed[va,INFERRED.index('ConflictingCues')],
                       po,typed[te,INFERRED.index('ConflictingCues')])
 assert .8 in ans and .9 in ans
 rng2=stable_rng(35009)
 it=typed[tr].copy(); it[:,9:]=it[rng2.permutation(len(tr)),9:]
 iv=typed[va].copy(); iv[:,9:]=iv[rng2.permutation(len(va)),9:]
 inter,log_i=reliability_table(it,yy[tr],g[tr],INFERRED)
 choices,_=select_calibration(yy[va],g[va],probs[va],raw[va],typed[va],flat,onto,
                              interaction_val=iv,interaction_table=inter)
 assert 'OWL_INTERACTION_SHUFFLED' in choices
 dump({'status':'SYNTHETIC_SOFTWARE_TEST_ONLY','n':n,'calibration_rows':len(logrows),
       'ontology_reasoner_software_test':owl_status},out/'STAGE35_SUMMARY.json')
 savecsv(pd.DataFrame(logrows),out/'SOFTWARE_TEST_CALIBRATION.csv')


def zip_outputs(out):
 out=pathlib.Path(out);target=out.parent/'IEEE_TCSS_STAGE35_ONE_RUN_RESULTS.zip'
 with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for file in sorted(out.rglob('*')):
   if file.is_file() and not any(v in file.parts for v in ('source_cache','model_cache')):
    z.write(file,file.relative_to(out))
 return target


def main(argv=None):
 ap=argparse.ArgumentParser();ap.add_argument('--stage23',required=True);ap.add_argument('--ref34',required=True)
 ap.add_argument('--out',default='/kaggle/working/IEEE_TCSS_STAGE35_OUTPUT')
 ap.add_argument('--mode',choices=['all','audit','selftest'],default='all');args=ap.parse_args(argv)
 out=pathlib.Path(args.out);out.mkdir(parents=True,exist_ok=True)
 failure=False
 try:run(args.stage23,args.ref34,out,args.mode)
 except Exception:
  failure=True;dump({'status':'FAILED_DIAGNOSTICS_AVAILABLE','traceback':traceback.format_exc()},out/'STAGE35_FAILURE.json')
  log(traceback.format_exc())
 finally:
  manifest=[]
  for f in sorted(out.rglob('*')):
   if f.is_file() and 'source_cache' not in f.parts:
    manifest.append(dict(file=f.relative_to(out).as_posix(),bytes=f.stat().st_size,sha256=sha(f)))
  savecsv(pd.DataFrame(manifest),out/'OUTPUT_SHA256_MANIFEST.csv')
  dest=zip_outputs(out)
  log('RESULT_ZIP',str(dest),'size',dest.stat().st_size)
  print('STAGE35_OUTPUT_EXISTS',dest.is_file(),flush=True)
 if failure:raise SystemExit(1)
 print('FINAL STATUS', 'COMPLETED_EXPLORATORY' if args.mode=='all' else args.mode.upper(),flush=True)

if __name__=='__main__':main()
