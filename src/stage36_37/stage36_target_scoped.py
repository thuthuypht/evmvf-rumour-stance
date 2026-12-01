#!/usr/bin/env python3
"""IEEE TCSS Stage36: target-scoped conversational stance under event shift.

RESEARCH STATUS: exploratory, not prospective/blind.
Includes an actual OWL-RL parity audit, not a claim that OWL syntax improves accuracy.
Only train events' labels supervise fitting, calibrations use disjoint validation events;
outer test labels are joined after predictions are frozen.
"""
from __future__ import annotations
import argparse, collections, hashlib, itertools, json, math, os, pathlib, random, re, shutil, sys, traceback, zipfile
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import stage32_complete as s32
import stage34_nli_eventcv as s34
import stage35_ontology_reliability as s35

LABELS=s34.LABELS; L2I=s34.L2I
SEEDS=[42,123]
CONFIG=dict(stage=36,method='Target-Scoped Contrastive Evidence Graph (TSCEG)',
    status='REPEATED_COHORT_EXPLORATORY_NOT_INDEPENDENT_CONFIRMATION',
    seed_policy='PRE_SPECIFIED_42_123',seeds=SEEDS,n_folds=3,
    base='microsoft/deberta-v3-small',epochs=3,lr=2e-5,batch_size=12,
    gradient_accumulation=2,eval_batch_size=32,max_length=208,
    clip_norm=1.0,weight_decay=.01,contrastive_lambda=.08,contrastive_tau=.15,
    max_claim_chars=520,max_parent_chars=300,supervised_contrastive_positive='same_stance_DIFFERENT_event',
    alpha_grid=[0.0,0.20,0.45,0.75],support_odds=[.8,1.,1.4],deny_odds=[.8,1.,1.5,2.],
    dirichlet=12.,min_rule_events=3,bootstrap=800,
    primary_contrasts=[['CTX_SUPCON','STAGE35_NEURAL_CAL'],['CTX_SUPCON','CTX_CE'],
        ['TSCEG_OWL','CTX_SUPCON_CAL'],['TSCEG_OWL','TSCEG_FLAT'],
        ['TSCEG_OWL','TSCEG_COMPOSITION_SHUFFLED'],['TSCEG_OWL','STAGE35_OWL_NO_STABILITY']],
    external_test='NOT_PERFORMED', label_inventory=LABELS,
    citation_urls=['https://aclanthology.org/S19-2147/',
       'https://aclanthology.org/2020.aacl-main.92/',
       'https://aclanthology.org/2024.findings-emnlp.286/',
       'https://pmc.ncbi.nlm.nih.gov/articles/PMC9461462/',
       'https://aclanthology.org/2025.emnlp-main.407/'])

# All ontology features must be derived from observed text/lineage or frozen NLI,
# NOT from gold labels or predictions of a trained stance classifier.
BASIC_CONTEXT=['ParentPresent','ParentLexicalLink','RootLexicalLink',
               'ParentRefutationCue','ParentQuestionCue','LineageVerified','EarlyEvidence']
INFER_CONTEXT={
    'RootScopedRefutationEvidence':['RefutationCue','RootLexicalLink','LineageVerified'],
    'ParentScopedRefutationEvidence':['RefutationCue','ParentLexicalLink','LineageVerified'],
    'ParentQuestionAnswerEvidence':['AffirmationCue','ParentQuestionCue','LineageVerified'],
    'RootScopedQuestionEvidence':['QuestionCue','RootLexicalLink','LineageVerified'],
    'RootConflictingEvidence':['RefutationCue','AffirmationCue','RootLexicalLink']}
# Existing Stage35 evidence predicates come before new context predicates.
BASE_NAMES=s35.INFERRED
FLAT_NAMES=['primitive_'+a for a in s35.FLAT]+BASIC_CONTEXT
TYPED_NAMES=BASE_NAMES+BASIC_CONTEXT+list(INFER_CONTEXT)


def info(*args):print('[STAGE36]',*args,flush=True)
def write_json(o,path):pathlib.Path(path).write_text(json.dumps(o,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def save_csv(d,p):d.to_csv(p,index=False,encoding='utf-8-sig')
def checksum(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def norm(p):return s34.norm(p)


def scope_text(txt):
    txt=str(txt or '').lower()
    return set(w for w in re.findall(r"[a-z][a-z0-9'-]{2,}",txt) if w not in {'this','that','what','with','from','have','will','there','they','would','about','which','could','their','where','your','when','into','such','been','also','were','said','should','claim'})
def root_link(root,reply):
    a=scope_text(root);b=scope_text(reply)
    if not a or not b:return 0
    return int(len(a&b)/max(1,min(len(a),len(b)))>=.16)


def context_features(cases):
    """Label-free features derived from root/parent/reply texts and the existing lineage."""
    data=[]
    for r in cases.itertuples(index=False):
        root=str(r.root_text or '');rep=str(r.post_text or '');pa=str(r.parent_text or '')
        parent_present=int(bool(getattr(r,'parent_known',0)) and bool(pa.strip()))
        # A direct parent in same thread is a source linkage fact, not stance evidence.
        lineage=int(bool(getattr(r,'root_id','')) and str(getattr(r,'parent_id',''))!='' and
                    bool(getattr(r,'parent_known',0)) and
                    str(getattr(r,'root_id','')) in getattr(r,'ancestor_ids',[]))
        hrs=getattr(r,'hours_since_root',np.nan)
        early=int(bool(getattr(r,'time_consistent',0)) and pd.notna(hrs) and 0<=hrs<=72)
        data.append([parent_present,parent_present*root_link(pa,rep),root_link(root,rep),
          parent_present*int(bool(s35.RE_REFUTE.search(pa))),
          parent_present*int(bool(s35.RE_QUESTION.search(pa))),lineage,early])
    return np.asarray(data,dtype=np.int8)


def make_extended_features(raw,typed,ctx):
    """Primitive cues are fully preserved in FLAT baseline; OWL may add conjunctions."""
    raw=np.asarray(raw,dtype=np.int8);typed=np.asarray(typed,dtype=np.int8);ctx=np.asarray(ctx,dtype=np.int8)
    if typed.shape[1]!=len(BASE_NAMES) or ctx.shape[1]!=len(BASIC_CONTEXT):
        raise RuntimeError('FEATURE_DIMENSION_MISMATCH')
    # Build flat baseline with all raw cues and all context primitives.
    flat=np.hstack([raw,ctx]).astype(np.int8)
    primitives={name:typed[:,i] for i,name in enumerate(BASE_NAMES)}
    primitives.update({name:ctx[:,i] for i,name in enumerate(BASIC_CONTEXT)})
    infer=np.stack([np.logical_and.reduce([primitives[x].astype(bool) for x in args]).astype(np.int8)
                  for name,args in INFER_CONTEXT.items()],axis=1)
    richer=np.hstack([typed,ctx,infer]).astype(np.int8)
    assert flat.shape[1]==len(FLAT_NAMES) and richer.shape[1]==len(TYPED_NAMES)
    return flat,richer


def owl_rl_parity(primitives,derived,out):
    """Actually execute OWL-RL on each unique primitive signature, audit equality.

    Schema expresses class intersections. It cannot infer falsity from absence;
    observed negatives are never introduced as closed-world OWL facts.
    """
    from rdflib import Graph,Namespace,RDF,OWL,BNode
    from rdflib.collection import Collection
    from owlrl import DeductiveClosure,OWLRL_Semantics
    from rdflib import URIRef
    ns=Namespace('https://example.org/tcss/stage36#')
    keys=sorted({x for vals in INFER_CONTEXT.values() for x in vals})
    bits=np.stack([primitives[k] for k in keys],axis=1).astype(np.int8)
    uniq,reverse=np.unique(bits,axis=0,return_inverse=True)
    g=Graph();g.bind('evidence',ns)
    for k in keys:g.add((ns[k],RDF.type,OWL.Class))
    for name,requirements in INFER_CONTEXT.items():
        g.add((ns[name],RDF.type,OWL.Class)); b=BNode();coll=BNode()
        g.add((ns[name],OWL.equivalentClass,b));g.add((b,RDF.type,OWL.Class));g.add((b,OWL.intersectionOf,coll))
        Collection(g,coll,[ns[x] for x in requirements])
    for i,line in enumerate(uniq):
        individual=ns['signature_'+str(i)]
        for k,b in zip(keys,line):
            if int(b):g.add((individual,RDF.type,ns[k]))
    asserted=len(g)
    DeductiveClosure(OWLRL_Semantics,rdfs_closure=False,axiomatic_triples=False,datatype_axioms=False).expand(g)
    closure=np.asarray([[int((ns['signature_'+str(i)],RDF.type,ns[k]) in g)
                         for k in INFER_CONTEXT] for i in range(len(uniq))],dtype=np.int8)
    observed=closure[reverse]
    if not np.array_equal(observed,derived[:,-len(INFER_CONTEXT):]):
        dif=int((observed!=derived[:,-len(INFER_CONTEXT):]).sum())
        raise RuntimeError('OWL_RL_BOOLEAN_PARITY_FAILED:'+str(dif))
    g.serialize(destination=str(out/'STAGE36_OWL_RL_GRAPH.ttl'),format='turtle')
    audit=dict(signatures=len(uniq),asserted_triples=asserted,closure_triples=len(g),
           feature_mismatches=0,intersections=INFER_CONTEXT,
           inferential_claim='Inference is valid; comparative predictive gain must be established separately')
    write_json(audit,out/'STAGE36_OWL_AUDIT.json')
    return audit



def blind_context_evidence_tasks(cases,extended,out,max_tasks=160):
    """Export blinded annotation stimuli, without gold, prediction or feature reliability.

    Two annotators should independently judge whether a cue is (i) explicitly
    expressed, (ii) refers to the root rather than a local parent, and (iii)
    provides evidence for the claimed relation. The exported task is unscored.
    """
    rng=np.random.default_rng(3610)
    k=len(INFER_CONTEXT)
    rule_cols=TYPED_NAMES[-k:]
    picks=[]
    for j,name in enumerate(rule_cols):
        indices=np.flatnonzero(extended[:,-k+j]>0)
        rng.shuffle(indices);picks.extend(indices[:max(8,max_tasks//(2*k))].tolist())
    # Label-free random controls; no labels used in selection.
    controls=rng.permutation(len(cases))[:max_tasks].tolist()
    picks=list(dict.fromkeys(picks+controls))[:max_tasks]
    subset=cases.iloc[picks].reset_index(drop=True)
    tasks=pd.DataFrame({
      'task_id':['S36_'+str(i+1).zfill(4) for i in range(len(subset))],
      'root_text':subset.root_text.fillna(''),
      'parent_text':subset.parent_text.fillna(''),
      'reply_text':subset.post_text.fillna(''),
      'root_target_referred_to':['']*len(subset),
      'parent_target_referred_to':['']*len(subset),
      'explicit_refutation':['']*len(subset),
      'explicit_agreement':['']*len(subset),
      'valid_reasoning_scope':['']*len(subset),
      'evidence_precision_notes':['']*len(subset),
      'annotator_id':['']*len(subset)})
    save_csv(tasks,out/'STAGE36_BLIND_CONTEXT_EVIDENCE_AUDIT_TASKS.csv')
    save_csv(pd.DataFrame({'task_id':tasks.task_id,'post_id':subset.post_id.astype(str),
        **{name:extended[picks,j] for j,name in enumerate(TYPED_NAMES)}}),
        out/'STAGE36_BLIND_AUDIT_LOOKUP_PRIVATE.csv')
    write_json({'task_count':len(tasks),'gold_in_tasks':False,
       'evaluation_plan':'Two independent raters; blinded binary scope/cue judgments; adjudication and Cohen kappa; not yet completed',
       'warning':'Untested audit sheet does not establish semantic precision'},
       out/'STAGE36_HUMAN_EVIDENCE_AUDIT_PROTOCOL.json')
    return len(tasks)

def stage36_figures(agg,comparisons,out):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    means=agg.groupby('model',as_index=False)[['macro_f1','deny_f1','event_balanced_macro_f1']].mean()
    for metric,fn in [('macro_f1','FIG_01_MACRO_F1.png'),('deny_f1','FIG_02_DENY_F1.png'),
                       ('event_balanced_macro_f1','FIG_03_EVENT_BALANCED_F1.png')]:
        m=means.sort_values(metric);fig,ax=plt.subplots(figsize=(10,5))
        ax.barh(m.model,m[metric]);ax.set_xlim(0,max(.1,float(m[metric].max())*1.15))
        ax.set_xlabel(metric);ax.set_title('Stage36 exploratory event-disjoint CV; no blind test')
        fig.tight_layout();fig.savefig(out/fn,dpi=150);plt.close(fig)
    d=comparisons[comparisons.metric=='macro_f1']
    if len(d):
        fig,ax=plt.subplots(figsize=(11,max(3,len(d)*.6+2)))
        y=np.arange(len(d));ax.errorbar(d.delta,y,xerr=[d.delta-d.ci_low,d.ci_high-d.delta],fmt='o')
        ax.axvline(0,color='gray',linestyle='--');ax.set_yticks(y,d.a+' − '+d.b)
        ax.set_xlabel('Paired difference in Macro-F1; event-cluster bootstrap')
        fig.tight_layout();fig.savefig(out/'FIG_04_PAIRED_CI.png',dpi=150);plt.close(fig)
    return means

def train_stance_model(train,valid,test,seed,fold,loss_mode,output_dir):
    """Same encoder, input and training budget. SupCon is the sole change in loss.

    The model NEVER receives test labels. Parent context available at prediction
    is included in BOTH control and proposed arms. Gold is used only for train loss.
    """
    if loss_mode not in {'CE','SUPCON'}:raise ValueError(loss_mode)
    import torch
    import torch.nn.functional as F
    from torch import nn
    from torch.utils.data import Dataset,DataLoader,WeightedRandomSampler
    from transformers import AutoTokenizer,AutoModel,get_linear_schedule_with_warmup
    s34.seedall(seed+fold*2000)  # identical initialization across CE and SUPCON arms
    s34.check_gpu()
    device='cuda'
    revision=s34.PINNED_MODEL_REVISIONS.get(CONFIG['base'],'main')
    tok=AutoTokenizer.from_pretrained(CONFIG['base'],revision=revision,use_fast=False,trust_remote_code=False)
    base=AutoModel.from_pretrained(CONFIG['base'],revision=revision,trust_remote_code=False)
    hidden=base.config.hidden_size
    class Network(nn.Module):
        def __init__(self,enc):
            super().__init__();self.enc=enc;self.drop=nn.Dropout(.12)
            self.cls=nn.Linear(hidden,4)
            self.proj=nn.Sequential(nn.Linear(hidden,256),nn.GELU(),nn.Linear(256,128))
        def forward(self,**kwargs):
            z=self.enc(**kwargs).last_hidden_state[:,0,:]
            return self.cls(self.drop(z)),F.normalize(self.proj(z).float(),dim=-1)
    model=Network(base).to(device)
    def make_inputs(frame,labels):
        c=[];r=[]
        for z in frame.itertuples(index=False):
            root=str(z.root_text or '')[:CONFIG['max_claim_chars']]
            parent=str(z.parent_text or '')[:CONFIG['max_parent_chars']]
            if not bool(getattr(z,'parent_known',0)) or parent==root:parent=''
            context='Rumour claim: '+root
            if parent:context+='\nDirect parent post: '+parent
            c.append(context);r.append(str(z.post_text or ''))
        enc=tok(c,r,max_length=CONFIG['max_length'],truncation='longest_first',padding=False)
        ev=frame.event_group.astype('category').cat.codes.to_numpy(int) if labels else None
        y=frame.label.map(L2I).to_numpy(int) if labels else None
        class DS(Dataset):
            def __len__(self):return len(c)
            def __getitem__(self,i):
                o={k:v[i] for k,v in enc.items()}
                if y is not None:o['labels']=int(y[i]);o['event']=int(ev[i])
                return o
        return DS()
    def collate(rows):
        enc=tok.pad([{k:v for k,v in o.items() if k not in ('event','labels')} for o in rows],
            padding=True,return_tensors='pt',pad_to_multiple_of=8)
        if 'labels' in rows[0]:
            enc['labels']=torch.as_tensor([v['labels'] for v in rows]);enc['event']=torch.as_tensor([v['event'] for v in rows])
        return enc
    y=train.label.map(L2I).to_numpy(int)
    alpha=(len(y)/(4*np.maximum(np.bincount(y,minlength=4),1)))**.20
    alpha=torch.tensor(np.clip(alpha/alpha.mean(),.5,2.5),dtype=torch.float,device=device)
    sw=s34.sample_weights(train)
    rng=torch.Generator().manual_seed(int(seed)+101*int(fold)+17)
    dl=DataLoader(make_inputs(train,True),batch_size=CONFIG['batch_size'],
        sampler=WeightedRandomSampler(torch.tensor(sw,dtype=torch.double),len(sw),replacement=True,generator=rng),
        num_workers=0,collate_fn=collate)
    opt=torch.optim.AdamW(model.parameters(),lr=CONFIG['lr'],weight_decay=CONFIG['weight_decay'])
    steps=math.ceil(len(dl)/CONFIG['gradient_accumulation'])*CONFIG['epochs']
    schedule=get_linear_schedule_with_warmup(opt,num_warmup_steps=max(1,int(.06*steps)),num_training_steps=steps)
    scaler=torch.amp.GradScaler('cuda',enabled=True)
    def cross_event_supcon(z,labels,events):
        # One positive pair = same label in a DIFFERENT training event.
        zz=F.normalize(z,dim=1)
        sim=(zz@zz.T)/CONFIG['contrastive_tau']
        n=sim.size(0);diag=torch.eye(n,device=sim.device,dtype=torch.bool)
        pos=(labels[:,None]==labels[None,:])&(events[:,None]!=events[None,:])&(~diag)
        valid=~diag
        sim=sim.masked_fill(~valid,-1e4)
        logprob=sim-torch.logsumexp(sim,dim=1,keepdim=True)
        pc=pos.sum(1)
        good=pc>0
        if not good.any():return z.sum()*0
        per=-(logprob*pos).sum(1)/pc.clamp(min=1)
        # Counter majority-class dominance, without duplicating positives or changing labels.
        rare=alpha[labels].clamp(max=2.5)
        return (per[good]*rare[good]).sum()/rare[good].sum()
    history=[];model.train();optim_steps=0
    for epoch in range(CONFIG['epochs']):
        model.train();opt.zero_grad(set_to_none=True);epoch_ce=0.;epoch_sc=0.;num=0
        for it,batch in enumerate(dl):
            yb=batch.pop('labels').to(device);event=batch.pop('event').to(device)
            batch={k:v.to(device) for k,v in batch.items()}
            with torch.autocast('cuda',dtype=torch.float16): logits,z=model(**batch)
            ce=F.cross_entropy(logits.float(),yb,weight=alpha,reduction='none')
            prob=torch.exp(-ce.detach()).clamp(0.0,1.0)
            ce=((1-prob)**.7*ce).mean()
            sc=cross_event_supcon(z.float(),yb,event) if loss_mode=='SUPCON' else z.sum()*0
            total=(ce+CONFIG['contrastive_lambda']*sc)/CONFIG['gradient_accumulation']
            scaler.scale(total).backward()
            if (it+1)%CONFIG['gradient_accumulation']==0 or it+1==len(dl):
                scaler.unscale_(opt);torch.nn.utils.clip_grad_norm_(model.parameters(),CONFIG['clip_norm'])
                scaler.step(opt);scaler.update();schedule.step();opt.zero_grad(set_to_none=True);optim_steps+=1
            epoch_ce+=float(ce.detach())*len(yb);epoch_sc+=float(sc.detach())*len(yb);num+=len(yb)
        history.append({'epoch':epoch+1,'ce':epoch_ce/num,'supcon':epoch_sc/num,'optimizer_steps':optim_steps})
        info('EPOCH',loss_mode,'fold',fold,'seed',seed,history[-1]);sys.stdout.flush()
    @torch.inference_mode()
    def predict(frame):
        loader=DataLoader(make_inputs(frame,False),batch_size=CONFIG['eval_batch_size'],
                          shuffle=False,collate_fn=collate,num_workers=0)
        model.eval();a=[]
        for bt in loader:
            bt={k:v.to(device) for k,v in bt.items()}
            with torch.autocast('cuda',dtype=torch.float16):l,z=model(**bt)
            a.append(torch.softmax(l.float(),dim=-1).cpu().numpy())
        return np.concatenate(a).astype('float32')
    pv=predict(valid);pt=predict(test)
    del model,base,opt,dl,scaler
    torch.cuda.empty_cache()
    return pv,pt,history


def fit_reliability(xtrain,ytrain,gtrain,columns):
    # Stage35 reliability with NO variance shrinkage; Stage35 ablation found shrinkage harmful.
    return s35.reliability_table(xtrain,ytrain,gtrain,columns,
              concentration=CONFIG['dirichlet'],min_events=CONFIG['min_rule_events'],stability=False)


def select_calibration(probs,features,table,y,g,base_type='neutral'):
    """Select on inner-val groups; candidate grid fixed before inspecting outer test."""
    best=None;rows=[]
    grid=[(a,so,do) for a in (CONFIG['alpha_grid'] if features is not None else [0.])
          for so in CONFIG['support_odds'] for do in CONFIG['deny_odds']]
    for alpha,so,do in grid:
        p=norm(probs)
        if features is not None:p=s35.apply_prior(p,features,table,alpha)
        p=s35.calibrate(p,so,do)
        score=s34.val_score(y,p,g)
        # Tie-break toward simpler/no-evidence models and less-distorted odds.
        simplicity=abs(float(alpha)) + abs(math.log(so)) + abs(math.log(do))
        key=(round(score,9),-simplicity)
        row={'alpha':alpha,'so':so,'do':do,'validation_score':float(score),
             'validation_macro_f1':float(f1_score(y,p.argmax(1),average='macro',labels=range(4),zero_division=0))}
        rows.append(row)
        if best is None or key>best[0]:best=(key,row)
    return best[1],rows


def predict_calibrated(probs,features,table,param):
    p=norm(probs)
    if features is not None:p=s35.apply_prior(p,features,table,param['alpha'])
    return s35.calibrate(p,param['so'],param['do'])


def pred_rows(test,seed,fold,name,p):
    x=test[['post_id','root_id','event_group','platform']].copy()
    x['seed']=int(seed);x['fold']=int(fold);x['model']=name
    x['pred_id']=np.asarray(p).argmax(1)
    for j,k in enumerate(LABELS):x['p_'+k]=np.asarray(p)[:,j]
    return x


def matched_reference(path,cases,foldmap):
    """Reference Stage35 predictions are used ONLY in output evaluation, never for fitting."""
    with zipfile.ZipFile(path) as z:
        p=pd.read_csv(z.open('STAGE35_LOCKED_OOF.csv'),dtype={'post_id':str})
        meta=json.loads(z.read('LOCKED_REFERENCE_METADATA.json'))
    if meta['status']!='EXPLORATORY_REFERENCE_NOT_FIT':raise RuntimeError('BAD_REFERENCE_STATUS')
    needed={'NEURAL_CAL':'STAGE35_NEURAL_CAL','OWL_NO_STABILITY':'STAGE35_OWL_NO_STABILITY'}
    p=p[p.model.isin(needed)].copy()
    if len(p)!=len(cases)*len(SEEDS)*2:raise RuntimeError('REFERENCE_ROW_COUNT_MISMATCH')
    if p.duplicated(['post_id','seed','model']).any():raise RuntimeError('DUP_REFERENCE')
    if sorted(p.seed.unique().tolist())!=sorted(SEEDS):raise RuntimeError('REFERENCE_SEEDS_MISMATCH')
    if set(p.post_id.astype(str))!=set(cases.post_id.astype(str)):raise RuntimeError('REFERENCE_COHORT_CHANGED')
    if any(foldmap[str(r.post_id)]!=int(r.fold) for r in p.itertuples(index=False)):
        raise RuntimeError('REFERENCE_FOLD_MISMATCH')
    # intentionally no gold in the reference and reference output never passed to training.
    assert 'gold_id' not in p.columns
    return p.replace({'model':needed})


def research(stage23,ref34,ref35,out,mode='all'):
    out=pathlib.Path(out);out.mkdir(parents=True,exist_ok=True)
    write_json(CONFIG,out/'FROZEN_STAGE36_PROTOCOL.json')
    for f in [stage23,ref34,ref35]:
        if not zipfile.is_zipfile(f):raise RuntimeError('INPUT_IS_NOT_ZIP:'+str(f))
    if mode=='selftest':return selftest(out)
    if mode=='audit':
        write_json({'status':'PREFLIGHT_ONLY_NO_RESULTS','sha256':{str(p):checksum(p) for p in [stage23,ref34,ref35]}},out/'STAGE36_SUMMARY.json');return
    s34.check_gpu()
    import owlrl,pyshacl,torch,transformers,rdflib,sklearn
    write_json({'torch':torch.__version__,'transformers':transformers.__version__,
       'rdflib':rdflib.__version__,'owlrl':owlrl.__version__,'cuda':torch.version.cuda},out/'ENVIRONMENT.json')
    ids,nli,checkpoints,locked,stage34_splits=s35.read_frozen_reference(ref34)
    s34.PINNED_MODEL_REVISIONS.update(checkpoints)
    cases=s32.reconstruct(stage23,out).sort_values('post_id').reset_index(drop=True)
    if len(cases)!=6636 or cases.event_group.nunique()!=49:raise RuntimeError('FROZEN_COHORT_CHANGED')
    idsmap={k:i for i,k in enumerate(ids.post_id.astype(str))}
    if set(idsmap)!=set(cases.post_id.astype(str)):raise RuntimeError('NLI_ID_SET_CHANGED')
    nli=nli[[idsmap[str(x)] for x in cases.post_id.astype(str)]]
    folds,audit=s34.split_event_group(cases)
    if not np.array_equal(audit.test_n.to_numpy(),stage34_splits.test_n.to_numpy()):raise RuntimeError('FROZEN_SPLITS_CHANGED')
    save_csv(audit,out/'EVENT_SPLIT_AUDIT.csv')
    foldmap={str(cases.iloc[idx].post_id):fold for fold,(_,te) in enumerate(folds) for idx in te}
    # Use Stage35 reference only for reporting after all training, not for feature selection.
    raw,_=s35.raw_features(cases,nli)
    typed,reasoner=s35.generate_inferences(raw,out/'STAGE35_BASE_OWL_INFERENCE.ttl')
    ctx=context_features(cases)
    flat,ext=make_extended_features(raw,typed,ctx)
    primitive={n:ext[:,TYPED_NAMES.index(n)] for args in INFER_CONTEXT.values() for n in args}
    proof=owl_rl_parity(primitive,ext,out)
    save_csv(pd.concat([cases[['post_id']],pd.DataFrame(ctx,columns=BASIC_CONTEXT)],axis=1),out/'CONTEXT_CUES_NO_GOLD.csv')
    save_csv(pd.concat([cases[['post_id']],pd.DataFrame(ext,columns=TYPED_NAMES)],axis=1),out/'TYPED_EVIDENCE_NO_GOLD.csv')
    # Stage35 SHACL + PROV-O verification on a fixed audit sample.
    prov=s35.validate_graph_and_provenance(cases,raw,typed,out,limit=300)
    write_json(prov,out/'PROVENANCE_SHACL_AUDIT.json')
    # No labels in evidence audit tasks. Human must annotate externally and blind.
    df=s35.blind_human_audit_tasks(cases,raw,typed,out)
    new_task_count=blind_context_evidence_tasks(cases,ext,out)
    write_json({'n':int(len(cases)),'parent_available':int(np.sum(ctx[:,0])),
      'lineage_verified':int(np.sum(ctx[:,5])), 'root_lexically_linked':int(np.sum(ctx[:,2])),
      'additional_owl_parity':proof,'stage35_base_reasoner':reasoner,'shacl':prov,'new_blind_annotation_tasks':new_task_count},out/'SEMANTIC_AUDIT.json')
    idix={k:i for i,k in enumerate(cases.post_id.astype(str))}
    rootids={str(x) for x in cases.root_id}
    if not rootids:raise RuntimeError('EMPTY_ROOTS')
    rows=[];val_logs=[];train_logs=[];reliab_logs=[]
    cache=out/'checkpoint_preds';cache.mkdir(exist_ok=True)
    fingerprint=hashlib.sha256((checksum(stage23)+checksum(ref34)+checksum(ref35)+checksum(__file__)+
       json.dumps(CONFIG,sort_keys=True)).encode()).hexdigest()
    write_json({'fingerprint':fingerprint},out/'CHECKPOINT_FINGERPRINT.json')
    for fold,(train_idx,test_idx) in enumerate(folds):
        outer=cases.iloc[train_idx].reset_index(drop=True)
        test=cases.iloc[test_idx].reset_index(drop=True)
        test_nolabel=test.drop(columns=['label','gold_id'],errors='ignore')
        ite=np.asarray([idix[str(x)] for x in test.post_id],int)
        for seed in SEEDS:
            tr,va=s34.inner_event_split(outer,seed,fold)
            val_nolabel=va.drop(columns=['label','gold_id'],errors='ignore')
            itr=np.asarray([idix[str(x)] for x in tr.post_id],int)
            iva=np.asarray([idix[str(x)] for x in va.post_id],int)
            assert not(set(tr.event_group)&set(va.event_group))
            assert not(set(tr.event_group)&set(test.event_group))
            assert not(set(va.event_group)&set(test.event_group))
            folder=cache/f'fold{fold}_seed{seed}';folder.mkdir(exist_ok=True)
            probs={}
            for arm in ['CE','SUPCON']:
                path=folder/(arm+'.npz');mp=folder/(arm+'.json')
                if path.exists() and mp.exists() and json.loads(mp.read_text())['fingerprint']==fingerprint:
                    pack=np.load(path,allow_pickle=False);pv=pack['val'];pt=pack['test']
                    hist=json.loads(mp.read_text())['history'];info('CACHE_REUSE',fold,seed,arm)
                else:
                    pv,pt,hist=train_stance_model(tr,val_nolabel,test_nolabel,seed,fold,arm,folder)
                    temp=folder/(arm+'.tmp.npz');np.savez_compressed(temp,val=pv,test=pt);os.replace(temp,path)
                    write_json({'fingerprint':fingerprint,'history':hist,'train_n':len(tr),
                       'val_n':len(va),'test_n':len(test)},mp)
                if pv.shape!=(len(va),4) or pt.shape!=(len(test),4):raise RuntimeError('BAD_SHAPE')
                probs[arm]=(pv,pt)
                train_logs.append({'fold':fold,'seed':seed,'arm':arm,'history':hist})
            ytr=tr.label.map(L2I).to_numpy(int);yva=va.label.map(L2I).to_numpy(int)
            gtr=tr.event_group.astype(str).to_numpy();gva=va.event_group.astype(str).to_numpy()
            flat_table,flatlog=fit_reliability(flat[itr],ytr,gtr,FLAT_NAMES)
            typed_table,typedlog=fit_reliability(ext[itr],ytr,gtr,TYPED_NAMES)
            flatlog.insert(0,'fold',fold);flatlog.insert(1,'seed',seed);flatlog.insert(2,'arm','FLAT')
            typedlog.insert(0,'fold',fold);typedlog.insert(1,'seed',seed);typedlog.insert(2,'arm','OWL')
            reliab_logs.extend([flatlog,typedlog])
            # Matched destruction test: only five NEW ontology conjunctions shuffled.
            rng=np.random.default_rng(36000+100*fold+seed)
            xa=ext[itr].copy();xb=ext[iva].copy();xc=ext[ite].copy()
            k=len(INFER_CONTEXT)
            xa[:,-k:]=xa[rng.permutation(len(xa)),-k:]
            xb[:,-k:]=xb[rng.permutation(len(xb)),-k:]
            xc[:,-k:]=xc[rng.permutation(len(xc)),-k:]
            shuffled_table,shlog=fit_reliability(xa,ytr,gtr,TYPED_NAMES)
            shlog.insert(0,'fold',fold);shlog.insert(1,'seed',seed);shlog.insert(2,'arm','COMPOSITION_SHUFFLED')
            reliab_logs.append(shlog)
            # Fixed training size, same neural model: causal ablation for context SupCon.
            neutral={'alpha':0.,'so':1.,'do':1.}
            rows.append(pred_rows(test_nolabel,seed,fold,'CTX_CE',probs['CE'][1]))
            rows.append(pred_rows(test_nolabel,seed,fold,'CTX_SUPCON',probs['SUPCON'][1]))
            conf={
              'CTX_SUPCON_CAL':(None,None,probs['SUPCON']),
              'TSCEG_FLAT':(flat,flat_table,probs['SUPCON']),
              'TSCEG_OWL':(ext,typed_table,probs['SUPCON']),
              'TSCEG_COMPOSITION_SHUFFLED':(None,shuffled_table,probs['SUPCON'])}
            for name,(x,table,modelp) in conf.items():
                if name=='CTX_SUPCON_CAL':fv=ft=None
                elif name=='TSCEG_COMPOSITION_SHUFFLED':fv=xb;ft=xc
                else:fv=x[iva];ft=x[ite]
                params,grid=select_calibration(modelp[0],fv,table,yva,gva)
                res=predict_calibrated(modelp[1],ft,table,params)
                rows.append(pred_rows(test_nolabel,seed,fold,name,res))
                val_logs.append({'fold':fold,'seed':seed,'arm':name,'parameters':params,
                                 'train_events':int(tr.event_group.nunique()),
                                 'val_events':int(va.event_group.nunique()),
                                 'val_deny':int((yva==1).sum()),'grid':grid})
            save_csv(pd.concat(rows,ignore_index=True),out/'PROGRESS_PREDICTIONS_NO_GOLD.csv')
            write_json(val_logs,out/'INNER_EVENT_CALIBRATION_LOG.json')
            info('FOLD_COMPLETE',fold,seed)
    pred=pd.concat(rows,ignore_index=True)
    ref=matched_reference(ref35,cases,foldmap)
    if set(ref.columns)!=set(pred.columns):
        # explicit strict reconciliation, only needed to align source column ordering
        ref=ref[pred.columns]
    pred=pd.concat([pred,ref],ignore_index=True)
    # No gold is exposed until after all fitting, calibration and model prediction decisions.
    gold=cases[['post_id','label']].copy();gold['gold_id']=gold.label.map(L2I).astype(int)
    pred=pred.merge(gold[['post_id','gold_id']],on='post_id',how='left',validate='many_to_one')
    if pred.gold_id.isna().any():raise RuntimeError('MISSING_GOLD_JOIN')
    for (name,seed),f in pred.groupby(['model','seed']):
        if len(f)!=len(cases) or f.post_id.nunique()!=len(cases):raise RuntimeError('INCOMPLETE_OOF:'+name)
    save_csv(pred,out/'STAGE36_EVENT_DISJOINT_OOF_PREDICTIONS_PRIVATE.csv')
    agg=[];per=[];platform=[]
    for (m,s),fr in pred.groupby(['model','seed']):
        agg.append({'model':m,'seed':int(s),'n':len(fr),
                    **s35.group_metrics(fr.gold_id,fr.pred_id,fr.event_group)})
        scores=f1_score(fr.gold_id,fr.pred_id,labels=[0,1,2,3],average=None,zero_division=0)
        for j,name in enumerate(LABELS):
            per.append({'model':m,'seed':int(s),'label':name,'f1':float(scores[j]),'support':int((fr.gold_id==j).sum())})
        for name,g in fr.groupby('platform'):
            platform.append({'model':m,'seed':int(s),'platform':name,'n':len(g),
                             **s35.group_metrics(g.gold_id,g.pred_id,g.event_group)})
    agg=pd.DataFrame(agg);save_csv(agg,out/'PAPER_TABLE_01_MODEL_METRICS.csv')
    save_csv(pd.DataFrame(per),out/'PAPER_TABLE_02_PER_CLASS.csv')
    save_csv(pd.DataFrame(platform),out/'PAPER_TABLE_03_PLATFORM.csv')
    means=agg.groupby('model',as_index=False)[['macro_f1','support_f1','deny_f1','event_balanced_macro_f1','weighted_f2']].mean()
    save_csv(means,out/'PAPER_TABLE_05_MEAN_SEEDS.csv')
    cis=[]
    for j,(a,b) in enumerate(CONFIG['primary_contrasts']):
        v=s35.paired_ci(pred,a,b,B=CONFIG['bootstrap'],seed=3652+j)
        cis.extend(v)
    ci=pd.DataFrame(cis);save_csv(ci,out/'PAPER_TABLE_04_PAIRED_EVENT_CI.csv')
    save_csv(pd.concat(reliab_logs,ignore_index=True),out/'TRAIN_ONLY_RULE_RELIABILITY.csv')
    write_json(train_logs,out/'TRAINING_LOGS.json')
    means_map=dict(zip(means.model,means.macro_f1))
    summary={'status':'COMPLETED_EXPLORATORY_TARGET_SCOPED_EVENT_CV',
       'n':len(cases),'n_events':cases.event_group.nunique(),'seeds':SEEDS,
       'neural_fine_tunings':len(SEEDS)*len(folds)*2,
       'model_means':means_map,'primary_paired_gains':ci[ci.metric=='macro_f1'].to_dict('records'),
       'OWL_reasoner_parity':proof,'training_ontology_independence':True,
       'human_annotated_evidence_count':0,'blind_annotation_tasks':new_task_count,'external_independent_test':'NOT_PERFORMED',
       'publication_gate':'BLOCKED_PENDING_INDEPENDENT_EVENT_BENCHMARK_AND_BLIND_EVIDENCE_ANNOTATION',
       'interpretation':'Even if gain observed, repeated Stage31-36 inspection prevents confirmatory inference.'}
    write_json(summary,out/'STAGE36_SUMMARY.json')
    (out/'PAPER_READINESS_AND_LIMITATIONS.md').write_text(
       '# Stage36 Readiness\n\nStage36 is an exploratory repeated-cohort experiment.\n'
       '- Matched neural ablation: CTX_CE versus CTX_SUPCON (same input, same epochs).\n'
       '- Stage35 reply-only models are locked reference comparisons, never fitting inputs.\n'
       '- Ontology-specific value requires TSCEG_OWL > TSCEG_FLAT and > composition shuffling, with event-level uncertainty.\n'
       '- OWL-RL feature parity proves symbolic correctness, not predictive superiority.\n'
       '- Additional rule features are observation-based heuristics and need blind human evidence annotation.\n'
       '- Classifier and ontology evidence labels are distinct. No claim of veracity inference.\n'
       '- Training is on inner-train events; calibration only on inner-validation events.\n'
       '- A genuinely new independent dataset is required for a confirmatory IEEE TCSS claim.\n',encoding='utf-8')
    try:stage36_figures(agg,ci,out)
    except Exception as e:info('PLOT_WARNING',repr(e))
    return summary


def selftest(out):
    from types import SimpleNamespace
    n=96;rng=np.random.default_rng(3601)
    ctx=rng.integers(0,2,size=(n,len(BASIC_CONTEXT)),dtype=np.int8)
    raw=rng.integers(0,2,size=(n,len(s35.FLAT)),dtype=np.int8)
    typed=s35.python_equivalent_inference(raw)
    flat,extended=make_extended_features(raw,typed,ctx)
    assert flat.shape==(n,len(FLAT_NAMES)) and extended.shape==(n,len(TYPED_NAMES))
    pri={name:extended[:,TYPED_NAMES.index(name)] for vals in INFER_CONTEXT.values() for name in vals}
    try:
        import owlrl
        proof=owl_rl_parity(pri,extended,out)
        owl_status='OWL_RL_PROOF_EXECUTED'
    except ImportError:
        proof={'feature_mismatches':'NOT_TESTED_NO_OWLRL_IN_LOCAL_ENV'}
        owl_status='SKIPPED_DEPENDENCY_MISSING_SOFTWARE_ONLY'
    y=rng.integers(0,4,size=n)
    g=np.asarray(['ev'+str(i//8) for i in range(n)])
    table,_=fit_reliability(extended,y,g,TYPED_NAMES)
    p=norm(rng.random((n,4)))
    params,_=select_calibration(p,extended,table,y,g)
    q=predict_calibrated(p,extended,table,params)
    assert q.shape==(n,4) and np.isfinite(q).all() and np.allclose(q.sum(1),1)
    write_json({'status':'PASS_SYNTHETIC_ONLY_NOT_REAL_MODEL_RESULTS',
                'owl_mismatch':proof['feature_mismatches'],'owl_status':owl_status,
                'probabilities_normalized':True},out/'STAGE36_SELFTEST.json')
    return {'status':'PASS_SYNTHETIC_ONLY_NOT_REAL_MODEL_RESULTS'}


def pack(out,archive):
    out=pathlib.Path(out);archive=pathlib.Path(archive)
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(out.rglob('*')):
            if p.is_file() and '/source_cache/' not in str(p):z.write(p,p.relative_to(out))
    return archive


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--stage23',required=True)
    ap.add_argument('--ref34',required=True);ap.add_argument('--ref35',required=True)
    ap.add_argument('--out',required=True);ap.add_argument('--mode',default='all',choices=['all','audit','selftest'])
    a=ap.parse_args();out=pathlib.Path(a.out);out.mkdir(parents=True,exist_ok=True)
    status=0
    try:research(a.stage23,a.ref34,a.ref35,out,a.mode)
    except Exception as ex:
        status=1;tb=traceback.format_exc();info('ERROR',tb)
        write_json({'status':'FAILED_NOT_A_COMPLETED_EXPERIMENT','exception':str(ex),'traceback':tb},out/'STAGE36_FAILURE.json')
    finally:
        dest=out.parent/'IEEE_TCSS_STAGE36_ONE_RUN_RESULTS.zip'
        pack(out,dest);info('ARCHIVED',dest, 'bytes',dest.stat().st_size)
    return status

if __name__=='__main__':sys.exit(main())
