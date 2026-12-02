import sys, json, numpy as np, pandas as pd
from sklearn.metrics import f1_score, confusion_matrix
S46=sys.argv[1]; OUT=sys.argv[2]
C=['support','deny','query','comment']
lab=pd.read_csv(f'{S46}/FOLD_ASSIGNMENT_NO_TEXT.csv',dtype={'row_id':str})
d=pd.read_csv(f'{S46}/FUSION_EXPORT_CALIBRATED_PROBS.csv.gz',dtype={'row_id':str})
d=d[d.part=='test']
P=['p_support','p_deny','p_query','p_comment']
ens=d.groupby(['arm','row_id'])[P].mean().reset_index()
ens=ens.merge(lab[['row_id','label','group','fold']],on='row_id')
ens['y']=ens.label.map({c:i for i,c in enumerate(C)})
res={}
for arm,g in ens.groupby('arm'):
    p=g[P].values; p=p/p.sum(1,keepdims=True); y=g.y.values; yh=p.argmax(1)
    f=f1_score(y,yh,average=None,labels=range(4))
    conf=p.max(1); corr=(yh==y)
    # ECE 10-bin
    bins=np.linspace(0,1,11); ece=0; rel=[]
    for b in range(10):
        m=(conf>bins[b])&(conf<=bins[b+1])
        if m.sum(): ece+=m.mean()*abs(corr[m].mean()-conf[m].mean()); rel.append((b,int(m.sum()),float(conf[m].mean()),float(corr[m].mean())))
    nll=-np.log(np.clip(p[np.arange(len(y)),y],1e-12,1)).mean()
    oh=np.eye(4)[y]; brier=((p-oh)**2).sum(1).mean()
    # risk-coverage
    order=np.argsort(-conf); cs=np.cumsum(~corr[order])/np.arange(1,len(y)+1)
    aurc=cs.mean()
    # per event macro f1
    ev={}
    for e,ge in g.groupby('group'):
        pe=ge[P].values.argmax(1); ye=ge.y.values
        ev[e]=dict(n=len(ye), macro=f1_score(ye,pe,average='macro',labels=sorted(set(ye)|set(pe)),zero_division=0), acc=float((pe==ye).mean()))
    plat={}
    for pf in ['twitter','reddit']:
        m=g.group.str.startswith(pf).values
        plat[pf]=dict(n=int(m.sum()),macro=f1_score(y[m],yh[m],average='macro',labels=range(4),zero_division=0),
                      f=list(f1_score(y[m],yh[m],average=None,labels=range(4),zero_division=0)))
    res[arm]=dict(macro=f.mean(),f=list(f),acc=corr.mean(),ece=ece,nll=nll,brier=brier,aurc=aurc,rel=rel,
                  cm=confusion_matrix(y,yh,labels=range(4)).tolist(),
                  rc=[float(x) for x in cs[np.linspace(0,len(y)-1,60).astype(int)]],
                  ev=ev,plat=plat)
    print(f'{arm:10s} macro {f.mean():.4f} F {np.round(f,4)} acc {corr.mean():.4f} ECE {ece:.4f} NLL {nll:.4f} Brier {brier:.4f} AURC {aurc:.4f} | tw {plat["twitter"]["macro"]:.4f} rd {plat["reddit"]["macro"]:.4f}')
json.dump(res,open(f'{OUT}/s46_derived.json','w'),default=float)
