"""Per-chain firing counts and accuracy (Fig. 2(b), Fig. 5(d)) from ONTOLOGY_DERIVATION_TRACES.csv."""
import os, re, sys
import pandas as pd

RES = os.environ.get('P1_DIR', 'results/P1_event_cv')
OUT = os.environ.get('DERIVED_DIR', 'derived')
os.makedirs(OUT, exist_ok=True)
T = pd.read_csv(f'{RES}/ONTOLOGY_DERIVATION_TRACES.csv')
REL = {'agree': 'agreesWith', 'disagree': 'disagreesWith', 'ask': 'asksEvidenceOf', 'neutral': 'neutralTo'}
PST = {'support': 'supports', 'deny': 'denies', 'query': 'queries', 'comment': 'commentsOn'}
INV = {v: k for k, v in PST.items()}
T = T[T.derivation.str.contains('=>', na=False)].copy()
T['rel'] = T.relation_pred.map(lambda r: REL.get(r, r))
T['pst'] = T.parent_pred.map(lambda s: PST.get(s, s))
T['derived'] = T.derivation.map(lambda d: INV[re.search(r'=>\s*reply\s+(\w+)\s+rumour', d).group(1)])
T['onto_ok'] = T.derived == T.gold
T['base_ok'] = T.base_pred == T.gold
T['fused_ok'] = T.onto_fused_pred == T.gold
A = (T.groupby(['rel', 'pst', 'derived'])
       .agg(n=('gold', 'size'), onto_acc=('onto_ok', 'mean'), base_acc=('base_ok', 'mean'), fused_acc=('fused_ok', 'mean'))
       .reset_index())
A.to_csv(f'{OUT}/axiom_reliability.csv', index=False)
print(A.to_string(index=False))
