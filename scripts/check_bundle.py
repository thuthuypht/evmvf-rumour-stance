#!/usr/bin/env python3
"""Quick source integrity/aggregate consistency checks. No private data required."""
from pathlib import Path
import ast, csv, json, sys
ROOT=Path(__file__).resolve().parents[1]
files=sorted((ROOT/'src').rglob('*.py'))
assert len(files)>=10, len(files)
for f in files:
    ast.parse(f.read_text(encoding='utf-8'),filename=str(f))
print('[PASS] Python syntax:',len(files),'files')
try:
    import nbformat
    for notebook in (ROOT/'notebooks').glob('*.ipynb'):
        nbformat.validate(nbformat.read(notebook,as_version=4))
    print('[PASS] Jupyter notebook schema')
except ImportError:
    print('[SKIP] Notebook schema validation: nbformat not installed')
agg=ROOT/'results'/'aggregate'
with (agg/'PAPER_TABLE_02_MEAN_SEEDS.csv').open(newline='',encoding='utf-8') as f:
    rows=list(csv.DictReader(f))
with (agg/'STAGE41_SUMMARY.json').open(encoding='utf-8') as f:
    summary=json.load(f)
print('[PASS] Aggregate files loaded:',len(rows),'rows; summary status:',summary.get('status'))
for required in ('PAPER_TABLE_07_PAIRED_EVENT_BOOTSTRAP.csv','PAPER_TABLE_11_MAIN_AND_ABLATION.csv','FIG_01_SAME_PROTOCOL_MACRO_F1.png'):
    assert (agg/required).exists(),required
assert not (ROOT/'data'/'local'/'STAGE41_FROZEN_INPUTS.zip').exists(), 'Private frozen archive should not be in release folder'
print('Aggregate-only code bundle checks complete; this is NOT a test-set rerun.')
