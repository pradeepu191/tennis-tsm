"""Independently validate saved perturbation artifacts, without GPU inference."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from engine import metrics
from eval.temporal_order import permutation, sha, save


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--input',required=True);a=p.parse_args()
    src=Path(a.input); prov=json.loads((src/'provenance.json').read_text())
    inv=json.loads((src/'inventory.json').read_text()); agg=pd.read_csv(src/'aggregate.csv')
    count=0; pairs={}
    for e in inv:
        assert sha(ROOT/e['path'])==e['sha256'], 'Checkpoint was changed'
        if e['path'] not in prov['selected']:continue
        name=e['cfg']['name']; df=pd.read_csv(src/name/'predictions.csv')
        assert not df.duplicated(['clip_id','condition','replicate']).any()
        t=e['cfg']['data']['num_frames']; n=len(df[df.condition=='normal'])
        assert len(df)==n*(2+len(prov['args']['seeds'])+t)
        normal=df[df.condition=='normal'].set_index('clip_id')
        for condition,g in df.groupby('condition'):
            values=[]
            for rep,h in g.groupby('replicate'):
                assert set(h.clip_id)==set(normal.index)
                m=metrics(h.truth,h.prediction,len(e['classes'])); values.append(m)
                z=np.array([json.loads(s) for s in h.logits])
                assert np.array_equal(z.argmax(1),h.prediction)
                if e['cfg']['model']['shift']=='none' and condition in ['reversed','shuffled']:
                    assert np.array_equal(normal.loc[h.clip_id,'prediction'],h.prediction)
            row=agg[(agg.model==name)&(agg.condition==condition)].iloc[0]
            for key in ['accuracy','macro_f1']:
                assert abs(row[key]-np.mean([m[key] for m in values]))<1e-12
        orders=[json.loads(line) for line in (src/name/'permutations.jsonl').read_text().splitlines()]
        assert len(orders)==n*len(prov['args']['seeds'])
        for r in orders:
            assert r['order']==permutation(r['clip_id'],t,r['seed']).tolist()
            assert sorted(r['order'])==list(range(t)) and r['order']!=list(range(t))
        key=(e['cfg']['model']['backbone'],e['cfg']['model']['pretrained'],e['cfg']['seed'],e['cfg']['data'].get('fold'))
        digest=sha(src/name/'permutations.jsonl')
        if key in pairs: assert pairs[key]==digest
        pairs[key]=digest;count+=len(df)
    save(src/'artifact_audit.json',dict(passed=True,prediction_rows=count,matched_pairs=len(pairs),
        checks=['checkpoint hashes unchanged','complete unique condition/replicate/clip grid',
                'saved predictions match logits','aggregate metrics recomputed without ensembling',
                'no-shift prediction invariance','deterministic nonidentity permutations identical within pairs']))
    print(f'Artifact audit passed: {count} predictions, {len(pairs)} matched pairs')


if __name__=='__main__':main()
