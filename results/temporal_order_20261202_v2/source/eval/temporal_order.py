"""Full-clip order interventions on all exactly matched checkpoint pairs."""
import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch.utils.data import DataLoader
from data.dataset import StrokeClips, sample_indices
from engine import metrics
from models import build_model
from models.temporal_shift import set_mode


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding='utf-8')


def table(path, rows):
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def permutation(clip_id, t, seed):
    if t < 2:
        raise ValueError('Order intervention requires at least two frames')
    digest = hashlib.sha256(f'{clip_id}|{seed}'.encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], 'little'))
    while True:
        p = rng.permutation(t)
        if not np.array_equal(p, np.arange(t)):
            return p


def pair_key(cfg, commit):
    cfg = copy.deepcopy(cfg)
    for key in ('name', 'base_name', 'bench', 'eval'):
        cfg.pop(key, None)
    cfg['model'].pop('shift')
    cfg['data'].pop('frames_root', None)
    return json.dumps([cfg, commit], sort_keys=True)


@torch.inference_mode()
def forward(model, x):
    model.eval()
    set_mode(model, 'clip')
    return model.forward_frames(x).float()


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--checkpoints', default='checkpoints')
    p.add_argument('--frames-root', default='data/frames')
    p.add_argument('--out', required=True)
    p.add_argument('--split', choices=['test', 'val'], default='test')
    p.add_argument('--device', default='cuda')
    p.add_argument('--workers', type=int, default=2)
    p.add_argument('--seeds', type=int, nargs='+', default=list(range(1729, 1739)))
    p.add_argument('--reference-metric-tolerance', type=float, default=1e-6)
    p.add_argument('--reference-note', default='')
    a = p.parse_args()
    if len(set(a.seeds)) < 10:
        p.error('At least 10 distinct shuffle seeds are required')
    if a.reference_metric_tolerance > 1e-6 and not a.reference_note:
        p.error('A widened historical-reference tolerance requires a documented diagnostic justification')
    os.chdir(ROOT)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    inventory, groups = [], {}
    for path in sorted(Path(a.checkpoints).rglob('*.pt')):
        ck = torch.load(path, map_location='cpu', weights_only=False)
        if not all(k in ck for k in ('cfg', 'model')):
            continue
        entry = dict(path=str(path), sha256=sha(path), cfg=ck['cfg'], epoch=ck.get('epoch'),
                     train_commit=ck.get('commit'), classes=ck.get('classes'))
        inventory.append(entry)
        groups.setdefault(pair_key(ck['cfg'], ck.get('commit')), []).append(entry)
    selected = []
    for members in groups.values():
        modes = [e['cfg']['model']['shift'] for e in members]
        if set(modes) == {'none', 'causal'}:
            if len(modes) != 2:
                raise ValueError('Ambiguous duplicate pair; use an isolated checkpoint group')
            selected.extend(members)
    save(out/'inventory.json', inventory)
    if not selected:
        raise RuntimeError('No matched trained pairs found')
    sources = list((ROOT/'models').glob('*.py')) + [ROOT/x for x in
        ['eval/temporal_order.py', 'engine.py', 'data/dataset.py', 'data/label_map.yaml',
         'data/splits/subjects.json', 'data/splits/cv5.json']]
    snapshot = out/'source'; snapshot.mkdir()
    for path in sources:
        dest = snapshot/path.relative_to(ROOT); dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(path.read_bytes())
    save(out/'provenance.json', dict(args=vars(a), torch=torch.__version__, numpy=np.__version__,
        cuda=torch.version.cuda, device=torch.cuda.get_device_name() if a.device == 'cuda' else a.device,
        git_head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        git_status=subprocess.check_output(['git', 'status', '--short'], text=True),
        source_sha256={str(x.relative_to(ROOT)):sha(x) for x in sources},
        frame_index_sha256=sha(Path(a.frames_root)/'index.csv'), selected=[e['path'] for e in selected],
        precision='float32, TF32 disabled; deterministic algorithms', normalization='ImageNet mean/std from dataset.py'))
    aggregate, diagnostics = [], []
    for entry in selected:
        cfg = copy.deepcopy(entry['cfg']); name = cfg['name']
        dest = out/name; dest.mkdir()
        ck = torch.load(entry['path'], map_location='cpu', weights_only=False)
        cfg['model']['pretrained'] = 'none'
        cfg['data']['frames_root'] = str(Path(a.frames_root).resolve())
        model = build_model(cfg).to(a.device).eval(); model.load_state_dict(ck['model'])
        ds = StrokeClips(cfg, a.split)
        assert ds.classes == ck['classes'], 'Checkpoint label mapping changed'
        loader = DataLoader(ds, batch_size=8, shuffle=False, num_workers=a.workers)
        t = cfg['data']['num_frames']; conditions = [('normal', 0), ('reversed', 0)]
        conditions += [('shuffled', s) for s in a.seeds] + [('repeated', i) for i in range(t)]
        logits = {c:[] for c in conditions}; labels = []; offset = 0
        checks = dict(order_max_abs=0., repeated_single_max_abs=0., isolation_max_abs=0.)
        with open(dest/'permutations.jsonl', 'w') as permfile:
            for x, y in loader:
                x = x.to(a.device); n = len(y); labels.extend(y.tolist())
                ids = [r['clip_id'] for r in ds.meta[offset:offset+n]]
                frames = forward(model, x); normal = frames.mean(1)
                for cond, rep in conditions:
                    if cond == 'normal':
                        z = normal
                    else:
                        if cond == 'reversed':
                            altered = x.flip(1)
                        elif cond == 'shuffled':
                            perms = [permutation(cid, t, rep) for cid in ids]
                            altered = torch.stack([clip[torch.as_tensor(order, device=x.device)] for clip, order in zip(x, perms)])
                            for cid, order in zip(ids, perms):
                                permfile.write(json.dumps(dict(clip_id=cid, seed=rep, order=order.tolist()))+'\n')
                        else:
                            altered = x[:, rep:rep+1].expand(-1,t,-1,-1,-1).contiguous()
                        z = forward(model, altered).mean(1)
                    logits[(cond, rep)].append(z.cpu().numpy())
                    if cfg['model']['shift'] == 'none' and cond != 'normal':
                        target = frames[:,rep] if cond == 'repeated' else normal
                        key = 'repeated_single_max_abs' if cond == 'repeated' else 'order_max_abs'
                        checks[key] = max(checks[key], float((z-target).abs().max()))
                        torch.testing.assert_close(z, target, atol=2e-5, rtol=2e-5)
                if offset == 0:
                    isolated = forward(model, x[:1]).mean(1)
                    checks['isolation_max_abs'] = float((isolated-normal[:1]).abs().max())
                    torch.testing.assert_close(isolated, normal[:1], atol=2e-5, rtol=2e-5)
                    torch.testing.assert_close(forward(model,x).mean(1), normal, atol=0, rtol=0)
                offset += n
                print(f'{name}: {offset}/{len(ds)} clips, all conditions', flush=True)
        y = np.array(labels); logits = {k:np.concatenate(v) for k,v in logits.items()}
        normal_pred = logits[('normal',0)].argmax(1)
        predictions, per_rep = [], []
        for (cond, rep), z in logits.items():
            pred = z.argmax(1); m = metrics(y,pred,len(ds.classes))
            m.update(condition=cond, replicate=rep, flip_rate=float(np.mean(pred != normal_pred)))
            per_rep.append(m)
            for i, row in enumerate(ds.meta):
                predictions.append(dict(clip_id=row['clip_id'], subject=int(row['subject']), truth=int(y[i]),
                    condition=cond, replicate=rep, prediction=int(pred[i]), logits=json.dumps(z[i].tolist())))
        table(dest/'predictions.csv', predictions); save(dest/'replicate_metrics.json', per_rep)
        normal_metrics = per_rep[0]
        historical = ROOT/'results'/f'{name}_{a.split}.json'
        reference = json.loads(historical.read_text()) if historical.exists() else ck['val'] if a.split=='val' else None
        checks['saved_reference'] = str(historical) if historical.exists() else 'checkpoint val' if reference else None
        if reference:
            checks['saved_metric_differences'] = {k: normal_metrics[k]-reference[k] for k in ('accuracy','macro_f1')}
            checks['saved_confusion_equal'] = normal_metrics['confusion'] == reference['confusion']
            checks['reference_metric_tolerance'] = a.reference_metric_tolerance
            checks['reference_note'] = a.reference_note
            checks['saved_confusion_l1_difference'] = int(np.abs(np.array(normal_metrics['confusion'])-np.array(reference['confusion'])).sum())
            save(dest/'checks.json', checks)
            if any(abs(v)>a.reference_metric_tolerance for v in checks['saved_metric_differences'].values()):
                raise AssertionError(f'Normal metrics differ; inspect {name}: {checks}')
        save(dest/'checks.json', checks)
        save(dest/'clips.json', [dict(**r, sampled_indices=sample_indices(int(r['num_frames']),t)) for r in ds.meta])
        for cond in ('normal','reversed','shuffled','repeated'):
            reps = [m for m in per_rep if m['condition']==cond]
            row = dict(model=name, backbone=cfg['model']['backbone'], shift=cfg['model']['shift'],
                       initialization=entry['cfg']['model']['pretrained'], fold=cfg['data'].get('fold'), seed=cfg['seed'],
                       condition=cond, clips=len(ds), subjects=len(set(r['subject'] for r in ds.meta)), replicates=len(reps))
            for k in ('accuracy','macro_f1','flip_rate'):
                row[k] = float(np.mean([m[k] for m in reps]))
                row[k+'_replicate_sd'] = float(np.std([m[k] for m in reps]))
            for k in ('accuracy','macro_f1'):
                row[k+'_drop'] = normal_metrics[k]-row[k]
            aggregate.append(row)
            for j, cls in enumerate(ds.classes):
                recall = float(np.mean([m['per_class_recall'][j] for m in reps]))
                diagnostics.append(dict(model=name, condition=cond, class_name=cls, recall=recall,
                                        recall_drop=normal_metrics['per_class_recall'][j]-recall))
        del model
    table(out/'aggregate.csv', aggregate); table(out/'per_class.csv', diagnostics)
    print('Complete:', out, flush=True)


if __name__ == '__main__':
    main()
