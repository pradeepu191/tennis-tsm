"""Audit the frozen custom videos, summarize evaluation, and package exact weights."""
import csv
import hashlib
import json
import os
from pathlib import Path
import zipfile

import cv2
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/external_tennis/custom_20261202'
DATA = ROOT / 'recordings/recordings/external_tennis'


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def save_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    manifest = json.loads((DATA / 'prepared_25/manifest.json').read_text())
    audit = []
    assert {p.resolve() for p in (DATA / 'tennis_stroke_clips').rglob('*.mp4')} == {
        (DATA / r['clip_filename']).resolve() for r in manifest}
    for row in manifest:
        path = DATA / row['clip_filename']
        assert sha(path) == row['source_sha256'], path
        video = cv2.VideoCapture(str(path))
        count = 0
        while True:
            ok, frame = video.read()
            if not ok:
                break
            count += 1
        video.release()
        assert count == row['num_frames'], (path, count)
        audit.append(dict(clip=row['clip_id'], frames=count, sha256=sha(path)))
    (OUT / 'video_audit.json').write_text(json.dumps(audit, indent=2))
    refs = {r['model']: r for r in csv.DictReader(
        (ROOT / 'results/recovered_heldout_20261202/summary.csv').open())}
    records, rows, recall = [], [], []
    for path in sorted(OUT.glob('run_*/metrics.json')):
        m = json.loads(path.read_text())
        preds = list(csv.DictReader((path.parent / 'predictions.csv').open()))
        yt = [m['classes'].index(p['true']) for p in preds]
        yp = [m['classes'].index(p['predicted']) for p in preds]
        assert len(preds) == 25 and len({p['clip_id'] for p in preds}) == 25
        assert np.isclose(accuracy_score(yt, yp), m['accuracy'])
        assert np.isclose(f1_score(yt, yp, labels=list(range(5)), average='macro', zero_division=0), m['macro_f1'])
        assert confusion_matrix(yt, yp, labels=list(range(5))).tolist() == m['confusion']
        assert sha(Path(m['checkpoint'])) == m['checkpoint_sha256']
        if m['config'] in refs:
            ref = refs[m['config']]
        else:
            ref = json.loads((ROOT / 'results/resnet_imagenet_20261202_v2' / m['config'] / 'test.json').read_text())
        assert ref['checkpoint_sha256'] == m['checkpoint_sha256']
        rows.append(dict(model=m['base_config'], correct=sum(a == b for a, b in zip(yt, yp)),
                         clips=25, accuracy=m['accuracy'], macro_f1=m['macro_f1'],
                         thetis_test_accuracy=float(ref['accuracy']), thetis_test_macro_f1=float(ref['macro_f1']),
                         accuracy_change_pp=100*(m['accuracy']-float(ref['accuracy'])),
                         earliest_fraction_90pct=m['earliest_fraction_at_90pct_full_accuracy']))
        recall.append(dict(model=m['base_config'], **dict(zip(m['classes'], m['per_class_recall']))))
        records.append(m)
    assert len(records) == 5
    save_csv(OUT / 'comparison_with_thetis.csv', rows)
    save_csv(OUT / 'per_class_recall.csv', recall)
    os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.cache/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = ['MobileNetV2\nNo shift', 'MobileNetV2\nTSM', 'MobileNetV3-S\nNo shift',
              'MobileNetV3-S\nTSM', 'ResNet-18\nNo shift']
    fig, axes = plt.subplots(2, 2, figsize=(14, 10), layout='constrained')
    x = np.arange(len(rows))
    for ax, key, title in zip(axes[0], ['accuracy', 'macro_f1'], ['Full-clip accuracy', 'Macro-F1']):
        ax.bar(x-.18, [r['thetis_test_'+key] for r in rows], .36, label='THETIS test (288 clips)', color='#94a3b8')
        bars = ax.bar(x+.18, [r[key] for r in rows], .36, label='Custom (25 clips)', color='#2563eb')
        ax.bar_label(bars, labels=[f'{r[key]:.2f}' for r in rows], padding=3)
        ax.set(xticks=x, xticklabels=labels, ylim=(0, 1), title=title)
        ax.legend(fontsize=8)
    matrix = np.array([m['per_class_recall'] for m in records])
    ax = axes[1, 0]
    ax.imshow(matrix, cmap='Blues', vmin=0, vmax=1, aspect='auto')
    for (i,j), value in np.ndenumerate(matrix):
        ax.text(j,i,f'{100*value:.0f}%',ha='center',va='center',color='white' if value>.6 else 'black')
    ax.set(xticks=np.arange(5), xticklabels=records[0]['classes'], yticks=x,
           yticklabels=[s.replace('\n',' ') for s in labels], title='Custom per-class recall (5 clips per class)')
    for label, path in zip(labels, sorted(OUT.glob('run_*/prefix.csv'))):
        curve = [r for r in csv.DictReader(path.open()) if r['mode']=='stream']
        axes[1,1].plot([float(r['fraction']) for r in curve], [float(r['accuracy']) for r in curve],
                       marker='.', label=label.replace('\n',' '))
    axes[1,1].set(xlabel='Fraction of trimmed clip observed', ylabel='Accuracy', ylim=(0,1),
                  title='Custom causal stream (abstentions count as errors)')
    axes[1,1].legend(fontsize=8)
    fig.suptitle('Custom tennis recordings | Fixed fold 0 / seed 0 checkpoints', fontsize=16)
    fig.savefig(OUT / 'report.png', dpi=160)
    plt.close(fig)
    lines = ['# Custom tennis evaluation — 2026-12-02', '',
             'Evaluated all five available trained checkpoints on 25 unseen clips (five per class), using fold 0 / seed 0 weights selected before this evaluation. No training, checkpoint selection, mirroring, or preprocessing tuning used these recordings. ResNet-18 TSM and other historical configurations have no local trained checkpoints.', '',
             'All 25 original MP4 hashes matched the frozen manifest and all 2,526 frames decoded successfully. The evaluator verified every prepared frame hash. First/middle/last contact-sheet frames were visually inspected. Portrait footage retains its aspect ratio with black square padding; the model uses its saved 8-frame, 224-pixel settings.', '',
             '| Model | Correct | Custom accuracy | Custom macro-F1 | THETIS test accuracy | THETIS test macro-F1 | Accuracy change (pp) |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append(f"| {r['model']} | {r['correct']}/25 | {100*r['accuracy']:.2f}% | {r['macro_f1']:.4f} | {100*r['thetis_test_accuracy']:.2f}% | {r['thetis_test_macro_f1']:.4f} | {r['accuracy_change_pp']:+.2f} |")
    lines += ['', 'THETIS reference scores are existing 288-clip held-out results, not rerun here. Checkpoint SHA-256 values match those references. These are single-run comparisons, not cross-validation averages. Historical training commits were marked dirty; the recovered V3 no-shift reference retains its documented small historical macro-F1 discrepancy.', '',
              '## Per-class recall', '', '| Model | Forehand | Backhand | Serve | Volley | Smash |', '|---|---:|---:|---:|---:|---:|']
    for r in recall:
        lines.append('| ' + r['model'] + ' | ' + ' | '.join(f'{100*v:.0f}%' for k,v in r.items() if k != 'model') + ' |')
    lines += ['', '## Interpretation and artifacts', '',
              'This is one player in one indoor setup, with air swings and a background/framing unlike THETIS. Each correct clip changes accuracy by 4 percentage points and each class recall by 20 points. Results measure this small domain shift; they do not establish performance across new players or real matches.', '',
              'Each `run_*` directory contains full metrics, confusion counts/plot, all 25 predictions, and stream/resampled-prefix curves at 5% intervals. Stream predictions abstain until a sampled frame is available; this differs from the historical THETIS at-least-one-frame convention. Prefix fractions refer to trimmed clip duration, not swing duration. The 90%-of-final earliness statistic is a first crossing, not sustained accuracy. No new latency benchmark was run.', '',
              '![Custom comparison](report.png)', '',
              'Reproduce from the repository root in PowerShell:', '', '```powershell',
              '$weights = @(Get-ChildItem checkpoints -Recurse -Filter best.pt | Sort-Object FullName | ForEach-Object { $_.FullName })',
              '.venv-resnet/Scripts/python.exe eval/external.py --data-root recordings/recordings/external_tennis/prepared_25 --checkpoints @weights --out results/external_tennis/custom_rerun --device auto', '```', '']
    (OUT / 'README.md').write_text('\n'.join(lines), encoding='utf-8')
    dest = ROOT / 'exports/custom_20261202'
    dest.mkdir(parents=True, exist_ok=True)
    metadata = [dict(model=m['config'], path=str(Path(m['checkpoint']).relative_to(ROOT)).replace('\\','/'),
                     bytes=Path(m['checkpoint']).stat().st_size, sha256=m['checkpoint_sha256']) for m in records]
    archives = []
    for name, subset in [('all_checkpoints.zip', metadata),
                         ('mobilenet_checkpoints.zip', [r for r in metadata if r['model'].startswith('mb')]),
                         ('resnet18_checkpoint.zip', [r for r in metadata if r['model'].startswith('resnet')])]:
        target = dest / name
        with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            for r in subset:
                z.write(ROOT / r['path'], r['path'])
            z.write(ROOT / 'data/label_map.yaml', 'data/label_map.yaml')
            z.writestr('CHECKPOINTS.json', json.dumps(subset, indent=2))
            z.writestr('README.txt', 'Exact original FP32 best.pt files; no quantization or tensor changes.\nExtract into the tennis-tsm repository root to restore checkpoint paths.\nEach checkpoint contains model weights and saved cfg; use the repository model loader.\nSee CHECKPOINTS.json for SHA-256 checksums. This archive contains no videos.\n')
        with zipfile.ZipFile(target) as z:
            assert z.testzip() is None
            for r in subset:
                assert hashlib.sha256(z.read(r['path'])).hexdigest() == r['sha256']
        assert target.stat().st_size < 100 * 1024**2
        if name != 'all_checkpoints.zip':
            assert target.stat().st_size < 50 * 1024**2
        archives.append(dict(file=name, bytes=target.stat().st_size, MiB=target.stat().st_size/1024**2, sha256=sha(target)))
    (dest / 'archives.json').write_text(json.dumps(archives, indent=2))
    package_notes = ['# Checkpoint downloads', '',
                     'These ZIPs preserve the exact evaluated weights, saved model configuration, and class map. No precision reduction was applied. ZIP CRC and extracted checkpoint SHA-256 verification passed.', '',
                     '| Archive | Size (MiB) | Contents |', '|---|---:|---|']
    for item, content in zip(archives, ['All five models', 'Four MobileNet models', 'ResNet-18 no-shift']):
        package_notes.append(f"| [{item['file']}]({item['file']}) | {item['MiB']:.2f} | {content} |")
    package_notes += ['', 'For a Git push without the large-file warning, use the MobileNet and ResNet ZIPs. Each is under 50 MiB. The combined ZIP is under the 100 MiB blocking limit but can trigger the warning above 50 MiB. Push either the combined archive or the two smaller archives, not all three redundant copies. These sizes target Git pushes; browser uploads have a lower limit.', '',
                      'Extract the selected archive(s) at the repository root to restore `checkpoints/<run>/best.pt`. The checkpoint paths remain ignored by Git; commit the ZIPs if distributing through the repository. `archives.json` contains archive checksums, and each ZIP includes checkpoint checksums.', '',
                      'GitHub limits: https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github', '']
    (dest / 'README.md').write_text('\n'.join(package_notes), encoding='utf-8')
    print(json.dumps(dict(results=rows, archives=archives), indent=2))


if __name__ == '__main__':
    main()
