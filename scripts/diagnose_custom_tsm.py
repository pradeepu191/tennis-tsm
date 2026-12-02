"""Exploratory sensitivity checks; does not replace the frozen external benchmark."""
import csv
import json
from copy import deepcopy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from data.dataset import crop_and_resize, sample_indices
from eval.external import ExternalClips, external_config
from engine import metrics
from models import build_model
from models.temporal_shift import CausalShift, set_mode
from data.prepare_external import sha256

DATA = ROOT / 'recordings/recordings/external_tennis/prepared_25'
BASE = ROOT / 'results/external_tennis/custom_20261202'
OUT = ROOT / 'results/external_tennis/diagnosis_20261202'


def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2), encoding='utf-8')


@torch.inference_mode()
def forward(model, clips, batch=4):
    return torch.cat([model.forward_frames(x.cuda()).cpu() for x in clips.split(batch)])


def centered(dataset, fraction):
    clips = []
    for clip_id, label, count in dataset.clips:
        length = int(count * fraction)
        start = (count-length)//2
        indices = [start+i for i in sample_indices(length, 8)]
        arrays = [np.asarray(Image.open(Path(dataset.root)/clip_id/f'{i+1:06d}.jpg').convert('RGB')).copy() for i in indices]
        tensor = torch.from_numpy(np.stack(arrays)).permute(0,3,1,2).float()/255
        clips.append(crop_and_resize(tensor, False, 224, False))
    return torch.stack(clips)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(0)
    runs = [json.loads(p.read_text()) for p in sorted(BASE.glob('run_*/metrics.json'))
            if 'resnet' not in p.read_text()]
    cfg = external_config(runs[0]['checkpoint_config'], DATA)
    dataset = ExternalClips(cfg)
    loaded = [dataset[i] for i in range(len(dataset))]
    clips = torch.stack([x for x,y in loaded])
    labels = np.array([y for x,y in loaded])
    centers = {f'center_{int(f*100)}pct': centered(dataset,f) for f in [.5,.75]}
    classes = dataset.classes
    manifest = json.loads((DATA/'manifest.json').read_text())
    # Full source image occupies x=56:200 of the padded 256-square image.
    assert all(r['source_video_info']['width']==1080 and r['source_video_info']['height']==1920 for r in manifest)
    custom_counts = np.array([c[2] for c in dataset.clips])
    thetis = list(csv.DictReader((ROOT/'data/frames/index.csv').open()))
    timing = {'custom_frames': {'min':int(custom_counts.min()),'median':float(np.median(custom_counts)),'max':int(custom_counts.max())},
              'custom_duration_seconds': {'min':float(custom_counts.min()/30),'median':float(np.median(custom_counts)/30),'max':float(custom_counts.max()/30)},
              'custom_sample_step_seconds_mean':float(np.mean([np.diff(sample_indices(n,8)).mean()/30 for n in custom_counts])),
              'thetis_frames': {k:float(fn([int(r['num_frames']) for r in thetis])) for k,fn in [('min',np.min),('median',np.median),('max',np.max)]},
              'padding_fraction':1-144/256,
              'thetis_prepared_first_image_dimensions':list(Image.open(ROOT/'data/frames'/thetis[0]['clip_id']/'000001.jpg').size)}
    save('data_geometry.json', timing)
    rows, predictions, checks, configs, precision = [], [], [], [], []
    default_cudnn_tf32=torch.backends.cudnn.allow_tf32
    default_matmul_tf32=torch.backends.cuda.matmul.allow_tf32
    for run in runs:
        name = run['base_config']
        print('Checking',name,flush=True)
        ckpt = torch.load(run['checkpoint'], map_location='cpu', weights_only=True)
        assert ckpt['classes']==classes
        assert sha256(Path(run['checkpoint']))==run['checkpoint_sha256']
        original = deepcopy(ckpt['cfg'])
        build_cfg = deepcopy(original)
        build_cfg['model']['pretrained']='none'
        model = build_model(build_cfg).cuda().eval()
        model.load_state_dict(ckpt['model'], strict=True)
        modules = [m for m in model.modules() if isinstance(m,CausalShift)]
        torch.backends.cudnn.allow_tf32=default_cudnn_tf32
        torch.backends.cuda.matmul.allow_tf32=default_matmul_tf32
        default_batch = forward(model,clips)
        default_single = forward(model,clips,1)
        precision.append(dict(model=name,
                 cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
                 matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
                 max_abs=float((default_batch-default_single).abs().max()),
                 changed_predictions=int((default_batch.mean(1).argmax(1)!=default_single.mean(1).argmax(1)).sum())))
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cuda.matmul.allow_tf32=False
        normal = forward(model, clips)
        normal_pred = normal.mean(1).argmax(1).numpy()
        oldpath = next(p for p in BASE.glob('run_*/metrics.json') if json.loads(p.read_text())['config']==run['config'])
        previous = list(csv.DictReader((oldpath.parent/'predictions.csv').open()))
        previous_pred=[classes.index(p['predicted']) for p in previous]
        assert default_batch.mean(1).argmax(1).tolist()==previous_pred
        precision[-1].update(fp32_accuracy=float((normal_pred==labels).mean()),
                             original_accuracy=run['accuracy'],
                             fp32_changed_clip_ids=[dataset.clips[i][0] for i in range(25) if normal_pred[i]!=previous_pred[i]])
        save('precision_checks.json',precision)
        single = forward(model, clips, 1)
        check = dict(model=name, shift_layers=len(modules), saved_classes=ckpt['classes'],
                     selected_epoch=ckpt['epoch'], parameter_count=sum(p.numel() for p in model.parameters()),
                     batch_vs_single_max_abs=float((normal-single).abs().max()),
                     batch_prediction_agreement=float((normal_pred==single.mean(1).argmax(1).numpy()).mean()),
                     default_precision_baseline_predictions_match=True, checkpoint_sha256=run['checkpoint_sha256'])
        assert check['batch_prediction_agreement']==1
        save('checks_in_progress.json',checks+[check])
        assert torch.allclose(normal,single,atol=2e-4,rtol=1e-4),check
        if modules:
            differences=[]
            stream_matches=[]
            with torch.inference_mode():
                for i in [0,5,10,15,20]:
                    set_mode(model,'stream')
                    stream=torch.cat([model.forward_frames(clips[i:i+1,t:t+1].cuda()).cpu() for t in range(8)],dim=1)
                    differences.append(float((stream-single[i:i+1]).abs().max()))
                    stream_matches.append(int(stream.mean(1).argmax(1))==int(normal_pred[i]))
                    assert torch.allclose(stream,single[i:i+1],atol=2e-4,rtol=1e-4)
                set_mode(model,'clip')
                changed=clips[:1].clone()
                changed[:,5:]=changed[:,5:].flip(-1)
                altered=forward(model,changed)
                assert torch.allclose(altered[:,:5],single[:1,:5],atol=2e-4,rtol=1e-4)
            check.update(stream_vs_clip_max_abs=max(differences),stream_predictions_match=all(stream_matches),causality_pass=True)
        configs.append(dict(model=name,cfg=original,epoch=ckpt['epoch'],val=ckpt['val']))
        checks.append(check)
        conditions=['normal','reversed','shuffled','repeat_middle','mirror','center_75pct','center_50pct','reflect_padding','stretch_no_padding']
        if modules:
            conditions.append('shift_disabled_same_weights')
        for condition in conditions:
            if condition=='normal': logits=normal
            else:
                if condition=='reversed': inputs=clips.flip(1)
                elif condition=='shuffled': inputs=clips[:,torch.randperm(8,generator=torch.Generator().manual_seed(101))]
                elif condition=='repeat_middle': inputs=clips[:,4:5].expand(-1,8,-1,-1,-1)
                elif condition=='mirror': inputs=clips.flip(-1)
                elif condition in centers: inputs=centers[condition]
                elif condition=='reflect_padding':
                    content=clips[:,:,:,:,49:175]
                    inputs=F.pad(content.flatten(0,1),(49,49,0,0),mode='reflect').reshape_as(clips)
                elif condition=='stretch_no_padding':
                    inputs=F.interpolate(clips[:,:,:,:,49:175].flatten(0,1),size=(224,224),mode='bilinear',align_corners=False,antialias=True).reshape_as(clips)
                elif condition=='shift_disabled_same_weights':
                    inputs=clips
                    for m in modules: m.shift_div=1000000
                logits=forward(model,inputs)
                for m in modules: m.shift_div=original['model']['shift_div']
            pred=logits.mean(1).argmax(1).numpy()
            probs=logits.mean(1).softmax(-1).numpy()
            result=metrics(labels,pred,5)
            if not modules and condition in ['reversed','shuffled']:
                assert np.array_equal(normal_pred,pred)
                assert torch.allclose(logits.mean(1),normal.mean(1),atol=2e-4,rtol=1e-4)
            row=dict(model=name,condition=condition,accuracy=result['accuracy'],macro_f1=result['macro_f1'],
                     changed_predictions=int(np.sum(pred!=normal_pred)),mean_confidence=float(probs.max(1).mean()),
                     **{f'recall_{c}':v for c,v in zip(classes,result['per_class_recall'])})
            rows.append(row)
            for i,(clip_id,_,_) in enumerate(dataset.clips):
                predictions.append(dict(model=name,condition=condition,clip_id=clip_id,true=classes[labels[i]],
                                        predicted=classes[pred[i]],confidence=float(probs[i,pred[i]])))
            print(condition,round(result['accuracy'],3),flush=True)
        save('checks.json',checks)
        save('checkpoint_configs.json',configs)
        for filename, data in [('sensitivity.csv',rows),('predictions.csv',predictions)]:
            with (OUT/filename).open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
        del model
    save('provenance.json',dict(torch=str(torch.__version__),device=torch.cuda.get_device_name(),
                               script_sha256=sha256(Path(__file__)),dataset_sha256=sha256(DATA/'preparation.json'),
                               scope='Exploratory diagnostics only, not a new held-out benchmark. No training or checkpoint selection.',
                               conditions=conditions,permutation_seed=101,stream_checked_clip_indices=[0,5,10,15,20]))
    print('Completed',OUT,flush=True)


if __name__=='__main__': main()
