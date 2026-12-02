"""Diagnose historical prediction changes under current decode/runtime and TF32."""
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import pandas as pd
import torch
from data.dataset import StrokeClips
from engine import load_checkpoint, metrics
from eval.temporal_order import forward, save

def main():
    torch.set_num_threads(4)
    result=[]
    for name in ['mbv3s_noshift_hflip_f0_s0_local_cuda_20261201']:
        model,cfg,ck=load_checkpoint(ROOT/'checkpoints'/name/'best.pt','cuda')
        cfg['data']['frames_root']=str(ROOT/'data/frames'); ds=StrokeClips(cfg,'test')
        old=pd.read_csv(ROOT/'results'/f'{name}_errors_test.csv').set_index('clip_id')
        new=pd.read_csv(ROOT/'results/temporal_order_20261202'/name/'predictions.csv').query("condition=='normal'").set_index('clip_id')
        for i,(cid,y,_) in enumerate(ds.clips):
            previous=ds.classes.index(old.loc[cid,'pred']) if cid in old.index else y
            if previous==new.loc[cid,'prediction']: continue
            x=ds[i][0].unsqueeze(0).to('cuda'); outputs={}
            for tf32 in [False,True]:
                torch.backends.cudnn.allow_tf32=tf32
                z=forward(model,x).mean(1)[0].cpu().numpy()
                outputs[str(tf32)]=dict(logits=z.tolist(),prediction=int(z.argmax()))
            z=json.loads(new.loc[cid,'logits']); ordered=sorted(z,reverse=True)
            result.append(dict(model=name,clip_id=cid,truth=y,historical_prediction=previous,
                               current_prediction=int(new.loc[cid,'prediction']), current_margin=ordered[0]-ordered[1],
                               single_clip_tf32=outputs))
    save(ROOT/'results/temporal_order_20261202/reproduction_diagnostic.json',result)
    print(json.dumps(result,indent=2))
    batch_results=[]
    for path in sorted((ROOT/'checkpoints').glob('mbv3*/best.pt')):
        model,cfg,ck=load_checkpoint(path,'cuda'); name=cfg['name']
        cfg['data']['frames_root']=str(ROOT/'data/frames'); ds=StrokeClips(cfg,'test')
        old=pd.read_csv(ROOT/'results'/f'{name}_errors_test.csv').set_index('clip_id')
        labels=[c[1] for c in ds.clips]
        historical=[ds.classes.index(old.loc[cid,'pred']) if cid in old.index else y for cid,y,_ in ds.clips]
        for tf32 in [False,True]:
            torch.backends.cudnn.allow_tf32=tf32
            pred=[]
            for x,y in torch.utils.data.DataLoader(ds,batch_size=8,num_workers=0):
                pred.extend(forward(model,x.to('cuda')).mean(1).argmax(1).tolist())
            changes=[dict(clip_id=ds.clips[i][0],old=int(historical[i]),new=int(pred[i])) for i in range(len(pred)) if historical[i]!=pred[i]]
            row=dict(model=name,tf32=tf32,metrics=metrics(labels,pred,5),changes=changes)
            batch_results.append(row);print(json.dumps(row),flush=True)
    save(ROOT/'results/temporal_order_20261202/reproduction_batch_diagnostic.json',batch_results)

if __name__=='__main__':main()
