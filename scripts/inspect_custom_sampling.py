"""Show the eight actual sampled inputs beside a fixed THETIS example per class."""
import csv
import json
from pathlib import Path
import cv2
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/external_tennis/diagnosis_20261202'
CUSTOM=ROOT/'recordings/recordings/external_tennis/prepared_25'


def main():
    pairs=[('forehand','p6_foreflat_s1','forehand_01'),('backhand','p6_backhand2h_s1','backhand_01'),
           ('serve','p6_serflat_s1','serve_01'),('volley','p6_bvolley_s1','volley_01'),('smash','p6_smash_s1','overhead_01')]
    indexes=[{r['clip_id']:r for r in csv.DictReader(p.open())} for p in [ROOT/'data/frames/index.csv',CUSTOM/'frames/index.csv']]
    canvas=Image.new('RGB',(8*150,10*170),'white')
    draw=ImageDraw.Draw(canvas)
    info=[]
    for p,(label,thetis,custom) in enumerate(pairs):
        for j,clip_id in enumerate([thetis,custom]):
            row=indexes[j][clip_id]
            n=int(row['num_frames'])
            indices=[min(n-1,int((i+.5)*n/8)) for i in range(8)]
            folder=(ROOT/'data/frames' if j==0 else CUSTOM/'frames')/clip_id
            y=(p*2+j)*170
            draw.text((3,y+2),f'{"THETIS" if j==0 else "Custom"} {label} - {clip_id} ({n} frames)',fill='black')
            for i,index in enumerate(indices):
                im=Image.open(folder/f'{index+1:06d}.jpg').convert('RGB')
                w,h=im.size
                im=im.crop(((w-h)//2,0,(w+h)//2,h)).resize((148,148))
                canvas.paste(im,(i*150,y+20))
            source=next((ROOT/'data/thetis/VIDEO_RGB').rglob(clip_id+'.avi')) if j==0 else None
            if source:
                video=cv2.VideoCapture(str(source))
                fps=video.get(cv2.CAP_PROP_FPS)
                dims=[video.get(cv2.CAP_PROP_FRAME_WIDTH),video.get(cv2.CAP_PROP_FRAME_HEIGHT)]
                video.release()
            else: fps=30;dims=[1080,1920]
            info.append(dict(dataset='THETIS' if j==0 else 'Custom',clip_id=clip_id,frames=n,fps=fps,
                             source_dimensions=dims,duration=n/fps,sampled_frame_indices_zero_based=indices))
    canvas.save(OUT/'sampled_inputs.jpg',quality=92)
    (OUT/'sampled_inputs.json').write_text(json.dumps(info,indent=2))
    print(json.dumps(info,indent=2))


if __name__=='__main__': main()
