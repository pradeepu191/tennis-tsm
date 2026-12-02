"""Paired subject bootstrap, figures and transparent example selection."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from eval.temporal_order import save, table, sha

CONDITIONS=['normal','reversed','shuffled','repeated']
COLORS={'none':'#4575b4','causal':'#d65f31'}


def scores(cm):
    tp=np.diagonal(cm,axis1=-2,axis2=-1)
    acc=tp.sum(-1)/cm.sum(axis=(-1,-2))
    denom=cm.sum(-2)+cm.sum(-1)
    f1=np.divide(2*tp,denom,out=np.zeros_like(tp,dtype=float),where=denom!=0).mean(-1)
    return {'accuracy':acc.mean(-1),'macro_f1':f1.mean(-1)}


def main():
    p=argparse.ArgumentParser(__doc__)
    p.add_argument('--input',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--bootstrap',type=int,default=2000)
    p.add_argument('--seed',type=int,default=20261202)
    a=p.parse_args(); src=Path(a.input); out=Path(a.out); out.mkdir(parents=True,exist_ok=False)
    agg=pd.read_csv(src/'aggregate.csv'); classes=pd.read_csv(src/'per_class.csv')
    if agg.initialization.nunique()!=1 or agg.groupby(['backbone','shift','condition']).size().max()!=1:
        raise ValueError('Poster requires one initialization group and one run per backbone/shift; analyze larger groups separately')
    inventory=json.loads((src/'inventory.json').read_text()); prov=json.loads((src/'provenance.json').read_text())
    frames_root=Path(prov['args']['frames_root'])
    predictions={name:pd.read_csv(src/name/'predictions.csv') for name in agg.model.unique()}
    reference=next(iter(predictions.values())).query("condition == 'normal'").sort_values('clip_id')
    for df in predictions.values():
        normal=df.query("condition == 'normal'").sort_values('clip_id')
        assert normal[['clip_id','subject','truth']].to_numpy().tolist()==reference[['clip_id','subject','truth']].to_numpy().tolist()
    if prov['args']['split']!='test' or len(reference)!=288 or reference.subject.nunique()!=8:
        raise ValueError('This poster narrative targets the 288-clip/eight-subject test cohort')
    (out/'report_temporal_order.py').write_bytes(Path(__file__).read_bytes())
    save(out/'report_provenance.json',dict(source_sha256=sha(__file__),args=vars(a),
         numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__,
         inputs={str(f):sha(f) for f in [src/'aggregate.csv',src/'per_class.csv',src/'provenance.json']}))
    subjects=sorted(next(iter(predictions.values())).subject.unique())
    weights=np.random.default_rng(a.seed).multinomial(len(subjects),np.ones(len(subjects))/len(subjects),size=a.bootstrap)
    bootstrap={}; intervals=[]; examples=[]; confusion_rows=[]
    for name,df in predictions.items():
        normal=df[df.condition=='normal'].sort_values('clip_id')
        for condition in CONDITIONS:
            group=df[df.condition==condition]; reps=sorted(group.replicate.unique())
            cm=np.zeros((len(reps),len(subjects),5,5),dtype=float)
            for r,rep in enumerate(reps):
                g=group[group.replicate==rep].sort_values('clip_id')
                assert g.clip_id.tolist()==normal.clip_id.tolist()
                assert g.subject.tolist()==normal.subject.tolist()
                for s,subject in enumerate(subjects):
                    h=g[g.subject==subject]
                    cm[r,s]=np.bincount(h.truth.to_numpy()*5+h.prediction.to_numpy(),minlength=25).reshape(5,5)
            bootstrap[name,condition]=scores(np.einsum('bs,rskl->brkl',weights,cm))
            mean_confusion=cm.sum(axis=1).mean(axis=0)
            for truth in range(5):
                for prediction in range(5):
                    confusion_rows.append(dict(model=name,condition=condition,truth=truth,
                                               prediction=prediction,mean_count=float(mean_confusion[truth,prediction])))
            for metric in ['accuracy','macro_f1']:
                values=bootstrap[name,condition][metric]
                lo,hi=np.percentile(values,[2.5,97.5])
                intervals.append(dict(model=name,condition=condition,metric=metric,low=lo,high=hi))
        normal_by_id=normal.set_index('clip_id')
        entry=next(e for e in inventory if e['cfg']['name']==name)
        if entry['cfg']['model']['shift']=='causal':
            reverse=df[df.condition=='reversed'].set_index('clip_id')
            for j,cls in enumerate(entry['classes']):
                candidates=normal_by_id[(normal_by_id.truth==j)&(normal_by_id.prediction==j)]
                for kind in ['correct_to_incorrect','remains_correct']:
                    ids=sorted(cid for cid in candidates.index if (reverse.loc[cid,'prediction']!=j)==(kind=='correct_to_incorrect'))
                    examples.append(dict(model=name,class_name=cls,transition=kind,count=len(ids),
                                         selected_clip=ids[0] if ids else '',reversed_prediction=int(reverse.loc[ids[0],'prediction']) if ids else -1))
            selected=[e for e in examples if e['model']==name and e['selected_clip']]
            meta={r['clip_id']:r for r in json.loads((src/name/'clips.json').read_text())}
            canvas=Image.new('RGB',(8*150, len(selected)*140),'white'); draw=ImageDraw.Draw(canvas)
            for row,e in enumerate(selected):
                cid=e['selected_clip']; label=f"{e['class_name']} | {e['transition']} | {cid} | reversed: {entry['classes'][e['reversed_prediction']]}"
                draw.text((5,row*140+3),label,fill='black')
                for col,index in enumerate(meta[cid]['sampled_indices']):
                    im=Image.open(frames_root/cid/f'{index+1:06d}.jpg').convert('RGB')
                    w,h=im.size; im=im.crop(((w-h)//2,0,(w+h)//2,h)); im.thumbnail((146,112))
                    canvas.paste(im,(col*150,row*140+24))
            canvas.save(out/f'{name}_examples.png')
    paired=[]
    for (backbone,init,fold,seed),g in agg.groupby(['backbone','initialization','fold','seed']):
        names={mode:g[g['shift']==mode].model.iloc[0] for mode in ['none','causal']}
        for condition in CONDITIONS:
            for metric in ['accuracy','macro_f1']:
                def estimate(mode,c):
                    return float(g[(g['shift']==mode)&(g.condition==c)][metric].iloc[0])
                if condition=='normal':
                    value=estimate('causal','normal')-estimate('none','normal')
                    draws=bootstrap[names['causal'],'normal'][metric]-bootstrap[names['none'],'normal'][metric]
                    contrast='TSM minus no-shift advantage'
                else:
                    value=(estimate('causal','normal')-estimate('causal',condition))-(estimate('none','normal')-estimate('none',condition))
                    draws=(bootstrap[names['causal'],'normal'][metric]-bootstrap[names['causal'],condition][metric])-(bootstrap[names['none'],'normal'][metric]-bootstrap[names['none'],condition][metric])
                    contrast='TSM minus no-shift degradation'
                lo,hi=np.percentile(draws,[2.5,97.5])
                paired.append(dict(backbone=backbone,initialization=init,fold=fold,seed=seed,condition=condition,metric=metric,contrast=contrast,value=value,low=lo,high=hi))
    table(out/'paired_contrasts.csv',paired); table(out/'subject_intervals.csv',intervals); table(out/'representative_clips.csv',examples)
    table(out/'mean_confusion.csv',confusion_rows)
    save(out/'bootstrap.json',dict(seed=a.seed,replicates=a.bootstrap,subjects=[int(s) for s in subjects],
        method='Paired percentile subject-cluster bootstrap; draw subjects with replacement, retain every clip and all model/condition/replicate pairings. Average replicate metrics, not predictions.',
        limitations='Eight held-out subjects; conditional on one trained pair per backbone. No training-run uncertainty.'))
    plt.rcParams.update({'font.size':12,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','pdf.fonttype':42})
    backbones=list(agg.backbone.unique())
    def export(fig,name):
        for ext in ['pdf','svg','png']:
            fig.savefig(out/f'{name}.{ext}',dpi=400,bbox_inches='tight')
        plt.close(fig)
    for drop in [False,True]:
        fig,axes=plt.subplots(1,len(backbones),figsize=(14,5.2),squeeze=False,sharey=True)
        for ax,backbone in zip(axes[0],backbones):
            for mode in ['none','causal']:
                g=agg[(agg.backbone==backbone)&(agg['shift']==mode)].set_index('condition').loc[CONDITIONS]
                name=g.model.iloc[0]; y=g.accuracy.to_numpy()
                if drop: y=y[0]-y
                x=np.arange(4)+(-.08 if mode=='none' else .08)
                lo=[]; hi=[]
                for c in CONDITIONS:
                    draws=bootstrap[name,c]['accuracy']
                    if drop: draws=bootstrap[name,'normal']['accuracy']-draws
                    bounds=np.percentile(draws,[2.5,97.5])*100;lo.append(bounds[0]);hi.append(bounds[1])
                ax.plot(x,y*100,'o-',color=COLORS[mode],label='No shift' if mode=='none' else 'Causal TSM',lw=2)
                ax.vlines(x,lo,hi,color=COLORS[mode],lw=1.4)
            ax.set_xticks(range(4),['Normal','Reversed','Shuffled','Repeated\nframe'])
            ax.set_title(backbone.replace('mobilenet_v2','MobileNetV2').replace('mobilenet_v3_small','MobileNetV3-Small'))
            ax.set_ylabel('Accuracy drop (percentage points)' if drop else 'Accuracy (%)')
            ax.axhline(0,color='#888',lw=.6); ax.grid(axis='y',alpha=.2);ax.legend(loc='upper left' if drop else 'upper right')
            ax.tick_params(axis='y',labelleft=True)
            if not drop: ax.set_ylim(0,100)
        fig.suptitle('Full-clip temporal interventions | ImageNet | fold 0, seed 0',fontsize=16)
        fig.text(.5,-.02,'Bars: 95% paired subject-cluster bootstrap intervals (2,000 resamples; 8 test subjects).\nShuffled: mean of 10 permutation metrics. Repeated frame: mean of 8 position metrics. No ensembling.',ha='center',fontsize=11)
        fig.tight_layout();export(fig,'accuracy_drop' if drop else 'accuracy_conditions')
    rows=[]; names=[]
    for name in agg.model.unique():
        short=('V3-Small' if 'mbv3' in name else 'V2')+(' TSM' if '_tsm_' in name else ' no shift')
        for condition in CONDITIONS[1:]:
            g=classes[(classes.model==name)&(classes.condition==condition)]
            rows.append(g.recall_drop.to_numpy()*100); names.append(short+' / '+condition)
    values=np.array(rows); values[np.abs(values)<.05]=0
    fig,ax=plt.subplots(figsize=(10,8))
    bound=max(abs(values.min()),abs(values.max()),1)
    image=ax.imshow(values,cmap='RdBu_r',vmin=-bound,vmax=bound,aspect='auto')
    ax.set_yticks(range(len(names)),names);ax.set_xticks(range(5),g.class_name.tolist())
    for i in range(len(rows)):
        for j in range(5): ax.text(j,i,f'{values[i,j]:+.1f}',ha='center',va='center',color='white' if abs(values[i,j])>.6*bound else 'black')
    fig.colorbar(image,ax=ax,label='Normal minus perturbed recall (percentage points)')
    ax.set_title('Per-class recall degradation | ImageNet | fold 0, seed 0\nMeans across 10 shuffles or all 8 repeated positions; no error bars')
    fig.tight_layout();export(fig,'per_class_degradation')
    lines=['# Temporal-order evaluation','',
        'Evaluation only: four existing ImageNet checkpoints; MobileNetV2 and MobileNetV3-Small, each fold 0 / seed 0. All available exactly matched pairs were included without test-based selection. ResNet-18 has only no-shift weights; no Kinetics weights are present. This is not the five-fold, three-seed study.',
        '', '## Protocol and checks','',
        '288 test clips from eight held-out subjects, eight uniformly sampled frames, 224-square center crop and ImageNet normalization. Perturbations follow deterministic preprocessing, retain labels, and use the same clip-ID/SHA-256-derived permutations for both models. Seeds 1729–1738 reject identity permutations. Every repeated-frame position is evaluated separately. Metrics are averaged across replicates; logits/predictions are never ensembled. Full-clip mode resets every temporal cache on every call; inference mode and fixed batch normalization are used.',
        '', f"Historical-reference metric tolerance: {prov['args'].get('reference_metric_tolerance',1e-6)}. Justification: {prov['args'].get('reference_note','strict reproduction')}. No-shift order and repeated-versus-single logits must satisfy atol=rtol=2e-5. Batch isolation and exact repeated-call determinism are checked. Detailed measured errors and historical confusion differences are in each model checks.json. Unit tests independently cover permutation determinism, no-shift consensus, single-frame equivalence, poisoned-cache isolation, and matching rules.",
        '', '## Results','', '| Model | Condition | Accuracy % | Macro-F1 % | Accuracy drop pp | F1 drop pp | Flips % |','|---|---|---:|---:|---:|---:|---:|']
    for _,r in agg.iterrows():
        short=('V3-Small' if 'mbv3' in r.model else 'V2')+(' TSM' if r['shift']=='causal' else ' no shift')
        lines.append(f'| {short} | {r.condition} | {100*r.accuracy:.2f} | {100*r.macro_f1:.2f} | {100*r.accuracy_drop:.2f} | {100*r.macro_f1_drop:.2f} | {100*r.flip_rate:.2f} |')
    lines += ['', '## Paired comparisons','']
    for r in paired:
        if r['metric']=='accuracy': lines.append(f"- {r['backbone']}, {r['condition']}: {r['contrast']} = {100*r['value']:+.2f} pp (95% subject-bootstrap interval {100*r['low']:+.2f} to {100*r['high']:+.2f}).")
    for backbone in backbones:
        g=agg[agg.backbone==backbone]
        plain=g[g['shift']=='none'].set_index('condition')
        tsm=g[g['shift']=='causal'].set_index('condition')
        lines += ['',f"For {backbone}, the normal-order TSM accuracy advantage is {100*(tsm.loc['normal','accuracy']-plain.loc['normal','accuracy']):+.2f} pp. It becomes {100*(tsm.loc['reversed','accuracy']-plain.loc['reversed','accuracy']):+.2f} pp under reversal and {100*(tsm.loc['shuffled','accuracy']-plain.loc['shuffled','accuracy']):+.2f} pp under shuffling. No-shift order invariance is an implementation control; these TSM changes are empirical findings."]
        name=tsm.model.iloc[0]
        for cls in ['serve','smash']:
            gclass=classes[(classes.model==name)&(classes.class_name==cls)].set_index('condition')
            lines.append(f"TSM {cls} recall: normal {100*gclass.loc['normal','recall']:.2f}%, reversed {100*gclass.loc['reversed','recall']:.2f}%, shuffled {100*gclass.loc['shuffled','recall']:.2f}%, repeated {100*gclass.loc['repeated','recall']:.2f}%.")
    lines += ['', '## Interpretation and uncertainty','',
        'Reversal and shuffling isolate ordering of the sampled preprocessed frames, but also introduce distribution shift. TSM degradation supports temporal-structure sensitivity; sensitivity alone does not prove useful motion reasoning. Compare the size of that degradation with the normal-order TSM advantage above. Small drops do not establish that motion is irrelevant: appearance or coarse multi-frame evidence may suffice. Repeated-frame changes remove frame diversity as well as motion and are not a pure order intervention. Reversed full clips deliberately expose reordered full sequences; this is not early recognition or a live-causality test.',
        '', 'Intervals use 2,000 paired subject-cluster resamples, preserving every model, condition and replicate for each sampled subject. With only eight held-out subjects they are approximate and potentially unstable. They describe subject variability conditional on these fixed checkpoints; training-run variability cannot be estimated from one seed/fold. Shuffle metric SD and repeated-position metric SD are separate columns in aggregate.csv, not independent-sample standard errors. Repeated clip evaluations do not enlarge the sample size.',
        '', '## All-class and representative-clip diagnostics','',
        'Training commits were recorded as dirty. Saved configurations establish matching initialization source and recipe but cannot recover the exact original uncommitted training code or independently certify historical split files. Current source/split/label hashes and saved-metric reproduction provide additional evidence, not a complete reconstruction of training provenance.', '',
        'The heatmap includes every class, including serve and smash. Representative clips are selected by a fixed transparent rule: lexicographically first clip in each class and reversal-transition category, among normally correct TSM predictions. Counts and missing categories are retained in representative_clips.csv. Chronological contact sheets show all sampled positions; reversal consumes those same images backwards. These examples illustrate outcomes and are not frequency estimates or evidence selected for a large effect.',
        '', 'Visual review of the deterministic contact sheets shows preparation, swing and follow-through among the sampled positions. Overhead poses occur in both serves and smashes. For example, MobileNetV2 p44_smash_s3 changes from smash to serve when reversed, while p13_smash_s1 remains smash; MobileNetV3-Small p30_serflat_s3 changes from serve to smash, while p13_serflat_s1 remains serve. These observations do not reveal which features the networks use. The lexicographic rule often picks the same subject, so these are reproducible illustrations rather than a representative subject sample.',
        '', '## Artifacts','',
        'Raw predictions and logits, every confusion matrix and recall vector, shuffle orders, sampled frame indices, saved configurations, checkpoint SHA-256 hashes, source snapshots/hashes and environment provenance are in the parent experiment directory. This report directory contains paired contrasts, subject intervals, examples, and three figure sets in PDF/SVG/400-dpi PNG. Existing results and checkpoints were preserved.']
    (out/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__': main()
