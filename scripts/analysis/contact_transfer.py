"""Compare contact decoding on new trials and on textures withheld from the decoder."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize, SplineTransformer
from threadpoolctl import threadpool_limits

from .comparisons import prediction_path

def export(root, tables, metadata):
    """Match trials by array index and sample five per contact cell using only eligibility."""
    with np.load(metadata) as z:
        meta=pd.DataFrame({k:z[k] for k in ('texture_codes','speeds','pseudo_forces','lengths','first_spike_cutoffs','first_spike_eligible')})
    runs=pd.read_csv(tables/'repeated.csv').query('model in ("snn","tsnn")')
    keys=['texture_codes','speeds','pseudo_forces']
    tests={}
    sets=[]
    for seed,g in runs.groupby('seed'):
        assert len(g)==4
        for r in g.itertuples():
            with np.load(prediction_path(root,r.run_id)) as z:
                ids=z['indices']
                ok=meta.loc[ids,'first_spike_eligible'].to_numpy()
                ids=ids[ok]
                assert len(np.unique(ids))==len(ids)
                tests.setdefault(seed,meta.loc[sorted(ids)])
                assert np.array_equal(np.sort(ids),tests[seed].index)
        counts=tests[seed].groupby(keys).size().unstack([1,2]).fillna(0)
        assert counts.shape[1]==20
        sets.append(set(counts.index[counts.min(axis=1)>=5]))
    textures=sorted(set.intersection(*sets))
    print('Common textures',textures)
    output={}
    for seed,g in runs.groupby('seed'):
        eligible=tests[seed]
        sample=eligible[eligible.texture_codes.isin(textures)].groupby(keys).sample(n=5,random_state=int(seed)).sort_values(keys,kind='stable')
        assert len(sample)==100*len(textures)
        for k in keys:
            output[f'{seed}_{k}']=sample[k].to_numpy(dtype=str if k=='texture_codes' else float)
        for r in g.itertuples():
            with np.load(prediction_path(root,r.run_id)) as z:
                pos=pd.Index(z['indices']).get_indexer(sample.index)
                assert pos.min()>=0
                key=f'{seed}_{r.input_duration}'
                duration=z['effective_duration_ms'][pos]
                assert np.array_equal(duration,sample['lengths' if r.input_duration=='full' else 'first_spike_cutoffs'])
                output[key]=duration
                output[key+'_'+r.model]=z['scores'][pos]
    np.savez_compressed(tables/'balanced_scores.npz',**output)

def evaluate(x,y,folds,representation):
    """Fit transformations on training folds only and score each balanced test fold."""
    for train,test in folds:
        steps=[]
        if representation=='duration':
            steps.append(SplineTransformer(n_knots=6,degree=3,include_bias=False))
        estimator=make_pipeline(*steps,StandardScaler(),LogisticRegression(C=1,max_iter=2000,solver='lbfgs'))
        estimator.fit(x[train],y[train])
        assert np.ptp(np.bincount(y[test]))==0
        yield float(100*estimator.score(x[test],y[test]))

def run(tables):
    """Decode both contact variables on matched balanced trials with two fold assignments."""
    rows=[]
    with np.load(tables/'balanced_scores.npz') as data, threadpool_limits(limits=1):
        for seed in range(5):
            t=data[f'{seed}_texture_codes']
            v=data[f'{seed}_speeds']
            f=data[f'{seed}_pseudo_forces']
            strata=np.array([f'{a}_{b}_{c}' for a,b,c in zip(t,v,f)])
            for speed in [0,*np.unique(v)]:
                mask=v==speed if speed else np.ones(len(t),bool)
                groups=t[mask]
                mixed=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=0).split(groups,strata[mask]))
                unseen=list(LeaveOneGroupOut().split(groups,groups=groups))
                assert all(not set(groups[i])&set(groups[j]) for i,j in unseen)
                for duration in ('full','first_spike'):
                    key=f'{seed}_{duration}'
                    features=[('control','duration',data[key][mask,None].astype(float))]
                    for model in ('snn','tsnn'):
                        scores=data[key+'_'+model][mask].astype(float)
                        features.extend([(model,'raw',scores),(model,'unit',normalize(scores))])
                    for target,labels in [('speed',v),('pseudo_force',f)]:
                        if target=='speed' and speed:
                            continue
                        y=np.unique(labels[mask],return_inverse=True)[1]
                        for protocol,folds in [('mixed',mixed),('withheld',unseen)]:
                            for model,rep,x in features:
                                for k,value in enumerate(evaluate(x,y,folds,rep)):
                                    label=groups[folds[k][1][0]] if protocol=='withheld' else str(k)
                                    rows.append([seed,model,duration,target,int(speed),protocol,rep,label,len(folds[k][1]),value])
            print('Completed seed',seed,flush=True)
    cols=['seed','model','duration','target','fixed_speed','protocol','representation','fold','n_test','balanced_accuracy']
    detail=pd.DataFrame(rows,columns=cols)
    detail.to_csv(tables/'contact_transfer_folds.csv',index=False)
    groups=['model','duration','target','protocol','representation']
    result=detail.groupby(groups+['seed','fixed_speed']).balanced_accuracy.mean().reset_index()
    result['setting']=np.where(result.fixed_speed==0,'pooled','within_speed')
    result=result.groupby(groups+['setting','seed']).balanced_accuracy.mean().reset_index()
    result.to_csv(tables/'contact_transfer_seeds.csv',index=False)
    result.groupby(groups+['setting']).balanced_accuracy.agg(['mean','std']).to_csv(tables/'contact_transfer_summary.csv')

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--tables", type=Path, default=Path("results/tables"))
    parser.add_argument("--spikes", type=Path, default=Path("data/spikes.npz"))
    args=parser.parse_args()
    export(args.results, args.tables, args.spikes)
    run(args.tables)
