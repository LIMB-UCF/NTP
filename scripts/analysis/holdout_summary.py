"""Summarize matched holdouts separately for sliding speed and pseudo-force."""
from pathlib import Path
import argparse
import pandas as pd

def summarize(tables):
    """Average levels within each seed and preserve the incomplete GRU endpoint cell."""
    raw=pd.concat([pd.read_csv(tables/f'{name}.csv') for name in ('holdout','combinations')])
    keys=['model','input_duration']
    records=[]
    levels={'speed_interior':('speed',[40,60,80]),'speed_extreme':('speed',[20,100]),'displacement_interior':('pseudo_force',[0.5,1]),'displacement_extreme':('pseudo_force',[0,1.5]),'pairs':('combination',list(range(5)))}
    for (model,duration),runs in raw.groupby(keys):
        for category,(factor,values) in levels.items():
            selected=runs[(runs.split_kind==factor)&runs.holdout_value.isin(values)]
            grid=selected.pivot(index='seed',columns='holdout_value',values='eligible_accuracy').reindex(index=[0,1,2],columns=values)
            avg=grid.mean(axis=1,skipna=False)
            if grid.isna().any().any():
                assert (model,duration,category)==('gru','full','displacement_extreme') and grid.isna().sum().sum()==1 and pd.isna(grid.loc[2,1.5])
            records.append([model,duration,category,*avg,grid.mean().mean(),avg.std(skipna=False),grid.count().sum()])
    out=pd.DataFrame(records,columns=keys+['condition','seed0','seed1','seed2','mean','sd','completed'])
    out.to_csv(tables/'holdout_by_variable.csv',index=False)
    print(out.round(3).to_string(index=False))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tables',type=Path,default=Path('results/tables'))
    summarize(parser.parse_args().tables)
