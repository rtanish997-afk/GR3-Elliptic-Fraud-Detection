from pathlib import Path
import numpy as np,pandas as pd
p=Path(__file__).parent
rows=[]
for method in ['psi','ks']:
    table=pd.read_csv(p/f'{method}.csv',index_col=0)
    for i,col in enumerate(table):
        group='local' if i<21 else 'incoming' if i<42 else 'degree'
        a=table.loc[35:42,col].mean()
        b=table.loc[43:49,col].mean()
        rows.append([method,group,i,a,b,b-a])
z=pd.DataFrame(rows,columns=['metric','group','index','before43','from43','difference'])
z.to_csv(p/'features.csv',index=False)
print(z.groupby(['metric','group']).mean())
