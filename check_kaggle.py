from pathlib import Path
import zipfile, shutil, json,sys
import pandas as pd
import numpy as np

default=Path.home()/'Downloads'
work=Path(__file__).resolve().parent
k=work/'kaggle'
k.mkdir(exist_ok=True)
source=Path(sys.argv[1]) if len(sys.argv)>1 else default/'GR3_verified_results.zip'
saved=work/'study'
with zipfile.ZipFile(source) as z:
    if z.testzip() is not None: raise ValueError('Invalid export')
    cloud=pd.read_csv(z.open('metrics.csv'))
    ref=pd.read_csv(saved/'metrics.csv')
    keys=['model','policy','seed','period']
    a,b=[x.set_index(keys).sort_index() for x in [cloud,ref]]
    assert len(a)==720 and a.index.is_unique and a.index.equals(b.index)
    fields=['n','fraud','accuracy','precision','recall','f1','ap','auc']
    for c in fields:
        np.testing.assert_allclose(a[c], b[c], rtol=0, atol=1e-5 if c in ('ap','auc') else 1e-10,equal_nan=True)
    diff=(a[fields]-b[fields]).abs().max()
    print(diff)
    raw=pd.read_csv(z.open('predictions.csv'))
    main=raw.groupby(['model','policy','seed'])
    assert len(raw)==300060 and len(main)==18 and not raw.duplicated(['model','policy','seed','node_id']).any()
    assert (main.size()==16670).all() and (main.label.sum()==1083).all()
    assert raw.risk.between(0,1).all() and raw.pred.isin([0,1]).all()
    for file in ['comparison.csv','confusion.csv','differences.csv','timeline.png','updates.csv','metrics.csv']:
        (k/file).write_bytes(z.read(file))
    diff.to_csv(k/'max_difference.csv',header=['max_abs_difference'])
    print('Checked 720 rows and 300,060 decisions. No node IDs exported.')
