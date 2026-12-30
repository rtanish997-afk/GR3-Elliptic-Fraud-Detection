"""Generate an offline dashboard from aggregate tables. No transaction IDs are embedded."""
from pathlib import Path
import pandas as pd
d=Path(__file__).resolve().parent
data=d.parent/'results'
def table(name):
    return pd.read_csv(data/f'{name}.csv').to_json(orient='records',double_precision=13)
html=(d/'template.html').read_text(encoding='utf8')
for key in ('periods','seeds','comparison'):
    html=html.replace('/*'+key+'*/',table(key))
(d/'GR3_Dashboard.html').write_text(html,encoding='utf8')
