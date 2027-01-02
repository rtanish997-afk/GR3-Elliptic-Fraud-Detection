"""Generate a portable dashboard and report figures using only published aggregates."""
from pathlib import Path
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from base64 import b64encode
here=Path(__file__).resolve().parent
audit=here.parent/'audit'
def read(name):return pd.read_csv(audit/(name+'.csv'),index_col=0)
s=read('scores')
names='fixed every5 every3 every2 even8 shift50 even11 shift25 every1'.split()
fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
for ax,col,title in zip(axes,['accuracy','F1'],['Accuracy (%)','Illicit F1 (%)']):
 ax.set(title=title,xlabel='Number of refreshes',xticks=[0,2,4,7,8,11,14],xlim=(-1,15.5))
 ax.spines[['right','top']].set_visible(False)
 ax.grid(axis='y',alpha=.25)
 for i,group in enumerate([names[:4]+['every1'],['even8','even11'],['shift50','shift25']]):
  d=s.loc[group]
  ax.plot(d.refits,d[col]*100,['o-','s','D'][i],color=['#204568','#bd5229','#008171'][i],markersize=7,label=['Regular or fixed','Even spacing','Drift trigger'][i])
 for name in ['fixed','every1','shift25','shift50','even11','even8']:
  r=s.loc[name]
  ax.annotate(name,(r.refits,r[col]*100),xytext=(0,10 if name.startswith('shift') or name=='fixed' else -17),textcoords='offset points',ha='center',fontsize=9)
 ax.margins(y=.18)
axes[0].legend(frameon=False,loc='lower right',fontsize=8)
def picture(name):
 path=here/(name+'.png')
 plt.savefig(path,dpi=160,bbox_inches='tight')
 plt.close()
 return 'data:image/png;base64,'+b64encode(path.read_bytes()).decode()
def table(d):
 return '<div>'+d.to_html(border=0,float_format=lambda x:f'{100*x:.2f}%')+'</div>'
items={'plot':picture('refresh')}
imp=read('attribution')
fig,ax=plt.subplots(figsize=(10,3.2),layout='constrained')
top=imp.mean().nlargest(8).index
m=ax.imshow(imp[top].T,cmap='YlGnBu',aspect='auto',vmin=0)
ax.set(xticks=range(15),xticklabels=imp.index,yticks=range(8),yticklabels=top,xlabel='Elliptic period')
fig.colorbar(m,ax=ax,label='Mean absolute SHAP (log odds)')
items['heat']=picture('shap')
items['scores']=table(s.sort_values('F1',ascending=False)[['accuracy','precision','recall','F1','AP','PR_AUC','ROC_AUC','lateF1','sdF1']])
items['late']=table(read('late').loc['fixed rolling budget0 budget2 every1 shift25 gnnEvery gnnShift x187every1'.split()])
items['pairs']=read('paired').to_html(border=0,float_format=lambda x:f'{x:.6f}')
items['main']=table(s.loc[names+['combined','shift75','shift90']].assign(updates=lambda d:d.refits.map('{:.2f}'.format))[['updates','accuracy','precision','recall','F1','lateF1']])
items['ablation']=table(pd.DataFrame([[s.loc[init,'F1'],s.loc[f'x{n}every1','F1'],s.loc[f'x{n}shift25','F1']] for n,init in [(43,'fixed'),(93,'x93fixed'),(187,'x187fixed'),(165,'full165'),(166,'full166')]],index=[43,93,187,165,166],columns=['Fixed','Every period','Shift25']))
items['gnn']=table(s.loc['fixed weighted decay deepGCN deepGCNDecay gnnEvery gnnShift deepSAGE deepBWGNN'.split(),['accuracy','precision','recall','F1','lateF1']])
page=(here/'template.html').read_text(encoding='utf8')
for k,v in items.items():page=page.replace('@'+k+'@',v)
(here/'GR3_Dashboard.html').write_text(page,encoding='utf8')
