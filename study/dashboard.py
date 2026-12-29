from pathlib import Path
import pandas as pd,json
root=Path(__file__).parent
m=pd.read_csv(root/'metrics.csv')
events=pd.read_csv(root/'drift_results.csv')
m=m.merge(events[['period','policy','seed','update']],on=['period','policy','seed'],how='left')
m['run']=m.model.replace({'BWGNN':'BWGNN variant'})+' / '+m.policy.replace({'selective':'shift only','combined':'shift + error'}).str.replace('_',' ')
m=m[~m.policy.isin(['no_replay','no_filter','no_weight','delay2'])]
assert len(m)==33*16
html=r"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>GR3 | Fraud detection</title>
<style>body{margin:auto;max-width:990px;padding:4vw;font:16px system-ui;color:#153448;background:#f3f7fa}small,b{color:#067366}h1{font-size:clamp(26px,4vw,44px);letter-spacing:-1px;margin:9px 0}section,article,select,button{background:white;border:1px solid #cddbe1;border-radius:12px;padding:16px;margin:5px 0}select,button{font:inherit;max-width:100%}button{background:#104451;color:white;cursor:pointer}div{display:flex;gap:8px;flex-wrap:wrap}article{flex:1}strong{display:block;font-size:25px}table{width:100%;text-align:right;border-collapse:collapse}td,th{padding:7px;border-bottom:1px solid #dae3eb}td:first-child,th:first-child{text-align:left}section{overflow:auto}p{line-height:1.5}</style>
<small>TEAM 64 &nbsp; / &nbsp; GR3 &nbsp; / &nbsp; ELLIPTIC</small><h1>Fraud detection over time</h1>
<p>Explore 16,670 labelled transactions across 15 test periods. Choose one experiment and one seed. AP means average precision. The test set contains 1,083 known illicit transactions.</p>
<div><select aria-label="Experiment" id="run"></select><select aria-label="Seed" id="seed"><option>42</option><option>123</option><option>2026</option></select><button id="download">Export periods</button></div>
<div id="cards"></div>
<section><b>What happened to the alerts?</b><p id="explain"></p>
<table><thead><tr><th>Actual class<th>Flagged<th>Cleared</thead><tbody id="matrix"></tbody></table></section><section><b>Illicit F1 by period</b><p>Orange dots mark an update after scoring. A gap means no known positives.</p><svg viewBox="0 0 800 215" width="100%" id="chart"></svg></section>
<section><b>Period detail</b><table><thead><tr><th>Period<th>Labelled<th>Illicit<th>Precision<th>Recall<th>F1<th>Update</thead><tbody id="rows"></tbody></table></section>
<p>Shift only requires both PSI and KS to cross validation limits. Shift + error also responds to observed mistakes. The delay2 run simulates labels arriving two periods late. The three-seed comparison below uses the mean of each pooled score.</p>
<section><b>Model comparison across three seeds</b><table><thead><tr><th>Experiment<th>Precision<th>Recall<th>F1<th>AP</thead><tbody id="ranked"></tbody></table></section>
<p>On the combined rule, only seed 42 triggered an update. Every-period refitting gave the highest F1. These results describe historical snapshots.</p>
<script>
const data=DATA, el=id=>document.getElementById(id),pct=x=>x==null?'—':(100*x).toFixed(2)+'%';
const main=data.filter(x=>x.period===0 && ['fixed','combined','every'].includes(x.policy));
const group=[...new Set(main.map(x=>x.run))].map(name=>{const g=main.filter(i=>i.run===name);return [name,...['precision','recall','f1','ap'].map(key=>g.reduce((v,x)=>v+x[key],0)/g.length)]});
el('ranked').innerHTML=group.sort((x,y)=>y[3]-x[3]).map(x=>'<tr><td>'+x[0]+'<td>'+x.slice(1).map(pct).join('<td>')).join('');
for(let r of new Set(data.map(x=>x.run)))el('run').add(new Option(r,r));
el('run').value='XGBoost / fixed';
function draw(){
let [all,...a]=data.filter(x=>x.run==el('run').value&&x.seed==el('seed').value).sort((a,b)=>a.period-b.period);
el('cards').innerHTML=['accuracy','precision','recall','f1','ap'].map(k=>'<article>'+k.toUpperCase()+'<strong>'+pct(all[k])+'</strong></article>').join('');
const tp=Math.round(all.recall*all.fraud),fn=all.fraud-tp,tn=Math.round(all.accuracy*all.n)-tp,fp=all.n-all.fraud-tn;
el("matrix").innerHTML="<tr><td>Illicit<td>"+tp+"<td>"+fn+"<tr><td>Licit<td>"+fp+"<td>"+tn;
const list=a.filter(x=>x.update).map(x=>x.period);
el("explain").textContent="The model flagged "+(tp+fp).toLocaleString()+" transactions. It caught "+tp+" of the "+all.fraud.toLocaleString()+" known illicit cases and missed "+fn+". "+(list.length?"Refits after periods "+list.join(", ")+".":"No refits during testing.");
let svg=[0,50,100].map(t=>'<text x="0" y="'+(177-t*1.6)+'">'+t+'%</text><path stroke="#d6dfe5" d="M52 '+(172-t*1.6)+'h740"/>').join('');
let prev='';
a.forEach((r,i)=>{let x=65+i*51,y=172-r.f1*160;
svg+='<text x="'+(x-8)+'" y="202">'+r.period+'</text>';
if(r.f1==null){prev='';return}
if(prev)svg+='<path d="M'+prev+' L'+x+' '+y+'" stroke="#167872" stroke-width="3"/>';
svg+='<circle cx="'+x+'" cy="'+y+'" r="6" fill="'+(r.update?'#e57222':'#167872')+'"><title>'+pct(r.f1)+'</title></circle>';prev=x+' '+y});
el('chart').innerHTML=svg;
el('rows').innerHTML=a.map(r=>'<tr><td>'+[r.period,r.n,r.fraud,pct(r.precision),pct(r.recall),pct(r.f1),r.update?'Yes':'No'].join('<td>')).join('');
el('download').onclick=()=>{let link=document.createElement('a');link.href=URL.createObjectURL(new Blob([[Object.keys(all),...a.map(Object.values)].join('\n')],{type:'text/csv'}));link.download='GR3_periods.csv';link.click();URL.revokeObjectURL(link.href)}
}
el('run').onchange=el('seed').onchange=draw;draw()
</script>"""
(root/'GR3_Dashboard.html').write_text(html.replace('DATA',m.to_json(orient='records')),encoding='utf8')

