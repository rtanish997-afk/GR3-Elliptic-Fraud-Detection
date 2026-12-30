// Pure view logic test. Optional Node.js, no browser or network required.
const fs=require('fs'),assert=require('assert'),path=require('path');
const src=fs.readFileSync(path.join(__dirname,'../dashboard/GR3_Dashboard.html'),'utf8').split('<script>')[1].split('</script>')[0];
const dom={};
function Option(){}
const document={getElementById:id=>dom[id]??=( {add(){},children:[],value:'42'} )};
eval(src+';for(const s of seeds)for(let p=35;p<=49;p++){dom.seed.value=s.seed;dom.run.value=id(s);dom.period.value=p;draw();const r=selected().find(x=>x.period===p);assert(dom.art.innerHTML.includes(pct(r.f1)));assert(!/NaN|undefined/.test(dom.art.innerHTML));assert.equal(dom.rows.innerHTML.split("<tr ").length,16);assert.equal(dom.rank.innerHTML.split("<tr ").length,17);assert.equal(r.tp+r.fn,r.fraud);assert.equal(r.tp+r.fp+r.tn+r.fn,r.n);}console.log(seeds.length*15,"dashboard combinations passed")');
