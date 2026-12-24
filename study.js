const fs=require('fs');
const {parse,metrics,encoder,fit}=require('./benchmark');
const catalogs={Kepler:parse(fs.readFileSync('Dataset/cumulative_2025.10.04_01.30.34.csv','utf8')),
  ...JSON.parse(fs.readFileSync(0,'utf8'))};
const report={};
for(const [mission,rows] of Object.entries(catalogs)){
  report[mission]={counts:[0,1,2,3].map(y=>rows.filter(r=>r.y===y).length)};
  if(mission==='K2') continue;
  const n=rows[0].x.length;
  for(const r of rows){
    r.fold=Number(r.star)%5;
    if(!Number.isInteger(r.fold)) throw Error(r.id);
    const [period,depth,duration,radius,,,temp,gravity,starRadius]=r.x;
    // Duty cycle, period-normalized duration, radius ratio, depth consistency.
    const ratio=radius>0&&starRadius>0?radius/(109.1*starRadius):null;
    r.x.push(period>0&&duration>0?duration/(24*period):null,
      period>0&&duration>0?duration/Math.cbrt(period):null,
      ratio,ratio&&depth>0?depth/(1e6*ratio**2):null);
  }
  const known=rows.filter(r=>r.y<2);
  const folds=[];
  for(let k=0;k<5;k++){
    const train=known.filter(r=>r.fold!==k);
    const test=known.filter(r=>r.fold===k);
    const encode=encoder(train);
    const cols=rows[0].x.map((_,j)=>j);
    const base=fit(train,encode,cols.slice(0,n)), engineered=fit(train,encode,cols);
    for(const r of rows.filter(r=>r.fold===k)){
      const x=encode(r);
      r.base=base(x);r.score=engineered(x);
    }
    folds.push({fold:k,base:metrics(test,'base'),engineered:metrics(test)});
  }
  Object.assign(report[mission],{base:metrics(known,'base'),engineered:metrics(known),folds});
  console.log(mission,report[mission].base,report[mission].engineered);
}
fs.writeFileSync('study.json',JSON.stringify(report,null,2)+'\n');
fs.writeFileSync('catalog.js','const catalogs='+JSON.stringify(catalogs).replaceAll('<','\\u003c')+';');
