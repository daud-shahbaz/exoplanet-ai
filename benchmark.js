'use strict';
// Kepler catalog experiment. Runs unchanged in a browser or Node.
const features = ['period','depth','duration','prad','teq','insol','steff','slogg','srad','impact'];
const labels = ['FALSE POSITIVE','CONFIRMED','CANDIDATE'];
const sigmoid = x => 1 / (1 + Math.exp(-x));
const sum = a => a.reduce((s,x) => s+x,0);
const mean = a => sum(a)/a.length;
function parse(csv) {
  const lines = csv.trim().split(/\r?\n/).filter(l => l && !l.startsWith('#'));
  const header = lines.shift().split(',');
  const ids = new Set();
  return lines.map(line => {
    // The bundled snapshot contains no quoted fields.
    const cells = line.split(',');
    const get = key => cells[header.indexOf(key)];
    const id = get('kepoi_name'), star = Number(get('kepid'));
    const y = labels.indexOf(get('koi_disposition'));
    const x = features.map(f => get('koi_'+f)==='' ? null : Number(get('koi_'+f)));
    if (!/^K\d+\.\d+$/.test(id) || ids.has(id) || !Number.isSafeInteger(star) || !star || y<0 ||
        line.includes('"') || cells.length!==header.length || x.some(v=>v!==null && !Number.isFinite(v)))
      throw Error('Invalid or duplicate record: '+id);
    ids.add(id);
    return {id,star,y,x,fold:star%5};
  });
}

// Training quantiles give each feature at most 32 ordered bins.
// Missing measurements map to the training median.
function encoder(train) {
  const columns = train[0].x.map((_,j) => {
    const values = train.map(r=>r.x[j]).filter(v=>v!==null).sort((a,b)=>a-b);
    if (!values.length) throw Error('Empty feature');
    const q = k => values[Math.floor(values.length*k/32)];
    const cuts = Array.from({length:31},(_,i)=>q(i+1));
    return v => cuts.reduce((b,t)=>b+Number((v ?? q(16))>t),0);
  });
  return r => columns.map((fn,j)=>fn(r.x[j]));
}

// Logistic gradient boosting. Newton leaf updates with L2 penalty 2.
function fit(train, encode, columns) {
  const X = train.map(encode), y = train.map(r=>r.y);
  const prior = mean(y), bias = Math.log(prior/(1-prior));
  const logits = y.map(()=>bias), trees = [];
  for (let round=0; round<60; round++) {
    const p = logits.map(sigmoid);
    const g = p.map((v,i)=>y[i]-v), h = p.map(v=>v*(1-v));
    function grow(ids,depth) {
      let G=0,H=0;
      for (const i of ids) { G+=g[i]; H+=h[i]; }
      let best = G*G/(H+2), col=-1, cut;
      if (depth<3 && ids.length>=40) for (const j of columns) {
        const grad = new Float64Array(32), weight = new Float64Array(32);
        const count = new Int32Array(32);
        for (const i of ids) {
          const b=X[i][j];
          grad[b]+=g[i]; weight[b]+=h[i]; count[b]++;
        }
        let s=0,w=0,n=0;
        for (let b=0;b<31;b++) {
          s+=grad[b]; w+=weight[b]; n+=count[b];
          if (n<20 || ids.length-n<20) continue;
          const gain=s*s/(w+2)+(G-s)**2/(H-w+2);
          if (gain>best) { best=gain; col=j; cut=b; }
        }
      }
      if (col<0) {
        const update=0.12*G/(H+2);
        for (const i of ids) logits[i]+=update;
        return update;
      }
      const left=[],right=[];
      for (const i of ids) (X[i][col]<=cut ? left : right).push(i);
      return {col,cut,left:grow(left,depth+1),right:grow(right,depth+1)};
    }
    trees.push(grow(y.map((_,i)=>i),0));
  }
  return x => {
    let score=bias;
    for (let node of trees) {
      while (typeof node!=='number') node=x[node.col]<=node.cut ? node.left : node.right;
      score+=node;
    }
    return sigmoid(score);
  };
}

function metrics(rows,key='score',threshold=0.5) {
  const ranked=rows.slice().sort((a,b)=>a[key]-b[key]);
  let tp=0,fp=0,tn=0,fn=0,pairs=0,neg=0;
  for (let i=0;i<ranked.length;) {
    const v=ranked[i][key];
    let a=0,b=0;
    do { if (ranked[i++].y===1) a++; else b++; }
    while (i<ranked.length && ranked[i][key]===v);
    pairs+=a*(neg+b/2); neg+=b;
    if (v>=threshold) { tp+=a; fp+=b; } else { fn+=a; tn+=b; }
  }
  return {tp,fp,tn,fn,accuracy:(tp+tn)/rows.length,precision:tp/(tp+fp)||0,
    recall:tp/(tp+fn),auc:pairs/(neg*(tp+fn)),brier:mean(rows.map(r=>(r[key]-r.y)**2))};
}

function experiment(csv) {
  const rows=parse(csv), known=rows.filter(r=>r.y!==2), candidates=rows.filter(r=>r.y===2);
  const folds=[];
  for (let k=0;k<5;k++) {
    const train=known.filter(r=>r.fold!==k), test=known.filter(r=>r.fold===k);
    const encode=encoder(train);
    const full=fit(train,encode,features.map((_,j)=>j));
    const transit=fit(train,encode,[0,1,2,9]);
    const radius=fit(train,encode,[3]);
    for (const r of rows.filter(r=>r.fold===k)) {
      const x=encode(r);
      r.score=full(x); r.transit=transit(x); r.radius=radius(x);
    }
    folds.push({fold:k,train:train.length,test:test.length,...metrics(test)});
  }
  const summary={
    objects:rows.length, stars:new Set(rows.map(r=>r.star)).size,
    classes:Object.fromEntries(labels.map((l,i)=>[l,rows.filter(r=>r.y===i).length])),
    missing:Object.fromEntries(features.map((f,j)=>[f,rows.filter(r=>r.x[j]===null).length])),
    radius:metrics(known,'radius'),transit:metrics(known,'transit'),full:metrics(known),
    completeCases:metrics(known.filter(r=>!r.x.includes(null))),
    at80:metrics(known,'score',0.8),
    strict:metrics(known,'score',0.9),folds,
    candidateAbove90:candidates.filter(r=>r.score>=0.9).length
  };
  return {rows,known,candidates,summary};
}

if (typeof module !== 'undefined') {
  module.exports={parse,metrics,experiment,encoder,fit};
  if (require.main===module) {
    const fs=require('node:fs');
    const csv=fs.readFileSync(__dirname+'/Dataset/cumulative_2025.10.04_01.30.34.csv','utf8');
    const {summary,rows}=experiment(csv);
    const json=JSON.stringify(summary,null,2)+'\n';
    if (process.argv.includes('--check')) {
      const assert=require('node:assert/strict');
      const expected=require('./benchmark.json');
      const rounded = obj => JSON.stringify(obj,(_,v)=>typeof v==='number'?+v.toFixed(10):v);
      assert.equal(rounded(summary),rounded(expected));
      assert.equal(metrics([{y:1,score:0.3},{y:0,score:0.3}]).auc,0.5);
      assert.equal(metrics([{y:1,score:1},{y:0,score:0}]).auc,1);
      const groups=new Map();
      for (const r of rows) {
        assert.ok(r.score>=0 && r.score<=1);
        if (groups.has(r.star)) assert.equal(groups.get(r.star),r.fold);
        groups.set(r.star,r.fold);
      }
      console.log('Benchmark, ranking and host checks passed');
    } else {
      console.log(json);
      if (process.argv.includes('--export')) {
        const data=rows.map(r=>[r.id,r.star,labels[r.y],r.fold,r.radius,r.transit,r.score].join(','));
        fs.writeFileSync('kepler-scores.csv',['koi,kepid,label,fold,radius_score,transit_score,full_score',...data].join('\n')+'\n');
      }
    }
  }
}

