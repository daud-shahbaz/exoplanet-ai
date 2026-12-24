'use strict';
const $=s=>document.querySelector(s);
const names=['False positive','Confirmed','Candidate','Refuted'];
const colors=['#9ba9c2','#1677db','#0ab49a','#e37455'];
const pages=['Atlas','Catalog','Models','About'];
const paths=['M3 3v18h18M8 14l4-5 4 3 5-8','M3 4h18v16H3zM3 10h18M10 10v10','M3 18V8m6 10V4m6 14v-7m6 7V6','M22 12a10 10 0 1 1-20 0a10 10 0 1 1 20 0M12 11v6M12 7v.5'];
const fmt=v=>v==null?'—':v.toLocaleString('en-US',{maximumFractionDigits:4});
const pct=v=>(100*v).toFixed(2)+'%';
const esc=v=>String(v).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;');
const dot=y=>'<i style="background:'+colors[y]+'"></i>'+names[y];
const line=(a,b)=>'<div class="flex line"><span>'+a+'</span><b>'+b+'</b></div>';
let mission='Kepler',page=0,rows,selected,filtered,offset=0,threshold=50,points=[];
const search=$('input'),filter=$('#filter'),canvas=$('canvas');
const scored=()=>mission!=='K2';
const art=`<svg viewBox="0 0 340 184" aria-hidden="true">
<defs><radialGradient id="ocean" cx=".25" cy=".17" r=".87"><stop stop-color="#c1ffeb"/><stop offset=".5" stop-color="#35c7bc"/><stop offset="1" stop-color="#174890"/></radialGradient>
<clipPath id="sphere"><circle cx="170" cy="92" r="69"/></clipPath></defs>
<g transform="rotate(-21 170 92)">
<ellipse cx="170" cy="92" rx="156" ry="32" fill="none" stroke="#509ac1" opacity=".6"/>
<circle cx="170" cy="92" r="69" fill="url(#ocean)"/>
<g clip-path="url(#sphere)" fill="none" stroke="#fff" opacity=".16">
<path d="M80 38Q126 78 240 47M90 65Q162 110 260 60M85 113Q170 160 254 110" stroke-width="11"/>
<path d="M90 86Q170 128 250 83M100 130Q170 170 235 126" stroke-width="4"/></g>
<path d="M48 92a122 24 0 0 0 244 0" fill="none" stroke="#fff" stroke-width="7"/>
<circle class="moon" cx="50" cy="112" r="8" fill="#2fa9cf"/></g>
<path d="M47 22v22m-11-11h22m218 96v16m-8-8h16" stroke="#389bb1" stroke-width="2"/></svg>`;
function details(){
  const r=selected,x=r.x;
  $('#right').innerHTML='<div class="card"><div class="flex"><b>'+mission+'</b><span>'+dot(r.y)+'</span></div>'+art+
    '<h2>'+esc(r.id)+'</h2><p>Host · '+esc(r.star)+'</p></div><div class="block"><h2>Measurements</h2>'+
    line('Period',fmt(x[0])+' d')+line('Planet radius',fmt(x[3])+' R⊕')+line('Stellar radius',fmt(x[8])+' R☉')+
    line('Stellar temperature',fmt(x[6])+' K')+(scored()?line('Depth',fmt(x[1])+' ppm')+line('Duration',fmt(x[2])+' h')+
    line('Baseline tree score',r.base.toFixed(3))+line('Tree score',r.score.toFixed(3)):'')+
    (r.status?line('Archive status',esc(r.status)):'')+'</div><p class="block">'+
    (scored()?'Scores rank signals by similarity to known planets. They are uncalibrated.':'Only default records are shown. Sparse radius data limits classification.')+
    '</p><small>October 2025 · Illustration</small>';
}
function chart(){
  if(page!==0)return;
  const w=canvas.clientWidth,h=canvas.clientHeight,d=devicePixelRatio;
  canvas.width=w*d;canvas.height=h*d;
  const c=canvas.getContext('2d');c.scale(d,d);
  const X=v=>51+(Math.log10(v)+1)*(w-80)/5,Y=v=>h-52-(Math.log10(v)+1)*(h-83)/4;
  c.font='12px "DM Sans", sans-serif';c.fillStyle='#546979';c.strokeStyle='#e6edf1';
  c.fillText('Radius (R⊕)',8,16);
  for(let i=-1;i<=4;i++){
    const v=10**i,x=X(v),y=Y(v);
    c.beginPath();c.moveTo(x,31);c.lineTo(x,h-52);
    c.textAlign='center';c.fillText(fmt(v),x,h-31);
    if(i<4){c.moveTo(51,y);c.lineTo(w-29,y);c.textAlign='right';c.fillText(fmt(v),42,y+4)}
    c.stroke();
  }
  c.textAlign='center';c.fillText('Orbital period (days)',w/2,h-7);
  points=[];
  for(const r of filtered.slice().reverse()){
    const x=X(r.x[0]),y=Y(r.x[3]);
    if(!(x>=51&&x<=w-29&&y>=31&&y<=h-52))continue;
    points.push({x,y,r});c.fillStyle=colors[r.y]+(filtered.length>2500?'80':'bf');
    c.beginPath();c.arc(x,y,filtered.length>2500?1.8:2.6,0,7);c.fill();
  }
  const p=points.find(o=>o.r===selected);
  if(p){c.beginPath();c.arc(p.x,p.y,6,0,7);c.strokeStyle='#11202e';c.lineWidth=2;c.stroke()}
  $('#coverage').textContent=fmt(points.length)+' plotted · '+fmt(filtered.length-points.length)+' missing or outside axes';
}
function nearest(e){
  let best=10,p;
  for(const o of points){const d=Math.hypot(o.x-e.offsetX,o.y-e.offsetY);if(d<best){p=o.r;best=d}}
  return p;
}
canvas.onmousemove=e=>{
  const r=nearest(e),tip=$('#tip');tip.hidden=!r;
  if(r){tip.textContent=r.id+' · '+fmt(r.x[0])+' d · '+fmt(r.x[3])+' R⊕';
    tip.style.left=Math.max(0,Math.min(innerWidth-285,e.clientX+10))+'px';tip.style.top=e.clientY-45+'px'}
};
canvas.onmouseleave=()=>$('#tip').hidden=true;
canvas.onclick=e=>{const r=nearest(e);if(r)choose(r)};
window.addEventListener('resize',chart);
function choose(r){
  selected=r;details();chart();table();
  if(innerWidth<=730)$('#right').scrollIntoView({behavior:'smooth'});
}
function table(){
  const end=Math.min(offset+12,filtered.length);
  $('thead').innerHTML='<tr><th>Object</th><th>Status</th><th>Days</th><th>R⊕</th>'+(scored()?'<th>Tree score</th>':'')+'</tr>';
  $('tbody').innerHTML=filtered.slice(offset,end).map((r,i)=>'<tr data-id="'+i+'" class="'+(r===selected?'chosen':'')+'"><td><button class="link">'+esc(r.id)+'</button></td><td>'+dot(r.y)+'</td><td>'+fmt(r.x[0])+'</td><td>'+fmt(r.x[3])+'</td>'+(scored()?'<td>'+r.score.toFixed(3)+'</td>':'')+'</tr>').join('');
  $('#count').textContent=filtered.length?(offset+1)+'–'+end+' of '+fmt(filtered.length):'No matching objects';
  $('#prev').disabled=!offset;$('#next').disabled=end>=filtered.length;
}
$('tbody').onclick=e=>{const tr=e.target.closest('tr');if(tr)choose(filtered[offset+Number(tr.dataset.id)])};
$('#prev').onclick=()=>{offset-=12;table()};
$('#next').onclick=()=>{offset+=12;table()};
function apply(){
  const q=search.value.trim().toLowerCase(),v=filter.value;
  filtered=rows.filter(r=>(r.id+' '+r.star).toLowerCase().includes(q)&&
    (v==='all'||v===String(r.y)||(v==='fp'&&r.y===0&&r.score>=threshold/100)||(v==='fn'&&r.y===1&&r.score<threshold/100)));
  offset=0;selected=filtered[0];
  if(selected)details();else $('#right').innerHTML='<p>No object selected</p>';
  chart();table();
}
search.oninput=filter.onchange=apply;
$('#export').onclick=()=>{
  const quote=v=>'"'+String(v??'').replaceAll('"','""')+'"';
  const csv=['object,host,status,period_days,radius_earth,baseline,engineered',...filtered.map(r=>[r.id,r.star,r.status||names[r.y],r.x[0],r.x[3],r.base,r.score].map(quote).join(','))];
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([csv.join('\n')],{type:'text/csv'}));
  a.download=mission+'-selection.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1500);
};
function neuralTable(){
  const report=neural[mission];
  const title={'DNN raw':'DNN baseline',DNN:'DNN',CNN:'1D CNN',LSTM:'LSTM','Neural mean':'Neural mean',Trees:'Boosted trees',Hybrid:'Hybrid'};
  const body=Object.entries(report.models).map(([key,m])=>'<tr><td>'+title[key]+'</td><td>'+pct(m.accuracy)+'</td><td>'+m.auc.toFixed(4)+'</td><td>'+pct(m.precision)+'</td><td>'+pct(m.recall)+'</td></tr>').join('');
  return '<h2 class="block">PyTorch benchmarks</h2><p>'+fmt(report.resolved)+' resolved objects · Five host folds · Fixed cutoff 0.50</p>'+
    '<div class="scroll"><table><thead><tr><th>Model</th><th>Accuracy</th><th>ROC-AUC</th><th>Precision</th><th>Recall</th></tr></thead><tbody>'+body+'</tbody></table></div>'+
    '<p class="block">Always choosing the larger class gives '+pct(report.majority)+' accuracy. The baseline DNN uses catalog inputs alone. The other networks include derived features. Neural mean averages the three enhanced networks.'+
    (scored()?' Hybrid averages that score with boosted trees.':'')+'</p>'+
    '<p class="block">The CNN and LSTM process catalog columns in a fixed order. These inputs contain no light curves.</p>';
}
function compare(){
  if(!scored()){
    $('#models').innerHTML=neuralTable()+'<h2 class="block">K2 data coverage</h2><p>Of 4,004 published rows, 1,806 are default records. A measured radius is much more common for confirmed planets. We exclude planet radius and use only complete orbital period, stellar temperature and stellar radius records. We derive relative stellar luminosity and period to the power 2/3 divided by stellar radius. The results apply only to this subset.</p>';
    $('#right').innerHTML='<h2>Radius available</h2>'+names.map((name,i)=>{const a=rows.filter(r=>r.y===i);return line(name,a.filter(r=>r.x[3]!=null).length+' / '+a.length)}).join('');return;
  }
  const known=rows.filter(r=>r.y<2);
  $('#models').innerHTML=neuralTable()+'<h2 class="block">Boosted tree features</h2><p>'+fmt(known.length)+' resolved objects · Five folds grouped by host</p><div id="results"></div><h2 class="block">Four derived features</h2>'+
    line('Transit duty cycle','Duration / (24 × period)')+line('Normalized duration','Duration / ∛period')+
    line('Radius ratio','Rₚ / (109.1 × R★)')+line('Depth consistency','Depth in ppm / (10⁶ × ratio²)')+
    '<p class="block">Both runs use the same 60 boosted trees per fit. Each star appears in one test fold. Median fills and bin boundaries come from training stars only.</p><p class="block">The archive may derive radius and depth from the same fit. Consistency can reflect catalog processing. Results apply to this snapshot.</p>';
  $('#right').innerHTML='<div class="card"><div class="flex"><b>Tree threshold</b><output></output></div><input type="range" min="1" max="99" aria-label="Review threshold" value="'+threshold+'"><div id="trade"></div></div><p class="block">This slider changes the tree comparison below. PyTorch benchmarks stay at 0.50.</p>';
  const update=()=>{
    const t=threshold/100,b=metrics(known,'base',t),m=metrics(known,'score',t);
    $('output').textContent=t.toFixed(2);
    $('#results').innerHTML='<div class="scroll"><table><thead><tr><th>Metric</th><th>Baseline</th><th>Engineered</th></tr></thead><tbody>'+
    ['accuracy','precision','recall','auc','brier','fp','fn'].map((k,i)=>{
      const f=r=>i<3?(k==='precision'&&!r.tp&&!r.fp?'—':pct(r[k])):i<5?r[k].toFixed(4):r[k];
      return '<tr><td>'+['Accuracy','Precision','Recall','ROC-AUC','Brier loss','False alarms','Missed planets'][i]+'</td><td>'+f(b)+'</td><td>'+f(m)+'</td></tr>';
    }).join('')+'</tbody></table></div>';
    $('#trade').innerHTML=line('Recovered',fmt(m.tp))+line('False alarms',fmt(m.fp))+line('Missed planets',fmt(m.fn))+line('Candidates above cutoff',fmt(rows.filter(r=>r.y===2&&r.score>=t).length));
  };
  $('#right input').oninput=e=>{threshold=+e.target.value;update()};update();
}
function render(){
  document.title=pages[page]+' | Exoplanet AI';
  $('nav').innerHTML=pages.map((s,i)=>'<button class="'+(page===i?'active':'')+'"><svg width="19" height="19" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.65" fill="none" stroke-linecap="round"><path d="'+paths[i]+'"/></svg>'+s+'</button>').join('');
  document.querySelectorAll('nav button').forEach((b,i)=>b.onclick=()=>{location.hash=pages[i].toLowerCase()});
  $('#workspace').hidden=page===3;
  $('#about').hidden=page!==3;
  document.querySelectorAll('nav button').forEach((b,i)=>b.setAttribute('aria-pressed',i===page));
  if(page===3)return;
  $('h1').textContent=['Exoplanet atlas','Object catalog','Model comparison'][page];
  $('.tabs').innerHTML=Object.keys(catalogs).map(m=>'<button class="'+(mission===m?'active':'')+'">'+m+'</button>').join('')+'<small>'+fmt(catalogs[mission].length)+' objects</small>';
  document.querySelectorAll('.tabs button').forEach(b=>b.onclick=()=>{mission=b.textContent;render()});
  document.querySelectorAll('nav button,.tabs button').forEach(b=>b.setAttribute('aria-pressed',b.classList.contains('active')));
  rows=catalogs[mission].slice().sort((a,b)=>(b.y===3?-1:b.y)-(a.y===3?-1:a.y)||(b.score??0)-(a.score??0));
  $('#plot').hidden=page!==0;$('#catalog').hidden=page===2;$('#models').hidden=page!==2;
  if(page===2){compare();return}
  search.value='';
  const keys=scored()?[1,2,0]:[1,2,0,3];
  $('.legend').innerHTML=keys.map(y=>'<span>'+dot(y)+' · '+fmt(rows.filter(r=>r.y===y).length)+'</span>').join('');
  filter.innerHTML='<option value="all">All objects</option>'+keys.map(y=>'<option value="'+y+'">'+names[y]+'</option>').join('')+(scored()?'<option value="fp">False alarms ≥ '+threshold/100+'</option><option value="fn">Missed planets &lt; '+threshold/100+'</option>':'');
  apply();
}
function route(){
  const slug=location.hash.slice(1);
  page=slug==='sources'?3:Math.max(0,pages.findIndex(name=>name.toLowerCase()===slug));
  render();
  if(slug==='sources')$('#sources').scrollIntoView();
  else window.scrollTo(0,0);
}
if(typeof catalogs==='undefined')$('#workspace').innerHTML='<h2>Build the catalog first</h2><p>Run python build.py from the repository, then reopen index.html.</p>';else {
  window.addEventListener('hashchange',route);
  route();
}


if(typeof catalogs!=='undefined')document.fonts.ready.then(chart);
