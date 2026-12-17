const $ = id => document.getElementById(id);
let mode = 'mnist', anchor = null;
const fmt = (x, d=6) => Number(x).toLocaleString(undefined,{maximumFractionDigits:d});
const safe = x => String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
async function api(path, data){
  const response = await fetch('/api/'+path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
  const body = await response.json(); if(!response.ok) throw new Error(body.error||'Calculation failed'); return body;
}
function setMode(next){
  mode=next; anchor=null; document.body.classList.toggle('sst',mode==='sst2');
  $('mnistTab').classList.toggle('selected',mode==='mnist'); $('sstTab').classList.toggle('selected',mode==='sst2');
  $('n').value=mode==='mnist'?'55000':'67349';
  $('taskDescription').textContent=mode==='mnist'
    ?'Recreate the three-phase MNIST privacy calibration from the archived numerical template.'
    :'Set a small SST-2 warm-up budget. Batch, clipping and steps are task-specific; do not reuse MNIST’s numerical noise.';
  $('calibrationOutput').className='empty'; $('calibrationOutput').textContent='Run calibration to see the task-specific privacy certificate.';
  $('transferOutput').className='empty'; $('transferOutput').textContent='Calibrate an anchor first. Then enter a larger privacy budget.';
}
$('mnistTab').onclick=()=>setMode('mnist'); $('sstTab').onclick=()=>setMode('sst2');
function showError(id,e){$(id).className='error';$(id).textContent=e.message||String(e)}
function renderAnchor(a){
  const rows=a.phases.map((p,i)=>`<tr><td>${i+1}</td><td><strong>${fmt(p.B,0)}</strong></td><td>${fmt(p.T,0)}</td><td>${fmt(p.C,6)}</td><td>${fmt(p.theta,10)}</td><td>${fmt(p.raw_sum_noise_sd,4)}</td></tr>`).join('');
  $('calibrationOutput').className='result-body';
  $('calibrationOutput').innerHTML=`<div class="cert"><span>${a.certificate.verified?'✓ INTERVAL VERIFIED':'NOT VERIFIED'} · ORDER ${a.order}</span><strong>ε ≤ ${fmt(a.certificate.epsilon_upper,9)}</strong></div>
    <div>For <strong>N = ${fmt(a.n,0)}</strong>, δ = ${safe(a.delta)}. The bound applies to one ideal continuous run.</div>
    <table class="result-table"><thead><tr><th>Phase</th><th>Batch</th><th>Steps</th><th>Clip C</th><th>θ</th><th>Sum noise SD</th></tr></thead><tbody>${rows}</tbody></table>
    <details class="assumptions"><summary>Privacy accounting assumptions</summary><ul>${a.assumptions.map(s=>`<li>${safe(s)}</li>`).join('')}</ul></details>`;
}
function renderTransfer(a){
  if(a.status!=='calibrated'){
    $('transferOutput').className='result-body';
    $('transferOutput').innerHTML=`<div class="cert"><span>PATH ENDPOINT</span><strong>No matched point</strong></div><p>The fixed-noise proportional batch path reaches a privacy bound below this target before its allowed endpoint. This is a search-policy limit, not a universal privacy limit.</p>`;
    return;
  }
  const rows=a.phases.map((p,i)=>`<tr><td>${i+1}</td><td><strong>${fmt(p.B,0)}</strong></td><td>${fmt(p.C,5)}</td><td>${fmt(p.theta,10)}</td><td>${fmt(p.sG,6)}</td></tr>`).join('');
  const lrs=a.phases.map((p,i)=>`<div><strong>Phase ${i+1} LR candidates:</strong> ${p.lr_candidates.map(r=>`${fmt(r.multiplier,2)}× → ${fmt(r.lr,9)}`).join(' · ')}</div>`).join('');
  $('transferOutput').className='result-body';
  $('transferOutput').innerHTML=`<div class="cert"><span>✓ INTERVAL VERIFIED · ORDER ${a.order}</span><strong>ε ≤ ${fmt(a.certificate.epsilon_upper,9)}</strong></div><div>Frozen: C, steps, m = 3, k = 8, θ. Recompute normalized sign scale for the new batch.</div><table class="result-table"><thead><tr><th>Phase</th><th>Batch</th><th>C</th><th>θ</th><th>sG</th></tr></thead><tbody>${rows}</tbody></table><div class="assumptions">${lrs}<p class="micro">These are candidates for validation, not observed accuracy or final selections.</p></div>`;
}
$('calibrationForm').onsubmit=async e=>{
  e.preventDefault(); const button=e.submitter;button.disabled=true;button.firstChild.textContent='Calibrating… ';
  const v=Object.fromEntries(new FormData(e.target).entries());v.mode=mode;
  try{anchor=await api('calibrate',v);renderAnchor(anchor)}catch(err){showError('calibrationOutput',err)}
  finally{button.disabled=false;button.firstChild.textContent='Run privacy calibration '}
};
$('transferForm').onsubmit=async e=>{
  e.preventDefault();if(!anchor){showError('transferOutput',new Error('Calibrate an anchor first'));return}
  const button=e.submitter;button.disabled=true;button.firstChild.textContent='Calculating… ';
  try{renderTransfer(await api('transfer',{...Object.fromEntries(new FormData(e.target).entries()),anchor_id:anchor.anchor_id}))}
  catch(err){showError('transferOutput',err)}finally{button.disabled=false;button.firstChild.textContent='Calculate transfer '}
};
function renderHistory(data){
  const rows=data.rows;
  $('historyRows').innerHTML=rows.map(r=>`<tr><td><strong>${fmt(r.epsilon,2)}</strong></td><td>${fmt(r.plrvo,3)}%</td><td>${r.gaussian==null?'—':fmt(r.gaussian,3)+'%'}</td><td class="${r.gaussian==null?'':r.plrvo>=r.gaussian?'gain':'loss'}">${r.gaussian==null?'—':(r.plrvo>=r.gaussian?'+':'')+fmt(r.plrvo-r.gaussian,3)+' pp'}</td><td>Historical report</td></tr>`).join('');
  $('historySource').textContent=data.source+' No archived test runs were executed by this dashboard.';
  const w=900,h=240,left=43,right=18,top=10,bottom=28,minY=84,maxY=100;
  const x=e=>left+(Math.log(e)-Math.log(.05))/(Math.log(2)-Math.log(.05))*(w-left-right);
  const y=v=>top+(maxY-v)/(maxY-minY)*(h-top-bottom);
  const path=(key)=>rows.filter(r=>r[key]!=null).map((r,i)=>`${i?'L':'M'}${x(r.epsilon).toFixed(1)},${y(r[key]).toFixed(1)}`).join(' ');
  let svg=`<svg viewBox="0 0 ${w} ${h}" preserveAspectRatio="none" aria-hidden="true">`;
  for(const tick of [85,90,95,100])svg+=`<line class="grid" x1="${left}" x2="${w-right}" y1="${y(tick)}" y2="${y(tick)}"/><text class="axis" x="3" y="${y(tick)+3}">${tick}%</text>`;
  for(const tick of [.05,.1,.2,.5,1,2])svg+=`<text class="axis" text-anchor="middle" x="${x(tick)}" y="${h-5}">${tick}</text>`;
  svg+=`<path class="line-b" d="${path('gaussian')}"/><path class="line-a" d="${path('plrvo')}"/>`;
  for(const r of rows){for(const [key,klass] of [['plrvo','dot-a'],['gaussian','dot-b']])if(r[key]!=null)svg+=`<circle class="${klass}" cx="${x(r.epsilon)}" cy="${y(r[key])}" r="4.4"><title>Historical ${key==='plrvo'?'PLRV-O':'Gaussian'}: ε ${r.epsilon}, ${r[key]}%</title></circle>`}
  $('chart').innerHTML=svg+'</svg>';
}
fetch('/api/bootstrap').then(r=>r.json()).then(renderHistory).catch(e=>showError('chart',e));
const imported = new Map();
const rawImported = new Map();
$('resultForm').onsubmit = async e => {
  e.preventDefault();
  try {
    const row = JSON.parse($('resultJson').value);
    const checked = await api('validate-result', row);
    imported.set(checked.run_id, checked);
    rawImported.set(checked.run_id, row);
    $('freshRows').innerHTML = [...imported.values()].map(r => `<tr><td><strong>${safe(r.run_id)}</strong></td><td>${safe(r.dataset)}</td><td>${safe(r.split)}</td><td>${fmt(r.accounted_epsilon_upper,6)}</td><td>${fmt(r.accuracy_percent,3)}%</td><td>Imported · schema checked</td></tr>`).join('');
    $('resultMessage').textContent = `${imported.size} imported run(s). Execution provenance has not been independently verified.`;
    $('resultJson').value = '';
  } catch (err) {
    $('resultMessage').textContent = 'Import rejected: ' + (err.message || String(err));
  }
};
$('selectValidation').onclick = async () => {
  const arm = $('selectArm').value;
  const rows = [...rawImported.values()].filter(r => r.mechanism === arm && r.split === 'validation');
  try {
    const selected = await api('select', {rows});
    $('selectionOutput').textContent = `Selected ${arm} LR ${fmt(selected.selected_lr,9)} from ${selected.run_ids.length} validation runs (mean ${fmt(selected.mean_validation_accuracy,3)}%). ${selected.privacy_scope}`;
  } catch (err) {
    $('selectionOutput').textContent = 'Selection unavailable: ' + (err.message || String(err));
  }
};
