const $ = id => document.getElementById(id);
let mode = 'mnist', anchor = null;
let catalog = null;
const fmt = (x, d=6) => Number(x).toLocaleString(undefined,{maximumFractionDigits:d});
const safe = x => String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
async function api(path, data){
  const response = await fetch('/api/'+path,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
  const body = await response.json(); if(!response.ok) throw new Error(body.error||'Calculation failed'); return body;
}
function setMode(next){
  if(!catalog) return;
  mode=next; anchor=null; document.body.classList.toggle('single',mode==='sst2');
  for(const [id,task] of [['mnistTab','mnist'],['cifarTab','cifar10'],['sstTab','sst2']])
    $(id).classList.toggle('selected',mode===task);
  const preset=catalog?.tasks?.[mode];
  if(preset){
    $('n').value=preset.n;
    if(preset.batch) $('calibrationForm').elements.batch.value=preset.batch;
    if(preset.clip) $('calibrationForm').elements.clip.value=preset.clip;
    if(preset.steps) $('calibrationForm').elements.steps.value=preset.steps;
  }
  $('anchorLrLabel').textContent=mode==='cifar10'?'CIFAR anchor LR input':mode==='sst2'?'Pilot anchor LR input':'MNIST anchor LR input';
  $('transferForm').elements.anchor_lr.value=mode==='sst2'?'0.001':'0.0010147081752322146';
  $('transferForm').elements.optimizer.value=mode==='sst2'?'adam':'sgd';
  $('taskDescription').textContent=mode==='mnist'
    ?'Recreate the archived three-phase MNIST geometry with a new numerical budget certificate.'
    :mode==='cifar10'
      ?'CIFAR-10 ViT transfer: the verified three-phase MNIST geometry is recalibrated for 45,000 records. This certificate does not establish CIFAR accuracy.'
      :'SST-2 warm-up preset: a small language-model pilot. Recalibrate its noise for its own batch, clipping and step schedule.';
  $('calibrationOutput').className='empty'; $('calibrationOutput').textContent='Run calibration to see the task-specific privacy certificate.';
  $('transferOutput').className='empty'; $('transferOutput').textContent='Calibrate an anchor first. Then enter a larger privacy budget.';
}
$('mnistTab').onclick=()=>setMode('mnist'); $('cifarTab').onclick=()=>setMode('cifar10'); $('sstTab').onclick=()=>setMode('sst2');
fetch('/api/catalog').then(r=>{if(!r.ok)throw Error('Task catalog unavailable');return r.json()})
  .then(data=>{catalog=data;setMode(mode)})
  .catch(err=>showError('calibrationOutput',err));
function showError(id,e){$(id).className='error';$(id).textContent=e.message||String(e)}
function renderAnchor(a){
  const rows=a.phases.map((p,i)=>`<tr><td>${i+1}</td><td><strong>${fmt(p.B,0)}</strong></td><td>${fmt(p.T,0)}</td><td>${fmt(p.C,6)}</td><td>${fmt(p.theta,10)}</td><td>${fmt(p.raw_sum_noise_sd,4)}</td></tr>`).join('');
  const top=Math.max(...a.arms.map(x=>x.raw_sum_noise_sd));
  const bars=a.arms.map(x=>`<div class="noise-row"><span>${safe(x.name)}</span><div class="noise-track"><i style="width:${Math.max(1,100*x.raw_sum_noise_sd/top).toFixed(2)}%"></i></div><strong>${fmt(x.raw_sum_noise_sd,4)}</strong></div>`).join('');
  $('calibrationOutput').className='result-body';
  $('calibrationOutput').innerHTML=`<div class="cert"><span>${a.certificate.verified?'✓ INTERVAL VERIFIED':'NOT VERIFIED'} · ORDER ${a.order}</span><strong>ε ≤ ${fmt(a.certificate.epsilon_upper,9)}</strong></div>
    <div><strong>${safe(a.task_title)}</strong> · N = ${fmt(a.n,0)} · δ = ${safe(a.delta)} · ${a.mode==='sst2'?'one-phase warm-up':'noise recalibrated for this task'}.</div>
    <div class="result-table-scroll"><table class="result-table"><thead><tr><th>Phase</th><th>Batch</th><th>Steps</th><th>Clip C</th><th>θ</th><th>Sum noise SD</th></tr></thead><tbody>${rows}</tbody></table></div>
    <div class="noise-profile"><strong>Computed raw-sum noise scale</strong>${bars}<p>Arms use different update rules; these scales alone do not rank accuracy. Each certificate covers one ideal run.</p></div>
    <p class="micro">Evidence: calibration only · accountant SHA-256 ${safe(a.accountant_sha256.slice(0,12))}…</p>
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
  $('transferOutput').innerHTML=`<div class="cert"><span>✓ INTERVAL VERIFIED · ORDER ${a.order}</span><strong>ε ≤ ${fmt(a.certificate.epsilon_upper,9)}</strong></div><div>Frozen: C, steps, m = 3, k = 8, θ. Recompute normalized sign scale for the new batch.</div><div class="result-table-scroll"><table class="result-table"><thead><tr><th>Phase</th><th>Batch</th><th>C</th><th>θ</th><th>sG</th></tr></thead><tbody>${rows}</tbody></table></div><div class="assumptions">${lrs}<p class="micro">${safe(a.lr_provenance)} These are candidates, not observed accuracy or final selections.</p></div>`;
}
$('calibrationForm').onsubmit=async e=>{
  e.preventDefault(); const button=e.submitter||e.target.querySelector('button[type="submit"]');button.disabled=true;button.firstChild.textContent='Calibrating… ';
  const v=Object.fromEntries(new FormData(e.target).entries());v.mode=mode;
  try{anchor=await api('calibrate',v);renderAnchor(anchor)}catch(err){showError('calibrationOutput',err)}
  finally{button.disabled=false;button.firstChild.textContent='Run privacy calibration '}
};
document.querySelectorAll('[data-epsilon]').forEach(button=>button.onclick=()=>{
  $('calibrationForm').elements.epsilon.value=button.dataset.epsilon;
  $('calibrationForm').requestSubmit();
});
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
    let row = JSON.parse($('resultJson').value);
    const converted=row.schema==='plrvo-cifar-mnist-method-result-v1';
    if(converted) row=await api('normalize-cifar',row);
    const checked = await api('validate-result', row);
    checked.import_origin=converted?'recovered_cifar':'runner_json';
    imported.set(checked.run_id, checked);
    rawImported.set(checked.run_id, row);
    $('freshRows').innerHTML = [...imported.values()].map(r => `<tr><td><strong>${safe(r.run_id)}</strong></td><td>${safe(r.dataset)}</td><td>${safe(r.split)}</td><td>${fmt(r.accounted_epsilon_upper,6)}</td><td>${fmt(r.accuracy_percent,3)}%</td><td>${r.import_origin==='recovered_cifar'?'CIFAR · interval replayed':'Imported · schema checked'}</td></tr>`).join('');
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
