const $ = id => document.getElementById(id)
const paths = {
  panel:'M5 3h14q2 0 2 2v14q0 2-2 2H5q-2 0-2-2V5q0-2 2-2ZM9 3v18',
  library:'M4 4v16M8 4v16m4-16v16m3-15 5 14', plus:'M12 4v16M4 12h16',
  up:'M12 20V4m-7 7 7-7 7 7', right:'m9 6 6 6-6 6', down:'m6 9 6 6 6-6',
  x:'m6 6 12 12M18 6 6 18', trash:'M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15m-9 4v7m4-7v7',
  arrow:'M5 19 19 5M6 5h13v13',
  database:'M3 6a9 3 0 1 0 18 0 9 3 0 1 0-18 0v12a9 3 0 0 0 18 0V6M3 12a9 3 0 0 0 18 0',
  sliders:'M3 7h3m5 0h10M3 17h10m5 0h3M6 7a2.5 2.5 0 1 0 5 0 2.5 2.5 0 1 0-5 0m7 10a2.5 2.5 0 1 0 5 0 2.5 2.5 0 1 0-5 0',
  layers:'M2 7 12 2 22 7 12 12ZM2 12l10 5 10-5M2 17l10 5 10-5',
  help:'M2 12a10 10 0 1 0 20 0 10 10 0 1 0-20 0M9 9a3 3 0 1 1 4.5 2.6Q12 12 12 14M12 17h.01',
  settings:'M10 2h4l.7 2.5 2.3 1.3 2.4-.6 2 3.5-1.8 1.8v3l1.8 1.8-2 3.5-2.4-.6-2.3 1.3L14 22h-4l-.7-2.5L7 18.2l-2.4.6-2-3.5 1.8-1.8v-3L2.6 8.7l2-3.5 2.4.6 2.3-1.3ZM8.5 12a3.5 3.5 0 1 0 7 0 3.5 3.5 0 1 0-7 0',
  chat:'M21 12a9 9 0 0 1-13 8l-5 1 1-5A9 9 0 1 1 21 12Z',
  store:'M4 10v11h16V10M3 7l2-4h14l2 4q0 6-6 2-3 4-6 0-6 4-6-2ZM9 21v-7h6v7',
  box:'M12 2 3 7v10l9 5 9-5V7ZM3 7l9 5 9-5m-9 5v10M7.5 4.5l9 5',
  shield:'M12 2 3 6q0 13 9 16 9-3 9-16ZM8 12l3 3 5-6'
}
const icon = name => `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${paths[name]}"/></svg>`
document.querySelectorAll('[data-icon]').forEach(el=>el.insertAdjacentHTML('afterbegin',icon(el.dataset.icon)))
const esc = value => String(value).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
const prompts = [
  ['store','Which brands are part of Restaurant Brands International?'],
  ['box','How much progress has McDonald’s made on its Primary Guest Packaging goal?'],
  ['shield','How does McDonald’s ensure food safety?']
]
let info, busy = false, recent = JSON.parse(localStorage.quariHistory || '[]')
let k = Number(localStorage.quariK || 5), generate = localStorage.quariGen !== 'false'
const small = matchMedia('(max-width:900px)')
const dialog = $('dialog')
function menu(open){
  document.body.classList.toggle('open',open && small.matches)
  document.body.classList.toggle('fold',!open && !small.matches)
  $('shade').hidden = !open || !small.matches
}
$('expand').onclick=()=>menu(true)
$('shade').onclick=$('collapse').onclick=()=>menu(false)
small.onchange=()=>menu(!small.matches)
const hideMenu=()=>{ if(small.matches) menu(false) }
function modal(title,html,wide=false){
  hideMenu()
  dialog.classList.toggle('wide',wide)
  $('dialogTitle').textContent=title
  $('body').innerHTML=html
  if(!dialog.open) dialog.showModal()
  dialog.scrollTop=0
}
$('close').onclick=()=>dialog.close()
dialog.onclick=e=>{if(e.target===dialog && !dialog.matches(':hover')) dialog.close()}
function notice(msg='',err=false){
  $('notice').textContent=msg
  $('notice').classList.toggle('error',err)
}
function working(state){
  busy=state
  for(const id of ['send','upload','new','scope','mode','question']) $(id).disabled=state
}
async function api(path,body){
  const r=await fetch('/api/'+path,body ? {method:'POST',headers:body instanceof FormData ? {'X-Quari':'1'} :
    {'Content-Type':'application/json','X-Quari':'1'},body:body instanceof FormData?body:JSON.stringify(body)} : {})
  if(!r.ok){
    const detail=(await r.json().catch(()=>({}))).detail
    throw Error(typeof detail==='string'?detail:'Unable to process the request. Please try again.')
  }
  return r.json()
}
function labels(){
  $('scopeName').textContent=$('scope').selectedOptions[0]?.textContent || 'Empty library'
  $('modeName').textContent=$('mode').value.toUpperCase()
  $('ideas').hidden=!info?.pages.some(p=>p.source) || !['all','sample'].includes($('scope').value) || !$('results').hidden
}
$('scope').onchange=$('mode').onchange=labels
async function refresh(scope){
  const initial=!info
  info=await api('info')
  $('retriever').textContent=info.retriever
  $('hostName').textContent=info.host
  document.querySelector('.dot').classList.add('connected')
  const select=$('scope')
  const prev=scope || select.value
  select.replaceChildren(new Option('All documents','all'))
  if(info.pages.some(p=>p.source)) select.add(new Option('ViDoRe v2','sample'))
  const docs=new Map(info.pages.filter(p=>p.doc).map(p=>[p.doc,p.file]))
  if(docs.size) select.add(new Option('My uploads','uploads'))
  docs.forEach((name,id)=>select.add(new Option(name,id)))
  select.value=[...select.options].some(o=>o.value===prev)?prev:'all'
  $('mode').options[1].disabled=!info.qt
  $('mode').options[1].textContent=info.qt?'QT · Rerank':'QT · Checkpoint required'
  if(initial || !info.qt) $('mode').value=info.qt?'qt':'m0'
  labels()
}
function showHistory(){
  $('clear').hidden=!recent.length
  $('history').innerHTML=recent.map(q=>`<button class="history">${icon('chat')}<span>${esc(q.question)}</span></button>`).join('') ||
    '<p class="empty">No questions yet</p>'
  document.querySelectorAll('.history').forEach((el,i)=>el.onclick=()=>{
    if(busy)return
    hideMenu()
    const item=recent[i]
    $('scope').value=item.scope
    if(!$('scope').value) $('scope').value='all'
    $('mode').value=info.qt?item.mode:'m0'
    $('question').value=item.question
    home(false)
  })
}
$('clear').onclick=()=>{recent=[];localStorage.removeItem('quariHistory');showHistory()}
function home(clear=true){
  hideMenu()
  $('results').hidden=true
  document.body.classList.remove('showing')
  $('home').hidden=false
  if(clear) $('question').value=''
  notice()
  labels()
  $('question').focus()
  scrollTo(0,0)
}
$('new').onclick=()=>home()
function showPage(pages,i){
  const p=pages[i]
  modal(p.file+' · Page '+p.page,`<div class="viewer"><img src="/api/page/${p.id}" alt="Page ${p.page}"></div>
  <div class="row pager"><button id="prev">← Previous</button><small>${i+1} / ${pages.length}</small><button id="next">Next →</button></div>`,true)
  $('prev').disabled=i===0
  $('next').disabled=i===pages.length-1
  $('prev').onclick=()=>showPage(pages,i-1)
  $('next').onclick=()=>showPage(pages,i+1)
  document.querySelector('.viewer img').onclick=e=>e.target.classList.toggle('zoom')
}
function cards(id,pages,mode){
  $(id).innerHTML=pages.map((p,i)=>{
    const delta=p.rank_m0-p.rank_qt
    const diff=mode==='qt'? `<span class="${delta>0?'rise':delta<0?'fall':''}">M0 #${p.rank_m0} ${delta>0?'↑'+delta:delta<0?'↓'+(-delta):'–'}</span>`:''
    return `<button class="page"><img alt="" loading="lazy" src="/api/page/${p.id}?thumb=true"><strong>${mode?'['+(i+1)+'] ':''}${esc(p.file)}</strong>
      <span class="meta">Page ${p.page}</span>${mode?`<span class="rank">${mode.toUpperCase()} ${p[mode].toFixed(4)} ${diff}</span>`:''}</button>`
  }).join('')
  ;[...$(id).children].forEach((el,i)=>el.onclick=()=>showPage(pages,i))
}
$('library').onclick=()=>{
  modal('Document library · '+info.pages.length+(info.pages.length===1?' page':' pages'),'<button class="primary" id="add">Upload a PDF or image</button><div class="pages" id="pages"></div>',true)
  cards('pages',info.pages)
  $('add').onclick=()=>{dialog.close();$('upload').click()}
}
$('upload').onclick=()=>$('file').click()
$('file').onchange=async()=>{
  const file=$('file').files[0]
  if(!file || busy) return
  $('file').value=''
  if(file.size>20*1024*1024) return notice('File exceeds 20 MB.',true)
  const form=new FormData()
  form.append('file',file)
  working(true)
  notice('Indexing '+file.name+'…')
  try{
    const r=await api('index',form)
    await refresh(r.doc)
    home(false)
    notice('Selected '+file.name+' · '+r.pages+(r.pages===1?' page.':' pages.'))
  }catch(e){notice(e.message,true)}
  finally{working(false)}
}
function results(query,r){
  $('home').hidden=$('ideas').hidden=true
  $('results').hidden=false
  document.body.classList.add('showing')
  const text=esc(r.answer || r.error || (info.generator?'Retrieval only. Turn on answer generation in Settings.':'Retrieval only. Connect vLLM to generate answers from these pages.'))
  const answer=text.replace(/\[([12])\]/g,(s,n)=>r.hits[n-1]?`<button class="cite" data-index="${n-1}">${s}</button>`:s)
  $('results').innerHTML=`<h1>${esc(query.question)}</h1>${r.answer?'<h2>Answer</h2>':''}<p>${answer}</p>
    <div class="row"><h2>Relevant pages</h2><span class="end meta">${query.mode.toUpperCase()} · ${r.seconds} s retrieval time</span></div><div id="hits"></div>`
  cards('hits',r.hits,query.mode)
  document.querySelectorAll('.cite').forEach(el=>el.onclick=()=>showPage(r.hits,Number(el.dataset.index)))
  $('question').value=''
  scrollTo(0,0)
}
$('prompts').innerHTML=prompts.map(([name,q])=>`<button class="prompt">${icon(name)}${q}<span class="end">${icon('arrow')}</span></button>`).join('')
document.querySelectorAll('.prompt').forEach((btn,i)=>btn.onclick=()=>{
  if(!busy){$('question').value=prompts[i][1];$('ask').requestSubmit()}
})
$('question').onkeydown=e=>{
  if(e.key==='Enter'&&!e.shiftKey&&!e.isComposing){e.preventDefault();$('ask').requestSubmit()}
}
$('ask').onsubmit=async e=>{
  e.preventDefault()
  const question=$('question').value.trim()
  if(!question || busy)return
  const query={question,scope:$('scope').value,mode:$('mode').value,k,generate}
  working(true)
  notice(generate&&info.generator?'Finding pages and generating an answer…':'Finding relevant pages…')
  try{
    const data=await api('search',query)
    notice()
    results(query,data)
    recent=[query,...recent.filter(q=>q.question!==question)].slice(0,20)
    localStorage.quariHistory=JSON.stringify(recent)
    showHistory()
  }catch(e){notice(e.message,true)}
  finally{working(false)}
}
$('settings').onclick=$('model').onclick=$('host').onclick=()=>{
  modal('Settings',`
    <div class="row">Server <strong>${esc(info.host)} · ${esc(info.device)}</strong></div>
    <div class="row">Retriever <strong>${esc(info.retriever)}</strong></div>
    <div class="row">QT τ 0.07 <strong>${info.qt?'last.pt loaded':'No checkpoint'}</strong></div>
    <div class="row">vLLM <strong>${info.online?'Connected':info.generator?'Unavailable':'Not configured'}</strong></div>
    ${info.generator?'<p>'+esc(info.generator)+'</p>':''}
    <label class="row">Generate answers <input id="gen" type="checkbox" ${generate&&info.generator?'checked':''} ${info.generator?'':'disabled'}></label>
    <label class="row">Pages per search <select id="count"><option>3</option><option>5</option><option>10</option></select></label>
    <button id="recheck">Check connection ↻</button>`)
  $('count').value=k
  $('count').onchange=e=>{k=Number(e.target.value);localStorage.quariK=k}
  $('gen').onchange=e=>{generate=e.target.checked;localStorage.quariGen=generate}
  $('recheck').onclick=async()=>{
    $('recheck').disabled=true
    try{await refresh(); if(dialog.open) $('settings').click()}
    catch{dialog.close();notice('Could not reach the server.',true)}
  }
}
$('help').onclick=()=>modal('Document Q&A',`
  <p>Try a suggested question using the <a target="_blank" rel="noopener" href="https://huggingface.co/datasets/vidore/esg_reports_v2">ViDoRe v2 ESG sample</a>, or select + to add a PDF or image. Files can be up to 20 MB and PDFs up to 30 pages.</p>
  <p><b>M0</b> ranks pages with MaxSim. <b>QT</b> reranks the top 100 pages when a checkpoint is available. Arrows show changes in rank. Scores use different scales.</p>
  <p>When enabled, vLLM reads the first two pages in the results. Click a citation or thumbnail to inspect a page. Each question is independent. Enter sends a question, Shift + Enter adds a line.</p>
  <p>Documents stay on the demo server. Recent questions are saved in this browser.</p>`)
showHistory()
working(true)
refresh().then(()=>working(false)).catch(()=>{
  $('hostName').textContent='Disconnected'
  notice('Could not reach the server. Please reload the page.',true)
})
