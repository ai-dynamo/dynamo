// Validate current offline pages, including pending replacements, through Chrome DevTools.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {readFile, writeFile} from 'node:fs/promises';
import {fileURLToPath, pathToFileURL} from 'node:url';
import path from 'node:path';

const root=path.dirname(fileURLToPath(import.meta.url));
const endpoint=process.env.CHROME_ENDPOINT || 'http://127.0.0.1:9247';
const target=await (await fetch(endpoint+'/json/new?about:blank',{method:'PUT'})).json();
const socket=new WebSocket(target.webSocketDebuggerUrl);
let nextId=0;
const pending=new Map(),exceptions=[],checks=[];
// A socket that fails or closes answers nothing more: every call still waiting fails with it.
const lost=()=>{for(const {reject,timer} of pending.values()){clearTimeout(timer);reject(new Error('Chrome closed the DevTools connection'));}pending.clear();};
socket.addEventListener('close',lost);socket.addEventListener('error',lost);
await new Promise((resolve,reject)=>{
 const timer=setTimeout(()=>reject(new Error('Chrome did not open the DevTools connection')),15000);
 socket.addEventListener('open',()=>{clearTimeout(timer);resolve();},{once:true});
 socket.addEventListener('error',()=>{clearTimeout(timer);reject(new Error('Chrome refused the DevTools connection'));},{once:true});
});
socket.addEventListener('message',event=>{
 const value=JSON.parse(event.data);
 if(value.method==='Runtime.exceptionThrown')exceptions.push(value.params.exceptionDetails);
 if(value.id&&pending.has(value.id)){
  const {resolve,reject,timer}=pending.get(value.id);pending.delete(value.id);clearTimeout(timer);
  value.error?reject(new Error(JSON.stringify(value.error))):resolve(value.result);
 }
});
function call(method,params={}){
 return new Promise((resolve,reject)=>{
  if(socket.readyState!==WebSocket.OPEN){reject(new Error('Chrome closed the DevTools connection: '+method));return;}
  const id=++nextId,timer=setTimeout(()=>{pending.delete(id);reject(new Error('CDP timeout: '+method));},15000);
  pending.set(id,{resolve,reject,timer});socket.send(JSON.stringify({id,method,params}));
 });
}
const sha256=async filename=>createHash('sha256').update(await readFile(path.join(root,filename))).digest('hex');
async function evaluate(expression){
 const value=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});
 assert(!value.exceptionDetails,JSON.stringify(value.exceptionDetails));return value.result.value;
}
async function navigate(filename){
 await call('Page.navigate',{url:pathToFileURL(path.join(root,filename)).href});
 for(let i=0;i<100;i++){
  if(await evaluate(`document.readyState==='complete'&&location.pathname.endsWith('/${filename}')&&typeof report!=='undefined'&&document.getElementById('app').textContent.length>100`))return;
  await new Promise(resolve=>setTimeout(resolve,50));
 }
 throw new Error('Page did not render: '+filename);
}
// A chart of goodput per GPU against goodput, against the report. The dots, the planner marks, the front and the
// table are worked out here again from the saved metrics, for the traces and planners the chart says it shows:
// the traces every planner completed or, for one trace, the planners that completed it. What is drawn is then
// measured: positions against the axes, colors, the front line, the labels and the texts.
async function pareto(key){
 const result=await evaluate(`(()=>{
  const host=document.querySelector('[data-pareto="${key}"]'),picked=host.querySelector('select')?.value||'',svg=host.querySelector('svg');
  const regime=document.querySelector('[data-regime][aria-pressed="true"]')?.dataset.regime||'all';
  const planners=[...host.querySelectorAll('[data-pareto-planner][aria-pressed="true"]')].map(b=>b.dataset.paretoPlanner);
  const shared=report.pages['${key}'].views[regime].core.shared_cases,view=report.pages['${key}'].cases.filter(c=>regime==='all'||c.regime===regime);
  const cases=view.filter(c=>picked?c.case_id===picked:shared.includes(c.case_id)),values={};
  let traces=0;
  for(const c of cases){
   const done=report.core.filter(p=>c.rows[p].status==='completed'),best=Math.max(...done.map(p=>c.rows[p].metrics.goodput_per_gpu));
   if(!(best>0))continue;
   traces++;
   for(const p of done)(values[p]||(values[p]=[])).push([c.rows[p].metrics.good_rate*100,c.rows[p].metrics.goodput_per_gpu/best*100,c]);
  }
  const shown=planners.filter(p=>values[p]),mean=(p,i)=>values[p].reduce((sum,v)=>sum+v[i],0)/values[p].length,at=Object.fromEntries(shown.map(p=>[p,[mean(p,0),mean(p,1)]]));
  const beaten=p=>shown.some(q=>at[q][0]>=at[p][0]&&at[q][1]>=at[p][1]&&(at[q][0]>at[p][0]||at[q][1]>at[p][1])),front=shown.filter(p=>!beaten(p)),single=traces===1;
  const marks=[...svg.querySelectorAll('.pareto-mark')],dots=[...svg.querySelectorAll('.pareto-dot')],labels=[...svg.querySelectorAll('.pareto-label')],frame=svg.viewBox.baseVal;
  const num=(e,name)=>Number(e.getAttribute(name)),mark=p=>marks.find(m=>m.dataset.planner===p),color=p=>traceStyle[p].color,name=p=>report.planners[p]+(['†','‡','§','¶','‖'][Object.keys(report.planner_notes).indexOf(p)]||'');
  // The axes as drawn: their 0 and 100 ticks give the scale every dot and mark must sit on.
  const tick=(anchor,value,name)=>num([...svg.querySelectorAll('text[text-anchor="'+anchor+'"]')].find(t=>t.textContent===value),name);
  const x0=tick('middle','0','x'),x1=tick('middle','100','x'),y0=tick('end','0','y'),y1=tick('end','100','y');
  const sits=e=>Math.abs(num(e,'cx')-(x0+e.dataset.x/100*(x1-x0)))<1.6&&Math.abs(num(e,'cy')-(y0+e.dataset.y/100*(y1-y0)))<1.6;
  const same=(a,b)=>Math.abs(a-b)<.11;
  // The front as drawn: from the vertical axis to its first planner, then down a step at each planner to the next.
  const line=(svg.querySelector('.pareto-front')?.getAttribute('d').slice(1).split('L')||[]).map(p=>p.split(' ').map(Number));
  const steps=[...front].sort((p,q)=>at[p][0]-at[q][0]||at[q][1]-at[p][1]).map(mark);
  const stepped=line.length===(steps.length?2*steps.length+1:0)&&steps.every((m,i)=>same(line[1+2*i][0],num(m,'cx'))&&same(line[1+2*i][1],num(m,'cy'))&&same(line[2+2*i][0],num(m,'cx'))&&(steps[i+1]?same(line[2+2*i][1],num(steps[i+1],'cy')):Math.abs(line[2+2*i][1]-y0)<1))&&(!steps.length||Math.abs(line[0][0]-x0)<1&&same(line[0][1],num(steps[0],'cy')));
  // Every label names its planner beside a square of the planner's color, on the plot, clear of every mark and of
  // the other labels, within 100 px of its mark. One that does not touch its mark, or that is nearer to another
  // mark, is tied to its own by a line, and no line passes through another label.
  const boxes=labels.map(l=>{const t=l.getBBox(),k=l.previousElementSibling.getBBox();return {x0:k.x,x1:t.x+t.width,y0:Math.min(t.y,k.y),y1:Math.max(t.y+t.height,k.y+k.height)};});
  const over=(a,b)=>Math.min(a.x1,b.x1)-Math.max(a.x0,b.x0)>1.5&&Math.min(a.y1,b.y1)-Math.max(a.y0,b.y0)>1.5;
  const disc=m=>({x0:num(m,'cx')-num(m,'r'),x1:num(m,'cx')+num(m,'r'),y0:num(m,'cy')-num(m,'r'),y1:num(m,'cy')+num(m,'r')});
  const reach=(m,b)=>Math.hypot(Math.max(b.x0-num(m,'cx'),0,num(m,'cx')-b.x1),Math.max(b.y0-num(m,'cy'),0,num(m,'cy')-b.y1));
  const through=(l,b)=>{
   let from=0,to=1;
   for(const [step,room] of [[num(l,'x1')-num(l,'x2'),num(l,'x1')-b.x0],[num(l,'x2')-num(l,'x1'),b.x1-num(l,'x1')],[num(l,'y1')-num(l,'y2'),num(l,'y1')-b.y0],[num(l,'y2')-num(l,'y1'),b.y1-num(l,'y1')]]){
    if(step<0)from=Math.max(from,room/step);else if(step>0)to=Math.min(to,room/step);else if(room<0)return false;
   }
   return from<to;
  };
  // A mark is the size of a planner's dot, or larger; one drawn inside another is still well larger than a trace dot.
  const size=frame.width<480?6:7,dotSize=dots.length?num(dots[0],'r'):size/2.4;
  const labelled=labels.length===marks.length&&labels.every((l,i)=>{
   const p=l.dataset.planner,m=mark(p),b=boxes[i],key=l.previousElementSibling,tie=svg.querySelector('line.leader[data-planner="'+p+'"]');
   const away=reach(m,b);
   return l.textContent===name(p)&&!!l.querySelector('.note-mark')===!!report.planner_notes[p]&&key.matches('rect.pareto-swatch')&&key.getAttribute('fill')===color(p)
    &&b.x0>=0&&b.x1<=frame.width&&b.y0>=0&&b.y1<=frame.height&&!marks.some(o=>over(b,disc(o)))&&!boxes.some((o,j)=>j>i&&over(b,o))
    &&away<=100&&(tie||!marks.some(o=>reach(o,b)<away-1.5))&&(away<=Math.max(size,num(m,'r'))+9||tie&&same(num(tie,'x1'),num(m,'cx'))&&same(num(tie,'y1'),num(m,'cy'))&&num(tie,'x2')>=b.x0-3&&num(tie,'x2')<=b.x1+3&&num(tie,'y2')>=b.y0-3&&num(tie,'y2')<=b.y1+3);
  });
  const share=v=>v.toLocaleString('en-US',{minimumFractionDigits:1,maximumFractionDigits:1})+'%',digits=v=>v===0?'0':v.toLocaleString('en-US',{maximumSignificantDigits:4}),count=n=>n+(n===1?' trace':' traces');
  const rows=shown.map(p=>{const m=values[p][0][2].rows[p].metrics;return [p,name(p),share(at[p][0])+(single?digits(m.goodput_rps)+' req/s':''),share(at[p][1])+(single?digits(m.goodput_per_gpu)+' req/s per GPU':''),...(single?[]:[String(values[p].length)]),front.includes(p)?'Yes':'No'];});
  const table=[...host.querySelectorAll('.pareto-table tbody tr')],left=picked?0:view.length-shared.length,foot=host.querySelector('.footnote').textContent;
  return {expected:{dots:single?0:shown.reduce((sum,p)=>sum+values[p].length,0),marks:[...shown].sort(),front:[...front].sort(),rows,told:count(traces)+' · '+shown.length+' of '+report.core.length+' planners'},
   actual:{dots:dots.length,marks:marks.map(m=>m.dataset.planner).sort(),front:marks.filter(m=>'front' in m.dataset).map(m=>m.dataset.planner).sort(),rows:table.map(r=>[r.dataset.planner,...[...r.cells].map(c=>c.textContent)]),told:host.querySelector('[data-pareto-count]').textContent},
   drawn:{
    marks:marks.every(m=>Math.abs(m.dataset.x-at[m.dataset.planner][0])<1e-9&&Math.abs(m.dataset.y-at[m.dataset.planner][1])<1e-9&&(single||Number(m.dataset.n)===values[m.dataset.planner].length)&&sits(m)&&num(m,'r')>=1.5*dotSize&&getComputedStyle(m).stroke!=='none'&&parseFloat(getComputedStyle(m).strokeWidth)>=1),
    // Every mark has a part that no later mark covers: of marks at one place the one on top is drawn smaller.
    seen:marks.every((m,i)=>Array.from({length:24},(_,k)=>k*Math.PI/12).some(a=>marks.slice(i+1).every(o=>Math.hypot(num(m,'cx')+(num(m,'r')-1.2)*Math.cos(a)-num(o,'cx'),num(m,'cy')+(num(m,'r')-1.2)*Math.sin(a)-num(o,'cy'))>=num(o,'r')+1))),
    // One dot for every shown planner on every trace: each dot is one of those pairs, no pair has two, and the
    // number of dots is the number of pairs.
    dots:new Set(dots.map(d=>d.dataset.planner+' '+d.dataset.paretoCase)).size===dots.length&&dots.every(d=>{const v=shown.includes(d.dataset.planner)&&values[d.dataset.planner].find(v=>v[2].case_id===d.dataset.paretoCase);return v&&Math.abs(d.dataset.x-v[0])<1e-9&&Math.abs(d.dataset.y-v[1])<1e-9&&sits(d);}),
    colors:new Set(report.core.map(color)).size===report.core.length&&[...dots,...marks].every(e=>e.getAttribute('fill')===color(e.dataset.planner))&&[...host.querySelectorAll('[data-pareto-planner]')].every(b=>b.querySelector('.pareto-key').style.getPropertyValue('--c')===color(b.dataset.paretoPlanner))&&table.every(r=>r.querySelector('.pareto-key').style.getPropertyValue('--c')===color(r.dataset.planner)),
    front:stepped&&svg.querySelectorAll('.pareto-ring').length===front.length&&[...svg.querySelectorAll('.pareto-ring')].every(ring=>front.some(p=>same(num(ring,'cx'),num(mark(p),'cx'))&&same(num(ring,'cy'),num(mark(p),'cy'))))&&table.every(r=>r.classList.contains('top')===front.includes(r.dataset.planner)),
    labels:labelled,
    leaders:[...svg.querySelectorAll('line.leader')].every(l=>labels.every((o,j)=>o.dataset.planner===l.dataset.planner||!through(l,boxes[j]))),
    axes:[...host.querySelectorAll('.pareto-axis')].map(e=>e.textContent).join('|')==='↑ Goodput per GPU, % of the best planner on the trace|Goodput, % of the trace’s requests served within SLO →',
    foot:(!traces?foot.startsWith('No planner has goodput per GPU above zero'):!shown.length?foot.startsWith('No planner is selected.'):foot.includes('Pareto front')&&foot.includes(single?'Each dot is one planner on '+picked:'mean over the '+count(traces)+' shown'))&&foot.includes('Left out: '+count(left)+' that not every planner completed.')===left>0,
    shape:frame.width===svg.parentNode.clientWidth&&frame.width<=1200&&frame.height>=300&&frame.width/frame.height<=1.61},
   traces};
 })()`);
 assert.deepEqual(result.actual,result.expected,key+' chart');
 assert(Object.values(result.drawn).every(Boolean)&&(result.actual.front.length>=1||!result.actual.marks.length),key+' chart '+JSON.stringify(result.drawn));
 return result;
}
// Where the chart and its table stand: the table beside the chart where the panel has room on a topology tab, below
// it otherwise and on the Overview. Every panel takes the width it is given.
async function paretoLayout(beside){
 const layout=await evaluate(`[...document.querySelectorAll('[data-pareto]')].map(host=>{const plot=host.querySelector('.pareto-chart').getBoundingClientRect(),table=host.querySelector('.pareto-table').getBoundingClientRect(),panel=host.getBoundingClientRect(),room=host.parentNode.getBoundingClientRect();return {beside:table.left>=plot.right&&table.top<plot.bottom,below:table.top>=plot.bottom&&Math.abs(table.left-plot.left)<1,filled:panel.width>=(host.parentNode.classList.contains('split')?.45:.9)*room.width,inside:table.right<=panel.right&&plot.right<=panel.right};})`);
 assert(layout.length&&layout.every(l=>l.filled&&l.inside&&(beside?l.beside:l.below)),'chart layout '+JSON.stringify(layout));
}
// A trace dot under the pointer tells its trace and its values; a click on it opens nothing.
async function dotTip(){
 // A report with at most one shared trace a topology draws no small dot.
 if(!await evaluate(`!!document.querySelector('.pareto-dot')`))return;
 const told=await evaluate(`(()=>{
  const dot=document.querySelector('.pareto-dot'),p=dot.dataset.planner,c=allCases.find(c=>c.case_id===dot.dataset.paretoCase),m=c.rows[p].metrics,tip=dot.closest('.pareto-plot').querySelector('.trace-tip');
  const best=Math.max(...report.core.map(p=>c.rows[p].metrics.goodput_per_gpu)),share=v=>v.toLocaleString('en-US',{minimumFractionDigits:1,maximumFractionDigits:1}),digits=v=>v===0?'0':v.toLocaleString('en-US',{maximumSignificantDigits:4});
  const box=dot.getBoundingClientRect();
  dot.dispatchEvent(new PointerEvent('pointerover',{bubbles:true,clientX:box.left+box.width/2,clientY:box.top+box.height/2}));
  const actual=[...tip.children].slice(0,5).map(e=>e.textContent),shown=!tip.hidden;
  dot.dispatchEvent(new PointerEvent('pointerout',{bubbles:true}));
  dot.dispatchEvent(new MouseEvent('click',{bubbles:true}));
  return {actual,expected:[report.planners[p]+(['†','‡','§','¶','‖'][Object.keys(report.planner_notes).indexOf(p)]||''),c.case_id+' · '+c.dataset,'Goodput'+digits(m.goodput_rps)+' req/s · '+share(m.good_rate*100)+'% of requests','Goodput per GPU'+digits(m.goodput_per_gpu)+' req/s per GPU · '+share(m.goodput_per_gpu/best*100)+'% of best','GPU hours'+share(m.gpu_hours)],shown,closed:tip.hidden,dialog:document.getElementById('case-dialog').open};
 })()`);
 assert.deepEqual(told.actual,told.expected);
 assert(told.shown&&told.closed&&!told.dialog,'trace dot '+JSON.stringify(told));
}
// A trace dot answers for the pointer at its own center, although the wider area of a neighbor reaches there too.
// Every dot that no planner mark covers is tried with an event at its center, sent to the element that is hit
// there; then the pointer itself is moved to the center of a dot where a neighbor that does not touch it is hit.
// The whole campaign has such a dot, and marks cover less than a third of its dots; a report with fewer results
// may have no such dot, and the marks of a few traces can cover more of theirs.
async function dotAim(key,dots){
 const aimed=await evaluate(`(()=>{
  const plot=document.querySelector('[data-pareto="${key}"] .pareto-plot'),tip=plot.querySelector('.trace-tip'),dots=[...plot.querySelectorAll('.pareto-dot')];
  plot.scrollIntoView({block:'center'});
  const at=d=>{const b=d.getBoundingClientRect();return [b.left+b.width/2,b.top+b.height/2];},gap=(a,b)=>Math.hypot(at(a)[0]-at(b)[0],at(a)[1]-at(b)[1]);
  const wrong=[];
  let tried=0,taken=0,far=null;
  for(const d of dots){
   const [x,y]=at(d),hit=document.elementFromPoint(x,y);
   if(!hit||!hit.matches('.pareto-dot'))continue;
   tried++;
   hit.dispatchEvent(new PointerEvent('pointermove',{bubbles:true,clientX:x,clientY:y}));
   const told=plot.querySelector('.pareto-dot.on');
   // The dot told is the one at the pointer, or one drawn at the same place, and the tooltip is its own.
   if(!told||gap(told,d)>.05||tip.hidden||!tip.textContent.startsWith(report.planners[told.dataset.planner])||!tip.textContent.includes(told.dataset.paretoCase+' · '))wrong.push(d.dataset.planner+' '+d.dataset.paretoCase);
   if(hit!==d&&gap(hit,d)>d.getBoundingClientRect().width){taken++;far=far||{x,y,planner:d.dataset.planner,trace:d.dataset.paretoCase};}
   hit.dispatchEvent(new PointerEvent('pointerout',{bubbles:true}));
  }
  return {dots:dots.length,tried,taken,wrong,far,closed:tip.hidden&&!plot.querySelector('.on')};
 })()`);
 const part=dots<whole.shared.all*whole.planners;
 assert(aimed.dots===dots&&(aimed.tried>=dots*2/3||part)&&(aimed.taken>=1||part)&&!aimed.wrong.length&&aimed.closed,key+' dot under the pointer '+JSON.stringify(aimed));
 if(!aimed.far)return;
 await call('Input.dispatchMouseEvent',{type:'mouseMoved',x:aimed.far.x,y:aimed.far.y});
 assert.deepEqual(await evaluate(`(()=>{const d=document.querySelector('[data-pareto="${key}"] .pareto-dot.on'),tip=document.querySelector('[data-pareto="${key}"] .trace-tip');return d&&[d.dataset.planner,d.dataset.paretoCase,!tip.hidden&&tip.textContent.includes(d.dataset.paretoCase+' · ')];})()`),[aimed.far.planner,aimed.far.trace,true],key+' pointer on a dot');
 await call('Input.dispatchMouseEvent',{type:'mouseMoved',x:0,y:0});
 assert(await evaluate(`!document.querySelector('.pareto-dot.on')&&[...document.querySelectorAll('.pareto-plot .trace-tip')].every(t=>t.hidden)`),key+' pointer off the dot');
}
const frames=()=>evaluate(`new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))`);
async function resize(width,height=900){
 await call('Emulation.setDeviceMetricsOverride',{width,height,deviceScaleFactor:1,mobile:width<500});
 await frames();
}
// What the report holds for a topology, which the charts are counted against: its planners, how many of them
// completed each trace with one of them above zero, the traces all of them completed, by regime, and the first of
// these. A pending result takes its trace out of the shared ones. The whole campaign is six planners on 30 traces
// a topology, 15 a regime.
const whole={planners:6,shared:{all:30,HT:15,LC:15}},count=n=>n+(n===1?' trace':' traces');
async function held(key){
 const found=await evaluate(`(()=>{
  const page=report.pages['${key}'],done=Object.fromEntries(page.cases.map(c=>{const p=report.core.filter(p=>c.rows[p].status==='completed');return [c.case_id,Math.max(...p.map(p=>c.rows[p].metrics.goodput_per_gpu))>0?p.length:0];}));
  const shared=regime=>page.views[regime].core.shared_cases.filter(id=>done[id]);
  return {planners:report.core.length,done,shared:{all:shared('all').length,HT:shared('HT').length,LC:shared('LC').length},probe:shared('all')[0],complete:report.counts.completed===report.expected};
 })()`);
 if(found.complete)assert.deepEqual([found.planners,found.shared,Object.values(found.done).every(n=>n===whole.planners)],[whole.planners,whole.shared,true],key+' whole campaign');
 // One trace is drawn alone: its planners as large marks, without small dots.
 return {...found,dots:(regime,planners=found.planners)=>found.shared[regime]===1?0:found.shared[regime]*planners};
}
// The tabs in the order of the navigation, which marks the one shown.
const tabs={'index.html':'Overview','aggregated.html':'Aggregated','disaggregated.html':'Disaggregated','latency.html':'Latency & SLO','datasets.html':'Datasets','traces.html':'Traces'};
await call('Runtime.enable');await call('Page.enable');
// No scrollbar takes width from the page: the content is as wide as the window in every Chrome.
await call('Emulation.setScrollbarsHidden',{hidden:true});
// Focus events reach the page although its window is not the one in front.
await call('Emulation.setFocusEmulationEnabled',{enabled:true});
try{
 for(const filename of Object.keys(tabs)){
  const digest=await sha256(filename);
  await navigate(filename);
  assert.deepEqual(await evaluate(`[...document.querySelectorAll('.nav a:not([hidden])')].map(a=>[a.getAttribute('href'),a.textContent,a.getAttribute('aria-current')])`),Object.entries(tabs).map(([href,name])=>[href,name,href===filename?'page':null]),filename+' navigation');
  // The link back to the Dynamo Hub shows only on a page that the hub serves, so not here. Shown, it is the first
  // line of the page, above the top bar, and fits a phone.
  assert.deepEqual(await evaluate(`[document.getElementById('hub-link').hidden,document.querySelector('.topbar').getBoundingClientRect().top,document.querySelector('#hub-link a').href,...['ai-dynamo.org','www.ai-dynamo.org','','127.0.0.1','docs.nvidia.com','notai-dynamo.org','ai-dynamo.org.example.com'].map(onHub)]`),[true,0,'https://ai-dynamo.org/#dashboards',true,true,false,false,false,false,false],filename+' hub link');
  await resize(360,844);
  assert.deepEqual(await evaluate(`(()=>{const bar=document.getElementById('hub-link');bar.hidden=false;const link=bar.querySelector('a').getBoundingClientRect(),top=document.querySelector('.topbar').getBoundingClientRect().top,shown={first:bar.getBoundingClientRect().top===0&&top===bar.getBoundingClientRect().bottom,inside:link.left>=0&&link.right<=360&&link.height>0,fits:document.documentElement.scrollWidth<=360,text:bar.textContent};bar.hidden=true;return shown;})()`),{first:true,inside:true,fits:true,text:'← All dashboards'},filename+' hub link shown');
  // Printed, the page has no such line: the print rules hide it with the top bar.
  await call('Emulation.setEmulatedMedia',{media:'print'});
  assert.equal(await evaluate(`(()=>{const bar=document.getElementById('hub-link');bar.hidden=false;const shown=getComputedStyle(bar).display;bar.hidden=true;return shown;})()`),'none',filename+' hub link in print');
  await call('Emulation.setEmulatedMedia',{media:''});
  await call('Emulation.clearDeviceMetricsOverride');await frames();
  // A planner's note (what the planner is; Dynamo-planner, Dynamo-MPC, KEDA and Reactive: a configuration selected
  // per trace, in-sample) is shown on every page with results
  // outside the folded notes, the folded notes repeat it, and every ranking row of that planner carries the mark
  // that points to it. The Datasets tab shows no planner's results.
  const noted=await evaluate(`(()=>{
   const notes=report.planner_notes||{},texts=Object.values(notes),shown=e=>!e.closest('details')&&e.getClientRects().length>0;
   const rows=[...document.querySelectorAll('table.ranking tbody tr[data-planner],.latency-table tbody tr[data-planner]')].filter(r=>notes[r.dataset.planner]);
   return {dynamo:(notes.planner||'').includes('It runs a planner configuration selected per trace by its goodput per GPU on that same trace (in-sample)'),
    selected:['mpc','keda','reactive'].every(p=>(notes[p]||'').includes('It runs settings selected per trace by its goodput per GPU on that same trace (in-sample)')),
    visible:texts.every(t=>[...document.querySelectorAll('.planner-note')].some(e=>shown(e)&&e.textContent.includes(t))),
    folded:[...document.querySelectorAll('details.methodology')].every(d=>texts.every(t=>d.textContent.includes(t))),
    planners:Object.keys(notes).map(p=>report.planners[p]),
    signs:[...new Set([...document.querySelectorAll('.planner-note')].map(e=>e.textContent[0]))].join(''),
    rows:rows.length,marked:rows.filter(r=>r.querySelector('.note-mark')?.textContent===['†','‡','§','¶','‖'][Object.keys(notes).indexOf(r.dataset.planner)]).length};
  })()`);
  // Five planners have a note, each with its own mark: one row per noted planner in every ranking or latency table.
  const noteRows=5*{'index.html':2,'aggregated.html':1,'disaggregated.html':1,'latency.html':2,'datasets.html':0,'traces.html':1}[filename];
  assert.deepEqual(noted,{dynamo:true,selected:true,visible:filename!=='datasets.html',folded:true,planners:['Dynamo-planner','Dynamo-MPC','Dynamo-Agent','KEDA','Reactive'],signs:filename==='datasets.html'?'':'†‡§¶‖',rows:noteRows,marked:noteRows},filename+' planner note');
  assert(await evaluate(`Object.keys(report.experiment_setup.budget_mismatches).length===0`));
  // Every tab but the Overview states the GPU allowance once; the Overview shows no GPU policy at all, folded or
  // not, and points to the Datasets tab. The folded notes name only what their own page has.
  if(filename==='index.html')assert(await evaluate(`!document.querySelector('[data-resource-policy],#experiment-setup')&&!/GPU (allowance|policy|ceiling)|largest per-worker|Experiment setup/.test(app.textContent)&&document.querySelector('details.methodology').textContent.includes('the Datasets tab lists every trace’s fleet and GPU limits')&&!!document.querySelector('details.methodology a[href="datasets.html"]')`),'Overview GPU policy');
  else assert(await evaluate(`(()=>{const p=report.resource_policy;const key=Number.isInteger(p.gpu_budget_extra_workers)?'baseline-plus-'+p.gpu_budget_extra_workers+'-max-workers':p.gpu_budget_multiplier+'x';return document.querySelectorAll('[data-resource-policy="'+key+'"]').length===1&&document.querySelectorAll('[data-resource-policy]').length===1;})()`));
  if(['aggregated.html','disaggregated.html','traces.html'].includes(filename))assert(await evaluate(`(()=>{const notes=document.querySelector('details.methodology').textContent,panel=document.querySelector('#experiment-setup h2'),banner=app.firstElementChild;return notes.includes('Every case has a maximum GPU allowance')&&!notes.includes('Experiment setup')&&(selected==='trace'?notes.includes('see the GPU allowance at the top of this page')&&banner.matches('[data-resource-policy]')&&banner.textContent.startsWith('GPU allowance'):notes.includes('see the GPU policy panel above')&&panel.textContent.startsWith('GPU policy')&&!!(panel.compareDocumentPosition(document.querySelector('details.methodology'))&Node.DOCUMENT_POSITION_FOLLOWING));})()`),filename+' folded notes');
  assert(await evaluate(`Object.values(report.experiment_setup.rows).every(s=>{const p=report.resource_policy;const expected=Number.isInteger(p.gpu_budget_extra_workers)?s.initial_gpus+p.gpu_budget_extra_workers*Math.max(...Object.values(s.gpus_per_worker)):p.gpu_budget_multiplier*s.initial_gpus;return s.gpu_budget===expected&&s.feasible_fleet_count>=1;})`));
  assert(await evaluate(`Object.values(report.pages).every(p=>p.cases.every(c=>Object.values(c.rows).every(r=>r.status!=='pending'||(Object.keys(r.metrics).length===0&&r.source_sha256===null))))`));
  if(filename==='index.html'){
   // Both charts side by side from a laptop window up, each with its table below it, at every width.
   for(const width of [390,1024,1280,2560]){
    await resize(width);
    for(const key of ['agg','disagg']){
     const dots=(await held(key)).dots('all');
     assert.equal((await pareto(key)).actual.dots,dots,key+' chart on the Overview at '+width);
     if(width===390||width===1280)await dotAim(key,dots);
    }
    await paretoLayout(false);
    assert.equal(await evaluate(`(()=>{const [a,b]=[...document.querySelectorAll('[data-pareto]')].map(e=>e.getBoundingClientRect());return a.top===b.top&&a.right<b.left;})()`),width>950,'Overview charts at '+width);
   }
   await dotTip();
   await call('Emulation.clearDeviceMetricsOverride');
  }
  if(['aggregated.html','disaggregated.html'].includes(filename)){
   const key=filename==='aggregated.html'?'agg':'disagg',has=await held(key),dots=has.dots('all');
   for(const regime of ['all','HT','LC']){
    await evaluate(`document.querySelector('[data-regime="${regime}"]').click()`);
    const data=await evaluate(`(()=>{const v=activePage.views[state.regime];return {actual:[...document.querySelectorAll('#core-ranking tbody tr')].map(r=>({planner:r.dataset.planner,rank:Number.isNaN(parseFloat(r.cells[0].textContent))?null:parseFloat(r.cells[0].textContent),mean:Number.isNaN(parseFloat(r.querySelector('.rank-value').textContent))?null:parseFloat(r.querySelector('.rank-value').textContent)})),expected:v.core.rows.map(r=>({planner:r.planner,rank:r.rank,mean:r.mean_rank==null?null:Number(r.mean_rank.toFixed(3))})),cases:document.querySelectorAll('#case-rows tr').length}})()`);
    assert.deepEqual(data.actual,data.expected);assert.equal(data.cases,regime==='all'?30:15);
    assert.equal((await pareto(key)).actual.dots,has.dots(regime));
   }
   // The chart at every width: never wider than 1.6 times its height, its table beside it where there is room.
   await evaluate(`document.querySelector('[data-regime="all"]').click()`);
   for(const width of [390,1024,1280,2560]){
    await resize(width);
    await pareto(key);await paretoLayout(width>=1280);
   }
   // One trace: the planners that completed it are the marks, six in the whole campaign, each with a label that
   // covers no mark and no other label, on a phone and on a laptop. A view that has the trace keeps it; one that
   // does not shows all of its own.
   const pick=id=>evaluate(`(()=>{const s=document.getElementById('pareto-trace');s.value='${id}';s.dispatchEvent(new Event('change',{bubbles:true}));})()`);
   const ids=await evaluate(`activePage.cases.map(c=>c.case_id)`),report_core=await evaluate(`report.core`);
   for(const width of [390,1280]){
    await resize(width);
    for(const id of ids){
     await pick(id);
     const one=await pareto(key),done=has.done[id];
     assert.deepEqual([one.traces,one.actual.dots,one.actual.marks.length,one.actual.rows.length],[done?1:0,0,done,done],id+' at '+width);
    }
   }
   const first=await evaluate(`activePage.cases.find(c=>c.regime==='HT').case_id`);
   await pick(first);
   assert.equal(await evaluate(`document.querySelectorAll('#pareto-trace option').length`),31);
   await evaluate(`document.querySelector('[data-regime="HT"]').click()`);
   assert.deepEqual([(await pareto(key)).traces,await evaluate(`document.querySelectorAll('#pareto-trace option').length`)],[has.done[first]?1:0,16]);
   await evaluate(`document.querySelector('[data-regime="LC"]').click()`);
   assert.deepEqual([(await pareto(key)).traces,await evaluate(`document.getElementById('pareto-trace').value`)],[has.shared.LC,'']);
   await evaluate(`document.querySelector('[data-regime="all"]').click()`);
   // A report with no shared trace has no mark to point at and no trace to take out: the chart checks below are
   // skipped, and the checks of one trace's dialog after them take the report's first trace.
   const probe=has.probe?`activePage.cases.find(c=>c.case_id==='${has.probe}')`:'activePage.cases[0]',left=has.shared.all-1;
   if(has.probe){
   // The legend takes a planner out of the chart, of the front and of the table, and puts it back; with none
   // left the chart says so. A mark tells its values on focus.
   const leader=(await pareto(key)).actual.front[0];
   await evaluate(`(()=>{const b=document.querySelector('[data-pareto-planner="${leader}"]');b.focus();b.click();})()`);
   const without=await pareto(key);
   assert(without.actual.dots===has.dots('all',has.planners-1)&&!without.actual.marks.includes(leader)&&await evaluate(`document.querySelectorAll('.pareto-plot [data-planner="${leader}"],.pareto-table [data-planner="${leader}"]').length===0&&document.activeElement.matches('[data-pareto-planner="${leader}"][aria-pressed="false"]')`),key+' legend');
   await evaluate(`document.querySelectorAll('[data-pareto-planner][aria-pressed="true"]').forEach(b=>b.click())`);
   assert.deepEqual([(await pareto(key)).actual.told,await evaluate(`document.querySelectorAll('.pareto-plot circle,.pareto-plot .pareto-label,.pareto-table tr').length`)],[count(has.shared.all)+' · 0 of '+has.planners+' planners',0],key+' empty legend');
   await evaluate(`document.querySelectorAll('[data-pareto-planner]').forEach(b=>b.click())`);
   assert.equal((await pareto(key)).actual.dots,dots);
   // A mark of one trace drawn alone tells the trace and its own values instead of a mean.
   assert.deepEqual(await evaluate(`(()=>{const m=document.querySelector('.pareto-mark[data-planner="${leader}"]'),tip=document.querySelector('.pareto-plot .trace-tip'),before=tip.hidden,share=v=>(+v).toFixed(1);m.focus();const shown=!tip.hidden&&tip.textContent.includes(report.planners['${leader}'])&&tip.textContent.includes('${has.shared.all===1?has.probe+' · ':'Mean over '+count(has.shared.all)}')&&tip.textContent.includes('${has.shared.all===1?' req/s · ':'Goodput'}'+share(m.dataset.x)+'% of requests')&&tip.textContent.includes('${has.shared.all===1?' req/s per GPU · ':'Goodput per GPU'}'+share(m.dataset.y)+'% of best')&&tip.textContent.includes('On the Pareto front')&&m.getAttribute('aria-label').endsWith(report.planner_notes['${leader}']||'on the front');m.blur();return [before,shown,tip.hidden];})()`),[true,true,true],key+' tooltip');
   await dotTip();await dotAim(key,dots);
   // A redraw keeps the keyboard on its mark. Only a new width redraws: a new height leaves the chart as it is.
   // A printed page gets the chart at the width of a page.
   assert.deepEqual(await evaluate(`(()=>{document.querySelector('.pareto-mark[data-planner="${leader}"]').focus();document.querySelector('.pareto-plot svg').dataset.kept='';return document.querySelector('.pareto-plot svg').viewBox.baseVal.width;})()`),await evaluate(`document.querySelector('.pareto-plot').clientWidth`));
   await resize(1280,700);
   assert(await evaluate(`'kept' in document.querySelector('.pareto-plot svg').dataset`),key+' redrawn for a new height');
   await resize(1100,700);
   assert(await evaluate(`!('kept' in document.querySelector('.pareto-plot svg').dataset)&&document.activeElement.matches('.pareto-mark[data-planner="${leader}"]')&&!document.querySelector('.pareto-plot .trace-tip').hidden`),key+' focus after a redraw');
   await evaluate(`document.activeElement.blur();window.dispatchEvent(new Event('beforeprint'))`);
   await frames();
   assert.equal(await evaluate(`document.querySelector('.pareto-plot svg').viewBox.baseVal.width`),660,key+' printed width');
   await evaluate(`window.dispatchEvent(new Event('afterprint'))`);
   await pareto(key);
   await call('Emulation.clearDeviceMetricsOverride');
   await frames();
   // A trace that a planner did not complete is left out of every mean, as it is left out of the ranks, and said
   // so; on its own it shows the planners that completed it and names the other. The trace tried is one that
   // every planner completed.
   await evaluate(`(()=>{const c=${probe},views=Object.values(activePage.views);window.kept=views.map(v=>v.core.shared_cases);c.rows.mpc.status='failed';views.forEach(v=>{v.core.shared_cases=v.core.shared_cases.filter(id=>id!==c.case_id);});renderPareto('${key}');})()`);
   const partial=await pareto(key);
   // The trace is left out; what remains decides the layout. One trace is drawn alone, without small dots and
   // without the column that counts the traces, and none leaves no row at all.
   assert.equal(partial.traces,left,key+' incomplete trace');
   if(left>1)assert.deepEqual([partial.actual.dots,partial.actual.rows.map(r=>r[4]).join()],[left*has.planners,Array(has.planners).fill(left).join()],key+' incomplete trace');
   else assert.deepEqual([partial.actual.dots,partial.actual.rows.length,partial.actual.rows.every(r=>r.length===5)],[0,left?has.planners:0,true],key+' incomplete trace');
   await pick(has.probe);
   const rest=await pareto(key);
   assert(rest.traces===1&&rest.actual.marks.length===has.planners-1&&!rest.actual.marks.includes('mpc')&&await evaluate(`document.querySelector('[data-pareto] .footnote').textContent.includes('No result on this trace: '+report.planners.mpc+'.')`),key+' incomplete trace alone');
   await evaluate(`(()=>{${probe}.rows.mpc.status='completed';Object.values(activePage.views).forEach((v,i)=>{v.core.shared_cases=window.kept[i];});})()`);
   await pick('');
   assert.equal((await pareto(key)).actual.dots,dots);
   // The front counts a tie: of two planners level on one axis, only the one ahead on the other axis is on it.
   // The saved results have no such pair, so one trace is given one, with the other planners hidden.
   const only=shown=>evaluate(`document.querySelectorAll('[data-pareto-planner]').forEach(b=>{if((b.getAttribute('aria-pressed')==='true')!==${JSON.stringify(shown)}.includes(b.dataset.paretoPlanner))b.click();})`);
   await only(['mpc','planner']);
   for(const behind of ['good_rate','goodput_per_gpu']){
    await evaluate(`(()=>{const rows=${probe}.rows,best=Math.max(...report.core.map(p=>rows[p].metrics.goodput_per_gpu)),level={good_rate:.8,goodput_per_gpu:best};window.kept=['mpc','planner'].map(p=>({...rows[p].metrics}));Object.assign(rows.mpc.metrics,level);Object.assign(rows.planner.metrics,level,{${behind}:level.${behind}/2});})()`);
    await pick(has.probe);
    const tied=await pareto(key);
    assert.deepEqual([tied.actual.marks,tied.actual.front,await evaluate(`[...document.querySelectorAll('.pareto-mark')].map(m=>[m.dataset.planner,Math.round(m.dataset.x),Math.round(m.dataset.y),'front' in m.dataset])`),await evaluate(`document.querySelectorAll('.pareto-ring').length`)],[['mpc','planner'],['mpc'],[['mpc',80,100,true],['planner',...(behind==='good_rate'?[40,100]:[80,50]),false]],1],key+' tie on one axis, behind in '+behind);
    await evaluate(`['mpc','planner'].forEach((p,i)=>Object.assign(${probe}.rows[p].metrics,window.kept[i]))`);
   }
   await only(report_core);
   await pick('');
   assert.equal((await pareto(key)).actual.dots,dots);
   }
   await evaluate(`document.querySelector('[data-regime="all"]').click();showCase(activePage.cases[0].case_id)`);
   assert(await evaluate(`document.getElementById('case-dialog').open&&document.querySelectorAll('.detail-table tbody tr').length===6`));
   assert(await evaluate(`document.querySelector('#case-content a[href="traces.html#'+activePage.cases[0].case_id+'"]')!==null`));
   // A trace's dialog says that a validated Static replay supplies the scores only when that replay is completed,
   // and a run that measured no peak RAM shows none, here and in the list of pending runs.
   assert.deepEqual(await evaluate(`(()=>{
    const c=${probe},row=c.rows.static,issues=report.issues,read=()=>{showCase(c.case_id);const text=document.getElementById('case-content').textContent;document.getElementById('close-dialog').click();return [text.includes('validated replay'),/undefined|NaN/.test(text)];};
    const completed=read();
    c.rows.static={...row,status:'pending',metrics:{},execution:{},provenance:{}};report.issues=[c.rows.static];renderFailures();
    const pending=read(),listed=document.getElementById('failures').textContent;
    c.rows.static=row;report.issues=issues;renderFailures();
    return [completed,pending,listed.includes('— peak RAM'),listed.includes('NaN')];
   })()`),[[true,false],[false,false],true,false],key+' Static replay that is not completed');
   await evaluate(`document.getElementById('close-dialog').click();document.getElementById('attention').click()`);
   assert(await evaluate(`document.querySelectorAll('#case-rows [data-case]').length===activePage.cases.filter(isIncomplete).length`));
   await evaluate(`document.getElementById('attention').click();document.getElementById('search').value='no-such-case';document.getElementById('search').dispatchEvent(new Event('input'))`);
   assert(await evaluate(`!!document.querySelector('#case-rows .empty')`));
  }
  if(filename==='latency.html'){
   assert(await evaluate(`document.querySelectorAll('.latency-table').length===2`));
   assert(await evaluate(`latencySummaryCounts().total.count===360`));
   // Every row of the summary accounts for all its results: one without metrics is counted as incomplete, in a
   // column that is there only when there is such a result.
   assert(await evaluate(`(()=>{const counts=latencySummaryCounts(),heads=[...document.querySelectorAll('#latency-summary thead th')].map(h=>h.textContent);return heads.includes('Incomplete')===counts.total.missing>0&&[...document.querySelectorAll('#latency-summary tbody tr')].every(r=>{const told=[...r.querySelectorAll('td')].map(d=>Number(d.textContent)),c=counts[r.dataset.summary];return told.join()===[c.yellow,c.red,c.clear,...(counts.total.missing?[c.missing]:[])].join()&&told.reduce((sum,n)=>sum+n,0)===c.count;});})()`),'latency summary');
   assert.deepEqual(await evaluate(`(()=>{const row=report.pages.agg.cases[0].rows[report.core.find(p=>p!=='static')],metrics=row.metrics,box=document.createElement('div');row.metrics={};const missing=latencySummaryCounts().total.missing;box.innerHTML=latencySummary();row.metrics=metrics;return [missing>0,box.querySelector('thead th:last-child').textContent,Number(box.querySelector('[data-summary="total"] td:last-child').textContent)===missing];})()`),[true,'Incomplete',true],'latency summary with an incomplete result');
   // A red result with a saved diagnosis opens it.
   const diagnosed=await evaluate(`(()=>{const b=document.querySelector('[data-diagnose-case]');if(b)b.click();return !!b;})()`);
   assert.equal(diagnosed,await evaluate(`Object.keys(report.diagnostics?.rows||{}).length>0`),'diagnosis controls');
   if(diagnosed){
    assert(await evaluate(`document.getElementById('case-dialog').open&&!!document.querySelector('.diagnosis-text').textContent`));
    await evaluate(`document.getElementById('close-dialog').click()`);
   }
  }
  if(filename==='datasets.html'){
   // Every trace of every dataset: its load is the saved arrival series, and its targets, engines and GPUs are
   // those of the report. A setting is on the trace or, when all traces share it, in the guide above them.
   const visible=()=>evaluate(`['dataset','trace'].map(key=>[...document.querySelectorAll('[data-'+key+']')].filter(e=>e.getClientRects().length).length)`);
   assert.deepEqual(await visible(),[11,60]);
   assert.deepEqual(await evaluate(`[new Set(allCases.map(c=>c.dataset)).size,allCases.length,Object.keys(arrivals).length,Object.keys(report.engines.rows).length,document.querySelectorAll('[data-trace] .load-line').length]`),[11,60,60,60,60]);
   const cards=await evaluate(`(()=>{
    const count=v=>v.toLocaleString('en-US'),digits=v=>v.toLocaleString('en-US',{maximumSignificantDigits:4}),rate=v=>digits(v)+' req/s';
    // A length in two units at most, rounded to the smaller one; the moment an axis label such as "6 h" names.
    const units=[['d',86400],['h',3600],['min',60],['s',1]];
    const length=s=>{const fine=units[Math.min(3,units.findIndex(u=>s>=u[1])+1)][1];let left=Math.round(s/fine)*fine;return units.map(([unit,size])=>{const n=Math.floor(left/size);left-=n*size;return n?n+' '+unit:'';}).filter(Boolean).join(' ');};
    const moment=t=>{const [n,unit]=t.split(' ');return n*units.find(u=>u[0]===unit)[1];};
    const policy=report.resource_policy,pool=p=>p==='aggregate'?'Shared pool':p==='prefill'?'Prefill':'Decode',settings=o=>Object.entries(o).map(([k,v])=>k+'='+v).join(' · ');
    const labels={model:'Model',router:'Router',system:'System',backend:'Backend',gpus:'GPUs per worker',tp:'TP','attention-dp':'Attention DP',moe:'MoE TP / EP',args:'Engine arguments',runtime:'Runtime'};
    const guide=Object.fromEntries([...document.querySelectorAll('#dataset-shared [data-shared]')].map(e=>[e.dataset.shared,e.textContent]));
    // A setting is stated once in the guide, for all traces, or on the trace, in its place.
    const stated=(where,facts)=>Object.entries(facts).every(([key,value])=>{const own=[...where.querySelectorAll(':scope>[data-fact="'+key+'"],:scope>div>[data-fact="'+key+'"]')];return key in guide?guide[key]===labels[key]+value&&!own.length:own.length===1&&own[0].textContent===labels[key]+' '+value;});
    const sizes=size=>[...new Set(allCases.filter(c=>c.size===size).map(c=>Object.values(report.experiment_setup.rows[c.case_id].initial_workers).reduce((a,b)=>a+b,0)))].sort((a,b)=>a-b).join(' or '),buckets=allCases.map(c=>arrivals[c.case_id].bucket_s);
    const read=[...document.querySelectorAll('.dataset-guide p')].map(p=>p.textContent);
    return {guide:read.includes('S · small initial deployment, '+sizes('small')+' workers. L · large initial deployment, '+sizes('large')+' workers. The number tells the traces of a group apart.')&&read.some(p=>p.includes('one time bucket of '+count(Math.min(...buckets))+' s to '+count(Math.max(...buckets))+' s'))&&read.some(p=>p.startsWith('The peak rate is the highest full bucket, so a shorter last bucket is drawn but not counted')),
     short:allCases.filter(c=>{const a=arrivals[c.case_id];return a.counts.at(-1)/(c.duration_s-(a.counts.length-1)*a.bucket_s)>Math.max(...a.counts.slice(0,-1))/a.bucket_s;}).map(c=>c.case_id),
     mismatches:allCases.filter(c=>{
     const card=document.querySelector('[data-trace="'+c.case_id+'"]'),s=report.experiment_setup.rows[c.case_id],e=report.engines.rows[c.case_id],saved=arrivals[c.case_id],width=saved.bucket_s;
     const texts=name=>[...card.querySelectorAll(name)].map(x=>x.textContent).join('|'),near=(a,b)=>Math.abs(a-b)<.051,close=(a,b)=>Math.abs(a-b)<1e-3,place=(x,side)=>parseFloat(x.style[side]);
     // The load: every bucket at its middle and its rate, in a chart as high as the highest bucket. The peak is
     // the highest full bucket: the dot, the labelled levels and the stated rate are its own, and the peak is
     // written on the axis as it is in the stated rate.
     const spans=saved.counts.map((v,i)=>Math.min(width,c.duration_s-i*width)),rates=saved.counts.map((v,i)=>v/spans[i]),top=Math.max(...rates),peak=Math.max(...rates.filter((v,i)=>spans[i]===width)),at=rates.indexOf(peak),Y=v=>100-v/top*100;
     const drawn=card.querySelector('.load-line').getAttribute('d').slice(1).split('L').map(p=>p.split(' ').map(Number)),lines=[...card.querySelectorAll('.load-plot svg line')],flat=lines.filter(l=>l.getAttribute('x1')==='0'),ticks=[...card.querySelectorAll('.load-x span')],levels=[...card.querySelectorAll('.load-y')],dot=card.querySelector('.load-peak');
     const load=saved.counts.reduce((a,b)=>a+b,0)===c.requests&&drawn.length===rates.length&&drawn.every(([x,y],i)=>near(x,(i*width+spans[i]/2)/c.duration_s*1000)&&near(y,Y(rates[i])))
      &&close(place(dot,'left'),(at+.5)*width/c.duration_s*100)&&close(place(dot,'top'),Y(peak))
      &&levels.map(l=>l.textContent).join('|')===[digits(peak),digits(peak/2),'0'].join('|')&&flat.length===3&&[peak,peak/2,0].every((v,i)=>close(place(levels[i],'top'),Y(v))&&near(Number(flat[i].getAttribute('y1')),Y(v)))
      &&ticks.length>=2&&moment(ticks[0].textContent)===0&&lines.length===3+ticks.length&&ticks.every((t,i)=>close(place(t,'left'),moment(t.textContent)/c.duration_s*100)&&near(Number(lines[3+i].getAttribute('x1')),place(t,'left')*10))
      &&texts('[data-load]>div')===['Requests'+count(c.requests),'Length'+length(c.duration_s),'Mean rate'+rate(c.requests/c.duration_s),'Peak rate · highest full '+count(width)+' s bucket'+rate(peak)].join('|');
     const sla=texts('[data-sla]')==='TTFT ≤ '+count(c.ttft_ms)+' ms · Request-mean ITL ≤ '+count(c.itl_ms)+' ms';
     const pools=Object.keys(e.engines),engine=stated(card.querySelector('[data-engine]'),{model:e.model,router:e.router})&&card.querySelectorAll('[data-pool]').length===pools.length&&pools.every(p=>{
      const x=e.engines[p];
      return x.tp_size*x.attention_dp_size===s.gpus_per_worker[p]&&stated(card.querySelector('[data-pool="'+p+'"]'),{system:x.system,backend:x.backend+' '+x.backend_version,gpus:s.gpus_per_worker[p],tp:x.tp_size,'attention-dp':x.attention_dp_size,moe:x.moe_tp_size+' / '+x.moe_ep_size,args:settings(x.extra_args),runtime:settings(x.runtime)});
     });
     // The GPUs: Static's fleet, the ceiling worked out from it, and the bounds of every pool, whole lines.
     const most=Math.max(...Object.values(s.gpus_per_worker)),extra=policy.gpu_budget_extra_workers,ceiling=Number.isInteger(extra)?[s.baseline_gpus+extra*most,s.baseline_gpus+' + '+extra+' × '+most]:[policy.gpu_budget_multiplier*s.baseline_gpus,policy.gpu_budget_multiplier+' × '+s.baseline_gpus];
     const fleet=pools.map(p=>s.initial_workers[p]+' '+(p==='aggregate'?'shared':p)+' '+(s.initial_workers[p]===1?'worker':'workers')+' × '+s.gpus_per_worker[p]+' GPUs').join(' + ')+' = '+pools.reduce((sum,p)=>sum+s.initial_workers[p]*s.gpus_per_worker[p],0)+' GPUs';
     const gpus=ceiling[0]===s.gpu_budget&&texts('[data-gpus]>div')===['Static: '+fleet,'Ceiling: '+ceiling[0]+' GPUs = '+ceiling[1]+' · Minimum: '+s.min_gpus+' GPUs',pools.map(p=>pool(p)+': '+s.min_workers[p]+'–'+s.max_workers[p]+' workers ('+s.min_workers[p]*s.gpus_per_worker[p]+'–'+s.max_workers[p]*s.gpus_per_worker[p]+' GPUs)').join(' · ')].join('|');
     const named=texts('h3>*')===[c.case_id+' ↗',c.topology==='agg'?'Aggregated':'Disaggregated',c.regime==='HT'?'HT · throughput':'LC · latency',c.size].join('|')&&card.querySelector('h3 a[href="traces.html#'+c.case_id+'"]')!==null&&card.closest('[data-dataset]').dataset.dataset===c.dataset;
     return !(load&&sla&&engine&&gpus&&named);
    }).map(c=>c.case_id)};
   })()`);
   assert.deepEqual(cards,{guide:true,short:['A-HT-L04','A-LC-L04','D-HT-L04','D-LC-L04'],mismatches:[]});
   // Some of it in the words of the page: a trace whose shorter last bucket is its highest, a pool of each kind,
   // and a length that rounds up to its larger unit.
   const text=name=>evaluate(`[...document.querySelectorAll('${name}')].map(e=>e.textContent)`);
   assert.deepEqual(await text('[data-trace="D-HT-L04"] [data-load]>div'),['Requests45,191','Length17 min 2 s','Mean rate44.22 req/s','Peak rate · highest full 5 s bucket57.6 req/s']);
   assert.deepEqual(await evaluate(`['A-HT-S01','D-HT-S03','D-LC-L05'].map(id=>[...document.querySelectorAll('[data-trace="'+id+'"] .load-y')].map(e=>e.textContent).concat(document.querySelector('[data-trace="'+id+'"] [data-load]>div:last-child').lastChild.textContent))`),[['11.94','5.97','0','11.94 req/s'],['62.37','31.18','0','62.37 req/s'],['15.99','7.997','0','15.99 req/s']]);
   assert.deepEqual(await text('[data-trace="D-LC-L05"] [data-pool],[data-trace="D-LC-L05"] [data-gpus]>div'),['Prefill: GPUs per worker 4 · TP 4 · Attention DP 1 · MoE TP / EP 4 / 1','Decode: GPUs per worker 8 · TP 8 · Attention DP 1 · MoE TP / EP 8 / 1','Static: 12 prefill workers × 4 GPUs + 4 decode workers × 8 GPUs = 80 GPUs','Ceiling: 104 GPUs = 80 + 3 × 8 · Minimum: 12 GPUs','Prefill: 1–24 workers (4–96 GPUs) · Decode: 1–12 workers (8–96 GPUs)']);
   assert.deepEqual(await text('[data-trace="A-HT-S01"] [data-pool]'),['Shared pool: GPUs per worker 8 · TP 1 · Attention DP 8 · MoE TP / EP 1 / 8']);
   assert.deepEqual(await evaluate(`allCases.filter(c=>c.duration_s>7190&&c.duration_s<7200).map(c=>document.querySelector('[data-trace="'+c.case_id+'"] [data-load]>div:nth-child(2)').textContent).filter((t,i,all)=>all.indexOf(t)===i)`),['Length2 h']);
   // The filters leave the traces they name, and the datasets that still have one.
   const filtered=async(topology,regime,query='')=>{
    await evaluate(`(()=>{document.querySelector('button[data-topology="${topology}"]').click();document.querySelector('button[data-regime="${regime}"]').click();const search=document.getElementById('dataset-search');search.value='${query}';search.dispatchEvent(new Event('input'));})()`);
    const [datasets,traces]=await visible();
    assert(await evaluate(`[...document.querySelectorAll('[data-trace]')].every(card=>{const c=allCases.find(c=>c.case_id===card.dataset.trace);return (card.getClientRects().length>0)===(('${topology}'==='all'||c.topology==='${topology}')&&('${regime}'==='all'||c.regime==='${regime}')&&(c.case_id+' '+c.dataset+' '+c.source_id).toLowerCase().includes('${query}'.trim().toLowerCase()));})&&[...document.querySelectorAll('[data-dataset]:not(.hidden)')].every(panel=>{const all=panel.querySelectorAll('[data-trace]').length,left=panel.querySelectorAll('[data-trace]:not(.hidden)').length;return panel.querySelector('[data-dataset-count]').textContent===(left===all?'':left+' of '+all+' traces shown');})&&document.querySelector('button[data-topology="${topology}"]').getAttribute('aria-pressed')==='true'&&document.querySelector('button[data-regime="${regime}"]').getAttribute('aria-pressed')==='true'&&document.getElementById('dataset-count').textContent.${traces?`startsWith('Showing ${traces} of 60 traces in ${datasets} of 11 datasets')`:`startsWith('No traces match')`}`),`Datasets filter ${topology} ${regime} ${query}`);
    return [datasets,traces];
   };
   for(const topology of ['agg','disagg']){
    assert.deepEqual(await filtered(topology,'all'),[11,30]);
    for(const regime of ['HT','LC'])assert.equal((await filtered(topology,regime))[1],15);
   }
   for(const regime of ['HT','LC'])assert.equal((await filtered('all',regime))[1],30);
   assert.deepEqual(await filtered('all','all','RAGPulse'),[1,8]);
   assert.deepEqual(await filtered('disagg','LC','d-lc-l05'),[1,1]);
   assert.deepEqual(await filtered('all','all','  ragpulse '),[1,8]);
   assert.deepEqual(await filtered('all','all','no-such-trace'),[0,0]);
   // Back from a trace returns to the traces that were shown.
   const kept=await filtered('all','LC','Mooncake');
   await evaluate(`document.querySelector('[data-trace]:not(.hidden) h3 a').click()`);
   for(let i=0;i<100&&!await evaluate(`location.pathname.endsWith('/traces.html')&&document.readyState==='complete'`).catch(()=>false);i++)await new Promise(resolve=>setTimeout(resolve,50));
   await evaluate(`history.back()`);
   for(let i=0;i<100&&!await evaluate(`location.pathname.endsWith('/datasets.html')&&document.readyState==='complete'&&typeof report!=='undefined'&&!!document.getElementById('dataset-count')`).catch(()=>false);i++)await new Promise(resolve=>setTimeout(resolve,50));
   assert.deepEqual([await evaluate(`[document.getElementById('dataset-search').value,document.querySelector('button[data-regime][aria-pressed="true"]').dataset.regime,document.querySelector('button[data-topology][aria-pressed="true"]').dataset.topology]`),await visible()],[['Mooncake','LC','all'],kept],'Datasets filters after Back');
   assert.deepEqual(await filtered('all','all'),[11,60]);
   // The traces of a dataset stand side by side where the window has room, and every chart fills its card. A
   // setting and a latency target stay on one line, number and unit together.
   for(const [width,least,most,chart] of [[320,1,1,180],[360,1,1,220],[390,1,1,220],[650,1,1,220],[1280,2,3,220],[2560,3,8,220]]){
    await resize(width);
    const layout=await evaluate(`(()=>{const cards=[...document.querySelector('[data-dataset]').querySelectorAll('[data-trace]')].map(c=>c.getBoundingClientRect());return {page:document.documentElement.scrollWidth,whole:[...document.querySelectorAll('[data-fact]:not([data-fact="args"]),[data-sla] strong')].every(fact=>new Set([...fact.getClientRects()].map(line=>line.top)).size===1),row:cards.filter(b=>b.top===cards[0].top).length,inside:cards.every(b=>b.left>=0&&b.right<=${width}),charts:[...document.querySelectorAll('.load-plot')].every(p=>{const b=p.getBoundingClientRect(),g=p.querySelector('svg').getBoundingClientRect();return b.width>=${chart}&&Math.abs(g.width-b.width)<1&&Math.round(g.height)===112&&[...p.parentNode.querySelectorAll('.load-y,.load-x span,.load-peak')].every(t=>{const r=t.getBoundingClientRect(),card=p.closest('[data-trace]').getBoundingClientRect();return r.left>=card.left&&r.right<=card.right;});})};})()`);
    assert(layout.page<=width&&layout.whole&&layout.row>=least&&layout.row<=most&&layout.inside&&layout.charts,`Datasets layout at ${width} px: ${JSON.stringify(layout)}`);
   }
   await call('Emulation.clearDeviceMetricsOverride');
  }
  if(filename==='traces.html'){
   // Every trace: the table ranks the saved scores, with the planners that have none below them, and the arrival
   // series is the whole trace. A chart is drawn for the arrivals and for every kind of series a planner of the
   // trace has: a trace with no series, its Static replay pending too, shows its arrivals alone.
   assert(await evaluate(`document.querySelectorAll('#trace-select option').length===60&&allCases.length===60`));
   const mismatches=await evaluate(`allCases.filter(c=>{
    showTrace(c.case_id,true);
    const all=[...document.querySelectorAll('#trace-leaderboard tbody tr')],rows=all.filter(r=>c.rows[r.dataset.planner].status==='completed'),scores=rows.map(r=>c.rows[r.dataset.planner].metrics.goodput_per_gpu);
    const ranks=rows.map(r=>Number(r.dataset.rank)),expected=scores.map(s=>scores.filter(o=>o>s).length+(scores.filter(o=>o===s).length+1)/2);
    const arrivals=traces.arrivals[c.case_id].counts.reduce((a,b)=>a+b,0);
    const lines=Object.entries(traceState.data.lines).filter(([p])=>!traceState.hidden.has(p)).map(([,line])=>line.series),kinds=['queued','ttft_ms','itl_ms','kv_utilization','cache_reuse',...(c.topology==='disagg'?['ready_prefill']:[]),'ready_decode','gpus'];
    const panels=1+kinds.filter(k=>lines.some(s=>s[k]?.some(v=>v!=null))).length;
    const drawn=traceState.panels.length===panels&&traceState.panels.every(p=>{const g=p.canvas.getContext('2d').getImageData(0,0,p.canvas.width,p.canvas.height).data;for(let i=3;i<g.length;i+=4)if(g[i])return true;return false;});
    return !(all.length===6&&rows.every((r,i)=>r===all[i])&&all.slice(rows.length).every(r=>!('rank' in r.dataset)&&!!r.querySelector('.badge.fail'))&&scores.every((s,i)=>i===0||scores[i-1]>=s)&&ranks.every((r,i)=>r===expected[i])&&arrivals===c.requests&&location.hash==='#'+c.case_id&&drawn);
   }).map(c=>c.case_id)`);
   assert.deepEqual(mismatches,[]);
   // A latency that a run does not report is shown as missing in the table, not as zero.
   assert.deepEqual(await evaluate(`(()=>{
    const c=allCases.find(c=>report.core.some(p=>c.rows[p].status==='completed'&&traces.details[c.case_id+'-'+p])),p=report.core.find(p=>c.rows[p].status==='completed'&&traces.details[c.case_id+'-'+p]);
    const detail=traces.details[c.case_id+'-'+p],metrics=c.rows[p].metrics,saved=[detail.p95_e2e_latency_ms,metrics.mean_itl_ms];
    detail.p95_e2e_latency_ms=metrics.mean_itl_ms=null;showTrace(c.case_id,true);
    const cells=[...document.querySelector('#trace-leaderboard tbody tr[data-planner="'+p+'"]').cells].map(cell=>cell.textContent);
    [detail.p95_e2e_latency_ms,metrics.mean_itl_ms]=saved;showTrace(c.case_id,true);
    return [cells[10],cells[11]];
   })()`),['—','—'],'unreported latency on the Traces tab');
   // A length is rounded to its smaller unit, not cut off.
   assert.deepEqual(await evaluate(`[7199.464,7191.734,86400,90061,3537,1022.025,59.6,45,0].map(traceLength)`),['2 h','2 h','1 d','1 d 1 h','58 min 57 s','17 min 2 s','1 min','45 s','0 s']);
   // A planner's line is its own saved telemetry, or absent: nothing is drawn for a run without a series, nor
   // for a planner without a completed result.
   assert(await evaluate(`allCases.every(c=>report.core.every(p=>{const d=traceData(c).lines[p],t=traces.timelines[c.case_id+'-'+p];return c.rows[p].status!=='completed'?d===undefined:t?d.measured&&d.series===t:p==='static'?d&&!d.measured&&Object.keys(d.series).sort().join()==='gpus,ready_decode,ready_prefill':d===undefined;}))`));
   // Controls: hiding a planner, which keeps the keyboard on its checkbox through the redraw, the value scales,
   // the period shown by button and key, and following the address.
   const controls=await evaluate(`(async()=>{
    showTrace('D-HT-L01',true);
    const before=traceState.panels.map(p=>p.key).join();
    const toggle=document.querySelector('[data-trace-planner="static"]');toggle.focus();toggle.click();
    const hidden=traceState.hidden.has('static')&&traceState.panels.every(p=>p.lines.every(l=>l.planner!=='static'));
    const focused=document.activeElement.matches('[data-trace-planner="static"]:not(:checked)');
    document.querySelector('[data-trace-planner="static"]').click();
    const restored=!traceState.hidden.has('static')&&traceState.panels.map(p=>p.key).join()===before;
    document.getElementById('trace-log').click();const log=traceState.log;document.getElementById('trace-log').click();
    const c=traceCase(),full=c.duration_s,id=name=>document.getElementById(name),shown=(from,to)=>{const [x0,x1]=traceWindow();return Math.abs(x0-from)<1e-6*full&&Math.abs(x1-to)<1e-6*full;};
    traceSetView(full/4,full/2);
    const zoomed=!id('trace-reset').disabled&&shown(full/4,full/2)&&id('trace-range').textContent===traceClock(full/4)+' – '+traceClock(full/2)+' ('+traceLength(full/4)+')';
    const top=p=>traceScale(p).ticks.at(-1),fitted=traceState.panels.map(top);
    id('trace-fit').click();const whole=traceState.panels.map(top),unfitted=!traceState.fit;id('trace-fit').click();
    const fit=unfitted&&traceState.fit&&fitted.every((v,i)=>v<=whole[i])&&fitted.some((v,i)=>v<whole[i]);
    id('trace-in').click();const nearer=shown(full*5/16,full*7/16);
    id('trace-out').click();const farther=shown(full/4,full/2);
    id('trace-right').click();const later=shown(full*3/8,full*5/8);
    for(let i=0;i<4;i++)id('trace-left').click();
    const earliest=shown(0,full/4)&&id('trace-left').disabled&&!id('trace-right').disabled;
    const key=name=>id('trace-charts').dispatchEvent(new KeyboardEvent('keydown',{key:name,bubbles:true,cancelable:true}));
    key('ArrowRight');key('-');const keyed=shown(0,full/2);
    key('+');key('+');
    for(let i=0;i<40;i++)id('trace-in').click();
    const [x0,x1]=traceWindow(),least=Math.abs(x1-x0-4*traceState.data.width)<1e-6*full&&id('trace-in').disabled&&x0>=0&&x1<=full;
    // The time axis names the moments it marks, whatever the period.
    const ticks=traceTicks(c,x0,x1,9),labelled=ticks.ticks.length>=2&&ticks.ticks.every(t=>t>=x0-1e-6&&t<=x1+1e-6)&&new Set(ticks.ticks.map(ticks.label)).size===ticks.ticks.length;
    key('0');
    const reset=traceState.view===null&&id('trace-reset').disabled&&id('trace-out').disabled&&id('trace-range').textContent.startsWith('Whole trace');
    location.hash='#A-LC-S10';await new Promise(resolve=>setTimeout(resolve,50));
    const followed=traceState.caseId==='A-LC-S10'&&document.getElementById('trace-select').value==='A-LC-S10';
    document.getElementById('trace-next').click();
    return {hidden,focused,restored,log,zoomed,fit,nearer,farther,later,earliest,keyed,least,labelled,reset,followed,next:traceState.caseId!=='A-LC-S10'};
   })()`);
   assert.deepEqual(controls,{hidden:true,focused:true,restored:true,log:true,zoomed:true,fit:true,nearer:true,farther:true,later:true,earliest:true,keyed:true,least:true,labelled:true,reset:true,followed:true,next:true});
   // The pointer itself: the wheel zooms around it and moves sideways, a drag picks a period or moves along
   // the trace, the strip's window can be dragged, and a double-click returns to the whole trace.
   await call('Emulation.setDeviceMetricsOverride',{width:1280,height:900,deviceScaleFactor:1,mobile:false});
   await evaluate(`showTrace('D-HT-L01',true);traceState.panels[0].canvas.scrollIntoView({block:'center'})`);
   await new Promise(resolve=>setTimeout(resolve,400));
   const area=await evaluate(`(()=>{const b=traceState.panels[0].canvas.getBoundingClientRect(),n=document.getElementById('trace-nav').getBoundingClientRect();return {left:b.left+traceMargin.left,width:b.width-traceMargin.left-traceMargin.right,y:b.top+b.height/2,strip:n.top+n.height/2,full:traceCase().duration_s};})()`);
   const at=share=>area.left+area.width*share,view=()=>evaluate(`traceWindow()`);
   const mouse=(type,x,y,options={})=>call('Input.dispatchMouseEvent',{type,x,y,button:'left',buttons:type==='mouseReleased'?0:1,clickCount:1,...options});
   const drag=async(from,to,y)=>{await mouse('mousePressed',at(from),y);await mouse('mouseMoved',at((from+to)/2),y);await mouse('mouseMoved',at(to),y);await mouse('mouseReleased',at(to),y);};
   const close=(actual,expected)=>assert(actual.every((v,i)=>Math.abs(v-expected[i])<2e-3*area.full),JSON.stringify({actual,expected}));
   await call('Input.dispatchMouseEvent',{type:'mouseWheel',x:at(.25),y:area.y,deltaX:0,deltaY:-120});
   let shown=await view(),span=shown[1]-shown[0];
   assert(span<area.full&&span>area.full/2);close([shown[0]+span/4],[area.full/4]);
   await call('Input.dispatchMouseEvent',{type:'mouseWheel',x:at(.25),y:area.y,deltaX:area.width/10,deltaY:0});
   close(await view(),[shown[0]+span/10,shown[1]+span/10]);
   shown=await view();
   await drag(.25,.75,area.y);
   close(await view(),[shown[0]+span/4,shown[0]+span*3/4]);
   shown=await view();span=shown[1]-shown[0];
   await evaluate(`document.querySelector('[data-trace-mode="pan"]').click()`);
   assert(await evaluate(`traceState.mode==='pan'&&document.getElementById('trace-charts').classList.contains('pan')&&document.querySelector('[data-trace-mode="pan"]').getAttribute('aria-pressed')==='true'`));
   await drag(.5,.25,area.y);
   close(await view(),[shown[0]+span/4,shown[1]+span/4]);
   shown=await view();
   await mouse('mousePressed',at(.5),area.y,{modifiers:8});await mouse('mouseMoved',at(.75),area.y,{modifiers:8});await mouse('mouseReleased',at(.75),area.y,{modifiers:8});
   close(await view(),[shown[0]+span/2,shown[0]+span*3/4]);
   shown=await view();span=shown[1]-shown[0];
   const middle=(shown[0]+shown[1])/2/area.full;
   await drag(middle,middle-.1,area.strip);
   close(await view(),[shown[0]-area.full/10,shown[1]-area.full/10]);
   await mouse('mousePressed',at(.9),area.strip);await mouse('mouseReleased',at(.9),area.strip);
   close(await view(),[area.full*.9-span/2,area.full*.9+span/2]);
   await evaluate(`document.querySelector('[data-trace-mode="zoom"]').click()`);
   await mouse('mousePressed',at(.5),area.y);await mouse('mouseReleased',at(.5),area.y);
   await mouse('mousePressed',at(.5),area.y,{clickCount:2});await mouse('mouseReleased',at(.5),area.y,{clickCount:2});
   assert(await evaluate(`traceState.view===null&&traceState.mode==='zoom'&&traceState.drag===null`));
   // Two fingers each keep the moment of the trace they touched, so spreading them zooms in.
   await call('Emulation.setTouchEmulationEnabled',{enabled:true,maxTouchPoints:2});
   const touch=(type,points)=>call('Input.dispatchTouchEvent',{type,touchPoints:points.map(([share,id])=>({x:at(share),y:area.y,id}))});
   await touch('touchStart',[[.4,1]]);await touch('touchStart',[[.4,1],[.6,2]]);await touch('touchMove',[[.3,1],[.7,2]]);await touch('touchEnd',[]);
   close(await view(),[area.full/4,area.full*3/4]);
   await call('Emulation.setTouchEmulationEnabled',{enabled:false});
   await evaluate(`showTrace('D-HT-L01',true)`);
   await call('Emulation.clearDeviceMetricsOverride');
  }
  // No page scrolls sideways on a phone or in a narrow window.
  const fitted=`[...document.querySelectorAll('.pareto-plot svg')].every(s=>s.viewBox.baseVal.width===s.parentNode.clientWidth&&Math.abs(s.getBoundingClientRect().width-s.parentNode.clientWidth)<1)`;
  for(const width of [360,390,650]){
   await resize(width,844);
   assert(await evaluate(`document.documentElement.scrollWidth<=${width}&&${fitted}`),filename+' overflow at '+width);
  }
  // The content follows the window: it fills a wide one, and the charts are drawn again at their new width.
  await resize(2560,1300);
  assert(await evaluate(`document.documentElement.scrollWidth<=2560&&app.getBoundingClientRect().width===2560&&[...document.querySelectorAll('canvas')].every(c=>c.width===c.clientWidth)&&${fitted}`),filename+' wide window');
  await call('Emulation.clearDeviceMetricsOverride');
  checks.push({page:filename,status:'passed',sha256:digest});
 }
 assert.equal(exceptions.length,0,JSON.stringify(exceptions));
 // The receipt names the bytes that passed: a page rebuilt while it was checked gets none, and a receipt whose
 // digests differ from the pages beside it is of an earlier build.
 for(const check of checks)assert.equal(await sha256(check.page),check.sha256,check.page+' changed during the check');
 const record={checked_at:new Date().toISOString(),checks,exceptions};
 await writeFile(path.join(root,'browser-validation.json'),JSON.stringify(record,null,2)+'\n');
 console.log(JSON.stringify(record));
}catch(error){console.error(JSON.stringify({exceptions}));throw error;}
finally{await call('Page.close').catch(()=>{});socket.close();}
