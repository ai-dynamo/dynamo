// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
// Capture the figures of the Planner Gym README from the saved pages, through Chrome DevTools.
//
//   google-chrome --headless=new --remote-debugging-port=9222 --use-angle=swiftshader --enable-unsafe-swiftshader &
//   CHROME_ENDPOINT=http://127.0.0.1:9222 node capture_figures.mjs
//
// Start Chrome with software GL as above and without --disable-gpu: otherwise the backdrop of the
// dialog in diagnosis.png is not blurred, and the script does not notice.
//
// Each figure is one region of one page, in the light theme. Numbered marks are drawn on the page
// before the capture; the README explains every number. Run it again after publishing results, so
// the figures show the saved numbers. The figures are written together, once every one of them is
// captured: a run that stops leaves the saved figures as they were.
import assert from 'node:assert/strict';
import {mkdir, mkdtemp, rename, rm, writeFile} from 'node:fs/promises';
import {fileURLToPath, pathToFileURL} from 'node:url';
import path from 'node:path';

const root=path.dirname(fileURLToPath(import.meta.url));
const out=path.join(root,'../../docs/images/leaderboard');
const endpoint=process.env.CHROME_ENDPOINT || 'http://127.0.0.1:9247';
// The trace the README follows through the tabs, the search that leaves it and its counterpart on disaggregated
// serving on the Datasets tab, and the period its charts show.
const trace='A-HT-S03',counterpart='D-HT-S03',search='HT-S03',period=[8*3600,14*3600],hover={panel:'ready_decode',share:.62};
// The red result that the two Latency & SLO figures show, as the cell of its heatmap: one with a saved diagnosis, on
// the counterpart when that has one, else the first of the page. The run prints which one it took.
const red=`(document.querySelector('.heat td[data-diagnose-case="${counterpart}"]')||document.querySelector('.heat td[data-diagnose-case]'))`;
const card=`[data-trace="${trace}"]`;

// Scripts that run in the page before its marks are drawn; what one returns is printed. A mark that no fixed
// selector finds gets a name here: name(element,'x') makes the element [data-figure="x"], and spot(x,y,'x') puts an
// empty one at a point of the page.
const helpers=`const name=(element,as)=>{if(!element)throw new Error('No element to name '+as);element.dataset.figure=as;return element;},
 spot=(x,y,as)=>{const at=document.body.appendChild(document.createElement('i'));at.style.cssText='position:absolute;left:'+(x+scrollX)+'px;top:'+(y+scrollY)+'px';return name(at,as);},
 diagnosed=()=>{const cell=${red};if(!cell)throw new Error('No red result with a saved diagnosis: the two Latency & SLO figures need one');return cell;},
 told=cell=>report.planners[cell.dataset.diagnosePlanner]+' on '+cell.dataset.diagnoseCase;`;
const prepare={
 // The last tab of the row.
 overview:`name([...document.querySelectorAll('.subnav a:not([hidden])')].at(-1),'tabs');`,
 // The planner mean that stands furthest from the others, marked on the side of its name away from its dot; and
 // the key of the front under the chart, a line or the ring of its only planner.
 pareto:`const marks=[...document.querySelectorAll('.pareto-mark')],at=m=>[+m.getAttribute('cx'),+m.getAttribute('cy')],far=m=>Math.min(...marks.filter(o=>o!==m).map(o=>Math.hypot(at(o)[0]-at(m)[0],at(o)[1]-at(m)[1])));
 const mean=marks.reduce((a,b)=>far(b)>far(a)?b:a),dot=mean.getBoundingClientRect(),label=document.querySelector('.pareto-label[data-planner="'+mean.dataset.planner+'"]').getBoundingClientRect();
 spot(label.left+label.width/2<dot.left?label.left-30:label.right+16,label.top+label.height/2,'mean');
 name(document.querySelector('.pareto .footnote :is(.key-front,.key-ring)').parentNode,'front');`,
 // The chart that has the red result, then the dialog its cell opens.
 latency:`const cell=diagnosed();name(cell.closest('section'),'chart');return told(cell);`,
 diagnosis:`const cell=diagnosed();cell.click();return told(cell);`,
 // The search, and the engine and GPUs of the traces it leaves, unfolded.
 datasets:`const box=document.getElementById('dataset-search');box.value='${search}';box.dispatchEvent(new Event('input',{bubbles:true}));for(const more of document.querySelectorAll('.trace-card:not(.hidden) details.trace-more'))more.open=true;return document.getElementById('dataset-count').textContent;`,
 // The table behind the bars, unfolded.
 table:`document.querySelector('#trace-leaderboard details.numbers').open=true;`,
 behavior:`traceSetView(${period[0]},${period[1]});const c=document.querySelector('[data-trace-panel="${hover.panel}"] canvas'),b=c.getBoundingClientRect();c.dispatchEvent(new PointerEvent('pointermove',{bubbles:true,pointerType:'mouse',clientX:b.left+b.width*${hover.share},clientY:b.top+b.height*.45}));`,
};

// page: the saved page. prepare: script run first. from, to: the region runs from the top of one
// element to the bottom of the other. frame: the element giving the width (the page content by
// default). marks: numbered in order; each sits beside its element's content, at the given
// fractions of its box plus an offset in pixels.
const figures=[
 {name:'overview',page:'index.html',prepare:prepare.overview,from:'.hubhead',to:'.overview-card',marks:[
  {on:'.crumbs a',x:0,dx:-18},{on:'[data-figure="tabs"]',x:1,dx:22,box:true},{on:'#themeBtn',x:0,dx:-20,box:true},
  {on:'[data-open-help]',x:.5,y:1,dy:17,box:true},{on:'.stat.leader .stat-value',x:1,dx:18},
  {on:'.rank-legend span:last-child',x:1,dx:18},{on:'.rank-head span:nth-child(4)',x:0,dx:-19},
  {on:'.overview-card .primary-link',x:0,dx:-17,box:true},{on:'.overview-card details.numbers summary',x:1,dx:18}]},
 {name:'topology-ranking',page:'aggregated.html',from:'.filterbar',to:'#core-ranking',marks:[
  {on:'.segmented',x:1,dx:20,box:true},{on:'#view-summary .stat:nth-child(2) .stat-value',x:1,dx:18},
  {on:'#core-ranking .rank-legend span:last-child',x:1,dx:18},
  {on:'#core-ranking .rank-head span:nth-child(4)',x:.5,y:0,dy:-14},{on:'#core-ranking .rank-head span:nth-child(5)',x:.5,y:0,dy:-14},
  {on:'#core-ranking .rank-head span:nth-child(6)',x:.5,y:0,dy:-14},{on:'#core-ranking details.numbers summary',x:1,dx:18}]},
 {name:'pareto',page:'aggregated.html',prepare:prepare.pareto,from:'section.pareto',to:'section.pareto',marks:[
  {on:'#pareto-trace',x:1,dx:20,box:true},{on:'.pareto-legend button:last-child',x:1,dx:20,box:true},
  {on:'.pareto-axis',x:1,dx:16},{on:'.pareto-axis.x',x:0,dx:-16},
  {on:'[data-figure="mean"]',box:true},{on:'[data-figure="front"]',x:1,dx:16},
  {on:'.pareto-table th:first-child',x:1,dx:16}]},
 {name:'topology-cases',page:'aggregated.html',from:'section:has(#case-heat)',to:'section:has(#case-heat)',marks:[
  {on:'#search',x:1,dx:-22,box:true},{on:'#case-heat .heat-legend span:last-child',x:1,dx:18},
  {on:`.heat-col[data-case="${trace}"]`,x:.5,y:0,dy:-13,box:true},{on:'#case-heat tbody tr:first-child .trace-name',x:1,dx:17},
  {on:'section:has(#case-heat) details.numbers summary',x:1,dx:18}]},
 {name:'latency',page:'latency.html',prepare:prepare.latency,from:'.latency-top',to:'[data-figure="chart"]',marks:[
  {on:'#latency-summary h2',x:1,dx:18},{on:'#latency-guide h2',x:1,dx:18},
  {on:'.segmented:has([data-heat-metric])',x:1,dx:20,box:true},{on:'#latency-legend .lead',x:0,dx:-18},
  {on:'[data-figure="chart"] tbody tr:first-child .trace-name',x:1,dx:17},{on:'[data-figure="chart"] .heat-dx button:last-child',x:1,dx:18},
  {on:'[data-figure="chart"] details.numbers summary',x:1,dx:18}]},
 {name:'diagnosis',page:'latency.html',prepare:prepare.diagnosis,from:'#case-dialog',to:'#case-dialog',frame:'#case-dialog',marks:[]},
 {name:'datasets',page:'datasets.html',prepare:prepare.datasets,from:'[data-trace-id-note]',to:`[data-dataset]:has(${card})`,marks:[
  {on:'.dataset-filters',x:1,dx:20,box:true},{on:`${card} h3 .badge:last-child`,x:1,dx:20,box:true},
  {on:`${card} .load-title`,x:1,dx:16},{on:`${card} [data-sla]`,x:1,dx:16},
  {on:`${card} [data-engine] > div:last-child`,x:1,dx:16},{on:`${card} [data-gpus] div:nth-child(2)`,x:1,dx:16}]},
 {name:'trace-table',page:'traces.html#'+trace,prepare:prepare.table,from:'.trace-controls',to:'#trace-leaderboard',marks:[
  {on:'.trace-picker label',x:0,dx:-16},{on:'#trace-specs [data-resource-policy]',x:1,dx:16},
  {on:'.tbar-head span:nth-child(3)',x:0,dx:-17,box:true},{on:'.tbar-head span:nth-child(4)',x:0,dx:-17,box:true},
  {on:'.tbar-head span:nth-child(5)',x:0,dx:-17,box:true},{on:'.tbar-head span:nth-child(6)',x:0,dx:-17,box:true},
  {on:'#trace-leaderboard details.numbers summary',x:1,dx:18}]},
 {name:'trace-behavior',page:'traces.html#'+trace,prepare:prepare.behavior,from:'#trace-behavior',to:'#trace-behavior',marks:[
  {on:'#trace-legend label:last-child',x:1,dx:18},{on:'.trace-zoom .segmented',x:0,dx:-13,box:true},
  {on:'#trace-fit',x:0,dx:-17,box:true},{on:'#trace-nav',x:0,dx:-13,box:true},
  {on:'[data-trace-panel="ttft_ms"] .trace-panel-title > span',x:0,dx:-17},{on:'#trace-tip',x:1,y:0,dx:2,dy:-2,box:true}]},
];

// Runs in the page: draws the marks and returns the region to capture.
const place=({from,to,frame,marks})=>{
 const box=(selector,whole)=>{
  const element=document.querySelector(selector);
  if(!element)throw new Error('No element for '+selector);
  if(!whole){const range=document.createRange();range.selectNodeContents(element);const text=range.getBoundingClientRect();if(text.width&&text.height)return text;}
  return element.getBoundingClientRect();
 };
 const badges=marks.map((mark,index)=>{
  const at=box(mark.on,mark.box),badge=document.createElement('b');
  badge.textContent=index+1;
  badge.style.cssText=`position:absolute;z-index:50;left:${at.left+scrollX+at.width*(mark.x??0)+(mark.dx??0)-12}px;top:${at.top+scrollY+at.height*(mark.y??.5)+(mark.dy??0)-12}px;width:24px;height:24px;border-radius:50%;background:#c2255c;color:#fff;font:700 14px/24px -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;text-align:center;box-shadow:0 0 0 2px #fff,0 2px 6px #0005;pointer-events:none`;
  return document.body.appendChild(badge);
 });
 // The region stays inside the page: a capture reaching outside it is not taken at the device scale.
 const first=box(from,true),last=box(to,true),width=box(frame||'#app',true),margin=frame?18:10;
 const x=Math.max(0,width.left-margin),y=Math.max(0,first.top+scrollY-margin);
 const region={x,y,width:Math.min(innerWidth,width.right+margin)-x,height:last.bottom+scrollY+margin-y,scale:1};
 // Every mark is inside the region with its white rim.
 badges.forEach((badge,index)=>{
  const at=badge.getBoundingClientRect(),left=at.left+scrollX-2,top=at.top+scrollY-2;
  if(left<x||top<y||left+28>x+region.width||top+28>y+region.height)throw new Error(`Mark ${index+1} is outside the figure`);
 });
 return region;
};

const target=await (await fetch(endpoint+'/json/new?about:blank',{method:'PUT'})).json();
const socket=new WebSocket(target.webSocketDebuggerUrl);
let nextId=0;
const pending=new Map(),exceptions=[];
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
  const id=++nextId,timer=setTimeout(()=>{pending.delete(id);reject(new Error('CDP timeout: '+method));},30000);
  pending.set(id,{resolve,reject,timer});socket.send(JSON.stringify({id,method,params}));
 });
}
async function evaluate(expression){
 const value=await call('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true});
 assert(!value.exceptionDetails,value.exceptionDetails?.exception?.description||JSON.stringify(value.exceptionDetails));return value.result.value;
}
const settle=()=>evaluate(`new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(()=>setTimeout(resolve,150))))`);
// The content of a page is a column of at most 1,240 px, and this window gives every figure that layout. Twice the
// pixels of the layout, so text stays sharp at the width of a README.
const view=height=>call('Emulation.setDeviceMetricsOverride',{width:1280,height,deviceScaleFactor:2,mobile:false});
await call('Runtime.enable');await call('Page.enable');
// No scrollbar takes width from the page: every figure is laid out 1,280 px wide.
await call('Emulation.setScrollbarsHidden',{hidden:true});
const shots=[];
try{
 for(const figure of figures){
  await view(900);
  await call('Page.navigate',{url:'about:blank'});
  await call('Page.navigate',{url:pathToFileURL(path.join(root,figure.page.split('#')[0])).href+(figure.page.includes('#')?'#'+figure.page.split('#')[1]:'')});
  for(let i=0;;i++){
   if(await evaluate(`document.readyState==='complete'&&typeof report!=='undefined'&&document.getElementById('app').textContent.length>100`))break;
   assert(i<100,'Page did not render: '+figure.page);
   await new Promise(resolve=>setTimeout(resolve,50));
  }
  // The view grows to the whole page, so the region is captured exactly as it is laid out.
  await view(Math.max(900,Math.ceil(await evaluate(`document.documentElement.scrollHeight`))));
  await settle();
  // The figures are of the light theme, whatever theme this Chrome last chose on a page.
  await evaluate(`setTheme('light',false)`);
  const chosen=figure.prepare&&await evaluate(`(()=>{${helpers}${figure.prepare}})()`);
  if(chosen)console.log(`${figure.name}: ${chosen}`);
  await settle();
  const clip=await evaluate(`(${place})(${JSON.stringify(figure)})`);
  await settle();
  const shot=await call('Page.captureScreenshot',{format:'png',clip});
  shots.push({name:figure.name+'.png',data:Buffer.from(shot.data,'base64'),clip});
 }
 assert.equal(exceptions.length,0,JSON.stringify(exceptions));
 await mkdir(out,{recursive:true});
 // Every figure is written beside the saved ones first and moved into place only when all are written: a write
 // that fails leaves the saved set as it was.
 const staging=await mkdtemp(path.join(out,'.capture-'));
 try{
  for(const {name,data} of shots)await writeFile(path.join(staging,name),data);
  for(const {name,clip} of shots){
   await rename(path.join(staging,name),path.join(out,name));
   console.log(`${name} ${Math.round(clip.width)} x ${Math.round(clip.height)}`);
  }
 }finally{await rm(staging,{recursive:true,force:true});}
}finally{await call('Page.close').catch(()=>{});socket.close();}
