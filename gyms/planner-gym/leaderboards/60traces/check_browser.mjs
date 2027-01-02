// Validate current offline pages, including pending replacements, through Chrome DevTools.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {access, readFile, writeFile} from 'node:fs/promises';
import {fileURLToPath, pathToFileURL} from 'node:url';
import path from 'node:path';

const root=path.dirname(fileURLToPath(import.meta.url));
const endpoint=process.env.CHROME_ENDPOINT || 'http://127.0.0.1:9247';
const target=await (await fetch(endpoint+'/json/new?about:blank',{method:'PUT'})).json();
const socket=new WebSocket(target.webSocketDebuggerUrl);
let nextId=0;
const pending=new Map(),exceptions=[],requests=[],checks=[];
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
 // An error that a page writes to the console counts as an exception.
 if(value.method==='Runtime.consoleAPICalled'&&value.params.type==='error')exceptions.push({text:'console.error',arguments:value.params.args.map(a=>a.value??a.description),url:value.params.stackTrace?.callFrames[0]?.url});
 // Everything a page asks for, to tell what it loads.
 if(value.method==='Network.requestWillBeSent')requests.push(value.params.request.url);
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
// What the checks below work out again from the report, with no function of the page: the marks and the names of the
// planners, the number formats, the ranks of a trace by goodput per GPU among the planners that completed it (planners
// level on a trace share the average rank), the best score of a trace, and a length in two units at most.
// What a reader can see is measured, not read from the markup. A chart is shown when it stands in no folded block,
// takes room, is visible and is not faded out by itself or by anything around it; it is met when, brought into the
// window, the point at its middle is its own. A text is legible when its color is solid and stands out from the
// ground it is on, the first background behind it that is not clear, by a contrast of 3 or more. Colors are compared
// as painted: steps fade when each stands out less from the ground than the one before it.
const tools=`
 const signs=['†','‡','§','¶','‖','#'],notes=report.planner_notes||{},sign=p=>signs[Object.keys(notes).indexOf(p)]||'',name=p=>report.planners[p]+sign(p);
 const number=(x,d=2)=>x==null?'—':x.toLocaleString('en-US',{maximumFractionDigits:d,minimumFractionDigits:d}),percent=x=>x==null?'—':number(x*100,1)+'%';
 const digits=x=>x==null?'—':x===0?'0':x.toLocaleString('en-US',{maximumSignificantDigits:4}),place=x=>x==null?'—':number(x,Number.isInteger(x)?0:1),real=x=>Number.isFinite(x)&&x>=0;
 const every=Object.values(report.pages).flatMap(p=>p.cases),done=(c,p)=>c.rows[p].status==='completed',value=(c,p)=>c.rows[p].metrics.goodput_per_gpu;
 const ranks=c=>{const all=report.core.filter(p=>done(c,p));return Object.fromEntries(all.map(p=>[p,all.filter(q=>value(c,q)>value(c,p)).length+(all.filter(q=>value(c,q)===value(c,p)).length+1)/2]));};
 const best=c=>{const all=report.core.filter(p=>done(c,p));return all.length?Math.max(...all.map(p=>value(c,p))):null;};
 // Scores of one trace that differ read differently: four significant digits, or as many more as it takes.
 const apart=values=>{const all=[...new Set(values.filter(real))],write=d=>x=>x===0?'0':x.toLocaleString('en-US',{maximumSignificantDigits:d});let d=4;while(d<8&&new Set(all.map(write(d))).size<all.length)d++;return write(d);};
 const units=[['d',86400],['h',3600],['min',60],['s',1]];
 const length=s=>{const fine=units[Math.min(3,units.findIndex(u=>s>=u[1])+1)][1];let left=Math.round(s/fine)*fine;return units.map(([unit,size])=>{const n=Math.floor(left/size);left-=n*size;return n?n+' '+unit:'';}).filter(Boolean).join(' ')||'0 s';};
 const shown=e=>{if(!e||e.closest('details:not([open])')||!e.getClientRects().length)return false;const b=e.getBoundingClientRect();if(b.width<1||b.height<1||getComputedStyle(e).visibility!=='visible')return false;for(let n=e;n&&n.nodeType===1;n=n.parentElement)if(Number(getComputedStyle(n).opacity)<.99)return false;return true;};
 const met=e=>{if(!shown(e))return false;const x=scrollX,y=scrollY;e.scrollIntoView({block:'center',inline:'nearest'});const b=e.getBoundingClientRect(),hit=document.elementFromPoint(b.left+b.width/2,b.top+b.height/2);scrollTo(x,y);return !!hit&&e.contains(hit);};
 // A cell of a heatmap stands in the row of its planner and under the column of its trace: the cells of a row name
 // the traces in the order of the columns, and each has the middle of its column's header above it.
 const placed=table=>{const heads=[...table?.querySelectorAll('.heat-col')||[]],wrong=[];for(const row of table?.querySelectorAll('tbody tr')||[]){const cells=[...row.querySelectorAll('td[data-case]')];if(cells.map(c=>c.dataset.case).join()!==heads.map(b=>b.dataset.case).join())wrong.push(row.dataset.planner+': cells not in the order of the columns');else if(cells.some((c,k)=>{const a=c.getBoundingClientRect(),b=heads[k].closest('th').getBoundingClientRect();return c.dataset.planner!==row.dataset.planner||Math.abs(a.left+a.width/2-b.left-b.width/2)>1;}))wrong.push(row.dataset.planner+': a cell of another planner, or a cell that is not under its column');}return wrong;};
 const paint=document.createElement('canvas').getContext('2d',{willReadFrequently:true}),painted=new Map();
 const rgba=color=>{if(!painted.has(color)){paint.clearRect(0,0,1,1);paint.fillStyle='#000';paint.fillStyle=color;paint.fillRect(0,0,1,1);painted.set(color,[...paint.getImageData(0,0,1,1).data]);}return painted.get(color);};
 const bright=color=>{const [r,g,b]=rgba(color).slice(0,3).map(v=>v/255).map(v=>v<=.03928?v/12.92:((v+.055)/1.055)**2.4);return .2126*r+.7152*g+.0722*b;},contrast=(a,b)=>(Math.max(bright(a),bright(b))+.05)/(Math.min(bright(a),bright(b))+.05);
 // The hue of a color in degrees, and how far it is from gray, 0 to 1.
 const hue=color=>{const [r,g,b]=rgba(color).slice(0,3).map(v=>v/255),most=Math.max(r,g,b),span=most-Math.min(r,g,b);return [span?60*(most===r?((g-b)/span+6)%6:most===g?(b-r)/span+2:(r-g)/span+4):0,most?span/most:0];};
 const ground=e=>{for(let n=e;n&&n.nodeType===1;n=n.parentElement){const c=getComputedStyle(n).backgroundColor;if(rgba(c)[3]===255)return c;}return 'rgb(255, 255, 255)';};
 const fill=e=>getComputedStyle(e).backgroundColor,legible=e=>{const c=getComputedStyle(e).color;return shown(e)&&rgba(c)[3]===255&&contrast(c,ground(e))>=3;};
 const fading=(colors,on)=>colors.every((c,i)=>rgba(c)[3]===255&&(!i||contrast(c,on)<contrast(colors[i-1],on)));
 const ordinal=n=>n+(n%100>10&&n%100<14?'th':['th','st','nd','rd'][n%10]||'th'),same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
 const policyTitle=Number.isInteger(report.resource_policy.gpu_budget_extra_workers)?'Static + '+report.resource_policy.gpu_budget_extra_workers+' × max(worker GPUs)':report.resource_policy.gpu_budget_multiplier+'× Static';
 const setup=report.experiment_setup.rows,pool=p=>p==='aggregate'?'Shared pool':p==='prefill'?'Prefill':'Decode';
 const fleet=c=>{const s=setup[c.case_id];return Object.entries(s.initial_workers).map(([p,n])=>n+' '+(p==='aggregate'?'shared':p)+' '+(n===1?'worker':'workers')+' × '+s.gpus_per_worker[p]+' GPUs').join(' + ')+' = '+s.initial_gpus+' GPUs';};
 const limits=c=>{const s=setup[c.case_id];return Object.keys(s.gpus_per_worker).map(p=>pool(p)+': '+s.min_workers[p]+'–'+s.max_workers[p]+' workers ('+s.min_workers[p]*s.gpus_per_worker[p]+'–'+s.max_workers[p]*s.gpus_per_worker[p]+' GPUs)');};
 // The latency rules. A result is red when its good rate is below 20% or a mean is 5 times its limit or more, yellow
 // when its good rate is 50% or less or a mean is above its limit, and without an alert only when all three are
 // known. A number next to a limit is written with the digits that tell it from the limit.
 const signals=(c,row)=>{
  const m=row.metrics||{},good=real(m.good_rate)&&m.good_rate<=1?m.good_rate:null,ttft=real(m.mean_ttft_ms)?m.mean_ttft_ms/c.ttft_ms:null,itl=real(m.mean_itl_ms)?m.mean_itl_ms/c.itl_ms:null;
  const mean=x=>x==null?'missing':x>=5?'red':x>1?'yellow':'clear',one={good:good==null?'missing':good<.2?'red':good<=.5?'yellow':'clear',ttft:mean(ttft),itl:mean(itl)},all=Object.values(one);
  return {m,good,ttft,itl,one,band:all.includes('red')?'red':all.includes('yellow')?'yellow':all.includes('missing')?'missing':'clear'};
 };
 const beside=(x,marks,d)=>{while(d<4&&marks.some(mark=>x!==mark&&number(x,d)===number(mark,d)))d++;return number(x,d);},timesText=x=>beside(x,[1,5],2),rateText=x=>real(x)?beside(x*100,[50,20],1)+'%':'—';
 const bandName={clear:'No alert',yellow:'Yellow',red:'Red',missing:'Incomplete'},bandClass={clear:'b-ok',yellow:'b-warn',red:'b-bad',missing:'miss'},bandKey={clear:'clear',yellow:'over',red:'severe',missing:'missing'};
`;
const derive=body=>evaluate(`(()=>{${tools}${body}})()`);
// The tabs in the order of the navigation, which marks the one shown.
const tabs={'index.html':'Overview','aggregated.html':'Aggregated','disaggregated.html':'Disaggregated','latency.html':'Latency & SLO','datasets.html':'Datasets','traces.html':'Traces'};
// A page is one file: all it may ask for is itself or another tab.
const local=new Set(['about:blank',...Object.keys(tabs).map(filename=>pathToFileURL(path.join(root,filename)).href)]);
async function navigate(filename){
 // Through an empty page, so the file is read again although only the part after # differs.
 await call('Page.navigate',{url:'about:blank'});
 await call('Page.navigate',{url:pathToFileURL(path.join(root,filename)).href});
 for(let i=0;i<100;i++){
  if(await evaluate(`document.readyState==='complete'&&location.pathname.endsWith('/${filename}')&&typeof report!=='undefined'&&document.getElementById('app').textContent.length>100`))return;
  await new Promise(resolve=>setTimeout(resolve,50));
 }
 throw new Error('Page did not render: '+filename);
}
// A chart of goodput per GPU against good rate, against the report. The dots, the planner marks, the front and the
// table are worked out here again from the saved metrics, for the traces and planners the chart says it shows:
// the traces every planner completed or, for one trace, the planners that completed it. What is drawn is then
// measured: positions against the axes, colors, the front line, the labels and the texts. The Overview draws the
// means alone; the Aggregated and Disaggregated tabs add a dot per planner and trace.
async function pareto(key){
 const result=await evaluate(`(()=>{
  const host=document.querySelector('[data-pareto="${key}"]'),picked=host.querySelector('select')?.value||'',svg=host.querySelector('svg'),overview=!host.querySelector('select');
  const regime=document.querySelector('[data-regime][aria-pressed="true"]')?.dataset.regime||'all';
  const planners=report.core.filter(p=>host.querySelector('[data-pareto-planner="'+p+'"][aria-pressed="true"]'));
  const core=report.pages['${key}'].views[regime].core,shared=core.shared_cases,view=report.pages['${key}'].cases.filter(c=>regime==='all'||c.regime===regime);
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
  const num=(e,name)=>Number(e.getAttribute(name)),mark=p=>marks.find(m=>m.dataset.planner===p),color=p=>traceStyle[p].color,name=p=>report.planners[p]+(['†','‡','§','¶','‖','#'][Object.keys(report.planner_notes).indexOf(p)]||'');
  // What is drawn can be seen: it takes room, is visible, and neither it nor anything around it is faded out. The
  // chart is met when, brought into the window, the point at its middle is its own or its tooltip's.
  const visible=e=>{if(!e||!e.getClientRects().length||getComputedStyle(e).visibility!=='visible')return false;const b=e.getBoundingClientRect();if(b.width<1||b.height<1)return false;for(let n=e;n&&n.nodeType===1;n=n.parentElement)if(Number(getComputedStyle(n).opacity)<.99)return false;return true;};
  const met=e=>{const x=scrollX,y=scrollY;e.scrollIntoView({block:'center',inline:'nearest'});const b=e.getBoundingClientRect(),hit=document.elementFromPoint(b.left+b.width/2,b.top+b.height/2);scrollTo(x,y);return !!hit&&(e.contains(hit)||!!hit.closest('.trace-tip'));};
  // The axes as drawn: each ends at 100 and starts at a grid line below the lowest value shown, with 3 points of
  // room under it; on the Overview at the ten below the lowest mean. The first and the last tick give the scale
  // every dot and mark must sit on.
  const ticks=axis=>[...svg.querySelectorAll('text[data-axis="'+axis+'"]')],xs=ticks('x'),ys=ticks('y'),from=[Number(svg.dataset.x0),Number(svg.dataset.y0)];
  const x0=num(xs[0],'x'),x1=num(xs.at(-1),'x'),y0=num(ys[0],'y'),y1=num(ys.at(-1),'y');
  const sits=e=>Math.abs(num(e,'cx')-(x0+(e.dataset.x-from[0])/(100-from[0])*(x1-x0)))<1.6&&Math.abs(num(e,'cy')-(y0+(e.dataset.y-from[1])/(100-from[1])*(y1-y0)))<1.6;
  const low=i=>Math.min(100,...shown.flatMap(p=>overview?[at[p][i]]:values[p].map(v=>v[i])))-3;
  const grid=(list,start,i)=>{const v=list.map(t=>Number(t.textContent)),unit=v[1]-v[0],ten=Math.max(0,Math.min(90,Math.floor(low(i)/10)*10));return v.length>=2&&v[0]===start&&v.at(-1)===100&&[10,20].includes(unit)&&v.every((t,k)=>t===start+k*unit)&&start===(overview?ten-ten%unit:Math.max(0,Math.min(100-unit,Math.floor(low(i)/unit)*unit)));};
  const same=(a,b)=>Math.abs(a-b)<.11;
  // The front as drawn, when it has two planners or more: from its first planner down a step at each planner to
  // the next. A front of one planner is its ring alone.
  const line=(svg.querySelector('.pareto-front')?.getAttribute('d').slice(1).split('L')||[]).map(p=>p.split(' ').map(Number));
  const steps=[...front].sort((p,q)=>at[p][0]-at[q][0]||at[q][1]-at[p][1]).map(mark);
  const stepped=line.length===(steps.length>1?2*steps.length-1:0)&&(steps.length<2||steps.every((m,i)=>same(line[2*i][0],num(m,'cx'))&&same(line[2*i][1],num(m,'cy'))&&(!steps[i+1]||same(line[2*i+1][0],num(m,'cx'))&&same(line[2*i+1][1],num(steps[i+1],'cy')))));
  // Every label names its planner beside a square of the planner's color, on the plot, clear of every mark and of
  // the other labels, within 100 px of its mark. One that does not touch its mark, or that is nearer to another
  // mark, is tied to its own by a line, and no line passes through another label. A window of 640 px or less has
  // no room for every name: there a planner has a label only where it touches its own mark, so no line is drawn;
  // a planner shown alone has all the room, and its label. Two boxes of a label are measured. The line of its
  // text, as the browser lays it out, is what must keep clear of the marks and of the other labels; how high it
  // is depends on the font. Its letters stand 7 px above and below the middle line the label is drawn on, 2 px
  // more above with a note mark, whatever the font: by them a label is on the plot, between its top and the
  // horizontal axis, and nearer to another mark than to its own. The page tells nearer by 0.5 px; with places
  // written to a tenth of a pixel and the width of a name as the chart draws it, a label nearer to another mark
  // by more than 1 px has a line to its own.
  const narrow=matchMedia('(max-width:640px)').matches;
  const boxes=labels.map(l=>{const t=l.getBBox(),k=l.previousElementSibling.getBBox();return {x0:k.x,x1:t.x+t.width,y0:Math.min(t.y,k.y),y1:Math.max(t.y+t.height,k.y+k.height)};});
  const letters=labels.map((l,i)=>({x0:boxes[i].x0,x1:boxes[i].x1,y0:num(l,'y')-7-(l.querySelector('.note-mark')?2:0),y1:num(l,'y')+7}));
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
  const size=frame.width<480?5:6,dotSize=dots.length?num(dots[0],'r'):size/2.4;
  const unlabelled=[];
  if(narrow?labels.length>marks.length||svg.querySelector('line.leader')||marks.length===1&&!labels.length:labels.length!==marks.length)unlabelled.push(labels.length+' labels for '+marks.length+' marks');
  if(new Set(labels.map(l=>l.dataset.planner)).size!==labels.length)unlabelled.push('two labels for one planner');
  labels.forEach((l,i)=>{
   const p=l.dataset.planner,m=mark(p),b=boxes[i],ink=letters[i],key=l.previousElementSibling,tie=svg.querySelector('line.leader[data-planner="'+p+'"]'),say=what=>unlabelled.push(p+' label '+what);
   const away=reach(m,b);
   if(l.textContent!==name(p)||!!l.querySelector('.note-mark')!==!!report.planner_notes[p])say('reads '+l.textContent);
   if(!key.matches('rect.pareto-swatch')||key.getAttribute('fill')!==color(p))say('without a square of its color');
   if(!(ink.x0>=0&&ink.x1<=frame.width+.5&&ink.y0>=-.05&&ink.y1<=y0+1&&b.y0>=ink.y0-4&&b.y1<=ink.y1+4&&l.getAttribute('dominant-baseline')==='central'))say('off the plot');
   if(marks.some(o=>over(b,disc(o))))say('on a mark');
   if(boxes.some((o,j)=>j>i&&over(b,o)))say('on another label');
   if(away>100)say(away+' px from its mark');
   if(!tie&&marks.some(o=>reach(o,ink)<reach(m,ink)-1))say('nearer to another mark, without a line');
   if(!visible(l)||!getComputedStyle(l).fill.startsWith('rgb(')||Number(getComputedStyle(l).fillOpacity)<.99)say('cannot be read');
   if(!(away<=Math.max(size,num(m,'r'))+9||tie&&same(num(tie,'x1'),num(m,'cx'))&&same(num(tie,'y1'),num(m,'cy'))&&num(tie,'x2')>=b.x0-3&&num(tie,'x2')<=b.x1+3&&num(tie,'y2')>=b.y0-3&&num(tie,'y2')<=b.y1+3))say(away+' px from its mark without a line to it');
  });
  // The table: the planners from the highest goodput per GPU. A share of the best planner on one trace is rounded
  // down, so that only the best planner reads 100.
  const share=v=>v.toLocaleString('en-US',{minimumFractionDigits:1,maximumFractionDigits:1})+'%',down=v=>share(v>=100?100:Math.floor(v*10)/10),digits=v=>v===0?'0':v.toLocaleString('en-US',{maximumSignificantDigits:4}),count=n=>n+(n===1?' trace':' traces');
  const rows=[...shown].sort((p,q)=>at[q][1]-at[p][1]||at[q][0]-at[p][0]).map(p=>{const m=values[p][0][2].rows[p].metrics;return [p,name(p),share(at[p][0])+(single?digits(m.goodput_rps)+' req/s':''),(single?down(at[p][1])+digits(m.goodput_per_gpu)+' req/s per GPU':share(at[p][1])),...(single?[]:[String(values[p].length)]),front.includes(p)?'Yes':'No'];});
  const table=[...host.querySelectorAll('.pareto-table tbody tr')],left=picked?0:view.length-shared.length,foot=host.querySelector('.footnote').textContent,alone=single&&shown.length?values[shown[0]][0][2].case_id:'';
  // The bars of the table: the good rate and the goodput per GPU of the row, each as long as its share of the cell.
  const long=(bar,v)=>{const share=Math.max(0,Math.min(100,v)),track=bar.parentNode.getBoundingClientRect();return Math.abs(parseFloat(bar.style.width)-share)<1e-3&&track.width>=20&&Math.abs(bar.getBoundingClientRect().width-track.width*share/100)<1&&bar.getBoundingClientRect().height>=2;};
  const out={expected:{dots:single||overview?0:shown.reduce((sum,p)=>sum+values[p].length,0),marks:[...shown].sort(),front:[...front].sort(),rows,told:count(traces)+' · '+shown.length+' of '+report.core.length+' planners',legend:core.rows.map(r=>r.planner)},
   actual:{dots:dots.length,marks:marks.map(m=>m.dataset.planner).sort(),front:marks.filter(m=>'front' in m.dataset).map(m=>m.dataset.planner).sort(),rows:table.map(r=>[r.dataset.planner,...[...r.cells].map(c=>c.textContent)]),told:host.querySelector('[data-pareto-count]').textContent,legend:[...host.querySelectorAll('[data-pareto-planner]')].map(b=>b.dataset.paretoPlanner)},
   drawn:{
    marks:marks.every(m=>Math.abs(m.dataset.x-at[m.dataset.planner][0])<1e-9&&Math.abs(m.dataset.y-at[m.dataset.planner][1])<1e-9&&(single||Number(m.dataset.n)===values[m.dataset.planner].length)&&sits(m)&&num(m,'r')>=1.5*dotSize&&getComputedStyle(m).stroke!=='none'&&parseFloat(getComputedStyle(m).strokeWidth)>=1),
    // Every mark has a part that no later mark covers: of marks at one place the one on top is drawn smaller.
    clear:marks.every((m,i)=>Array.from({length:24},(_,k)=>k*Math.PI/12).some(a=>marks.slice(i+1).every(o=>Math.hypot(num(m,'cx')+(num(m,'r')-1.2)*Math.cos(a)-num(o,'cx'),num(m,'cy')+(num(m,'r')-1.2)*Math.sin(a)-num(o,'cy'))>=num(o,'r')+1))),
    // One dot for every shown planner on every trace: each dot is one of those pairs, no pair has two, and the
    // number of dots is the number of pairs.
    dots:new Set(dots.map(d=>d.dataset.planner+' '+d.dataset.paretoCase)).size===dots.length&&dots.every(d=>{const v=shown.includes(d.dataset.planner)&&values[d.dataset.planner].find(v=>v[2].case_id===d.dataset.paretoCase);return v&&Math.abs(d.dataset.x-v[0])<1e-9&&Math.abs(d.dataset.y-v[1])<1e-9&&sits(d);}),
    colors:new Set(report.core.map(color)).size===report.core.length&&[...dots,...marks].every(e=>e.getAttribute('fill')===color(e.dataset.planner))&&[...host.querySelectorAll('[data-pareto-planner]')].every(b=>b.querySelector('.pareto-key').style.getPropertyValue('--c')===color(b.dataset.paretoPlanner))&&table.every(r=>r.querySelector('.pareto-key').style.getPropertyValue('--c')===color(r.dataset.planner)),
    front:stepped&&svg.querySelectorAll('.pareto-ring').length===front.length&&[...svg.querySelectorAll('.pareto-ring')].every(ring=>front.some(p=>same(num(ring,'cx'),num(mark(p),'cx'))&&same(num(ring,'cy'),num(mark(p),'cy'))))&&table.every(r=>r.classList.contains('top')===front.includes(r.dataset.planner)),
    labels:!unlabelled.length,
    leaders:[...svg.querySelectorAll('line.leader')].every(l=>labels.every((o,j)=>o.dataset.planner===l.dataset.planner||!through(l,boxes[j]))),
    // Every planner is named by its button and, when it is shown, by its row, with its note mark.
    named:[...host.querySelectorAll('[data-pareto-planner]')].every(b=>b.textContent===name(b.dataset.paretoPlanner)),
    bars:table.every(r=>{const v=at[r.dataset.planner],bars=[...r.querySelectorAll('.cellbar>i')];return !!v&&bars.length===2&&long(bars[0],v[0])&&long(bars[1],v[1])&&r.querySelector('.cellbar').style.getPropertyValue('--c')===color(r.dataset.planner);}),
    // The chart and its table are shown: visible, not faded out, and the chart is under the pointer at its middle.
    seen:visible(svg)&&met(svg)&&(!marks.length||marks.every(visible)&&visible(host.querySelector('.pareto-table table')))&&dots.every(d=>getComputedStyle(d).visibility==='visible'&&Number(getComputedStyle(d).opacity)>0),
    axes:[...host.querySelectorAll('.pareto-axis')].map(e=>e.textContent).join('|')==='↑ Goodput per GPU, % of the best planner on the trace|Good rate, % of the trace’s requests served within SLO →'&&grid(xs,from[0],0)&&grid(ys,from[1],1),
    foot:(!traces?foot.startsWith('No planner has goodput per GPU above zero'):!shown.length?foot.startsWith('No planner is selected.'):foot.includes('Pareto front')&&foot.includes(single?'Each dot is one planner on '+alone:'mean over the '+count(traces)+' shown'))&&foot.includes('Left out: '+count(left)+' that not every planner completed.')===left>0,
    // The key under the chart shows what is drawn: the mark of a planner, a dot of one trace where the chart has
    // them, and the front as a line through its planners or as the ring of its only planner.
    keys:[...host.querySelectorAll('.footnote i')].map(i=>i.className).join()===(!traces||!shown.length?'':['key-mark',...(single||overview?[]:['key-dot']),front.length>1?'key-front':'key-ring'].join()),
    // The chart takes the width of its place, is never wider than 1.61 times its height, and its axes span it.
    shape:frame.width===svg.parentNode.clientWidth&&frame.width<=1200&&frame.height>=300&&frame.width/frame.height<=1.61&&x1-x0>=frame.width-60&&y0-y1>=frame.height-45},
   traces,unlabelled,names:labels.length,where:[regime,picked||'all traces',innerWidth+' px'].join(', ')};
  // A narrow chart leaves out only the names that have no room. The chart is drawn once more at its own width as
  // a wide window draws it, with every name, and then again as it was. A name that stands there without a line,
  // on the plot and a pixel clear of every mark and of every other name has room beside its mark: the narrow
  // chart shows it.
  if(narrow&&marks.length){
   const have=new Set(labels.map(l=>l.dataset.planner)),cross=(a,b)=>a.x0<b.x1&&b.x0<a.x1&&a.y0<b.y1&&b.y0<a.y1;
   drawPareto('${key}',frame.width);
   const full=host.querySelector('svg'),names=[...full.querySelectorAll('.pareto-label')],discs=[...full.querySelectorAll('.pareto-mark')].map(m=>({x0:num(m,'cx')-num(m,'r')-2,x1:num(m,'cx')+num(m,'r')+2,y0:num(m,'cy')-num(m,'r')-2,y1:num(m,'cy')+num(m,'r')+2}));
   const inks=names.map(l=>{const t=l.getBBox(),k=l.previousElementSibling.getBBox();return {x0:k.x-1,x1:t.x+t.width+1,y0:num(l,'y')-8-(l.querySelector('.note-mark')?2:0),y1:num(l,'y')+8};});
   if(full.viewBox.baseVal.width!==frame.width||names.length!==marks.length)unlabelled.push('drawn as in a wide window, '+names.length+' labels for '+marks.length+' marks');
   names.forEach((l,i)=>{const k=inks[i];if(!full.querySelector('line.leader[data-planner="'+l.dataset.planner+'"]')&&k.x0>=x0&&k.x1<=frame.width&&k.y0>=0&&k.y1<=y0-1&&!discs.some(d=>cross(k,d))&&!inks.some((o,j)=>j!==i&&cross(k,o))&&!have.has(l.dataset.planner))unlabelled.push(l.dataset.planner+' has room beside its mark and no label');});
   drawPareto('${key}');
   if(host.querySelectorAll('svg .pareto-label').length!==labels.length)unlabelled.push('drawn again, the narrow chart has other labels');
   out.drawn.labels=!unlabelled.length;
  }
  return out;
 })()`);
 assert.deepEqual(result.actual,result.expected,key+' chart ('+result.where+')');
 assert(Object.values(result.drawn).every(Boolean)&&(result.actual.front.length>=1||!result.actual.marks.length),key+' chart ('+result.where+') '+JSON.stringify(result.drawn)+' '+result.unlabelled.join('; '));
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
  const best=Math.max(...report.core.map(p=>c.rows[p].metrics.goodput_per_gpu)),share=v=>v.toLocaleString('en-US',{minimumFractionDigits:1,maximumFractionDigits:1}),down=v=>share(v>=100?100:Math.floor(v*10)/10),digits=v=>v===0?'0':v.toLocaleString('en-US',{maximumSignificantDigits:4});
  const box=dot.getBoundingClientRect();
  dot.dispatchEvent(new PointerEvent('pointerover',{bubbles:true,clientX:box.left+box.width/2,clientY:box.top+box.height/2}));
  const actual=[...tip.children].slice(0,5).map(e=>e.textContent),shown=!tip.hidden;
  dot.dispatchEvent(new PointerEvent('pointerout',{bubbles:true}));
  dot.dispatchEvent(new MouseEvent('click',{bubbles:true}));
  return {actual,expected:[report.planners[p]+(['†','‡','§','¶','‖','#'][Object.keys(report.planner_notes).indexOf(p)]||''),c.case_id+' · '+c.dataset,'Good rate'+share(m.good_rate*100)+'% of requests · '+digits(m.goodput_rps)+' req/s','Goodput per GPU'+digits(m.goodput_per_gpu)+' req/s per GPU · '+down(m.goodput_per_gpu/best*100)+'% of best','GPU hours'+share(m.gpu_hours)],shown,closed:tip.hidden,dialog:document.getElementById('case-dialog').open};
 })()`);
 assert.deepEqual(told.actual,told.expected,'trace dot tooltip');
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
// A planner mark that takes the keyboard tells its values: its mean over the traces shown or, for one trace drawn
// alone, the trace and its own values.
async function markTip(key,planner,alone,traces){
 assert.deepEqual(await evaluate(`(()=>{const m=document.querySelector('[data-pareto="${key}"] .pareto-mark[data-planner="${planner}"]'),tip=m.closest('.pareto-plot').querySelector('.trace-tip'),before=tip.hidden,share=v=>(+v).toFixed(1),down=v=>share(v>=100?100:Math.floor(v*10)/10);m.focus();const shown=!tip.hidden&&tip.textContent.includes(report.planners['${planner}'])&&tip.textContent.includes('${alone?alone+' · ':'Mean over '+count(traces)}')&&tip.textContent.includes('Good rate'+share(m.dataset.x)+'% of requests${alone?' · ':''}')&&tip.textContent.includes('${alone?` req/s per GPU · '+down(m.dataset.y)+'`:`Goodput per GPU'+share(m.dataset.y)+'`}% of best')&&tip.textContent.includes('On the Pareto front')==='front' in m.dataset&&m.getAttribute('aria-label').endsWith(report.planner_notes['${planner}']||'on the front');m.blur();return [before,shown,tip.hidden];})()`),[true,true,true],key+' tooltip of a planner mark');
}
const frames=()=>evaluate(`new Promise(resolve=>requestAnimationFrame(()=>requestAnimationFrame(resolve)))`);
// One planner shown alone in a chart by the buttons above it, or every planner again. In a narrow window, where a
// name stands in the chart only beside its own mark, a planner shown alone has the room: the chart names it.
const solo=(key,planner=null)=>evaluate(`document.querySelectorAll('[data-pareto="${key}"] [data-pareto-planner]').forEach(b=>{if((b.getAttribute('aria-pressed')==='true')!==(${JSON.stringify(planner)}===null||b.dataset.paretoPlanner===${JSON.stringify(planner)}))b.click();})`);
async function namedAlone(key,where){
 const lead=(await pareto(key)).actual.front[0];
 if(!lead)return;
 await solo(key,lead);
 const alone=await pareto(key);
 assert.deepEqual([alone.actual.marks,alone.names],[[lead],1],where+' a planner shown alone in a narrow chart has its name beside its mark');
 await solo(key);
}
async function resize(width,height=900){
 await call('Emulation.setDeviceMetricsOverride',{width,height,deviceScaleFactor:1,mobile:width<500});
 await frames();
}
// The pointer and the keyboard themselves.
const mouse=(type,x,y,options={})=>call('Input.dispatchMouseEvent',{type,x,y,button:'left',buttons:type==='mouseReleased'?0:1,clickCount:1,...options});
const hover=(x,y)=>call('Input.dispatchMouseEvent',{type:'mouseMoved',x,y});
const click=async(x,y)=>{await hover(x,y);await mouse('mousePressed',x,y);await mouse('mouseReleased',x,y);};
const enter=async()=>{await call('Input.dispatchKeyEvent',{type:'keyDown',key:'Enter',code:'Enter',windowsVirtualKeyCode:13,text:'\r'});await call('Input.dispatchKeyEvent',{type:'keyUp',key:'Enter',code:'Enter',windowsVirtualKeyCode:13});};
// The middle of an element, brought into the window first; the pointer is sent there once the page is drawn at
// its new place.
async function middle(selector){
 await evaluate(`document.querySelector(${JSON.stringify(selector)}).scrollIntoView({block:'center'})`);
 await frames();
 return evaluate(`(()=>{const b=document.querySelector(${JSON.stringify(selector)}).getBoundingClientRect();return [b.left+b.width/2,b.top+b.height/2];})()`);
}
// What the dialog of a trace shows: the trace in its title, a row per planner with the one asked for marked, the
// way to the Traces tab, and no number that is not one.
const dialog=()=>evaluate(`(()=>{const d=document.getElementById('case-dialog'),text=document.getElementById('case-content').textContent;return {open:d.open,diagnosis:d.classList.contains('diagnosis-dialog'),title:document.getElementById('case-title').textContent,rows:document.querySelectorAll('#case-content .detail-table tbody tr').length,marked:[...document.querySelectorAll('#case-content .detail-table tbody tr.on')].map(r=>r.dataset.planner).join(),broken:/undefined|NaN/.test(text),tip:!document.getElementById('chart-tip').hidden};})()`);
// The numbers of that dialog against the report: the facts of the trace, its fleet, GPU ceiling and worker bounds
// and, per planner, the scores and the latency numbers of the result the tab shows. The Latency & SLO tab takes
// Static's from its latency rerun.
async function dialogNumbers(id,where){
 const found=await derive(`
  const c=every.find(c=>c.case_id==='${id}'),s=setup[c.case_id],row=p=>selected==='latency'&&p==='static'&&report.static_latency?.rows[c.case_id]||c.rows[p],write=apart(report.core.map(p=>row(p).status==='completed'?row(p).metrics.goodput_per_gpu:null));
  const mean=(value,ratio)=>ratio==null?'—':number(value,1)+timesText(ratio)+'×';
  return {actual:{facts:[...document.querySelector('#case-content .case-specs').children].map(d=>d.textContent),fleet:[...document.querySelectorAll('#case-content .experiment-case>div')].map(d=>d.textContent),rows:[...document.querySelectorAll('#case-content .detail-table tbody tr')].map(r=>[r.dataset.planner,...[...r.cells].map(td=>td.textContent)].filter((text,i)=>i!==2||text==='Completed'))},
   expected:{facts:['Length'+length(c.duration_s),'Requests'+number(c.requests,0),'SLOTTFT ≤ '+number(c.ttft_ms,0)+' ms · ITL ≤ '+number(c.itl_ms,0)+' ms'],fleet:['Initial / Static: '+fleet(c),'Ceiling ('+policyTitle+'): '+s.gpu_budget+' GPUs',...limits(c),...(c.topology==='disagg'?['Combined: '+s.worker_limits.min_total+'–'+s.worker_limits.max_total+' workers total · '+s.min_gpus+'–'+s.gpu_budget+' GPUs']:[])],rows:report.core.map(p=>{const r=row(p),m=r.metrics,f=signals(c,r);return r.status!=='completed'?[p,report.planners[p],...Array(8).fill('—')]:[p,report.planners[p],'Completed',write(m.goodput_per_gpu),digits(m.goodput_rps),rateText(m.good_rate),mean(m.mean_ttft_ms,f.ttft),mean(m.mean_itl_ms,f.itl),number(m.p99_ttft_ms),number(m.gpu_hours),bandName[f.band]];})}};`);
 assert.deepEqual(found.actual,found.expected,where+' numbers of the dialog of '+id);
}
// What the report holds for a topology, which the charts are counted against: its planners, how many of them
// completed each trace with one of them above zero, the traces all of them completed, by regime, and the first of
// these. A pending result takes its trace out of the shared ones. The whole campaign is seven planners on 30 traces
// a topology, 15 a regime, from 11 datasets.
const whole={planners:7,shared:{all:30,HT:15,LC:15},datasets:11},count=n=>n+(n===1?' trace':' traces');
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
// The leaderboard of a view as a chart and as a table, against the report. A row per planner in the order of the
// mean rank; its bar counts every shared trace once, at the place the planner took on it: the ranks are worked out
// here from the saved scores, a tie at its average rank rounded half down. The mean of those ranks, the wins (a
// tie splits one) and the mean good rate are the saved ones, and the numbers beside the bar and in the table are
// those. A segment is as long as its share of the traces and at least 6 px high. The key above the bars names the
// places in their order, each beside the color its segments have, and the colors fade from the first place to the
// last. The traces a planner tied on are counted per place for the tooltip. The chart shows without opening anything
// and can be pointed at, its names and numbers can be read; the table is folded under "All numbers".
async function ranked(key,regime,wide,where){
 const found=await derive(`
  const page=report.pages['${key}'],core=page.views['${regime}'].core,cases=page.cases.filter(c=>core.shared_cases.includes(c.case_id)),steps=Math.min(core.rows.length,6);
  const least=Math.min(...core.rows.map(r=>r.mean_rank??Infinity)),split=core.rows.some(r=>!Number.isInteger(r.wins)),near=(a,b)=>a==null||b==null?a==b:Math.abs(a-b)<1e-9,wrong=[];
  const chart=document.querySelector('[data-rank-chart="${key}"]'),table=chart.parentNode.querySelector('details.numbers table.ranking'),swatches=[...chart.querySelectorAll('.rank-legend span:not(.lead)')];
  const expected=core.rows.map(r=>{
   const at=cases.map(c=>ranks(c)[r.planner]),spread=Array(steps).fill(0),tied=Array(steps).fill(0),top=c=>report.core.filter(p=>value(c,p)===best(c));
   cases.forEach((c,k)=>{const step=Math.min(steps,Math.ceil(at[k]-.5))-1;spread[step]++;if(Object.values(ranks(c)).filter(rank=>rank===at[k]).length>1)tied[step]++;});
   if(!near(cases.length?at.reduce((a,b)=>a+b,0)/at.length:null,r.mean_rank))wrong.push(r.planner+': the saved mean rank is not the mean of its ranks');
   if(!near(cases.reduce((sum,c)=>sum+(top(c).includes(r.planner)?1/top(c).length:0),0),r.wins))wrong.push(r.planner+': the saved wins are not its wins');
   if(!near(cases.length?cases.reduce((sum,c)=>sum+c.rows[r.planner].metrics.good_rate,0)/cases.length:null,r.mean_good_rate))wrong.push(r.planner+': the saved mean good rate is not the mean of its good rates');
   return {planner:r.planner,name:name(r.planner),place:place(r.rank),top:r.mean_rank!=null&&r.mean_rank===least,mean:number(r.mean_rank,3),wins:number(r.wins,split?2:0),good:percent(r.mean_good_rate),completed:r.completed+' / '+r.expected,spread,tied};
  });
  const short=r=>${wide}?{...r,completed:undefined}:{...r,wins:undefined,good:undefined,completed:undefined};
  const tints=Object.fromEntries(swatches.map(s=>[s.querySelector('i')?.className.split(' ').pop(),fill(s.querySelector('i')||s)]));
  const rows=[...chart.querySelectorAll('[data-rank-row]')].map((row,i)=>{
   const segments=[...row.querySelectorAll('.rank-seg')],all=segments.reduce((sum,s)=>sum+s.getBoundingClientRect().width,0),spread=row.dataset.spread.split(',').map(Number),say=what=>wrong.push(row.dataset.rankRow+': '+what);
   if(spread.reduce((a,b)=>a+b,0)!==cases.length)say('its bar counts '+spread.reduce((a,b)=>a+b,0)+' of '+cases.length+' traces');
   if(segments.map(s=>[s.dataset.place,s.dataset.n,s.style.flexGrow,s.className].join()).join(' ')!==spread.map((n,k)=>[k,n,n,'rank-seg r'+(k+1)].join()).filter((s,k)=>spread[k]).join(' '))say('the segments of its bar are not its places');
   if(row.dataset.mean!==expected[i]?.mean||!row.getAttribute('aria-label').includes('mean rank '+expected[i]?.mean+';'))say('mean rank '+row.dataset.mean);
   for(const s of segments){
    const n=Number(s.dataset.n),b=s.querySelector('b'),box=s.getBoundingClientRect();
    if(all>0&&Math.abs(box.width/all-n/cases.length)>.03)say('segment '+s.dataset.place+' is '+box.width+' of '+all+' px for '+n+' of '+cases.length+' traces');
    // The wide chart numbers a segment from 3% of the traces; the narrow one where the segment is 14 px wide or more.
    if(${wide}?s.textContent!==(n/cases.length<.03?'':String(n)):s.textContent!==String(n)||(getComputedStyle(b).display!=='none')!==(box.width>=14))say('number of segment '+s.dataset.place);
    if(box.height<6||!shown(s))say('segment '+s.dataset.place+' is '+box.height+' px high, or not shown');
    if(fill(s)!==tints['r'+(Number(s.dataset.place)+1)])say('segment '+s.dataset.place+' has not the color of its place in the key');
    if(b&&getComputedStyle(b).display!=='none'&&!legible(s))say('number of segment '+s.dataset.place+' cannot be read');
   }
   if(![row.querySelector('.place'),row.querySelector('.rank-name'),row.querySelector('.rank-mean'),...row.querySelectorAll('.rank-wins,.rank-slo')].every(legible))say('a name or a number that cannot be read');
   return {planner:row.dataset.rankRow,name:row.querySelector('.rank-name').textContent,place:row.querySelector('.place').textContent,top:row.classList.contains('top'),mean:row.querySelector('.rank-mean').lastChild.textContent,
    wins:row.querySelector('.rank-wins')?.lastChild.textContent,good:row.querySelector('.rank-slo')?.lastChild.textContent,completed:undefined,spread,tied:row.dataset.tied.split(',').map(Number)};
  });
  const first=chart.querySelector('[data-rank-row] .rank-seg');
  const listed=[...table.tBodies[0].rows].map(r=>({planner:r.dataset.planner,name:r.cells[1].textContent,place:r.cells[0].textContent,top:r.classList.contains('top'),mean:r.querySelector('.rank-value').textContent,wins:r.cells[3].textContent,good:r.cells[4].textContent,completed:r.cells[5].textContent,spread:[...r.cells].slice(6).map(c=>Number(c.textContent))}));
  return {chart:rows,table:listed,expected:expected.map(r=>({...r,tied:undefined})),short:expected.map(short),traces:[Number(chart.dataset.traces),cases.length],wrong,shown:shown(chart)&&chart.classList.contains('wide')===${wide},folded:!!table.closest('details.numbers:not([open])'),
   key:[[chart.querySelector('.rank-legend .lead')?.textContent,...swatches.map(s=>[s.querySelector('i')?.className,s.textContent])],['Place on a trace',...Array.from({length:steps},(_,i)=>['sw r'+(i+1),ordinal(i+1)+(i===steps-1&&core.rows.length>steps?'+':'')])]],
   fading:fading(swatches.map(s=>fill(s.querySelector('i')||s)),ground(chart)),met:!first||met(first)&&swatches.every(shown)};`);
 assert.deepEqual(found.traces[0],found.traces[1],where+' traces of the rank chart');
 assert.deepEqual(found.chart,found.short,where+' rank chart');
 assert.deepEqual(found.table,found.expected,where+' rank table under "All numbers"');
 assert.deepEqual(found.wrong,[],where+' rank chart');
 assert(found.shown&&found.folded,where+' rank chart shown, its table folded '+JSON.stringify([found.shown,found.folded]));
 assert.deepEqual(found.key[0],found.key[1],where+' key of the rank chart: places in order, each beside its color');
 assert(found.fading&&found.met,where+' rank chart: colors fade from the first place to the last, and a bar is under the pointer at its middle '+JSON.stringify([found.fading,found.met]));
}
// A segment of a rank bar under the pointer tells its planner, the leaderboard and its traces, then a line per place
// in the order and the colors of the key, with the traces the planner took there and how many of them it tied on,
// the place pointed at marked, and the mean rank; the numbers are those of the row, which ranked() holds against
// the report. The tooltip goes when the pointer leaves the page content. A report without a shared trace has no
// segment.
async function rankTip(where){
 const told=await derive(`
  const s=[...document.querySelectorAll('[data-rank-row] .rank-seg')].at(-1);
  if(!s)return {flags:[true,true,true,true,true,true],lines:[[],[]]};
  const row=s.closest('[data-rank-row]'),chart=row.closest('[data-rank-chart]'),tip=document.getElementById('chart-tip'),before=tip.hidden,n=Number(s.dataset.n),spread=row.dataset.spread.split(',').map(Number),tied=row.dataset.tied.split(',').map(Number);
  s.dispatchEvent(new PointerEvent('pointerover',{bubbles:true}));
  const text=tip.textContent,on=tip.querySelector('.on')?.textContent||'',seen=!tip.hidden&&s.getAttribute('aria-describedby')==='chart-tip',parts=[...tip.children];
  const lines=[parts[0]?.textContent,parts[1]?.textContent,...parts.slice(2,2+spread.length).map(d=>[d.querySelector('i')?.className,d.querySelector('span')?.textContent,d.querySelector('b')?.textContent,d.classList.contains('on')]),parts[2+spread.length]?.textContent];
  app.dispatchEvent(new PointerEvent('pointerleave'));
  return {flags:[before,seen,text.includes(report.planners[row.dataset.rankRow]),on.includes(n+(n===1?' trace':' traces')),text.includes('Mean rank'+row.dataset.mean),tip.hidden],
   lines:[lines,[name(row.dataset.rankRow),report.pages[chart.dataset.rankChart].title+' · '+chart.dataset.traces+' traces',...spread.map((n,i)=>['sw r'+(i+1),ordinal(i+1)+(i===spread.length-1&&report.core.length>spread.length?'+':''),n+(n===1?' trace':' traces')+(tied[i]?' · '+tied[i]+' tied':''),i===Number(s.dataset.place)]),'Mean rank'+row.dataset.mean]]};`);
 assert.deepEqual(told.flags,[true,true,true,true,true,true],where+' tooltip of a rank segment');
 assert.deepEqual(told.lines[0],told.lines[1],where+' tooltip of a rank segment: a line per place');
}
// The tiles above a leaderboard: the leader of the view, or the leaders when the best mean rank is shared, with
// that mean rank; then the counts of the report.
async function tiles(expected,where){
 const found=await derive(`
  const lead=(label,rows)=>{const least=Math.min(...rows.map(r=>r.mean_rank??Infinity)),top=rows.filter(r=>r.mean_rank!=null&&r.mean_rank===least);return [label+(top.length>1?' (tie)':''),top.length?top.map(r=>name(r.planner)).join(', '):'—',top.length?'Mean rank '+number(least,3):'No trace compared yet'];};
  const all=[...document.querySelectorAll('.stats .stat')];
  return {actual:all.map(s=>[s.querySelector('.stat-label').textContent,s.querySelector('.stat-value').textContent,s.querySelector('.small').textContent]),expected:${expected},leaders:all.map(s=>s.classList.contains('leader')).join(),shown:shown(document.querySelector('.stats')),
   read:all.length>0&&all.every(s=>[s.querySelector('.stat-label'),s.querySelector('.stat-value'),s.querySelector('.small')].every(legible)&&fill(s)===ground(s.querySelector('.stat-value')))&&met(all[0].querySelector('.stat-value'))};`);
 assert.deepEqual(found.actual,found.expected,where+' tiles');
 assert(found.shown,where+' tiles shown');
 assert(found.read,where+' tiles can be read and pointed at');
}
// The GPU policy panel against the report: one bar per GPU range, from the Static GPUs to the ceiling, on one
// scale; beside it the groups of traces with that range, each with its fleet, and their worker bounds in its
// tooltip. A group is the traces of one topology, one regime (both regimes of aggregated serving) and one fleet
// under one ceiling: it is named for them, with the number of its traces, and the groups and the bars stand in the
// order in which the report has their first trace. Every trace of the tab is in one bar. The table under "All
// numbers" has a row per group, in the same order, under its whole name.
async function policy(topology,where){
 const found=await derive(`
  const scope=every.filter(c=>${topology?`c.topology==='${topology}'`:'true'}),pair=c=>setup[c.case_id].baseline_gpus+' → '+setup[c.case_id].gpu_budget+' GPUs',by=id=>every.find(c=>c.case_id===id),wrong=[];
  const panel=document.getElementById('experiment-setup'),rows=[...panel.querySelectorAll('.gpu-row')],most=Math.max(...scope.map(c=>setup[c.case_id].gpu_budget)),short=c=>Object.entries(setup[c.case_id].initial_workers).map(([p,n])=>n+' '+(p==='aggregate'?'shared':p)+' '+(n===1?'worker':'workers')).join(' + ');
  const whole=c=>(c.topology==='agg'?'Aggregated · HT & LC':'Disaggregated · '+c.regime)+' · '+c.size,called=c=>${topology?`whole(c).split(' · ').slice(1).join(' · ')`:'whole(c)'},groups=new Map(),bars=new Map();
  for(const c of scope){const key=JSON.stringify([c.topology,c.topology==='agg'?'both':c.regime,setup[c.case_id].initial_workers,setup[c.case_id].gpu_budget]);if(!groups.has(key))groups.set(key,{c,n:0});groups.get(key).n++;}
  for(const g of groups.values()){if(!bars.has(pair(g.c)))bars.set(pair(g.c),[]);bars.get(pair(g.c)).push(g);}
  let counted=0;
  for(const row of rows){
   const list=row.dataset.setupRange.split(' ').map(by),s=setup[list[0].case_id],say=what=>wrong.push(row.dataset.setupRange+': '+what),track=row.querySelector('.gpu-track').getBoundingClientRect().width;
   if(!list.every(c=>pair(c)===pair(list[0])))say('traces of different GPU ranges in one bar');
   if(row.querySelector('.gpu-nums').textContent!==pair(list[0]))say('numbers '+row.querySelector('.gpu-nums').textContent+' for '+pair(list[0]));
   if(Math.abs(parseFloat(row.querySelector('i.gpu-static').style.width)-s.baseline_gpus/most*100)>1e-3||Math.abs(parseFloat(row.querySelector('i.gpu-room').style.width)-(s.gpu_budget-s.baseline_gpus)/most*100)>1e-3)say('bar lengths');
   if(Math.abs(row.querySelector('i.gpu-static').getBoundingClientRect().width-track*s.baseline_gpus/most)>1||Math.abs(row.querySelector('i.gpu-room').getBoundingClientRect().width-track*(s.gpu_budget-s.baseline_gpus)/most)>1)say('bar as drawn');
   if(row.dataset.lines!==list.map(c=>fleet(c)+' · '+limits(c).join(' · ')).join(' | '))say('fleet and worker bounds '+row.dataset.lines);
   const labels=[...row.querySelectorAll('.gpu-label small')].map(e=>e.textContent);
   if(labels.length!==list.length||!labels.every((text,i)=>/^\\d+ traces? · /.test(text)&&text.split(' · ').slice(1).join(' · ')===short(list[i])))say('labels '+labels.join(' | '));
   counted+=labels.reduce((sum,text)=>sum+parseInt(text),0);
   if(!shown(row))say('not shown');
   if([...row.querySelectorAll('.gpu-track i')].some(i=>i.getBoundingClientRect().height<6||!shown(i)||rgba(fill(i))[3]!==255||fill(i)===ground(row)))say('a bar less than 6 px high, or that cannot be seen');
   if(![row.querySelector('.gpu-nums'),...row.querySelectorAll('.gpu-label>span,.gpu-label small')].every(legible))say('a name or a number that cannot be read');
  }
  return {wrong,ranges:[rows.map(row=>row.querySelector('.gpu-nums').textContent),[...new Set(scope.map(pair))]],counted:[counted,scope.length],
   groups:[rows.map(row=>({range:row.querySelector('.gpu-nums').textContent,traces:row.dataset.setupRange,groups:[...row.querySelectorAll('.gpu-label>span')].map(g=>[g.firstChild.textContent,g.querySelector('small')?.textContent])})),
    [...bars].map(([range,list])=>({range,traces:list.map(g=>g.c.case_id).join(' '),groups:list.map(g=>[called(g.c),g.n+(g.n===1?' trace':' traces')+' · '+short(g.c)])}))],
   table:[[...panel.querySelectorAll('details.numbers:not([open]) .setup-table tbody tr')].map(r=>[r.dataset.setupGroup,...[...r.cells].map(c=>c.textContent)]),[...groups.values()].map(({c})=>[c.case_id,whole(c),fleet(c),String(setup[c.case_id].baseline_gpus),String(setup[c.case_id].gpu_budget),limits(c).join('')])],
   head:[panel.querySelector('h2').textContent,'GPU policy: '+policyTitle],met:!rows.length||met(rows[0].querySelector('.gpu-track i'))};`);
 assert.deepEqual(found.wrong,[],where+' GPU policy rows');
 assert.deepEqual(found.ranges[0],found.ranges[1],where+' GPU ranges, one bar each, in the order of the report');
 assert.deepEqual(found.counted[0],found.counted[1],where+' traces counted by the GPU policy rows');
 assert.deepEqual(found.groups[0],found.groups[1],where+' GPU policy groups: the name and the traces of each, in the order of the report');
 assert.deepEqual(found.table[0],found.table[1],where+' GPU policy table under "All numbers"');
 assert.deepEqual(found.head[0],found.head[1],where+' GPU policy heading');
 assert(found.met,where+' GPU policy bar under the pointer at its middle');
}
// A heatmap wider than its card scrolls inside it and says so: its right edge fades while more traces follow, the
// fade goes at the end, and the planner names stay in view. On a phone the whole campaign does not fit a card.
async function heatScroll(width,where){
 const before=await evaluate(`[...document.querySelectorAll('.heat-scroll')].map(box=>{const more=box.scrollLeft+box.clientWidth<box.scrollWidth-1,fade=getComputedStyle(box).maskImage!=='none',names=box.querySelector('tbody th'),columns=box.querySelectorAll('.heat-col').length;box.scrollLeft=box.scrollWidth;return {more,told:box.classList.contains('more'),fade,inside:box.getBoundingClientRect().right<=${width},pinned:getComputedStyle(names).position==='sticky',columns};})`);
 await frames();
 const after=await evaluate(`[...document.querySelectorAll('.heat-scroll')].map(box=>{const names=box.querySelector('tbody th').getBoundingClientRect(),end=box.scrollLeft+box.clientWidth>=box.scrollWidth-1,out={end,told:box.classList.contains('more'),fade:getComputedStyle(box).maskImage!=='none',names:Math.abs(names.left-box.getBoundingClientRect().left)<1};box.scrollLeft=0;return out;})`);
 await frames();
 assert(before.length>0&&before.every(b=>b.told===b.more&&b.fade===b.more&&b.inside&&b.pinned&&(width>=500||b.columns<whole.shared.HT||b.more))&&after.every(a=>a.end&&!a.told&&!a.fade&&a.names),where+' heatmap that scrolls in its card at '+width+': '+JSON.stringify({before,after}));
}
await call('Runtime.enable');await call('Page.enable');await call('Network.enable');
// No scrollbar takes width from the page: the content is as wide as the window in every Chrome.
await call('Emulation.setScrollbarsHidden',{hidden:true});
// Focus events reach the page although its window is not the one in front.
await call('Emulation.setFocusEmulationEnabled',{enabled:true});
// The page scrolls at once where it is told to: what is measured after a scroll is where the scroll ends.
const calm=[{name:'prefers-reduced-motion',value:'reduce'}];
await call('Emulation.setEmulatedMedia',{media:'',features:calm});
try{
 for(const filename of Object.keys(tabs)){
  const digest=await sha256(filename),results=filename!=='datasets.html';
  // The page as a first visitor gets it: no theme saved, so light.
  await resize(1280);
  await navigate(filename);
  if(await evaluate(`(()=>{const saved=localStorage.getItem('hubTheme');localStorage.removeItem('hubTheme');return saved!==null;})()`))await navigate(filename);
  assert.deepEqual(await evaluate(`[...document.querySelectorAll('.nav a:not([hidden])')].map(a=>[a.getAttribute('href'),a.textContent,a.getAttribute('aria-current')])`),Object.entries(tabs).map(([href,name])=>[href,name,href===filename?'page':null]),filename+' navigation');
  // The header of the Dynamo Hub stands on every page, wherever the page is served: the logo drawn in the page,
  // the tabs of the hub and its three outside links, each at its own full https address, and the theme button.
  // Under it the way back to the dashboards, then the six tabs of the gym. The page starts with the link that
  // skips them.
  const chrome=await derive(`
   const head=document.querySelector('header.hubhead'),logo=head.querySelector('a.logo'),picture=logo.querySelector('svg.mark'),box=picture.getBoundingClientRect(),button=head.querySelector('button#themeBtn');
   const date=new Date(report.generated_at).toLocaleDateString('en-US',{year:'numeric',month:'short',day:'numeric',timeZone:'America/Los_Angeles'}),title=document.querySelector('#app>.dsec h1').textContent;
   return {header:{order:document.body.firstElementChild.matches('a.skip[href="#app"]')&&document.body.children[1]===head&&head.getBoundingClientRect().top===0,
     logo:[logo.getAttribute('href'),logo.textContent,picture.querySelectorAll('path[d]').length,box.width>=20&&box.height>=20,head.querySelectorAll('img').length],
     hub:[...head.querySelectorAll('#navTabs>a')].map(a=>[a.getAttribute('href'),a.textContent,a.classList.contains('active')]),
     outside:[...head.querySelectorAll('#navTabs .ext a')].map(a=>[a.textContent,a.getAttribute('href'),a.querySelectorAll('svg').length]),
     absolute:[...head.querySelectorAll('a')].every(a=>a.getAttribute('href').startsWith('https://')),
     theme:[button.getAttribute('aria-label'),button.getAttribute('aria-pressed'),button.querySelectorAll('svg').length,document.documentElement.dataset.theme,localStorage.getItem('hubTheme')]},
    way:{crumbs:[...document.querySelectorAll('.crumbs>*')].map(e=>[e.tagName,e.textContent,e.getAttribute('href')]),gym:document.querySelector('.subnav .lbl').textContent,current:document.querySelectorAll('[aria-current]').length},
    // The title block: the category, the name of the tab, the date of the build; the footer has the date too.
    title:{named:[document.querySelector('#app>.dsec .cat').textContent,title===(report.pages[selected]?.title||{'index.html':'Autoscaling Gym'}['${filename}']||${JSON.stringify(tabs[filename])}),document.title.endsWith('Autoscaling Gym | Dynamo Hub')&&(!selected||selected==='trace'||document.title.startsWith(title+' · '))],
     dated:[[...document.querySelectorAll('.dsec-meta .pill')].at(-1).textContent,document.querySelector('footer.footer span').textContent]},date:['Updated '+date,'Dynamo Hub · Autoscaling Gym · Updated '+date],
    // The sentence under the title counts what the tab holds: the planners and the traces of the report.
    said:(text=>[text,${JSON.stringify(filename)}==='index.html'?text.startsWith(report.core.length+' autoscaling planners ranked ')&&text.includes(' on '+report.case_count+' traces replayed in simulation'):report.pages[selected]?text.includes(' on the same '+report.pages[selected].cases.length+' traces.'):selected==='datasets'?text.startsWith('The benchmark replays '+every.length+' traces derived from '+new Set(every.map(c=>c.dataset)).size+' datasets.'):selected==='trace'?document.querySelector('.dsec-meta .pill').textContent===every.length+' traces · '+report.core.length+' planners':!/\\d/.test(text)])(document.querySelector('#app>.dsec p').textContent),
    // What a page lets its reader save, and every address in it that is not a full one: another tab or a file
    // that is saved beside the pages.
    downloads:[...document.querySelectorAll('#app a[download]')].map(a=>a.getAttribute('href')),
    links:[...new Set([...document.querySelectorAll('[href]')].map(a=>a.getAttribute('href')).filter(href=>!href.startsWith('https://')&&!href.startsWith('#')).map(href=>href.split('#')[0]))].sort(),
    // Nothing in the page is loaded from a file or from the network, and nothing is unfolded.
    loaded:[...document.querySelectorAll('[src],link,object,embed,iframe,[srcset],[poster]')].map(e=>e.outerHTML.slice(0,120)).concat(performance.getEntriesByType('resource').map(entry=>entry.name)),
    folded:{open:[...document.querySelectorAll('details[open]')].length,tip:[document.getElementById('chart-tip').hidden,!!document.getElementById('chart-tip').closest('#app')]}};`);
  const saved=[...(filename==='datasets.html'?[]:['validation.json','leaderboards.json']),'leaderboard-summary.csv',...(filename==='aggregated.html'?['aggregated-runs.csv']:filename==='disaggregated.html'?['disaggregated-runs.csv']:filename==='latency.html'?['static-latency-runs.csv']:[])];
  assert.deepEqual(chrome.header,{order:true,logo:['https://ai-dynamo.org/','Dynamo Hub',1,true,0],
   hub:[['https://ai-dynamo.org/#top','Community',false],['https://ai-dynamo.org/#updates','Updates',false],['https://ai-dynamo.org/#slides','Slides',false],['https://ai-dynamo.org/#dashboards','Dashboards',true]],
   outside:[['Docs ↗','https://docs.nvidia.com/dynamo/dev',1],['GitHub ↗','https://github.com/ai-dynamo/dynamo',1],['Slack ↗','https://ai-dynamo.org/slack',1]],absolute:true,theme:['Dark theme','false',1,'light',null]},filename+' hub header: logo, hub links, theme button');
  assert.deepEqual(chrome.way,{crumbs:[['A','← All dashboards','https://ai-dynamo.org/#dashboards'],['SPAN','/',null],['B','Autoscaling Gym',null]],gym:'Autoscaling Gym',current:1},filename+' way back to the dashboards');
  assert.deepEqual(chrome.title,{named:['Autoscaling',true,true],dated:chrome.date},filename+' title block and footer');
  assert(chrome.said[1],filename+' sentence under the title counts the planners and the traces of the report: '+chrome.said[0]);
  assert.deepEqual(chrome.downloads,saved,filename+' downloads');
  assert.deepEqual(chrome.loaded,[],filename+' loads from a file or from the network');
  assert.deepEqual(chrome.folded,{open:0,tip:[true,false]},filename+' opens with nothing unfolded');
  for(const href of chrome.links)assert(href in tabs||saved.includes(href),filename+' links to a file that is not a tab or a download: '+href);
  for(const href of saved)await access(path.join(root,href)).catch(()=>assert.fail(filename+' offers a download that is not saved beside it: '+href));
  assert.deepEqual(requests.filter(url=>!local.has(url.split('#')[0])),[],filename+' loads from the network');
  // "How to read" under the title unfolds the reading help at the end of the page.
  assert.deepEqual(await evaluate(`(()=>{const help=document.querySelector('#app details.methodology,#app details.guide'),before=help.open;document.querySelector('.dsec-meta button[data-open-help]').click();const after=help.open&&document.activeElement===help.querySelector('summary');help.open=false;document.activeElement.blur();scrollTo(0,0);return [before,after];})()`),[false,true],filename+' "How to read" button');
  // "Skip to content" moves the keyboard to the content and leaves the address as it is.
  assert.deepEqual(await evaluate(`(()=>{const before=[location.hash,history.length];document.querySelector('a.skip').click();const on=document.activeElement===app&&app.getAttribute('tabindex')==='-1',kept=[location.hash,history.length].join()===before.join();app.blur();return [on,kept,app.hasAttribute('tabindex')];})()`),[true,true,false],filename+' skip link');
  // On a phone the header, the way back and the six tabs fit the window.
  await resize(360,844);
  assert.deepEqual(await evaluate(`(()=>{const inside=e=>{const b=e.getBoundingClientRect();return b.left>=0&&b.right<=360&&b.height>0;};return {fits:document.documentElement.scrollWidth<=360,logo:inside(document.querySelector('header.hubhead svg.mark')),button:inside(document.getElementById('themeBtn')),back:inside(document.querySelector('.crumbs a')),tabs:[...document.querySelectorAll('.subnav a.sub:not([hidden])')].filter(inside).length};})()`),{fits:true,logo:true,button:true,back:true,tabs:Object.keys(tabs).length},filename+' page, header and tabs fit a phone');
  // Printed, the page has no header, no way back and no tabs.
  await call('Emulation.setEmulatedMedia',{media:'print',features:calm});
  assert.deepEqual(await evaluate(`['header.hubhead','a.skip','.crumbs','.subnav'].map(s=>getComputedStyle(document.querySelector(s)).display)`),['none','none','none','none'],filename+' header in print');
  await call('Emulation.setEmulatedMedia',{media:'',features:calm});
  await resize(1280);
  // A planner's note (what the planner is; Dynamo-planner, Dynamo-MPC, KEDA and Reactive: a configuration selected
  // per trace, in-sample) is shown once on every page with results, outside the folded notes: its mark and its
  // text, and nothing more. The folded notes repeat the texts under "Planners", these and no other, and every row
  // of that planner, in a chart or in a table, carries the mark that points to it. The Datasets tab shows no
  // planner's results.
  const noted=await evaluate(`(()=>{
   const notes=report.planner_notes||{},texts=Object.values(notes),shown=e=>!e.closest('details')&&e.getClientRects().length>0,signs=['†','‡','§','¶','‖','#'],sign=p=>signs[Object.keys(notes).indexOf(p)];
   const rows=[...document.querySelectorAll('table.ranking tbody tr[data-planner],.latency-table tbody tr[data-planner]')].filter(r=>notes[r.dataset.planner]);
   const charted=[...document.querySelectorAll('[data-rank-row],.heat tbody tr[data-planner],[data-trace-row],[data-pareto-planner],.pareto-table tr[data-planner]')].map(r=>[r.dataset.rankRow||r.dataset.traceRow||r.dataset.paretoPlanner||r.dataset.planner,r]);
   return {dynamo:(notes.planner||'').includes('It runs a planner configuration selected per trace by its goodput per GPU on that same trace (in-sample)'),
    selected:['mpc','keda','reactive'].every(p=>(notes[p]||'').includes('It runs settings selected per trace by its goodput per GPU on that same trace (in-sample)')),
    visible:JSON.stringify([...document.querySelectorAll('.planner-note')].filter(shown).map(e=>e.textContent))===JSON.stringify(Object.keys(notes).map(p=>sign(p)+' '+notes[p])),
    once:document.querySelectorAll('.planner-note').length,block:document.querySelectorAll('#app>section#planners .planner-note').length,
    folded:[...document.querySelectorAll('details.methodology')].every(d=>{const head=[...d.querySelectorAll('h3')].find(h=>h.textContent==='Planners');return !!head&&JSON.stringify([...head.nextElementSibling.querySelectorAll('li')].map(li=>li.textContent))===JSON.stringify(texts);}),
    planners:Object.keys(notes).map(p=>report.planners[p]),
    signs:[...document.querySelectorAll('.planner-note')].map(e=>e.textContent[0]).join(''),
    rows:rows.length,marked:rows.filter(r=>r.querySelector('.note-mark')?.textContent===sign(r.dataset.planner)).length,
    charts:charted.length>0,unmarked:charted.filter(([p,r])=>(r.querySelector('.note-mark')?.textContent||'')!==(notes[p]?sign(p):'')).map(([p])=>p)};
  })()`);
  // Six planners have a note, each with its own mark: one row per noted planner in every ranking or latency table.
  const noteRows=6*{'index.html':2,'aggregated.html':1,'disaggregated.html':1,'latency.html':2,'datasets.html':0,'traces.html':1}[filename];
  assert.deepEqual(noted,{dynamo:true,selected:true,visible:results,once:results?6:0,block:results?6:0,folded:true,planners:['Dynamo-planner','Dynamo-MPC','Dynamo-Agent','KEDA','Reactive','Dynamo-RL'],signs:results?'†‡§¶‖#':'',rows:noteRows,marked:noteRows,charts:results,unmarked:[]},filename+' planner note');
  assert(await evaluate(`Object.keys(report.experiment_setup.budget_mismatches).length===0`),filename+' GPU budgets of the report');
  // Every tab but the Overview states the GPU allowance once; the Overview shows no GPU policy at all, folded or
  // not, and points to the Datasets tab. The folded notes name only what their own page has.
  if(filename==='index.html')assert(await evaluate(`!document.querySelector('[data-resource-policy],#experiment-setup')&&!/GPU (allowance|policy|ceiling)|largest per-worker|Experiment setup/.test(app.textContent)&&document.querySelector('details.methodology').textContent.includes('the Datasets tab lists every trace’s fleet and GPU limits')&&!!document.querySelector('details.methodology a[href="datasets.html"]')`),'Overview GPU policy');
  else assert(await evaluate(`(()=>{const p=report.resource_policy;const key=Number.isInteger(p.gpu_budget_extra_workers)?'baseline-plus-'+p.gpu_budget_extra_workers+'-max-workers':p.gpu_budget_multiplier+'x';return document.querySelectorAll('[data-resource-policy="'+key+'"]').length===1&&document.querySelectorAll('[data-resource-policy]').length===1;})()`),filename+' states the GPU allowance once');
  // Where it is stated: in the GPU policy panel of the Aggregated, Disaggregated and Latency tabs, above their
  // folded notes; among the facts of the trace on the Traces tab; in the folded guide of the Datasets tab.
  if(['aggregated.html','disaggregated.html','latency.html','traces.html'].includes(filename))assert(await evaluate(`(()=>{const notes=document.querySelector('details.methodology').textContent,panel=document.querySelector('#experiment-setup h2'),stated=document.querySelector('[data-resource-policy]');return notes.includes('Every case has a maximum GPU allowance')&&!notes.includes('Experiment setup')&&(selected==='trace'?notes.includes('see the GPU allowance at the top of this page')&&!!stated.closest('#trace-specs')&&stated.textContent.startsWith('GPU allowance'):notes.includes('see the GPU policy panel above')&&stated.id==='experiment-setup'&&panel.textContent.startsWith('GPU policy')&&!!(panel.compareDocumentPosition(document.querySelector('details.methodology'))&Node.DOCUMENT_POSITION_FOLLOWING));})()`),filename+' folded notes');
  if(filename==='datasets.html')assert(await evaluate(`!!document.querySelector('details#dataset-guide:not([open]) [data-resource-policy]')&&!document.querySelector('details.methodology')`),filename+' GPU policy in the folded guide');
  assert(await evaluate(`Object.values(report.experiment_setup.rows).every(s=>{const p=report.resource_policy;const expected=Number.isInteger(p.gpu_budget_extra_workers)?s.initial_gpus+p.gpu_budget_extra_workers*Math.max(...Object.values(s.gpus_per_worker)):p.gpu_budget_multiplier*s.initial_gpus;return s.gpu_budget===expected&&s.feasible_fleet_count>=1;})`),filename+' GPU ceilings of the report');
  assert(await evaluate(`Object.values(report.pages).every(p=>p.cases.every(c=>Object.values(c.rows).every(r=>r.status!=='pending'||(Object.keys(r.metrics).length===0&&r.source_sha256===null))))`),filename+' pending results of the report');
  if(['aggregated.html','disaggregated.html','latency.html'].includes(filename))await policy({'aggregated.html':'agg','disaggregated.html':'disagg'}[filename]||'',filename);
  if(filename==='index.html'){
   // The tiles: the leader of each topology with its mean rank, then the traces and the results of the report.
   await tiles(`[...Object.entries(report.pages).map(([key,page])=>lead((key==='agg'?'Aggregated':'Disaggregated')+' leader',page.views.all.core.rows)),['Traces',String(report.case_count),Object.entries(report.pages).map(([key,page])=>page.cases.length+' '+(key==='agg'?'aggregated':'disaggregated')).join(' · ')+' · '+new Set(every.map(c=>c.dataset)).size+' datasets'],['Results validated',report.counts.completed+' / '+report.expected,report.core.length+' planners × '+report.case_count+' traces']]`,filename);
   // A card per topology: the rank chart, the way to its leaderboard, and its table folded.
   for(const key of ['agg','disagg'])await ranked(key,'all',false,filename+' '+key);
   assert.deepEqual(await evaluate(`[...document.querySelectorAll('[data-rank-card]')].map(card=>[card.dataset.rankCard,card.querySelector('h2').textContent===report.pages[card.dataset.rankCard].title,card.querySelector('a.primary-link').getAttribute('href')])`),[['agg',true,'aggregated.html'],['disagg',true,'disaggregated.html']],filename+' rank cards');
   await rankTip(filename);
   // Both charts side by side in a wide window, each with its table below it, at every width. The Overview
   // draws the means alone.
   for(const width of [390,1024,1280,2560]){
    await resize(width);
    for(const key of ['agg','disagg']){
     assert.equal((await pareto(key)).actual.dots,0,key+' chart on the Overview at '+width);
     if(width===390)await namedAlone(key,filename+' '+key+' at '+width+':');
     // The compact rank chart numbers a segment where it has room, at every width.
     await ranked(key,'all',false,filename+' '+key+' at '+width);
    }
    await paretoLayout(false);
    assert.equal(await evaluate(`(()=>{const [a,b]=[...document.querySelectorAll('[data-pareto]')].map(e=>e.getBoundingClientRect());return a.top===b.top&&a.right<=b.left;})()`),width>1180,'Overview charts at '+width);
   }
   await resize(1280);
   for(const key of ['agg','disagg']){
    const has=await held(key);
    if(has.probe)await markTip(key,(await pareto(key)).actual.front[0],has.shared.all===1?has.probe:'',has.shared.all);
   }
  }
  if(['aggregated.html','disaggregated.html'].includes(filename)){
   const key=filename==='aggregated.html'?'agg':'disagg',has=await held(key),dots=has.dots('all');
   // The traces across a heatmap: those of the regime shown that the filters leave.
   const heat=()=>derive(`
    const regime=document.querySelector('[data-regime][aria-pressed="true"]').dataset.regime,query=document.getElementById('search').value.trim().toLowerCase(),only=document.getElementById('attention').checked,view=activePage.views[regime],wrong=[];
    const cases=activePage.cases.filter(c=>(regime==='all'||c.regime===regime)&&(c.case_id+' '+c.dataset+' '+c.source_id).toLowerCase().includes(query)&&(!only||report.core.some(p=>!done(c,p)))),host=document.getElementById('case-heat');
    const groups=[];
    for(const c of cases){const label=c.regime+' · '+c.size;if(groups.at(-1)?.[0]!==label)groups.push([label,0]);groups.at(-1)[1]++;}
    // A cell: the planner's goodput per GPU as a share of the best planner on the trace, in six steps. The best
    // planner reads 100, any other its share rounded down, in a number that can be read on its color. The key
    // names the steps from the best one down, each beside the color its cells have, and the colors fade in
    // that order.
    const colors={};
    for(const cell of host.querySelectorAll('tbody td[data-case]')){
     const c=cases.find(c=>c.case_id===cell.dataset.case),p=cell.dataset.planner,say=what=>wrong.push(cell.dataset.case+' '+p+': '+what);
     if(!c){say('a trace that is not in view');continue;}
     if(!done(c,p)){if(cell.className!=='miss'||cell.textContent!==(c.rows[p].status==='not_scheduled'?'—':'!'))say('cell of a run without a result');continue;}
     const top=best(c),won=top>0&&value(c,p)===top,share=top>0?value(c,p)/top*100:0;
     if(Math.abs(cell.dataset.share-share)>1e-9)say('share '+cell.dataset.share+' for '+share);
     if(cell.textContent!==String(won?100:Math.floor(share)))say('number '+cell.textContent+' for '+(won?100:Math.floor(share)));
     if(cell.className!=='r'+(won?1:2+[98,95,85,70].filter(step=>share<step).length))say('step '+cell.className+' for a share of '+share);
     if(cell.dataset.tip!=='cell')say('no tooltip');
     if(!legible(cell))say('number that cannot be read');
     (colors[cell.className]||(colors[cell.className]=new Set())).add(getComputedStyle(cell).backgroundColor);
    }
    if(Object.values(colors).some(set=>set.size!==1)||new Set(Object.values(colors).map(set=>[...set][0])).size!==Object.keys(colors).length)wrong.push('the steps do not have one color each');
    for(const what of placed(host.querySelector('table.heat')))wrong.push(what);
    const legend=host.querySelector('.heat-legend')?.textContent||'',missing=cases.some(c=>report.core.some(p=>!done(c,p)));
    if(cases.length&&(!['% of the best planner','best','≥ 98%','≥ 95%','≥ 85%','≥ 70%','< 70%'].every(text=>legend.includes(text))||legend.includes('no result')!==missing))wrong.push('legend '+legend);
    if(cases.length){
     const key=[...host.querySelectorAll('.heat-legend>span')].map(s=>[s.querySelector('i')?.className||s.className,s.textContent]),steps=[...host.querySelectorAll('.heat-legend i.sw:not(.miss)')];
     if(!same(key,[['lead','% of the best planner'],['sw r1','best'],['sw r2','≥ 98%'],['sw r3','≥ 95%'],['sw r4','≥ 85%'],['sw r5','≥ 70%'],['sw r6','< 70%'],...(missing?[['sw miss','no result']]:[])]))wrong.push('key '+JSON.stringify(key));
     if(!steps.every(i=>shown(i)&&(!colors[i.classList[1]]||colors[i.classList[1]].has(fill(i)))))wrong.push('a color of the key is not the color of its cells');
     if(!fading(steps.map(fill),ground(host)))wrong.push('the colors of the key do not fade from the best step to the last');
    }
    // The table under "All numbers": the same traces, a row each, with the goodput per GPU of every planner in
    // digits that tell two different scores apart, and the best planner of a complete trace marked.
    const rows=cases.map(c=>{const write=apart(report.core.map(p=>done(c,p)?value(c,p):null)),top=report.core.every(p=>done(c,p))?best(c):null;return [c.case_id,c.dataset,...report.core.map(p=>c.rows[p].status==='not_scheduled'?'—':!done(c,p)?null:write(value(c,p))+(top>0&&value(c,p)===top?' best':''))];});
    return {wrong,
     actual:{rows:[...host.querySelectorAll('.heat tbody tr')].map(r=>r.dataset.planner),columns:[...host.querySelectorAll('.heat-col')].map(b=>[b.dataset.case,b.textContent,b.getAttribute('aria-label')]),groups:[...host.querySelectorAll('.heat-groups th')].map(t=>[t.textContent,t.colSpan]),cells:host.querySelectorAll('tbody td[data-case]').length,
      count:document.getElementById('case-count').textContent,empty:[host.querySelectorAll('.empty').length,document.querySelector('#case-rows .empty')?.colSpan||0],
      heads:[...document.querySelectorAll('table.matrix thead th')].map(h=>h.textContent),table:[...document.querySelectorAll('#case-rows tr:not(:has(.empty))')].map(tr=>[tr.querySelector('button[data-case]').textContent,tr.querySelector('.dataset').textContent,...[...tr.cells].slice(1).map(td=>td.querySelector('.badge.fail')?null:td.textContent+(td.classList.contains('best')?' best':''))])},
     expected:{rows:cases.length?view.core.rows.map(r=>r.planner):[],columns:cases.map(c=>[c.case_id,c.case_id.split('-').pop(),c.case_id+' · '+c.dataset]),groups,cells:cases.length*report.core.length,
      count:cases.length+(cases.length===1?' trace':' traces')+' shown',empty:cases.length?[0,0]:[1,report.core.length+1],heads:['Trace / dataset',...report.core.map(name)],table:rows},
     cases:cases.map(c=>c.case_id),shown:!cases.length||shown(host.querySelector('table.heat'))&&met(host.querySelector('tbody td[data-case]')),folded:!!document.querySelector('details.numbers:not([open]) #case-rows')};`);
   const heated=async where=>{
    const found=await heat();
    assert.deepEqual(found.actual,found.expected,where+' heatmap of every trace and its table');
    assert.deepEqual(found.wrong,[],where+' heatmap cells');
    assert(found.shown&&found.folded,where+' heatmap shown, its table folded');
    return found.cases;
   };
   for(const regime of ['all','HT','LC']){
    await evaluate(`document.querySelector('[data-regime="${regime}"]').click()`);
    const data=await evaluate(`(()=>{const v=activePage.views[state.regime];return {actual:[...document.querySelectorAll('#core-ranking tbody tr')].map(r=>({planner:r.dataset.planner,rank:Number.isNaN(parseFloat(r.cells[0].textContent))?null:parseFloat(r.cells[0].textContent),mean:Number.isNaN(parseFloat(r.querySelector('.rank-value').textContent))?null:parseFloat(r.querySelector('.rank-value').textContent)})),expected:v.core.rows.map(r=>({planner:r.planner,rank:r.rank,mean:r.mean_rank==null?null:Number(r.mean_rank.toFixed(3))})),cases:document.querySelectorAll('#case-rows tr').length,held:activePage.cases.filter(c=>state.regime==='all'||c.regime===state.regime).length,pressed:[...document.querySelectorAll('[data-regime][aria-pressed="true"]')].map(b=>b.dataset.regime).join(),caption:document.querySelector('#core-ranking .panel-head p').textContent,traces:v.core.shared_cases.length}})()`);
    assert.deepEqual(data.actual,data.expected,filename+' '+regime+' ranks');assert.equal(data.cases,data.held,filename+' '+regime+' rows of traces');
    if(has.complete)assert.equal(data.cases,whole.shared[regime],filename+' '+regime+' traces of the whole campaign');
    assert(data.pressed===regime&&data.caption.endsWith(`on ${data.traces} traces. Lower mean rank is better. A tie splits one win.`),filename+' '+regime+' leaderboard caption '+data.caption);
    // The tiles of the view, its rank chart and table, its chart of goodput per GPU and its heatmap.
    await tiles(`(view=>{const failed=view.expected-(view.counts.completed||0);return [lead('Leader',view.core.rows),['Traces compared',view.core.shared_cases.length+' / '+view.core.case_count,'Completed by all '+report.core.length+' planners'],['Results validated',(view.counts.completed||0)+' / '+view.expected,failed?failed+' pending or failed, excluded from ranks':report.core.length+' planners × '+view.core.case_count+' traces']];})(activePage.views['${regime}'])`,filename+' '+regime);
    await ranked(key,regime,true,filename+' '+regime);
    assert.equal((await pareto(key)).actual.dots,has.dots(regime),filename+' '+regime+' dots');
    assert.equal((await heated(filename+' '+regime)).length,await evaluate(`document.querySelectorAll('#case-rows tr').length`),filename+' '+regime+' traces of the heatmap');
   }
   await evaluate(`document.querySelector('[data-regime="all"]').click()`);
   await rankTip(filename);
   // A table that was unfolded stays so when the view changes.
   assert.deepEqual(await evaluate(`(()=>{document.querySelector('#core-ranking details').open=true;document.querySelector('[data-regime="HT"]').click();const kept=document.querySelector('#core-ranking details').open;document.querySelector('[data-regime="all"]').click();document.querySelector('#core-ranking details').open=false;return kept;})()`),true,filename+' unfolded rank table across views');
   // The chart at every width: never wider than 1.6 times its height, its table beside it where there is room.
   for(const width of [390,1024,1280,2560]){
    await resize(width);
    await pareto(key);await paretoLayout(width>=1280);
    if(width===390)await namedAlone(key,filename+' at '+width+':');
    await ranked(key,'all',true,filename+' at '+width);
   }
   // One trace: the planners that completed it are the marks, seven in the whole campaign, each with a label that
   // covers no mark and no other label, on a phone and on a laptop. A view that has the trace keeps it; one that
   // does not shows all of its own.
   const pick=id=>evaluate(`(()=>{const s=document.getElementById('pareto-trace');s.value='${id}';s.dispatchEvent(new Event('change',{bubbles:true}));})()`);
   const ids=await evaluate(`activePage.cases.map(c=>c.case_id)`),report_core=await evaluate(`report.core`);
   for(const width of [390,1280]){
    await resize(width);
    let marks=0,names=0;
    for(const id of ids){
     await pick(id);
     const one=await pareto(key),done=has.done[id];
     assert.deepEqual([one.traces,one.actual.dots,one.actual.marks.length,one.actual.rows.length],[done?1:0,0,done,done],id+' at '+width);
     marks+=one.actual.marks.length;names+=one.names;
    }
    // A narrow chart drops the names that have no room beside their marks, not all of them on every trace.
    assert(!marks||names>0,filename+' at '+width+': no trace of the tab has a planner named in its chart');
   }
   const first=await evaluate(`activePage.cases.find(c=>c.regime==='HT').case_id`),options=await evaluate(`['all','HT'].map(regime=>1+activePage.cases.filter(c=>regime==='all'||c.regime===regime).length)`);
   await pick(first);
   assert.equal(await evaluate(`document.querySelectorAll('#pareto-trace option').length`),options[0],filename+' traces to pick');
   assert.deepEqual(await evaluate(`[...document.querySelectorAll('#pareto-trace option')].map(o=>[o.value,o.textContent,o.parentNode.label||''])`),await evaluate(`[['','All traces in view',''],...[...new Set(activePage.cases.map(c=>c.dataset))].flatMap(d=>activePage.cases.filter(c=>c.dataset===d).map(c=>[c.case_id,c.case_id+' · '+c.dataset,d]))]`),filename+' traces to pick, as they read');
   await evaluate(`document.querySelector('[data-regime="HT"]').click()`);
   assert.deepEqual([(await pareto(key)).traces,await evaluate(`document.querySelectorAll('#pareto-trace option').length`)],[has.done[first]?1:0,options[1]],filename+' picked trace in a view that has it');
   await evaluate(`document.querySelector('[data-regime="LC"]').click()`);
   assert.deepEqual([(await pareto(key)).traces,await evaluate(`document.getElementById('pareto-trace').value`)],[has.shared.LC,''],filename+' picked trace in a view without it');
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
   await markTip(key,leader,has.shared.all===1?has.probe:'',has.shared.all);
   await dotTip();await dotAim(key,dots);
   // A redraw keeps the keyboard on its mark. Only a new width redraws: a new height leaves the chart as it is.
   // A printed page gets the chart at the width of a page, in the light theme, with its tables unfolded.
   assert.deepEqual(await evaluate(`(()=>{document.querySelector('.pareto-mark[data-planner="${leader}"]').focus();document.querySelector('.pareto-plot svg').dataset.kept='';return document.querySelector('.pareto-plot svg').viewBox.baseVal.width;})()`),await evaluate(`document.querySelector('.pareto-plot').clientWidth`));
   await resize(1280,700);
   assert(await evaluate(`'kept' in document.querySelector('.pareto-plot svg').dataset`),key+' redrawn for a new height');
   await resize(1100,700);
   assert(await evaluate(`!('kept' in document.querySelector('.pareto-plot svg').dataset)&&document.activeElement.matches('.pareto-mark[data-planner="${leader}"]')&&!document.querySelector('.pareto-plot .trace-tip').hidden`),key+' focus after a redraw');
   await evaluate(`document.activeElement.blur();window.dispatchEvent(new Event('beforeprint'))`);
   await frames();
   assert.deepEqual(await evaluate(`[document.querySelector('.pareto-plot svg').viewBox.baseVal.width,document.querySelectorAll('details.numbers:not([open])').length,document.documentElement.dataset.theme]`),[660,0,'light'],key+' printed width, tables unfolded');
   await evaluate(`window.dispatchEvent(new Event('afterprint'))`);
   assert.equal(await evaluate(`document.querySelectorAll('details[open]').length`),0,key+' tables folded again after printing');
   await pareto(key);
   await resize(1280);
   // A trace that a planner did not complete is left out of every mean, as it is left out of the ranks, and said
   // so; on its own it shows the planners that completed it and names the other. The trace tried is one that
   // every planner completed.
   const [ahead,behind]=report_core;
   await evaluate(`(()=>{const c=${probe},views=Object.values(activePage.views);window.kept=views.map(v=>v.core.shared_cases);c.rows['${ahead}'].status='failed';views.forEach(v=>{v.core.shared_cases=v.core.shared_cases.filter(id=>id!==c.case_id);});renderPareto('${key}');})()`);
   const partial=await pareto(key);
   // The trace is left out; what remains decides the layout. One trace is drawn alone, without small dots and
   // without the column that counts the traces, and none leaves no row at all.
   assert.equal(partial.traces,left,key+' incomplete trace');
   if(left>1)assert.deepEqual([partial.actual.dots,partial.actual.rows.map(r=>r[4]).join()],[left*has.planners,Array(has.planners).fill(left).join()],key+' incomplete trace');
   else assert.deepEqual([partial.actual.dots,partial.actual.rows.length,partial.actual.rows.every(r=>r.length===5)],[0,left?has.planners:0,true],key+' incomplete trace');
   await pick(has.probe);
   const rest=await pareto(key);
   assert(rest.traces===1&&rest.actual.marks.length===has.planners-1&&!rest.actual.marks.includes(ahead)&&await evaluate(`document.querySelector('[data-pareto] .footnote').textContent.includes('No result on this trace: '+report.planners['${ahead}']+'.')`),key+' incomplete trace alone');
   await evaluate(`(()=>{${probe}.rows['${ahead}'].status='completed';Object.values(activePage.views).forEach((v,i)=>{v.core.shared_cases=window.kept[i];});})()`);
   await pick('');
   assert.equal((await pareto(key)).actual.dots,dots);
   // The front counts a tie: of two planners level on one axis, only the one ahead on the other axis is on it.
   // The saved results have no such pair, so one trace is given one, with the other planners hidden.
   const only=shown=>evaluate(`document.querySelectorAll('[data-pareto-planner]').forEach(b=>{if((b.getAttribute('aria-pressed')==='true')!==${JSON.stringify(shown)}.includes(b.dataset.paretoPlanner))b.click();})`);
   await only([ahead,behind]);
   for(const axis of ['good_rate','goodput_per_gpu']){
    await evaluate(`(()=>{const rows=${probe}.rows,best=Math.max(...report.core.map(p=>rows[p].metrics.goodput_per_gpu)),level={good_rate:.8,goodput_per_gpu:best};window.kept=['${ahead}','${behind}'].map(p=>({...rows[p].metrics}));Object.assign(rows['${ahead}'].metrics,level);Object.assign(rows['${behind}'].metrics,level,{${axis}:level.${axis}/2});})()`);
    await pick(has.probe);
    const tied=await pareto(key);
    assert.deepEqual([tied.actual.marks,tied.actual.front,await evaluate(`[...document.querySelectorAll('.pareto-mark')].map(m=>[m.dataset.planner,Math.round(m.dataset.x),Math.round(m.dataset.y),'front' in m.dataset])`),await evaluate(`document.querySelectorAll('.pareto-ring').length`)],[[ahead,behind].sort(),[ahead],[[ahead,80,100,true],[behind,...(axis==='good_rate'?[40,100]:[80,50]),false]],1],key+' tie on one axis, behind in '+axis);
    await evaluate(`['${ahead}','${behind}'].forEach((p,i)=>Object.assign(${probe}.rows[p].metrics,window.kept[i]))`);
   }
   await only(report_core);
   await pick('');
   assert.equal((await pareto(key)).actual.dots,dots);
   }
   await evaluate(`document.querySelector('[data-regime="all"]').click();showCase(activePage.cases[0].case_id)`);
   assert(await evaluate(`document.getElementById('case-dialog').open&&document.querySelectorAll('.detail-table tbody tr').length===report.core.length`),filename+' dialog of a trace');
   assert(await evaluate(`document.querySelector('#case-content a[href="traces.html#'+activePage.cases[0].case_id+'"]')!==null`),filename+' way from the dialog to the Traces tab');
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
   // A cell of the heatmap under the pointer tells its numbers, and a click on it opens the dialog of its trace
   // with the row of its planner marked. A click beside the dialog closes it. A column head opens the same dialog
   // from the keyboard, and "Close" closes it.
   const [trace,planner]=await evaluate(`[${probe}.case_id,report.core.at(-1)]`),cell=`#case-heat td[data-case="${trace}"][data-planner="${planner}"]`;
   const [x,y]=await middle(cell);
   await hover(x,y);
   const told=!has.probe?{shown:true}:await derive(`const c=every.find(c=>c.case_id==='${trace}'),tip=document.getElementById('chart-tip'),m=c.rows['${planner}'].metrics,s=setup[c.case_id];return {shown:!tip.hidden,actual:[...tip.children].map(e=>e.textContent).slice(0,7),expected:[name('${planner}'),c.case_id+' · '+c.dataset,'Goodput per GPU'+digits(m.goodput_per_gpu)+' req/s per GPU','Against the best'+(m.goodput_per_gpu===best(c)?'100':number(Math.floor(m.goodput_per_gpu/best(c)*100*10)/10,1))+'% · rank '+place(ranks(c)['${planner}'])+' of '+Object.keys(ranks(c)).length,'Good rate'+percent(m.good_rate),'GPU hours'+number(m.gpu_hours,1),'GPUsStatic '+s.baseline_gpus+' · ceiling '+s.gpu_budget]};`);
   assert(told.shown,filename+' tooltip of a heatmap cell');assert.deepEqual(told.actual,told.expected,filename+' tooltip of a heatmap cell');
   await click(x,y);
   assert.deepEqual(await dialog(),{open:true,diagnosis:false,title:await evaluate(`${probe}.case_id+' · '+${probe}.dataset`),rows:has.planners,marked:planner,broken:false,tip:false},filename+' dialog from a heatmap cell');
   await dialogNumbers(trace,filename);
   await click(4,4);
   assert.equal((await dialog()).open,false,filename+' dialog closed by a click beside it');
   await evaluate(`document.querySelector('#case-heat .heat-col[data-case="${trace}"]').focus()`);
   await enter();
   assert.deepEqual(await dialog(),{open:true,diagnosis:false,title:await evaluate(`${probe}.case_id+' · '+${probe}.dataset`),rows:has.planners,marked:'',broken:false,tip:false},filename+' dialog from a column head of the heatmap');
   await evaluate(`document.getElementById('close-dialog').click()`);
   assert.equal((await dialog()).open,false,filename+' dialog closed by its button');
   await hover(0,0);
   // The filters act on the columns of the heatmap and on the rows of the table.
   await evaluate(`document.getElementById('attention').click()`);
   assert.deepEqual(await heated(filename+' pending or failed'),await evaluate(`activePage.cases.filter(isIncomplete).map(c=>c.case_id)`),filename+' traces with pending or failed runs');
   assert(await evaluate(`document.querySelectorAll('#case-rows [data-case]').length===activePage.cases.filter(isIncomplete).length`));
   const word=await evaluate(`activePage.cases.at(-1).dataset`);
   await evaluate(`document.getElementById('attention').click();document.getElementById('search').value=' ${word.toUpperCase()} ';document.getElementById('search').dispatchEvent(new Event('input'))`);
   const sought=await heated(filename+' search'),named=await evaluate(`activePage.cases.filter(c=>c.dataset===${JSON.stringify(word)}).map(c=>c.case_id)`);
   assert(named.length>0&&named.every(id=>sought.includes(id))&&sought.length<ids.length,filename+' traces of a dataset searched for '+JSON.stringify(sought));
   await evaluate(`document.getElementById('search').value='no-such-case';document.getElementById('search').dispatchEvent(new Event('input'))`);
   assert.deepEqual(await heated(filename+' empty search'),[],filename+' search without a match');
   assert(await evaluate(`!!document.querySelector('#case-rows .empty')`));
   await evaluate(`document.getElementById('search').value='';document.getElementById('search').dispatchEvent(new Event('input'))`);
  }
  if(filename==='latency.html'){
   assert(await evaluate(`document.querySelectorAll('details.numbers:not([open]) .latency-table').length===2`),filename+' two latency tables under "All numbers"');
   assert.deepEqual(await evaluate(`[latencySummaryCounts().total.count,report.core.length*allCases.length]`),[2*whole.shared.all*whole.planners,2*whole.shared.all*whole.planners],filename+' results counted');
   // The results by band, worked out here from the saved metrics and the rules: the bar of each topology, the
   // numbers beside it and the table under "All numbers" have these counts, and so has the page's own count.
   // Every row accounts for all its results: one without metrics is counted as incomplete, in a column that is
   // there only when there is such a result.
   const bands=await derive(`
    const tally=key=>{const n={clear:0,yellow:0,red:0,missing:0};for(const c of report.pages[key].cases)for(const p of report.core)n[signals(c,p==='static'&&report.static_latency?.rows[c.case_id]||c.rows[p]).band]++;return n;};
    const counts={disagg:tally('disagg'),agg:tally('agg')},total=Object.fromEntries(Object.keys(counts.agg).map(band=>[band,counts.agg[band]+counts.disagg[band]])),kinds=['clear','yellow','red',...(total.missing?['missing']:[])],of=key=>Object.values(counts[key]).reduce((a,b)=>a+b,0),wrong=[];
    for(const row of document.querySelectorAll('[data-band-row]')){
     const bar=row.querySelector('.rank-bar').getBoundingClientRect().width,segments=[...row.querySelectorAll('.rank-seg')];
     for(const s of segments)if(Math.abs(s.getBoundingClientRect().width-(bar-2*(segments.length-1))*s.dataset.n/s.dataset.of)>3.5)wrong.push(row.dataset.bandRow+' '+s.dataset.band+' segment is '+s.getBoundingClientRect().width+' of '+bar+' px for '+s.dataset.n+' of '+s.dataset.of);
     if(!shown(row))wrong.push(row.dataset.bandRow+' bar not shown');
     if(segments.some(s=>s.getBoundingClientRect().height<6||!shown(s)||rgba(fill(s))[3]!==255))wrong.push(row.dataset.bandRow+' bar less than 6 px high, or that cannot be seen');
     if(![row.querySelector('.band-label'),...row.querySelectorAll('[data-band-count]')].every(legible)||!met(segments[0]))wrong.push(row.dataset.bandRow+' bar that cannot be read or pointed at');
    }
    // The key above the bars: the bands in the order of the bars, each beside the color its segments have. The
    // results without a band are a gray in both, not held to one shade.
    const key=[...document.querySelectorAll('.band-head .band-nums>span')].map(s=>[s.querySelector('i')?.className,s.textContent]),tint=Object.fromEntries([...document.querySelectorAll('.band-head .band-nums i.sw')].map(i=>[i.classList[1],fill(i)]));
    if(!same(key,kinds.map(band=>['sw '+bandClass[band],bandName[band]]))||[...document.querySelectorAll('[data-band-row] .rank-seg:not(.miss)')].some(s=>fill(s)!==tint[s.classList[1]]))wrong.push('key of the bands '+JSON.stringify(key));
    const page=latencySummaryCounts(),results=of('agg')+of('disagg');
    return {wrong,said:[document.querySelector('#latency-summary .panel-head p').textContent.split('. ')[0],results+' results: '+report.core.length+' planners × '+every.length+' traces'],
     actual:{chart:[...document.querySelectorAll('[data-band-row]')].map(row=>({key:row.dataset.bandRow,numbers:[...row.querySelectorAll('[data-band-count]')].map(s=>[s.dataset.bandCount,Number(s.lastChild.textContent)]),segments:[...row.querySelectorAll('.rank-seg')].map(s=>[s.dataset.band,Number(s.dataset.n),Number(s.dataset.of),Number(s.style.flexGrow),s.className,s.textContent]),label:row.getAttribute('aria-label').split(': ')[1]})),
      heads:[...document.querySelectorAll('#latency-summary thead th')].map(h=>h.textContent),table:[...document.querySelectorAll('#latency-summary details.numbers:not([open]) tbody tr')].map(r=>[r.dataset.summary,...[...r.querySelectorAll('td')].map(d=>Number(d.textContent))]),
      page:['disagg','agg','total'].map(key=>[page[key].clear,page[key].yellow,page[key].red,page[key].missing,page[key].count])},
     expected:{chart:['disagg','agg'].map(key=>({key,numbers:kinds.map(band=>[band,counts[key][band]]),segments:kinds.filter(band=>counts[key][band]).map(band=>[band,counts[key][band],of(key),counts[key][band],'rank-seg '+bandClass[band],'']),label:kinds.map(band=>counts[key][band]+' '+bandName[band].toLowerCase()).join(', ')+' of '+of(key)+' results'})),
      heads:['Topology',...kinds.map(band=>bandName[band])],table:[['disagg',...kinds.map(band=>counts.disagg[band])],['agg',...kinds.map(band=>counts.agg[band])],['total',...kinds.map(band=>total[band])]],
      page:[[...Object.values(counts.disagg),of('disagg')],[...Object.values(counts.agg),of('agg')],[...Object.values(total),of('agg')+of('disagg')]]}};`);
   assert.deepEqual(bands.actual,bands.expected,filename+' results by band: chart, table and count');
   assert.deepEqual(bands.wrong,[],filename+' band bars');
   assert.deepEqual(bands.said[0],bands.said[1],filename+' sentence of the results by band');
   assert.deepEqual(await evaluate(`(()=>{const row=report.pages.agg.cases[0].rows[report.core.find(p=>p!=='static')],metrics=row.metrics,box=document.createElement('div');row.metrics={};const counts=latencySummaryCounts(),missing=counts.total.missing;box.innerHTML=latencySummary();row.metrics=metrics;return [missing>0,box.querySelector('thead th:last-child').textContent,Number(box.querySelector('[data-summary="total"] td:last-child').textContent)===missing,counts.agg.missing>0&&Number(box.querySelector('[data-band-row="agg"] [data-band-count="missing"]').lastChild.textContent)===counts.agg.missing];})()`),[true,'Incomplete',true,true],'latency summary with an incomplete result');
   // A band of a bar under the pointer tells its count and its share.
   assert.deepEqual(await evaluate(`(()=>{const s=document.querySelector('[data-band-row] .rank-seg'),tip=document.getElementById('chart-tip');s.dispatchEvent(new PointerEvent('pointerover',{bubbles:true}));const told=[!tip.hidden,tip.textContent.includes(s.dataset.n+' of '+s.dataset.of+' results · '+(s.dataset.n/s.dataset.of*100).toFixed(1)+'%')];app.dispatchEvent(new PointerEvent('pointerleave'));return [...told,tip.hidden];})()`),[true,true,true],filename+' tooltip of a band');
   // The limits: a tile per regime and pair of limits, with the traces that have them. A tile names its regime
   // and the numbers of its traces as they are read: the small and the large ones apart, runs of numbers that
   // follow each other as one range.
   const limits=await derive(`
    const groups={};
    for(const c of every)(groups[[c.regime,c.ttft_ms,c.itl_ms].join()]||(groups[[c.regime,c.ttft_ms,c.itl_ms].join()]=[])).push(c.case_id);
    const runs=ids=>['S','L'].flatMap(size=>{const all=[...new Set(ids.map(id=>id.split('-').at(-1)).filter(t=>t[0]===size).map(t=>Number(t.slice(1))))].sort((a,b)=>a-b),tag=n=>size+String(n).padStart(2,'0'),out=[];for(const n of all){if(out.length&&out.at(-1)[1]===n-1)out.at(-1)[1]=n;else out.push([n,n]);}return out.map(([a,b])=>tag(a)+(b===a?'':'–'+tag(b)));}).join(' · ');
    return {actual:[...document.querySelectorAll('.latency-slo-card')].map(t=>[[t.dataset.sloRegime,t.dataset.ttft,t.dataset.itl].join(),t.dataset.traces,[...t.querySelectorAll('span:has(strong)')].map(s=>s.textContent).join(' · '),shown(t)&&[...t.children].every(legible),t.querySelector('b').textContent,t.querySelector('.mono').textContent,t.children.length]),
     expected:Object.entries(groups).map(([key,ids])=>[key,ids.join(),'TTFT ≤ '+number(Number(key.split(',')[1]),0)+' ms · ITL ≤ '+number(Number(key.split(',')[2]),0)+' ms',true,key.split(',')[0]==='HT'?'HT · throughput':'LC · latency',runs(ids),4])};`);
   assert.deepEqual(limits.actual,limits.expected,filename+' SLO limits');
   // The heatmaps, one per topology, colored by the worst of the three signals of a result or by one signal:
   // every cell against the report in each view. The band of the signal shown gives the color; a cell of one
   // signal has its number and, without an alert, one of three steps. A red result with a saved diagnosis has
   // its corner and opens the diagnosis; its name stands under the chart.
   const heat=view=>derive(`
    const view='${view}',regime=document.querySelector('[data-regime][aria-pressed="true"]').dataset.regime,query=document.getElementById('latency-search').value.trim().toLowerCase(),wrong=[],colors={},tables=[...document.querySelectorAll('#latency-tables table.heat')];
    const result=(c,p)=>p==='static'&&report.static_latency?.rows[c.case_id]||c.rows[p],close=(a,b)=>a==null?b==null:Math.abs(a-b)<=1e-9*Math.max(1,Math.abs(b));
    const round=(x,marks,d,by)=>{const hit=marks.find(mark=>x!==mark&&number(x,d+1)===number(mark,d+1));return hit==null?number(x,d&&x>=10?0:marks.some(mark=>Math.abs(x-mark)<by)?d+1:d):(x>hit?'>':'<')+number(hit,d);};
    const text={alert:()=>'',good:f=>round(f.good*100,[50,20],0,.5),ttft:f=>round(f.ttft,[1,5],1,.05),itl:f=>round(f.itl,[1,5],1,.05)},step={good:f=>1+[.9,.7].filter(mark=>f.good<mark).length,ttft:f=>1+[.5,.8].filter(mark=>f.ttft>mark).length,itl:f=>1+[.5,.8].filter(mark=>f.itl>mark).length};
    const expected=[],actual=[];
    let missing=false,noted=0;
    for(const key of ['disagg','agg']){
     const page=report.pages[key],cases=page.cases.filter(c=>(regime==='all'||c.regime===regime)&&(c.case_id+' '+c.dataset+' '+c.source_id).toLowerCase().includes(query)),table=tables.find(t=>t.dataset.heat===key),named=[];
     expected.push({key,view,rows:cases.length?report.core:[],columns:cases.map(c=>c.case_id),cells:cases.length*report.core.length,count:(regime==='all'?'':(regime==='HT'?'HT · throughput':'LC · latency')+' · ')+cases.length+(cases.length===1?' trace':' traces')+' · '+report.core.length+' planners'});
     actual.push({key,view:table?.dataset.heatView||view,rows:[...table?.querySelectorAll('tbody tr')||[]].map(r=>r.dataset.planner),columns:[...table?.querySelectorAll('.heat-col')||[]].map(b=>b.dataset.case),cells:table?.querySelectorAll('tbody td[data-case]').length||0,count:document.querySelector('#latency-'+key+' .right-note').textContent});
     for(const cell of table?.querySelectorAll('tbody td[data-case]')||[]){
      const c=cases.find(c=>c.case_id===cell.dataset.case),p=cell.dataset.planner,say=what=>wrong.push(view+' '+cell.dataset.case+' '+p+': '+what);
      if(!c){say('a trace that is not in view');continue;}
      if(result(c,p).status!=='completed'){missing=true;if(cell.className!=='miss'||cell.textContent!=='—')say('cell of a run without a result');continue;}
      const f=signals(c,result(c,p)),band=view==='alert'?f.band:f[view]==null?'missing':f.one[view],dx=f.band==='red'&&!!report.diagnostics?.rows[c.case_id+'-'+p];
      if(band==='missing')missing=true;
      if(dx)named.push(c.case_id+'-'+p);
      if(cell.className!==bandClass[band]+(dx?' dx':''))say('color '+cell.className+' for a '+band+' result');
      if(cell.textContent!==(band==='missing'?'—':text[view](f)))say('number '+cell.textContent+' for '+text[view](f));
      if(cell.dataset.band!==bandKey[f.band])say('band '+cell.dataset.band+' for '+f.band);
      if(!close(f.good,cell.dataset.good)||!close(f.ttft,cell.dataset.ttft)||!close(f.itl,cell.dataset.itl))say('signals '+[cell.dataset.good,cell.dataset.ttft,cell.dataset.itl]+' for '+[f.good,f.ttft,f.itl]);
      if((cell.dataset.diagnoseCase||'')!==(dx?c.case_id:'')||(cell.dataset.diagnosePlanner||'')!==(dx?p:''))say('diagnosis of a '+f.band+' result');
      if((cell.dataset.step||'')!==(view!=='alert'&&band==='clear'?String(step[view](f)):''))say('step '+cell.dataset.step);
      // Colored by the worst signal, a red cell carries a sign and a yellow one none.
      if(getComputedStyle(cell,'::before').content!==(view==='alert'&&band==='red'?'"!"':'none'))say('sign '+getComputedStyle(cell,'::before').content);
      if(!cell.getAttribute('aria-label').startsWith(bandName[f.band]+(f.good==null?'':', good rate '+rateText(f.good))+(f.ttft==null?'':', TTFT '+timesText(f.ttft)+'× SLO')))say('label '+cell.getAttribute('aria-label'));
      if(cell.textContent&&!legible(cell))say('number that cannot be read');
      (colors[band+(cell.dataset.step||'')]||(colors[band+(cell.dataset.step||'')]=new Set())).add(getComputedStyle(cell).backgroundColor);
     }
     noted+=named.length;
     if([...document.querySelectorAll('#latency-'+key+' .heat-dx button')].map(b=>b.dataset.diagnoseCase+'-'+b.dataset.diagnosePlanner).join()!==named.join())wrong.push(view+' '+key+': the diagnoses under the chart are not those of its red results');
     if(table&&!(shown(table)&&met(table.querySelector('tbody td[data-case]'))))wrong.push(view+' '+key+': heatmap not shown');
     for(const what of placed(table))wrong.push(view+' '+key+' '+what);
    }
    if(Object.values(colors).some(set=>set.size!==1)||new Set(Object.values(colors).map(set=>[...set][0])).size!==Object.keys(colors).length)wrong.push(view+': the bands and steps do not have one color each');
    // The key, once for both charts: the rules of the view, and what a corner means when there is one. Its marks
    // stand in the order of the bands, each beside its own words and in the color its cells have: no alert in a
    // gray, in three steps that grow stronger toward the limit in a view of one signal, then yellow, then red.
    const legend=document.getElementById('latency-legend'),words=legend.textContent,marks=[...legend.querySelectorAll('.sw')].map(i=>[i.className,getComputedStyle(i,'::before').content==='"!"']);
    const rules={alert:['Worst of 3 signals','No alert','Yellow: good rate ≤ 50%, or a mean above 1× its SLO','Red: good rate below 20%, or a mean at 5× its SLO or more'],good:['from 90%','from 70%','above 50%','20% to 50%','below 20%'],ttft:['Mean TTFT ÷ SLO','up to 0.5×','up to 0.8×','up to 1×','above 1×','5× or more'],itl:['Mean ITL ÷ SLO','up to 0.5×','up to 0.8×','up to 1×','above 1×','5× or more']}[view];
    if(tables.length&&(!rules.every(rule=>words.includes(rule))||words.includes('incomplete')!==missing||words.includes('with a diagnosis')!==noted>0||document.querySelectorAll('.heat-legend').length!==1))wrong.push(view+' legend: '+words);
    if(view==='alert'&&tables.length&&marks.map(m=>m.join()).join(' ')!==['sw b-ok,false','sw b-warn,false','sw b-bad sign,true',...(missing?['sw miss,false']:[]),...(noted?['sw b-bad sign dx,true']:[])].join(' '))wrong.push('alert legend marks: '+marks.join(' '));
    if(tables.length){
     const stepped=(a,b,c)=>[['sw b-ok','1',a],['sw b-ok','',b],['sw b-ok','3',c]],means=[...stepped('up to 0.5×','up to 0.8×','up to 1×'),['sw b-warn','','above 1×'],['sw b-bad','','5× or more']];
     const keys={alert:[['sw b-ok','','No alert'],['sw b-warn','','Yellow: good rate ≤ 50%, or a mean above 1× its SLO'],['sw b-bad sign','','Red: good rate below 20%, or a mean at 5× its SLO or more']],good:[...stepped('from 90%','from 70%','above 50%'),['sw b-warn','','20% to 50%'],['sw b-bad','','below 20%']],ttft:means,itl:means}[view];
     const items=[...legend.querySelectorAll(':scope>span:has(>i.sw)')],key=items.map(s=>[s.querySelector('i').className,s.querySelector('i').dataset.step||'',s.textContent]),tint=i=>fill(i.querySelector('i'));
     if(!same(key,[...keys,...(missing?[['sw miss','','incomplete']]:[]),...(noted?[view==='alert'?['sw b-bad sign dx','','red result with a diagnosis']:['sw dx ring','','red on its worst signal, with a diagnosis']]:[])])||legend.firstElementChild.textContent!==rules[0]&&view!=='good'||view==='good'&&legend.firstElementChild.textContent!=='Good rate')wrong.push(view+' key: '+JSON.stringify(key));
     // A mark of the key has the color of the cells of its band and step, where the charts have such a cell.
     const band={'b-ok':'clear','b-warn':'yellow','b-bad':'red'};
     for(const [i,[cls,step]] of key.slice(0,keys.length).entries()){const cells=colors[band[cls.split(' ')[1]]+(view==='alert'||cls!=='sw b-ok'?'':step||'2')];if(!shown(items[i])||cells&&!cells.has(tint(items[i])))wrong.push(view+' key: the color beside "'+key[i][2]+'" is not the color of its cells');}
     const quiet=items.filter((s,i)=>i<keys.length&&key[i][0]==='sw b-ok').map(tint),warn=hue(tint(items[keys.length-2])),bad=hue(tint(items[keys.length-1]));
     if(!(quiet.every(c=>hue(c)[1]<.25)&&(quiet.length<2||fading([...quiet].reverse(),ground(legend)))&&warn[0]>=35&&warn[0]<=70&&warn[1]>=.5&&(bad[0]<=20||bad[0]>=340)&&bad[1]>=.5))wrong.push(view+' key: no alert is not gray in steps toward the limit, or yellow is not yellow, or red is not red');
    }
    return {wrong,actual,expected,pressed:[...document.querySelectorAll('[data-heat-metric][aria-pressed="true"]')].map(b=>b.dataset.heatMetric).join(),noted,hooks:['#latency-tables table.heat td[data-diagnose-case]','.heat-dx button[data-diagnose-case]','.latency-table button[data-diagnose-case]','[data-diagnose-case]'].map(s=>document.querySelectorAll(s).length),empty:document.querySelectorAll('#latency-tables .empty').length,tables:document.querySelectorAll('.latency-table').length};`);
   const heated=async(view,where)=>{
    const found=await heat(view);
    assert.equal(found.pressed,view,where+' view chosen');
    assert.deepEqual(found.actual,found.expected,where+' heatmaps');
    assert.deepEqual(found.wrong,[],where+' heatmap cells');
    return found;
   };
   for(const view of ['alert','good','ttft','itl','alert']){
    await evaluate(`document.querySelector('[data-heat-metric="${view}"]').click()`);
    await heated(view,filename+' colored by '+view);
   }
   // The tables under "All numbers": every result with its good rate, both means in milliseconds and as
   // multiples of the limit, and its band; a red result with a diagnosis has its button.
   const cells=await derive(`
    const wrong=[],result=(c,p)=>p==='static'&&report.static_latency?.rows[c.case_id]||c.rows[p],actual=[],expected=[];
    for(const key of ['disagg','agg']){
     const table=document.querySelector('#latency-'+key+' details.numbers:not([open]) .latency-table'),cases=report.pages[key].cases;
     actual.push([[...table.querySelectorAll('thead th[data-trace]')].map(h=>[h.dataset.trace,h.querySelector('button[data-case]').textContent,h.querySelector('.dataset').textContent].join()),[...table.querySelectorAll('tbody tr')].map(r=>r.dataset.planner),table.querySelectorAll('tbody td').length]);
     expected.push([cases.map(c=>[c.case_id,c.case_id,c.dataset].join()),report.core,cases.length*report.core.length]);
     for(const cell of table.querySelectorAll('tbody td')){
      const c=cases.find(c=>c.case_id===cell.dataset.case),p=cell.dataset.planner,say=what=>wrong.push(cell.dataset.case+' '+p+': '+what),row=c&&result(c,p);
      if(!c||cell.parentNode.dataset.planner!==p){say('not the cell of its row and column');continue;}
      if(row.status!=='completed'){if(!cell.querySelector('.badge.fail'))say('cell of a run without a result');continue;}
      const f=signals(c,row),line=(name,value,ratio)=>{const l=cell.querySelector('.latency-line[data-metric="'+name+'"]');return ratio==null?!l:!!l&&l.querySelector('.latency-value').textContent===number(value,1)+' ms'&&l.querySelector('.latency-ratio').textContent===timesText(ratio)+'×'&&l.querySelector('.latency-ratio').className.trim()===('latency-ratio '+({red:'severe',yellow:'over'}[f.one[name]]||'')).trim();};
      if(cell.dataset.health!==bandKey[f.band]||cell.querySelector('.latency-health').textContent!==bandName[f.band]+(f.band!=='missing'&&Object.values(f.one).includes('missing')?' *':''))say('band '+cell.dataset.health+' for '+f.band);
      if(cell.querySelector('.latency-good').textContent!==(f.good==null?'—':rateText(f.good)))say('good rate '+cell.querySelector('.latency-good').textContent);
      if(!line('ttft',f.m.mean_ttft_ms,f.ttft))say('mean TTFT');
      if(!line('itl',f.m.mean_itl_ms,f.itl))say('mean ITL');
      if(!!cell.querySelector('button[data-diagnose-case="'+c.case_id+'"][data-diagnose-planner="'+p+'"]')!==(f.band==='red'&&!!report.diagnostics?.rows[c.case_id+'-'+p]))say('Diagnose button');
     }
    }
    return {wrong,actual,expected};`);
   assert.deepEqual(cells.actual,cells.expected,filename+' latency tables: traces, planners, cells');
   assert.deepEqual(cells.wrong,[],filename+' latency table cells');
   // A cell under the pointer tells its three numbers against the limits.
   const [trace,planner]=await evaluate(`(()=>{const cell=document.querySelector('#latency-agg table.heat td[data-case][data-band]');return cell?[cell.dataset.case,cell.dataset.planner]:['',''];})()`);
   let [x,y]=trace?await middle(`#latency-agg table.heat td[data-case="${trace}"][data-planner="${planner}"]`):[0,0];
   await hover(x,y);
   const told=!trace?{shown:true}:await derive(`const c=every.find(c=>c.case_id==='${trace}'),f=signals(c,'${planner}'==='static'&&report.static_latency?.rows[c.case_id]||c.rows['${planner}']),tip=document.getElementById('chart-tip'),lines=[...tip.children].map(e=>e.textContent);return {shown:!tip.hidden&&lines[6].startsWith('Result'+bandName[f.band]),actual:lines.slice(0,6),expected:[name('${planner}'),c.case_id+' · '+c.dataset,'Good rate'+rateText(f.good),'Mean TTFT'+number(f.m.mean_ttft_ms,1)+' ms · '+timesText(f.ttft)+'× SLO','Mean ITL'+number(f.m.mean_itl_ms,1)+' ms · '+timesText(f.itl)+'× SLO','SLOTTFT ≤ '+number(c.ttft_ms,0)+' ms · ITL ≤ '+number(c.itl_ms,0)+' ms']};`);
   assert(told.shown,filename+' tooltip of a heatmap cell');assert.deepEqual(told.actual,told.expected,filename+' tooltip of a heatmap cell');
   // A red result with a saved diagnosis opens it, from its cell, from its name under the chart and from its
   // button in the table; the diagnosis leads on to every number of the trace. The report says how many there are.
   const found=await heated('alert',filename),diagnoses=await evaluate(`(()=>{const rows=report.diagnostics?.rows||{};return Object.keys(rows).length;})()`);
   assert.deepEqual(found.hooks,[found.noted,found.noted,found.noted,3*found.noted],filename+' diagnosis controls');
   assert(found.noted<=diagnoses&&(found.noted>0)===(diagnoses>0),filename+' diagnoses of the report shown: '+found.noted+' of '+diagnoses);
   const diagnosed=await evaluate(`(()=>{const b=document.querySelector('[data-diagnose-case]');if(b)b.click();return !!b;})()`);
   assert.equal(diagnosed,diagnoses>0,'diagnosis controls');
   if(diagnosed){
    assert(await evaluate(`document.getElementById('case-dialog').open&&!!document.querySelector('.diagnosis-text')?.textContent`),filename+' diagnosis of a red result');
    await evaluate(`document.getElementById('close-dialog').click()`);
    for(const hook of ['#latency-tables table.heat td[data-diagnose-case]','.heat-dx button[data-diagnose-case]','.latency-table button[data-diagnose-case]']){
     const told=await evaluate(`(()=>{const e=document.querySelector('${hook}'),d=document.getElementById('case-dialog');e.click();const first=[d.open,d.classList.contains('diagnosis-dialog'),document.getElementById('case-title').textContent===report.planners[e.dataset.diagnosePlanner]+' · '+e.dataset.diagnoseCase,document.querySelector('.diagnosis-text')?.textContent===report.diagnostics.rows[e.dataset.diagnoseCase+'-'+e.dataset.diagnosePlanner].summary];document.querySelector('#case-content button[data-case]')?.click();return {first,trace:e.dataset.diagnoseCase,planner:e.dataset.diagnosePlanner};})()`);
     assert.deepEqual(told.first,[true,true,true,true],filename+' diagnosis from '+hook);
     assert.deepEqual(await dialog(),{open:true,diagnosis:false,title:await evaluate(`allCases.find(c=>c.case_id==='${told.trace}').case_id+' · '+allCases.find(c=>c.case_id==='${told.trace}').dataset`),rows:await evaluate(`report.core.length`),marked:told.planner,broken:false,tip:false},filename+' from the diagnosis to every number of the trace');
     await evaluate(`document.getElementById('close-dialog').click()`);
    }
    // The pointer itself on a cell with a corner opens the diagnosis.
    [x,y]=await middle('#latency-tables table.heat td[data-diagnose-case]');
    await click(x,y);
    assert.deepEqual(await dialog().then(d=>[d.open,d.diagnosis]),[true,true],filename+' click on a red cell with a diagnosis');
    await click(4,4);
    assert.equal((await dialog()).open,false,filename+' diagnosis closed by a click beside it');
   }
   // The pointer on any other cell opens the dialog of its trace with the row of its planner marked; a column
   // head opens it from the keyboard.
   const plain=await evaluate(`(()=>{const cell=document.querySelector('#latency-tables table.heat td[data-case]:not([data-diagnose-case])');return [cell.dataset.case,cell.dataset.planner,allCases.find(c=>c.case_id===cell.dataset.case).dataset,cell.closest('table').dataset.heat];})()`);
   [x,y]=await middle(`#latency-${plain[3]} table.heat td[data-case="${plain[0]}"][data-planner="${plain[1]}"]`);
   await click(x,y);
   assert.deepEqual(await dialog(),{open:true,diagnosis:false,title:plain[0]+' · '+plain[2],rows:await evaluate(`report.core.length`),marked:plain[1],broken:false,tip:false},filename+' dialog from a heatmap cell');
   await dialogNumbers(plain[0],filename);
   await click(4,4);
   assert.equal((await dialog()).open,false,filename+' dialog closed by a click beside it');
   await evaluate(`document.querySelector('#latency-${plain[3]} .heat-col[data-case="${plain[0]}"]').focus()`);
   await enter();
   assert.deepEqual(await dialog().then(d=>[d.open,d.diagnosis,d.title,d.marked]),[true,false,plain[0]+' · '+plain[2],''],filename+' dialog from a column head of the heatmap');
   await evaluate(`document.getElementById('close-dialog').click()`);
   await hover(0,0);
   // The regime and the search act on both charts and both tables; a table that was unfolded stays so.
   await evaluate(`document.querySelector('#latency-agg details').open=true;document.querySelector('[data-regime="HT"]').click()`);
   assert.deepEqual((await heated('alert',filename+' HT')).actual.map(t=>t.columns.length),await evaluate(`['disagg','agg'].map(key=>report.pages[key].cases.filter(c=>c.regime==='HT').length)`),filename+' HT traces');
   assert.deepEqual(await evaluate(`[[...document.querySelectorAll('#latency-tables details')].map(d=>d.open),[...document.querySelectorAll('.latency-table')].map(t=>t.querySelectorAll('thead th[data-trace]').length)]`),[[false,true],await evaluate(`['disagg','agg'].map(key=>report.pages[key].cases.filter(c=>c.regime==='HT').length)`)],filename+' HT tables, the unfolded one still unfolded');
   const word=await evaluate(`allCases.at(-1).dataset`);
   await evaluate(`document.querySelector('#latency-agg details').open=false;document.querySelector('[data-regime="all"]').click();document.getElementById('latency-search').value=' ${word.toUpperCase()} ';document.getElementById('latency-search').dispatchEvent(new Event('input'))`);
   const sought=(await heated('alert',filename+' search')).actual.flatMap(t=>t.columns),named=await evaluate(`allCases.filter(c=>c.dataset===${JSON.stringify(word)}).map(c=>c.case_id)`);
   assert(named.length>0&&named.every(id=>sought.includes(id))&&sought.length<await evaluate(`allCases.length`),filename+' traces of a dataset searched for '+JSON.stringify(sought));
   await evaluate(`document.getElementById('latency-search').value='no-such-trace';document.getElementById('latency-search').dispatchEvent(new Event('input'))`);
   assert.deepEqual(await heated('alert',filename+' empty search').then(f=>[f.empty,f.tables,f.hooks[3]]),[2,0,0],filename+' search without a match');
   await evaluate(`document.getElementById('latency-search').value='';document.getElementById('latency-search').dispatchEvent(new Event('input'))`);
   await heated('alert',filename+' after the filters');
  }
  if(filename==='datasets.html'){
   // Every trace of every dataset: its load is the saved arrival series, and its targets, engines and GPUs are
   // those of the report. A setting is on the trace or, when all traces share it, stated once for all of them.
   // The engines and the GPUs of a trace are folded in its card; the load and the targets are not.
   const visible=()=>evaluate(`['dataset','trace'].map(key=>[...document.querySelectorAll('[data-'+key+']')].filter(e=>e.getClientRects().length).length)`);
   assert.deepEqual(await visible(),[whole.datasets,2*whole.shared.all],filename+' datasets and traces');
   assert.deepEqual(await evaluate(`[new Set(allCases.map(c=>c.dataset)).size,allCases.length,Object.keys(arrivals).length,Object.keys(report.engines.rows).length,document.querySelectorAll('[data-trace] .load-line').length]`),[whole.datasets,...Array(4).fill(2*whole.shared.all)],filename+' series and engines of the report');
   assert.deepEqual(await evaluate(`[document.querySelectorAll('details.trace-more:not([open])').length,[...document.querySelectorAll('[data-trace]')].every(card=>card.querySelector('details.trace-more [data-engine]')&&card.querySelector('details.trace-more [data-gpus]')&&!card.querySelector('details [data-sla],details .load-plot,details [data-load]')),document.querySelector('#app>details.guide#dataset-guide:not([open])>summary').textContent,document.querySelectorAll('.planner-note,table.ranking,.latency-table').length]`),[2*whole.shared.all,true,'How to read a trace',0],filename+' folded parts');
   // The datasets stand in the order in which the report has their first trace, each under its name with the
   // number of its traces and, when they are all as long, their length.
   const panels=await derive(`
    const names=[...new Set(every.map(c=>c.dataset))];
    return [[...document.querySelectorAll('[data-dataset]')].map(panel=>[panel.dataset.dataset,panel.querySelector('h2').textContent,panel.querySelector('.panel-head p').textContent,panel.querySelectorAll('[data-trace]').length]),
     names.map(n=>{const all=every.filter(c=>c.dataset===n),long=new Set(all.map(c=>c.duration_s));return [n,n,all.length+' traces'+(long.size===1?', each '+length(all[0].duration_s)+' long':''),all.length];})];`);
   assert.deepEqual(panels[0],panels[1],filename+' datasets in the order of the report, each with its traces counted');
   const cards=await evaluate(`(()=>{
    const count=v=>v.toLocaleString('en-US'),digits=v=>v.toLocaleString('en-US',{maximumSignificantDigits:4}),rate=v=>digits(v)+' req/s';
    // A length in two units at most, rounded to the smaller one; the moment an axis label such as "6 h" names.
    const units=[['d',86400],['h',3600],['min',60],['s',1]];
    const length=s=>{const fine=units[Math.min(3,units.findIndex(u=>s>=u[1])+1)][1];let left=Math.round(s/fine)*fine;return units.map(([unit,size])=>{const n=Math.floor(left/size);left-=n*size;return n?n+' '+unit:'';}).filter(Boolean).join(' ');};
    const moment=t=>{const [n,unit]=t.split(' ');return n*units.find(u=>u[0]===unit)[1];};
    const policy=report.resource_policy,pool=p=>p==='aggregate'?'Shared pool':p==='prefill'?'Prefill':'Decode',settings=o=>Object.entries(o).map(([k,v])=>k+'='+v).join(' · ');
    const labels={model:'Model',router:'Router',system:'System',backend:'Backend',gpus:'GPUs per worker',tp:'TP','attention-dp':'Attention DP',moe:'MoE TP / EP',args:'Engine arguments',runtime:'Runtime'};
    const guide=Object.fromEntries([...document.querySelectorAll('#dataset-shared [data-shared]')].map(e=>[e.dataset.shared,e.textContent]));
    // A setting is stated once for all traces, or on the trace, in its place.
    const stated=(where,facts)=>Object.entries(facts).every(([key,value])=>{const own=[...where.querySelectorAll(':scope>[data-fact="'+key+'"],:scope>div>[data-fact="'+key+'"]')];return key in guide?guide[key]===labels[key]+value&&!own.length:own.length===1&&own[0].textContent===labels[key]+' '+value;});
    const sizes=size=>[...new Set(allCases.filter(c=>c.size===size).map(c=>Object.values(report.experiment_setup.rows[c.case_id].initial_workers).reduce((a,b)=>a+b,0)))].sort((a,b)=>a-b).join(' or '),buckets=allCases.map(c=>arrivals[c.case_id].bucket_s);
    const read=[...document.querySelectorAll('.dataset-guide p')].map(p=>p.textContent);
    return {guide:read.includes('S · small initial deployment, '+sizes('small')+' workers. L · large initial deployment, '+sizes('large')+' workers. The number tells the traces of a group apart.')&&read.some(p=>p.includes('one time bucket of '+count(Math.min(...buckets))+' s to '+count(Math.max(...buckets))+' s'))&&read.some(p=>p.startsWith('The peak rate is the highest full bucket, so a shorter last bucket is drawn but not counted')),
     // The line under the title spells out a trace ID, and the settings every trace shares stand after the datasets.
     line:document.querySelector('[data-trace-id-note]').textContent===('Trace ID. '+Object.entries(report.pages).map(([key,page])=>page.prefix+' '+(key==='agg'?'aggregated':'disaggregated')+' serving').join(' · ')+' · HT throughput-focused · LC latency-focused · S small initial deployment, '+sizes('small')+' workers · L large, '+sizes('large')+' workers · the number tells the traces of a group apart.'),
     shared:Object.keys(guide).length>0&&document.getElementById('dataset-shared').getClientRects().length>0&&document.getElementById('dataset-shared-title').textContent==='Settings shared by all '+allCases.length+' traces',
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
     const sla=texts('[data-sla]')==='TTFT ≤ '+count(c.ttft_ms)+' ms · ITL ≤ '+count(c.itl_ms)+' ms'&&texts('[data-sla] strong')===count(c.ttft_ms)+' ms|'+count(c.itl_ms)+' ms';
     const pools=Object.keys(e.engines),engine=stated(card.querySelector('[data-engine]'),{model:e.model,router:e.router})&&card.querySelectorAll('[data-pool]').length===pools.length&&pools.every(p=>{
      const x=e.engines[p];
      return x.tp_size*x.attention_dp_size===s.gpus_per_worker[p]&&stated(card.querySelector('[data-pool="'+p+'"]'),{system:x.system,backend:x.backend+' '+x.backend_version,gpus:s.gpus_per_worker[p],tp:x.tp_size,'attention-dp':x.attention_dp_size,moe:x.moe_tp_size+' / '+x.moe_ep_size,args:settings(x.extra_args),runtime:settings(x.runtime)});
     });
     // The GPUs: Static's fleet, the ceiling worked out from it, and the bounds of every pool, whole lines; the
     // line that unfolds them states the range from the Static GPUs to the ceiling.
     const most=Math.max(...Object.values(s.gpus_per_worker)),extra=policy.gpu_budget_extra_workers,ceiling=Number.isInteger(extra)?[s.baseline_gpus+extra*most,s.baseline_gpus+' + '+extra+' × '+most]:[policy.gpu_budget_multiplier*s.baseline_gpus,policy.gpu_budget_multiplier+' × '+s.baseline_gpus];
     const fleet=pools.map(p=>s.initial_workers[p]+' '+(p==='aggregate'?'shared':p)+' '+(s.initial_workers[p]===1?'worker':'workers')+' × '+s.gpus_per_worker[p]+' GPUs').join(' + ')+' = '+pools.reduce((sum,p)=>sum+s.initial_workers[p]*s.gpus_per_worker[p],0)+' GPUs';
     const gpus=ceiling[0]===s.gpu_budget&&texts('[data-gpus]>div')===['Static: '+fleet,'Ceiling: '+ceiling[0]+' GPUs = '+ceiling[1]+' · Minimum: '+s.min_gpus+' GPUs',pools.map(p=>pool(p)+': '+s.min_workers[p]+'–'+s.max_workers[p]+' workers ('+s.min_workers[p]*s.gpus_per_worker[p]+'–'+s.max_workers[p]*s.gpus_per_worker[p]+' GPUs)').join(' · ')].join('|')&&texts('details.trace-more>summary')==='Engine and GPUs · '+s.baseline_gpus+' → '+s.gpu_budget+' GPUs';
     const named=texts('h3>*')===[c.case_id+' →',c.topology==='agg'?'Aggregated':'Disaggregated',c.regime==='HT'?'HT · throughput':'LC · latency',c.size].join('|')&&card.querySelector('h3 a[href="traces.html#'+c.case_id+'"]')!==null&&card.closest('[data-dataset]').dataset.dataset===c.dataset;
     return !(load&&sla&&engine&&gpus&&named);
    }).map(c=>c.case_id)};
   })()`);
   assert.deepEqual(cards,{guide:true,line:true,shared:true,short:['A-HT-L04','A-LC-L04','D-HT-L04','D-LC-L04'],mismatches:[]},filename+' trace cards against the report');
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
    assert(await evaluate(`[...document.querySelectorAll('[data-trace]')].every(card=>{const c=allCases.find(c=>c.case_id===card.dataset.trace);return (card.getClientRects().length>0)===(('${topology}'==='all'||c.topology==='${topology}')&&('${regime}'==='all'||c.regime==='${regime}')&&(c.case_id+' '+c.dataset+' '+c.source_id).toLowerCase().includes('${query}'.trim().toLowerCase()));})&&[...document.querySelectorAll('[data-dataset]:not(.hidden)')].every(panel=>{const all=panel.querySelectorAll('[data-trace]').length,left=panel.querySelectorAll('[data-trace]:not(.hidden)').length;return panel.querySelector('[data-dataset-count]').textContent===(left===all?'':left+' of '+all+' traces shown');})&&document.querySelector('button[data-topology="${topology}"]').getAttribute('aria-pressed')==='true'&&document.querySelector('button[data-regime="${regime}"]').getAttribute('aria-pressed')==='true'&&document.getElementById('dataset-count').textContent.${traces?`startsWith('Showing ${traces} of '+allCases.length+' traces in ${datasets} of '+new Set(allCases.map(c=>c.dataset)).size+' datasets')`:`startsWith('No traces match')`}`),`Datasets filter ${topology} ${regime} ${query}`);
    return [datasets,traces];
   };
   for(const topology of ['agg','disagg']){
    assert.deepEqual(await filtered(topology,'all'),[whole.datasets,whole.shared.all]);
    for(const regime of ['HT','LC'])assert.equal((await filtered(topology,regime))[1],whole.shared[regime]);
   }
   for(const regime of ['HT','LC'])assert.equal((await filtered('all',regime))[1],2*whole.shared[regime]);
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
   assert.deepEqual(await filtered('all','all'),[whole.datasets,2*whole.shared.all]);
   // The traces of a dataset stand side by side where the window has room, and every chart fills its card. A
   // setting and a latency target stay on one line, number and unit together: the settings are unfolded to be
   // measured.
   await evaluate(`document.querySelectorAll('details.trace-more').forEach(d=>{d.open=true;})`);
   for(const [width,least,most,chart] of [[320,1,1,180],[360,1,1,220],[390,1,1,220],[650,1,1,220],[1280,2,3,220],[2560,3,3,220]]){
    await resize(width);
    const layout=await evaluate(`(()=>{const cards=[...document.querySelector('[data-dataset]').querySelectorAll('[data-trace]')].map(c=>c.getBoundingClientRect());return {page:document.documentElement.scrollWidth,whole:[...document.querySelectorAll('[data-fact]:not([data-fact="args"]),[data-sla] strong')].every(fact=>new Set([...fact.getClientRects()].map(line=>line.top)).size===1),row:cards.filter(b=>b.top===cards[0].top).length,inside:cards.every(b=>b.left>=0&&b.right<=${width}),charts:[...document.querySelectorAll('.load-plot')].every(p=>{const b=p.getBoundingClientRect(),g=p.querySelector('svg').getBoundingClientRect();return b.width>=${chart}&&Math.abs(g.width-b.width)<1&&Math.round(g.height)===112&&[...p.parentNode.querySelectorAll('.load-y,.load-x span,.load-peak')].every(t=>{const r=t.getBoundingClientRect(),card=p.closest('[data-trace]').getBoundingClientRect();return r.left>=card.left&&r.right<=card.right;});})};})()`);
    assert(layout.page<=width&&layout.whole&&layout.row>=least&&layout.row<=most&&layout.inside&&layout.charts,`Datasets layout at ${width} px: ${JSON.stringify(layout)}`);
   }
   await evaluate(`document.querySelectorAll('details.trace-more').forEach(d=>{d.open=false;})`);
   await resize(1280);
  }
  if(filename==='traces.html'){
   // Every trace: the bars and the table rank the saved scores, with the planners that have none below them, and
   // the arrival series is the whole trace. A row of bars per planner: goodput per GPU against the best planner
   // of the trace, the good rate, the average GPUs against the ceiling with a line at the Static GPUs, and the
   // mean TTFT and ITL as multiples of their limits with a line at 1×, on a scale that ends at the largest
   // multiple of the trace, between 1.25× and 5×. The table under "All numbers" has every column, in its order.
   // A chart is drawn for the arrivals and for every kind of series a planner of the trace has: a trace with no
   // series, its Static replay pending too, shows its arrivals alone.
   assert(await evaluate(`document.querySelectorAll('#trace-select option').length===allCases.length&&[...document.querySelectorAll('#trace-select option')].every((o,i)=>o.value===allCases[i].case_id)&&allCases.length===${2*whole.shared.all}`),filename+' traces to pick');
   // An option reads as its trace, dataset and deployment size, under its topology and regime.
   assert.deepEqual(await evaluate(`[...document.querySelectorAll('#trace-select option')].map(o=>[o.textContent,o.parentNode.label])`),await evaluate(`allCases.map(c=>[c.case_id+' · '+c.dataset+' · '+c.size,report.pages[c.topology].title+' · '+(c.regime==='HT'?'HT · throughput':'LC · latency')])`),filename+' traces to pick, as they read');
   const mismatches=await derive(`
    const wrong=[],heads=['Rank','Planner','Goodput / GPU ↑','Good rate','Goodput','GPU hours','Avg GPUs','Mean TTFT','P95 TTFT','P99 TTFT','Mean ITL','P95 E2E','Oscillations','Scale events','SLO status'];
    const ms=v=>number(v,v>=1000?0:1),close=(a,b)=>Math.abs(a-b)<=1e-9*Math.max(1,Math.abs(b)),end=t=>number(t,Number.isInteger(t)?0:2)+'×';
    let pointed=false;
    for(const c of every){
     showTrace(c.case_id,true);
     const say=what=>wrong.push(c.case_id+': '+what),s=setup[c.case_id],order=ranks(c),top=best(c);
     const all=[...document.querySelectorAll('#trace-leaderboard tbody tr')],rows=all.filter(r=>done(c,r.dataset.planner)),scores=rows.map(r=>value(c,r.dataset.planner));
     if(all.length!==report.core.length||!rows.every((r,i)=>r===all[i])||!scores.every((s,i)=>i===0||scores[i-1]>=s))say('rows of the table not in the order of the scores');
     if(!all.slice(rows.length).every(r=>!('rank' in r.dataset)&&!!r.querySelector('.badge.fail')))say('row of a run without a result');
     if(!rows.every(r=>Number(r.dataset.rank)===order[r.dataset.planner]))say('ranks '+rows.map(r=>r.dataset.rank));
     if(traces.arrivals[c.case_id].counts.reduce((a,b)=>a+b,0)!==c.requests)say('arrivals are not the requests of the trace');
     if(location.hash!=='#'+c.case_id)say('address '+location.hash);
     const lines=Object.entries(traceState.data.lines).filter(([p])=>!traceState.hidden.has(p)).map(([,line])=>line.series),kinds=['queued','ttft_ms','itl_ms','kv_utilization','cache_reuse',...(c.topology==='disagg'?['ready_prefill']:[]),'ready_decode','gpus'];
     const panels=1+kinds.filter(k=>lines.some(s=>s[k]?.some(v=>v!=null))).length;
     if(![...document.querySelectorAll('#trace-charts [data-trace-panel]')].every(panel=>panel.querySelectorAll('canvas').length===1&&!panel.querySelector('svg,img'))||document.querySelectorAll('#trace-charts [data-trace-panel]').length!==panels)say('a chart over time that is not one canvas');
     if(!(traceState.panels.length===panels&&traceState.panels.every(p=>{const g=p.canvas.getContext('2d').getImageData(0,0,p.canvas.width,p.canvas.height).data;for(let i=3;i<g.length;i+=4)if(g[i])return true;return false;})))say('charts over time not drawn');
     if([...document.querySelectorAll('#trace-leaderboard thead th')].map(h=>h.firstChild.textContent).join('|')!==heads.join('|')||!document.querySelector('#trace-leaderboard details.numbers:not([open]) table.ranking.trace-table'))say('columns of the table, folded under "All numbers"');
     // The facts of the trace above its leaderboard, with its GPU allowance.
     if([...document.querySelectorAll('#trace-specs>div')].map(d=>d.textContent).join('|')!==['Serving'+(c.topology==='agg'?'Aggregated':'Disaggregated')+' · '+c.regime+' · '+c.size,'Length'+length(c.duration_s),'Requests'+number(c.requests,0),'SLOTTFT ≤ '+number(c.ttft_ms,0)+' ms · ITL ≤ '+number(c.itl_ms,0)+' ms','GPU allowanceStatic '+s.baseline_gpus+' → ceiling '+s.gpu_budget+' GPUs'].join('|'))say('facts '+document.getElementById('trace-specs').textContent);
     const finished=report.core.filter(p=>done(c,p)),list=finished.map(p=>value(c,p)),write=apart(list),f=Object.fromEntries(finished.map(p=>[p,signals(c,c.rows[p])]));
     // The goodput per GPU beside a bar: one number of decimals for the trace, enough to tell two scores apart.
     let decimals=list.some(v=>v>0)?Math.max(0,3-Math.floor(Math.log10(Math.max(...list)))):0;
     while(decimals<10&&new Set(list.map(v=>v.toFixed(decimals))).size<new Set(list).size)decimals++;
     const scale=key=>Math.max(1.25,Math.min(5,Math.max(0,...finished.map(p=>f[p][key]).filter(v=>v!=null)))),tops={ttft:scale('ttft'),itl:scale('itl')},bars=document.querySelector('#trace-leaderboard .tbars');
     if(bars.dataset.traceBars!==c.case_id||!close(Number(bars.dataset.topTtft),tops.ttft)||!close(Number(bars.dataset.topItl),tops.itl)||!shown(bars))say('scales of the latency bars');
     // The bars and the charts over time can be seen: every bar at least 6 px high on a track that stands out,
     // every chart visible and not faded out. Every chart of the first trace is pointed at, and a bar of the first
     // trace that has one: a trace with no finished run has no bar.
     if([...bars.querySelectorAll('.tbar .cellbar')].some(t=>t.getBoundingClientRect().height<6||!shown(t)||t.firstElementChild.getBoundingClientRect().height<6||getComputedStyle(t.firstElementChild).visibility!=='visible')||![...bars.querySelectorAll('.tbar b,.trace-name,.place')].every(legible))say('a bar less than 6 px high, or a bar or a number that cannot be seen');
     if(!traceState.panels.every(p=>shown(p.canvas)))say('a chart over time that is not shown');
     if(c===every[0]&&!traceState.panels.every(p=>met(p.canvas)))say('a chart over time that is not under the pointer at its middle');
     if(!pointed&&bars.querySelector('.tbar .cellbar')){pointed=true;if(!met(bars.querySelector('.tbar .cellbar')))say('a bar that is not under the pointer at its middle');}
     if([...bars.querySelectorAll('.tbar-head small')].map(e=>e.textContent).join('|')!==['req/s per GPU','of requests','line: Static '+s.baseline_gpus+' · full bar: ceiling '+s.gpu_budget,'line: 1× = '+number(c.ttft_ms,0)+' ms · full bar: '+end(tops.ttft),'line: 1× = '+number(c.itl_ms,0)+' ms · full bar: '+end(tops.itl)].join('|'))say('what the bars are measured against: '+[...bars.querySelectorAll('.tbar-head small')].map(e=>e.textContent).join(' | '));
     const drawn=[...bars.querySelectorAll('[data-trace-row]')];
     if(drawn.map(r=>r.dataset.traceRow).join()!==all.map(r=>r.dataset.planner).join())say('rows of bars not in the order of the table');
     for(const [i,line] of drawn.entries()){
      const p=line.dataset.traceRow,cells=[...(all[i]?.cells||[])].map(td=>td.textContent);
      if(!done(c,p)){if('rank' in line.dataset||!line.querySelector('.badge.fail'))say(p+' row of bars of a run without a result');continue;}
      const m=c.rows[p].metrics,d=traces.details[c.case_id+'-'+p]||{},won=top>0&&m.goodput_per_gpu===top;
      if(Number(line.dataset.rank)!==order[p]||line.classList.contains('top')!==won||line.querySelector('.place').textContent!==place(order[p])||line.style.getPropertyValue('--c')!==traceStyle[p].color||line.querySelector('.trace-name').textContent!==name(p))say(p+' place, name or color of its row of bars');
      const want={goodput_per_gpu:[m.goodput_per_gpu,top>0?m.goodput_per_gpu/top:0,number(m.goodput_per_gpu,decimals),null],good_rate:[m.good_rate,m.good_rate,rateText(m.good_rate),null],average_gpus:[d.average_gpus,d.average_gpus/s.gpu_budget,number(d.average_gpus,1),s.baseline_gpus/s.gpu_budget],ttft:[f[p].ttft,f[p].ttft/tops.ttft,timesText(f[p].ttft)+'×',1/tops.ttft],itl:[f[p].itl,f[p].itl/tops.itl,timesText(f[p].itl)+'×',1/tops.itl]};
      if([...line.querySelectorAll('.tbar')].map(b=>b.dataset.bar).join()!==Object.keys(want).join())say(p+' bars '+[...line.querySelectorAll('.tbar')].map(b=>b.dataset.bar));
      for(const [key,[v,share,text,mark]] of Object.entries(want)){
       const bar=line.querySelector('[data-bar="'+key+'"]'),track=bar.querySelector('.cellbar'),fill=track.firstElementChild,told=bar.querySelector('b').textContent;
       if(!real(v)){if(told!=='—'||fill.style.width!=='0%'||'value' in bar.dataset)say(p+' '+key+' bar of a value that is not reported');continue;}
       if(!close(Number(bar.dataset.value),v)||!close(Number(bar.dataset.share),share))say(p+' '+key+' bar value '+bar.dataset.value+' for '+v);
       if(told!==text)say(p+' '+key+' bar number '+told+' for '+text);
       if(Math.abs(parseFloat(fill.style.width)-Math.min(1,share)*100)>1e-3||Math.abs(fill.getBoundingClientRect().width-track.getBoundingClientRect().width*Math.min(1,share))>1||fill.classList.contains('clip')!==share>1)say(p+' '+key+' bar length '+fill.style.width+' for a share of '+share);
       if(mark==null?track.style.getPropertyValue('--ref')!=='':Math.abs(parseFloat(track.style.getPropertyValue('--ref'))-mark*100)>1e-3)say(p+' '+key+' bar line '+track.style.getPropertyValue('--ref'));
      }
      const expected=[place(order[p]),name(p),write(m.goodput_per_gpu),rateText(m.good_rate),digits(m.goodput_rps),number(m.gpu_hours,1),number(d.average_gpus,1),ms(m.mean_ttft_ms)+(f[p].ttft==null?'':timesText(f[p].ttft)+'×'),ms(d.p95_ttft_ms),ms(m.p99_ttft_ms),number(m.mean_itl_ms,2)+(f[p].itl==null?'':timesText(f[p].itl)+'×'),number(d.p95_e2e_latency_ms==null?null:d.p95_e2e_latency_ms/1000,2),number(d.oscillation_count,0),number(d.scale_events,0),bandName[f[p].band]];
      expected.forEach((text,k)=>{if(cells[k]!==text)say(p+' '+heads[k]+' in the table: '+cells[k]+' for '+text);});
      if(cells.length!==expected.length||all[i].classList.contains('top')!==won)say(p+' row of the table');
     }
    }
    return wrong;`);
   assert.deepEqual(mismatches,[],filename+' leaderboard of every trace: bars, table, charts');
   // A latency that a run does not report is shown as missing in the table and in the bars, not as zero.
   assert.deepEqual(await evaluate(`(()=>{
    const c=allCases.find(c=>report.core.some(p=>c.rows[p].status==='completed'&&traces.details[c.case_id+'-'+p])),p=report.core.find(p=>c.rows[p].status==='completed'&&traces.details[c.case_id+'-'+p]);
    const detail=traces.details[c.case_id+'-'+p],metrics=c.rows[p].metrics,saved=[detail.p95_e2e_latency_ms,metrics.mean_itl_ms];
    detail.p95_e2e_latency_ms=metrics.mean_itl_ms=null;showTrace(c.case_id,true);
    const cells=[...document.querySelector('#trace-leaderboard tbody tr[data-planner="'+p+'"]').cells].map(cell=>cell.textContent),bar=document.querySelector('[data-trace-row="'+p+'"] [data-bar="itl"]');
    const drawn=[bar.querySelector('b').textContent,bar.querySelector('.cellbar i').style.width];
    [detail.p95_e2e_latency_ms,metrics.mean_itl_ms]=saved;showTrace(c.case_id,true);
    return [cells[10],cells[11],...drawn];
   })()`),['—','—','—','0%'],'unreported latency on the Traces tab');
   // A length is rounded to its smaller unit, not cut off.
   assert.deepEqual(await evaluate(`[7199.464,7191.734,86400,90061,3537,1022.025,59.6,45,0].map(traceLength)`),['2 h','2 h','1 d','1 d 1 h','58 min 57 s','17 min 2 s','1 min','45 s','0 s']);
   // A planner's line is its own saved telemetry, or absent: nothing is drawn for a run without a series, nor
   // for a planner without a completed result.
   assert(await evaluate(`allCases.every(c=>report.core.every(p=>{const d=traceData(c).lines[p],t=traces.timelines[c.case_id+'-'+p];return c.rows[p].status!=='completed'?d===undefined:t?d.measured&&d.series===t:p==='static'?d&&!d.measured&&Object.keys(d.series).sort().join()==='gpus,ready_decode,ready_prefill':d===undefined;}))`),filename+' lines of the saved telemetry');
   // The GPU allowance among the facts tells the fleet and the worker bounds of the trace to the pointer.
   assert.deepEqual(await derive(`const fact=document.querySelector('#trace-specs [data-resource-policy]'),tip=document.getElementById('chart-tip'),c=every.find(c=>c.case_id===traceState.caseId);fact.dispatchEvent(new PointerEvent('pointerover',{bubbles:true}));const told=[!tip.hidden,tip.textContent.includes('Static'+fleet(c)),tip.textContent.includes('Ceiling'+setup[c.case_id].gpu_budget+' GPUs'),limits(c).every(line=>tip.textContent.includes(line))];app.dispatchEvent(new PointerEvent('pointerleave'));return [...told,tip.hidden];`),[true,true,true,true,true],filename+' tooltip of the GPU allowance');
   // Controls: hiding a planner, which keeps the keyboard on its checkbox through the redraw, the value scales,
   // the period shown by button and key, and following the address. An address that names no trace changes
   // nothing, and "Skip to content" leaves the trace and the address as they are.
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
    const here=()=>[location.hash,traceState.caseId,document.querySelector('#trace-leaderboard h2').textContent,history.length].join();
    const at=here();
    document.querySelector('a.skip').click();await new Promise(resolve=>setTimeout(resolve,50));
    const skipped=here()===at&&at.startsWith('#A-LC-S10,A-LC-S10,Leaderboard · A-LC-S10,')&&document.activeElement===app;
    app.blur();
    location.hash='#app';await new Promise(resolve=>setTimeout(resolve,50));
    const unnamed=traceState.caseId==='A-LC-S10'&&document.querySelector('#trace-leaderboard h2').textContent==='Leaderboard · A-LC-S10';
    location.hash='#A-LC-S10';await new Promise(resolve=>setTimeout(resolve,50));
    document.getElementById('trace-next').click();
    return {hidden,focused,restored,log,zoomed,fit,nearer,farther,later,earliest,keyed,least,labelled,reset,followed,skipped,unnamed,next:traceState.caseId!=='A-LC-S10'};
   })()`);
   assert.deepEqual(controls,{hidden:true,focused:true,restored:true,log:true,zoomed:true,fit:true,nearer:true,farther:true,later:true,earliest:true,keyed:true,least:true,labelled:true,reset:true,followed:true,skipped:true,unnamed:true,next:true},filename+' controls');
   // A table that was unfolded stays so on the next trace.
   assert.deepEqual(await evaluate(`(()=>{document.querySelector('#trace-leaderboard details').open=true;document.getElementById('trace-next').click();const kept=document.querySelector('#trace-leaderboard details').open;document.querySelector('#trace-leaderboard details').open=false;return kept;})()`),true,filename+' unfolded table across traces');
   // The pointer itself: the wheel zooms around it and moves sideways, a drag picks a period or moves along
   // the trace, the strip's window can be dragged, and a double-click returns to the whole trace.
   await call('Emulation.setDeviceMetricsOverride',{width:1280,height:900,deviceScaleFactor:1,mobile:false});
   await evaluate(`showTrace('D-HT-L01',true);traceState.panels[0].canvas.scrollIntoView({block:'center'})`);
   await new Promise(resolve=>setTimeout(resolve,400));
   const area=await evaluate(`(()=>{const b=traceState.panels[0].canvas.getBoundingClientRect(),n=document.getElementById('trace-nav').getBoundingClientRect();return {left:b.left+traceMargin.left,width:b.width-traceMargin.left-traceMargin.right,y:b.top+b.height/2,strip:n.top+n.height/2,full:traceCase().duration_s};})()`);
   const at=share=>area.left+area.width*share,view=()=>evaluate(`traceWindow()`);
   const drag=async(from,to,y)=>{await mouse('mousePressed',at(from),y);await mouse('mouseMoved',at((from+to)/2),y);await mouse('mouseMoved',at(to),y);await mouse('mouseReleased',at(to),y);};
   const close=(actual,expected)=>assert(actual.every((v,i)=>Math.abs(v-expected[i])<2e-3*area.full),JSON.stringify({actual,expected}));
   await call('Input.dispatchMouseEvent',{type:'mouseWheel',x:at(.25),y:area.y,deltaX:0,deltaY:-120});
   let shown=await view(),span=shown[1]-shown[0];
   assert(span<area.full&&span>area.full/2,filename+' wheel zoom');close([shown[0]+span/4],[area.full/4]);
   await call('Input.dispatchMouseEvent',{type:'mouseWheel',x:at(.25),y:area.y,deltaX:area.width/10,deltaY:0});
   close(await view(),[shown[0]+span/10,shown[1]+span/10]);
   shown=await view();
   await drag(.25,.75,area.y);
   close(await view(),[shown[0]+span/4,shown[0]+span*3/4]);
   shown=await view();span=shown[1]-shown[0];
   await evaluate(`document.querySelector('[data-trace-mode="pan"]').click()`);
   assert(await evaluate(`traceState.mode==='pan'&&document.getElementById('trace-charts').classList.contains('pan')&&document.querySelector('[data-trace-mode="pan"]').getAttribute('aria-pressed')==='true'`),filename+' drag to move');
   await drag(.5,.25,area.y);
   close(await view(),[shown[0]+span/4,shown[1]+span/4]);
   shown=await view();
   await mouse('mousePressed',at(.5),area.y,{modifiers:8});await mouse('mouseMoved',at(.75),area.y,{modifiers:8});await mouse('mouseReleased',at(.75),area.y,{modifiers:8});
   close(await view(),[shown[0]+span/2,shown[0]+span*3/4]);
   shown=await view();span=shown[1]-shown[0];
   const center=(shown[0]+shown[1])/2/area.full;
   await drag(center,center-.1,area.strip);
   close(await view(),[shown[0]-area.full/10,shown[1]-area.full/10]);
   await mouse('mousePressed',at(.9),area.strip);await mouse('mouseReleased',at(.9),area.strip);
   close(await view(),[area.full*.9-span/2,area.full*.9+span/2]);
   await evaluate(`document.querySelector('[data-trace-mode="zoom"]').click()`);
   await mouse('mousePressed',at(.5),area.y);await mouse('mouseReleased',at(.5),area.y);
   await mouse('mousePressed',at(.5),area.y,{clickCount:2});await mouse('mouseReleased',at(.5),area.y,{clickCount:2});
   assert(await evaluate(`traceState.view===null&&traceState.mode==='zoom'&&traceState.drag===null`),filename+' double-click for the whole trace');
   // Two fingers each keep the moment of the trace they touched, so spreading them zooms in.
   await call('Emulation.setTouchEmulationEnabled',{enabled:true,maxTouchPoints:2});
   const touch=(type,points)=>call('Input.dispatchTouchEvent',{type,touchPoints:points.map(([share,id])=>({x:at(share),y:area.y,id}))});
   await touch('touchStart',[[.4,1]]);await touch('touchStart',[[.4,1],[.6,2]]);await touch('touchMove',[[.3,1],[.7,2]]);await touch('touchEnd',[]);
   close(await view(),[area.full/4,area.full*3/4]);
   await call('Emulation.setTouchEmulationEnabled',{enabled:false});
   await evaluate(`showTrace('D-HT-L01',true)`);
   await hover(0,0);
  }
  // The theme button turns the page dark and light again, and the choice is kept under the key the Dynamo Hub
  // uses: the page opens in the theme that was chosen last. The colors of the page and of the charts follow the
  // theme, the charts on a canvas by being drawn again. What is read is what is painted: the page itself, which
  // fades from one theme to the other, has the background and the text color the theme names once it has settled,
  // every panel, tile and card changes its background with the theme, and in each theme the steps of a color key
  // fade from its first to its last. A page opened in a saved theme is drawn in it from the start: its canvas
  // charts are, pixel for pixel, what drawing them again gives. In both themes no page scrolls sideways on a phone
  // or in a narrow window, and a table unfolded there scrolls in its own box to its last column.
  const look=()=>derive(`
   const sheet=e=>{const s=getComputedStyle(e);return [s.backgroundColor,s.fill,s.stroke].join();},ink=c=>{const d=c.getContext('2d').getImageData(0,0,c.width,c.height).data;let sum=0;for(let i=0;i<d.length;i+=4)sum=(sum*31+d[i]+3*d[i+1]+7*d[i+2]+11*d[i+3])%999983;return sum;};
   const tokens=['--bg','--text'].map(token=>getComputedStyle(document.documentElement).getPropertyValue(token).trim()),body=getComputedStyle(document.body);
   return {theme:[document.documentElement.dataset.theme,document.getElementById('themeBtn').getAttribute('aria-pressed'),localStorage.getItem('hubTheme')],page:tokens.join(),
    // The page as painted against the colors its theme names.
    painted:[rgba(body.backgroundColor).join(),rgba(body.color).join()],named:tokens.map(token=>rgba(token).join()),
    surfaces:['.panel','.stat','.overview-card','header.hubhead','dialog'].map(s=>document.querySelector(s)).filter(Boolean).map(e=>fill(e)),
    keys:[...document.querySelectorAll('.rank-legend,.heat-legend')].filter(shown).map(key=>fading([...key.querySelectorAll('i.sw')].filter(i=>/^r\\d$/.test(i.classList[1])).map(fill),ground(key))),
    charts:['.rank-seg','.heat tbody td[class]','.pareto-label','text[data-axis]','.load-line','.gpu-track i','.tbar .cellbar','.band-row .rank-seg'].map(s=>document.querySelector(s)).filter(Boolean).map(sheet),canvases:[...document.querySelectorAll('canvas')].map(ink)};`);
  // The page fades to the colors of its theme in a fifth of a second: it is looked at when it has them, or after
  // two seconds as it is.
  const settled=async()=>{let seen=await look();for(let i=0;i<80&&seen.painted.join()!==seen.named.join();i++){await new Promise(resolve=>setTimeout(resolve,25));seen=await look();}return seen;};
  const fitted=`[...document.querySelectorAll('.pareto-plot svg')].every(s=>s.viewBox.baseVal.width===s.parentNode.clientWidth&&Math.abs(s.getBoundingClientRect().width-s.parentNode.clientWidth)<1)`;
  const light=await look();
  assert.deepEqual(light.theme,['light','false',null],filename+' light theme before the button');
  await evaluate(`document.getElementById('themeBtn').click()`);
  const dark=await settled();
  assert.deepEqual(dark.theme,['dark','true','dark'],filename+' dark theme by the button, saved');
  assert(dark.page!==light.page&&dark.charts.length===light.charts.length&&dark.charts.every((chart,i)=>chart!==light.charts[i])&&dark.canvases.length===light.canvases.length&&dark.canvases.every((canvas,i)=>canvas!==light.canvases[i]),filename+' dark theme on the page and its charts '+JSON.stringify({light,dark}));
  for(const [name,seen] of [['light',light],['dark',dark]]){
   assert.deepEqual(seen.painted,seen.named,filename+' '+name+' theme: the page is painted in the background and the text color of the theme');
   assert(seen.keys.every(Boolean),filename+' '+name+' theme: the colors of a key fade from its first step to its last');
  }
  assert(dark.surfaces.length>=2&&dark.surfaces.length===light.surfaces.length&&dark.surfaces.every((surface,i)=>surface!==light.surfaces[i]),filename+' dark theme on the panels, tiles and cards '+JSON.stringify([light.surfaces,dark.surfaces]));
  await evaluate(`document.getElementById('themeBtn').click()`);
  const again=await settled();
  assert.deepEqual([again.theme,again.page,again.charts,again.canvases],[['light','false','light'],light.page,light.charts,light.canvases],filename+' light theme again by the button, saved');
  assert.deepEqual([again.painted,again.surfaces],[light.painted,light.surfaces],filename+' light theme again: the page as painted');
  await evaluate(`document.getElementById('themeBtn').click()`);
  for(const theme of ['dark','light']){
   // The page read again opens in the theme saved, painted and drawn in it.
   await navigate(filename);
   await frames();
   const opened=await look();
   assert.deepEqual(opened.theme,[theme,String(theme==='dark'),theme],filename+' opens in the '+theme+' theme saved');
   assert.deepEqual([opened.painted,opened.surfaces],theme==='dark'?[dark.painted,dark.surfaces]:[light.painted,light.surfaces],filename+' opens painted in the '+theme+' theme saved');
   if(opened.canvases.length){
    // The button pressed twice draws the canvas charts again in the same theme.
    await evaluate(`document.getElementById('themeBtn').click();document.getElementById('themeBtn').click()`);
    await frames();
    const drawn=await settled();
    assert.deepEqual([drawn.theme,opened.canvases],[opened.theme,drawn.canvases],filename+' opens with its charts drawn in the '+theme+' theme saved, as drawing them again gives');
   }
   for(const width of [360,390,650]){
    await resize(width,844);
    assert(await evaluate(`document.documentElement.scrollWidth<=${width}&&${fitted}`),filename+' overflow at '+width+' in the '+theme+' theme');
    if(['aggregated.html','disaggregated.html','latency.html'].includes(filename))await heatScroll(width,filename+' '+theme);
    // A table under "All numbers", unfolded on a phone: it stays in a box of its own that scrolls sideways,
    // inside the window, to its last column.
    if(width===390)assert.deepEqual(await evaluate(`(()=>{
     const folded=[...document.querySelectorAll('details.numbers:not([open])')],wrong=[];
     folded.forEach(d=>{d.open=true;});
     const tables=[...document.querySelectorAll('details.numbers table')].filter(t=>t.getClientRects().length);
     for(const table of tables){
      let box=table.parentElement;
      while(box&&!box.matches('details.numbers')&&!['auto','scroll'].includes(getComputedStyle(box).overflowX))box=box.parentElement;
      const say=what=>wrong.push((table.getAttribute('aria-label')||table.className)+': '+what);
      if(!box||box.matches('details.numbers')){say('in no box that scrolls sideways');continue;}
      const b=box.getBoundingClientRect();
      if(b.left<0||b.right>${width}||b.width<100)say('its box is not inside the window');
      if(box.scrollWidth<table.getBoundingClientRect().width-1)say('its box does not hold all of it');
      box.scrollLeft=box.scrollWidth;
      if(table.getBoundingClientRect().right>box.getBoundingClientRect().right+1)say('its last column cannot be scrolled to');
      box.scrollLeft=0;
     }
     const page=document.documentElement.scrollWidth<=${width};
     folded.forEach(d=>{d.open=false;});
     return {tables:tables.length>0||!folded.length,page,wrong};
    })()`),{tables:true,page:true,wrong:[]},filename+' tables under "All numbers" unfolded at '+width+' in the '+theme+' theme');
   }
   // The content keeps to a column of 1,240 px in the middle of a wide window, and the charts are drawn again
   // at their width.
   await resize(2560,1300);
   assert.deepEqual(await evaluate(`(()=>{const box=app.getBoundingClientRect(),head=document.querySelector('header.hubhead .wrap').getBoundingClientRect();return {page:document.documentElement.scrollWidth<=2560,width:box.width,centered:Math.abs(box.left-(2560-box.right))<=1,header:head.width===box.width&&head.left===box.left,canvases:[...document.querySelectorAll('canvas')].every(c=>c.width===c.clientWidth),charts:${fitted}};})()`),{page:true,width:1240,centered:true,header:true,canvases:true,charts:true},filename+' wide window in the '+theme+' theme');
   await resize(1280);
   if(theme==='dark')await evaluate(`document.getElementById('themeBtn').click()`);
  }
  await evaluate(`localStorage.removeItem('hubTheme')`);
  // The report the page was checked against is the one saved beside it: every part of it that the page carries,
  // the parts this script reads among them, is that part of leaderboards.json, to the last digit.
  const carried=await evaluate(`report`),kept=JSON.parse(await readFile(path.join(root,'leaderboards.json'),'utf8'));
  assert(['pages','core','planners','planner_notes','experiment_setup','resource_policy','counts','expected','case_count','generated_at'].every(part=>part in carried)&&Object.keys(carried).every(part=>part in kept),filename+' report of the page: a part is missing, or leaderboards.json has not one of its parts');
  for(const part of Object.keys(carried))assert.deepEqual(carried[part],kept[part],filename+' report of the page against leaderboards.json: '+part);
  // The page asked for nothing but itself and its tabs, and nothing went wrong in it.
  assert.deepEqual(requests.filter(url=>!local.has(url.split('#')[0])),[],filename+' loads from the network');
  assert.deepEqual(exceptions,[],filename+' exceptions');
  checks.push({page:filename,status:'passed',sha256:digest});
 }
 await call('Emulation.clearDeviceMetricsOverride');
 assert.equal(exceptions.length,0,JSON.stringify(exceptions));
 // The receipt names the bytes that passed: a page rebuilt while it was checked gets none, and a receipt whose
 // digests differ from the pages beside it is of an earlier build.
 for(const check of checks)assert.equal(await sha256(check.page),check.sha256,check.page+' changed during the check');
 const record={checked_at:new Date().toISOString(),checks,exceptions};
 await writeFile(path.join(root,'browser-validation.json'),JSON.stringify(record,null,2)+'\n');
 console.log(JSON.stringify(record));
}catch(error){console.error(JSON.stringify({exceptions}));throw error;}
finally{await call('Page.close').catch(()=>{});socket.close();}
