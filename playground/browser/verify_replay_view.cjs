// Presentation contract check without a browser or dependencies. This does not
// replace rendered/browser QA: minimal DOM stubs inspect the replay projection.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path');
const Liar=require('./engine.js'),LIAR_ASSETS=JSON.parse(fs.readFileSync(process.argv[2],'utf8'));
class Element {
  constructor(tag='div'){this.tag=tag;this.children=[];this.attributes={};this.dataset={};this.style={setProperty(){}};this.hidden=false;this.value='';this.className='';this.textContent='';this.offsetLeft=0;this.offsetWidth=100;this.scrollLeft=0;this.clientWidth=500;}
  setAttribute(k,v){this.attributes[k]=String(v)}
  removeAttribute(k){delete this.attributes[k]}
  append(...nodes){this.children.push(...nodes)}
  replaceChildren(...nodes){this.textContent='';this.children=[...nodes]}
  get classList(){const e=this;return {toggle(n,v){let a=new Set(e.className.split(' ').filter(Boolean));if(v)a.add(n);else a.delete(n);e.className=[...a].join(' ')},remove(){},add(){}}}
}
const html=fs.readFileSync(path.join(__dirname,'index.html'),'utf8');
const elements=new Map([...html.matchAll(/\bid="([^"]+)"/g)].map(m=>[m[1],new Element()]));
const document={documentElement:new Element(),getElementById:id=>{assert.ok(elements.has(id),'missing '+id);return elements.get(id)},querySelectorAll:()=>[],querySelector:()=>new Element(),createElement:tag=>new Element(tag)};
const context=vm.createContext({Liar,window:{LIAR_ASSETS,scrollTo(){}},document,Option:class extends Element{constructor(t,v){super('option');this.textContent=t;this.value=v}},console});
vm.runInContext(fs.readFileSync(path.join(__dirname,'app.js'),'utf8'),context);
const flattened=e=>[e.textContent,...e.children.flatMap(flattened)];
const faces=e=>e.children.map(d=>d.attributes['aria-label']);
const hidden=e=>e.children.length===1&&e.children[0].className==='concealed-hand';
let decisions=0,agentSteps=0,humanSteps=0,challenges=0;
for(const [rule,n,opponent] of [['classic',5,'tuned'],['classic',5,'probabilistic'],['classic',5,'learned'],['hong-kong',5,'tuned'],['hong-kong',5,'learned'],['hong-kong',5,'probabilistic']]){
 for(let k=0;k<12;k++){
  let seed=17+k*132;
  const rng=()=>((seed=(1664525*seed+1013904223)>>>0)/2**32);
  const round=new Liar.Round({rule,n,opponent,humanSeat:k%2,starter:0,rng},LIAR_ASSETS);
  let s=round.state();
  while(!s.done){const a=s.legal.find(a=>a.type==='challenge')||s.legal[0];s=round.move(a)}
  context.fixture=s;
  for(let i=0;i<s.replay.length;i++){
   vm.runInContext('reviewState=fixture; selected='+i+';reveal=false;renderReview()',context);
   const r=s.replay[i];decisions++;if(r.player==='agent')agentSteps++;else humanSteps++;if(r.action.type==='challenge')challenges++;
   assert.ok(hidden(elements.get('replay-other-dice')),'other hand must remain hidden');
   assert.deepEqual(faces(elements.get('replay-actor-dice')),r.hand.map(v=>'Die face '+v));
   assert.equal(elements.get('perspective-label').textContent,r.player==='agent'?'Agent’s point of view':'Your point of view');
   const previous=s.history.slice(0,i).findLast(row=>row.action.type==='bid')?.action;
   const claim=elements.get('replay-claim');
   if(previous)assert.deepEqual([claim.children[0].textContent,claim.children[1].attributes['aria-label']],[previous.count+' '+(previous.count===1?['','one','two','three','four','five','six'][previous.face]:['','ones','twos','threes','fours','fives','sixes'][previous.face]),'Die face '+previous.face]);
   else assert.equal(claim.textContent,'No previous bid');
   if(r.action.type==='challenge')assert.ok(!flattened(elements.get('decision-detail')).includes('Chosen bid is true'));
   const detail=flattened(elements.get('decision-detail'));
   if(r.policy_top&&1-r.policy_top.reduce((sum,q)=>sum+q.probability,0)>.0005)assert.ok(detail.includes('Other actions'));
   vm.runInContext('reveal=true;renderReview()',context);
   assert.deepEqual(faces(elements.get('replay-other-dice')),s.agent_hand.map(v=>'Die face '+v));
   assert.deepEqual(faces(elements.get('replay-actor-dice')),s.hand.map(v=>'Die face '+v));
   vm.runInContext('reveal=false;renderReview()',context);
   assert.ok(hidden(elements.get('replay-other-dice')));
  }
 }
}
console.log(JSON.stringify({rounds:72,decisions,agentSteps,humanSteps,challenges,check:'actor hand only, prior public bid, challenge semantics, residual action mass, outcome reveal and return'},null,2));
