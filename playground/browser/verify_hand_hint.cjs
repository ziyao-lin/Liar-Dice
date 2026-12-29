// Exercise the actual presentation selector against the engine's public action list.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path'),L=require('./engine.js');
const source=fs.readFileSync(path.join(__dirname,'app.js'),'utf8');
const start=source.indexOf('function handHint('),end=source.indexOf('function renderHandHint(',start);
assert.ok(start>=0&&end>start);
const hint=vm.runInNewContext(source.slice(start,end)+';handHint',{L});
let cases=0;
function check(s,face,mode,busy,phase,bid,source){
 const h=hint(s,face,mode,busy,phase);
 if(!bid){assert.equal(h,null);cases++;return}
 assert.equal(h.source,source);assert.equal(h.face,bid.face);assert.equal(h.mode,bid.mode);
 assert.equal(h.count,L.matches(s.hand,bid));
 assert.deepEqual(Array.from(h.hits),s.hand.map(v=>v===bid.face||bid.mode==='wild'&&v===1));
 assert.equal(h.hits.filter(Boolean).length,h.count);cases++;
}
for(let j=0;j<6**5;j++){
 const hand=Array.from({length:5},(_,i)=>1+Math.floor(j/6**i)%6);
 for(const rule of ['classic','hong-kong']){
  const last=rule==='classic'?{type:'bid',count:3,face:2,mode:'wild'}:{type:'bid',count:3,face:4,mode:'wild'};
  const state={rule,hand,done:false,last_bid:last,legal:L.legal(rule,5,last)};
  Object.defineProperty(state,'agent_hand',{get(){throw Error('hidden hand accessed')}});
  check(state,null,'wild',false,'idle',last,'current');
  for(const mode of ['wild','exact'])for(let f=1;f<=6;f++){
   const choice=state.legal.find(a=>a.type==='bid'&&a.face===f&&(rule==='classic'||a.mode===mode));
   check(state,f,mode,false,'idle',choice||last,choice?'draft':'current');
   check(state,f,mode,true,'thinking',last,'current');
  }
  for(const phase of ['deal','challenge','reveal','count','cap'])check(state,4,'wild',true,phase,null,null);
  check({rule,hand,done:true,last_bid:last,legal:[]},4,'wild',false,'idle',null,null);
  const opening={rule,hand,done:false,last_bid:null,legal:L.legal(rule,5,null)};
  check(opening,null,'wild',false,'idle',null,null);
  for(const mode of ['wild','exact'])for(let f=1;f<=6;f++){
   const choice=opening.legal.find(a=>a.type==='bid'&&a.face===f&&(rule==='classic'||a.mode===mode));
   check(opening,f,mode,false,'idle',choice||null,'draft');
  }
 }
}
console.log(JSON.stringify({hands:6**5,rules:2,cases,check:'public bid or explicit legal draft; wild/exact engine count; no hidden opponent read; suppression during deal/reveal/count/terminal'},null,2));
