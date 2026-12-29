const assert=require('node:assert/strict'),fs=require('node:fs'),L=require('./engine.js');
const a=JSON.parse(fs.readFileSync(process.argv[2])),cases=JSON.parse(fs.readFileSync(0,'utf8'));
const key=x=>x.type==='challenge'?'C':x.mode+':'+x.count+':'+x.face;
const base={theta_challenge:.25,target_raise:.60,max_extra_raise:2};
let max=0,nn=0,rules=0,encoded=0;
for(const [i,c] of cases.entries()){
 const v=c.v,legal=L.legal(v.rule,v.n,v.last);
 assert.deepEqual(legal.map(key).sort(),c.legal.map(key).sort(),'legal '+i);
 c.legal.forEach((x,j)=>{const p=L.truth(v.hand,v.n,x);assert.ok(x.type==='challenge'?p===null:Math.abs(p-c.truth[j])<1e-10,'truth '+i);});
 assert.equal(key(L.ruleDecision(v,base).action),key(c.rule),'rule '+i+' '+JSON.stringify(v));
 assert.equal(key(L.ruleDecision(v,a.tuned).action),key(c.tuned),'tuned '+i+' '+JSON.stringify(v)); rules+=2;
 if(c.encoding){assert.deepEqual(L.encode(v),c.encoding,'encode '+i);encoded++}
 if(c.ppo){const r=L.ppo(v,a.ppo),py=[...c.ppo].sort((x,y)=>y.probability-x.probability);assert.equal(key(r[0].action),key(py[0].action),'PPO action '+i);assert.deepEqual(r.map(x=>key(x.action)).sort(),py.map(x=>key(x.action)).sort(),'PPO mask '+i);for(const p of r){const q=py.find(x=>key(x.action)===key(p.action));max=Math.max(max,Math.abs(q.probability-p.probability));assert.ok(Math.abs(q.probability-p.probability)<2e-5,'PPO probability '+i);}nn++}
}
let complete=0,unfinished=0,moves=0;
for(const [rule,n] of [['classic',5],['hong-kong',5]])for(const o of L.compatible(rule,n))for(let j=0;j<150;j++){
 const round=new L.Round({rule,n,opponent:o},a);let s=round.state();
 while(!s.done){assert.ok(!('agent_hand'in s)&&!('replay'in s));assert.ok(s.legal.length);const action=s.legal[Math.floor(Math.random()*s.legal.length)];s=round.move(action);moves++;}
 if(s.outcome==='unfinished'){unfinished++;assert.equal(s.history.length,200)}else{complete++;assert.ok(s.actual_count===L.matches(s.hand,s.last_bid)+L.matches(s.agent_hand,s.last_bid));const challenger=s.history.at(-1).player;const won=s.actual_count>=s.last_bid.count?challenger==='agent':challenger==='you';assert.equal(s.outcome,won?'win':'loss');}
 assert.equal(s.replay.length,s.history.length);
}
// Original allows wild/exact cycles. A cap is not a completed game.
const cyclic=new L.Round({rule:'hong-kong',n:5,opponent:'tuned',humanSeat:0,starter:0,hands:[[2,2,3,3,4],[1,4,5,6,6]]},a);
let cap=cyclic.state();
assert.throws(()=>cyclic.move({type:'challenge'}),/Illegal move/);
while(!cap.done){
 const b=cap.legal.filter(x=>x.type==='bid'),m=cap.last_bid?.mode==='wild'?'exact':'wild';
 let q=b.filter(x=>x.mode===m).sort((x,y)=>x.count-y.count||x.face-y.face);if(!q.length)q=b.sort((x,y)=>x.count-y.count||x.face-y.face);
 assert.ok(q.length); cap=cyclic.move(q[0]);
}
assert.equal(cap.outcome,'unfinished');assert.equal(cap.history.length,200);
assert.throws(()=>new L.Round({rule:'hong-kong',n:1},a),/Unavailable rules/);
assert.throws(()=>new L.Round({rule:'classic',n:1,opponent:'learned'},a),/Unavailable rules/);
assert.throws(()=>new L.Round({rule:'classic',n:5,opponent:'cfr'},a),/Incompatible opponent/);
console.log(JSON.stringify({cap_fixture:200,reference_states:cases.length,rule_decisions:rules,encoder_states:encoded,ppo_states:nn,ppo_max_abs_probability_error:max,completed_rounds:complete,unfinished_rounds:unfinished,human_actions:moves},null,2));
