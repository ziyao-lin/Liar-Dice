const assert=require('node:assert/strict'),fs=require('node:fs'),L=require('./engine.js');
const a=JSON.parse(fs.readFileSync(process.argv[2]));
assert.deepEqual(Object.keys(a).sort(),['checkpoint_sha256','evidence','ppo','tuned']);
assert.ok(!('classic_mini' in a.evidence.classic));
assert.deepEqual(L.compatible('classic',1),[]);
assert.throws(()=>new L.Round({rule:'classic',n:1},a),/Unavailable rules/);
assert.throws(()=>new L.Round({rule:'classic',n:5,opponent:'cfr'},a),/Incompatible opponent/);
let moves=0,completed=0,unfinished=0,rounds=0;
for(const rule of ['classic','hong-kong'])for(const opponent of L.compatible(rule,5))for(let i=0;i<100;i++){
 let seed=(i+1)*719+23, rng=()=>((seed=(1664525*seed+1013904223)>>>0)/2**32);
 const game=new L.Round({rule,n:5,opponent,humanSeat:i%2,starter:i%2,rng},a);
 let s=game.state();rounds++;
 while(!s.done){
  assert.ok(!('agent_hand' in s)&&!('replay' in s));
  assert.equal(s.hand.length,5);assert.ok(s.legal.length>0);
  s=game.move(s.legal[Math.floor(rng()*s.legal.length)]);moves++;
 }
 assert.equal(s.replay.length,s.history.length);
 assert.equal(s.agent_hand.length,5);
 assert.equal(s.actual_count,L.matches(s.hand,s.last_bid)+L.matches(s.agent_hand,s.last_bid));
 if(s.outcome==='unfinished'){unfinished++;assert.equal(s.history.length,200)}
 else{completed++;assert.equal(s.history.at(-1).action.type,'challenge');const win=s.actual_count>=s.last_bid.count?s.history.at(-1).player==='agent':s.history.at(-1).player==='you';assert.equal(s.outcome,win?'win':'loss')}
}
console.log(JSON.stringify({rounds,completed,unfinished,human_moves:moves,check:'all six five-dice rule/policy combinations; private hand; legal moves; reveal and terminal outcome; one-die excluded'}))
