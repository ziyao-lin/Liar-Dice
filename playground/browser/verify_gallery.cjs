// Check the actual gallery projection, not an independently reconstructed display.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path'),L=require('./engine.js');
const source=fs.readFileSync(path.join(__dirname,'app.js'),'utf8'),assets=JSON.parse(fs.readFileSync(process.argv[2],'utf8')),e=assets.evidence;
const a=source.indexOf('function galleryEvidence('),b=source.indexOf('function galleryMethod(',a);
const select=vm.runInNewContext(source.slice(a,b)+';galleryEvidence');
const classic={tuned:'adapted_tuned_rule',probabilistic:'adapted_original_rule',learned:'projected_original_ppo'};
let projections=0;
for(const r of ['classic','hong-kong']){
 assert.deepEqual(L.compatible(r,5),['tuned','probabilistic','learned']);
 for(const id of L.compatible(r,5)){
  const x=select(e,r,id);
  const row=r==='classic'?e.classic.classic_5x6[classic[id]]:id==='learned'?e.heldout.results['PPO (16,384 + imitation)']:e.rule_fit.heldout[id==='tuned'?'tuned':'original'];
  assert.equal(x.random,row.random);
  assert.equal(x.baseline,row[r==='classic'?'adapted_original_rule':'probabilistic']);
  assert.equal(x.cohort,r==='classic'?'classic':id==='learned'?'ppo-heldout':'rule-fit');
  for(const m of [x.random,x.baseline]){
   assert.equal(m.games,400);assert.equal(m.wins+m.losses+m.unfinished,m.games);assert.equal(m.wins/m.games,m.win_rate);projections++;
  }
 }
}
console.log(JSON.stringify({rules:2,playable_agents:3,metric_projections:projections,check:'real deployed policy and original evaluation cohort; no miniature CFR or historical PPO checkpoint mixed into cards'},null,2));
