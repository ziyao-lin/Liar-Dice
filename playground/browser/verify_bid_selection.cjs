// Exhaustive projection of engine legal actions into independent partial picks.
// Evaluate the actual presentation helper from app.js, not a duplicate.
const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert/strict'),path=require('node:path');
const L=require('./engine.js');
const js=fs.readFileSync(path.join(__dirname,'app.js'),'utf8');
const a=js.indexOf('function bidSelection('),b=js.indexOf('function clearDraft()',a);
assert.ok(a>=0&&b>a);
const project=vm.runInNewContext(js.slice(a,b)+';bidSelection');
let cases=0,states=0,partial=0,complete=0;
for(const rule of ['classic','hong-kong']){
 const history=[null,...L.legal(rule,5,null),...L.legal(rule,5,{type:'bid',count:3,face:2,mode:'wild'}).filter(a=>a.type==='bid')];
 // Hong Kong allows exact bids below 3 after switching mode, include all
 // engine-valid count/face/mode combinations as preceding bids.
 if(rule==='hong-kong')for(let q=1;q<=10;q++)for(let f=1;f<=6;f++)for(const mode of ['wild','exact'])if(mode==='exact'||f!==1)history.push({type:'bid',count:q,face:f,mode});
 for(const last of history)for(const mode of rule==='classic'?['classic']:['wild','exact']){
  const pool=L.legal(rule,5,last).filter(a=>a.type==='bid'&&(rule==='classic'||a.mode===mode));
  states++;
  for(const q of [null,1,2,3,4,5,6,7,8,9,10])for(const f of [null,1,2,3,4,5,6]){
   const p=project(pool,q,f);
   for(let x=1;x<=10;x++)assert.equal(p.quantities.has(x),pool.some(a=>a.count===x&&(f===null||a.face===f)));
   for(let x=1;x<=6;x++)assert.equal(p.faces.has(x),pool.some(a=>a.face===x&&(q===null||a.count===q)));
   assert.deepEqual(p.action,pool.find(a=>a.count===q&&a.face===f)||null);
   cases++;if(q===null||f===null)partial++;else complete++;
  }
 }
}
console.log(JSON.stringify({states,cases,partial,complete,check:'bidder quantity/face constraints in both orders; no implicit selection; selected action exact or null'},null,2));
