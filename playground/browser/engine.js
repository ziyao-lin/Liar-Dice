/* Browser adapter for env.py, playground/classic.py and the exported M1 actor.
   Python remains the research authority; verify_browser.py checks parity. */
(function(root){
"use strict";
const bid=(count,face,mode)=>({type:'bid',count,face,mode});
const challenge={type:'challenge'};
const same=(a,b)=>a&&b&&a.type===b.type&&(a.type==='challenge'||a.mode===b.mode&&a.count===b.count&&a.face===b.face);
const rank=f=>f===1?6:f-1, face=r=>r===6?1:r+1;
const classicId=a=>(a.count-1)*6+rank(a.face)-1;
const fromClassic=i=>bid(Math.floor(i/6)+1,face(i%6+1),i%6===5?'exact':'wild');
const ppoId=a=>a.type==='challenge'?0:a.count<3?-1:1+(a.mode==='exact'?0:48)+(a.count-3)*6+a.face-1;
const counts=hand=>Array.from({length:6},(_,i)=>hand.filter(f=>f===i+1).length);
function legal(rule,n,last) {
  let out=last?[challenge]:[];
  if(rule==='classic'){
    for(let i=last?classicId(last)+1:0;i<2*n*6;i++)out.push(fromClassic(i));
  }else{
    for(const mode of ['wild','exact'])for(let count=last?1:3;count<=10;count++)for(let f=mode==='wild'?2:1;f<=6;f++){
      if(!last||(mode===last.mode?(count>last.count||count===last.count&&(mode==='wild'?f>last.face:rank(f)>rank(last.face))):mode==='exact'?count>=Math.ceil(last.count/2):count>=last.count*2))out.push(bid(count,f,mode));
    }
  }
  return out;
}
function matches(hand,a){return hand.filter(x=>x===a.face||(a.mode==='wild'&&x===1)).length;}
function choose(n,k){let x=1;for(let i=1;i<=k;i++)x=x*(n-i+1)/i;return x;}
function truth(hand,n,a) {
  if(!a||a.type!=='bid')return null;
  const need=a.count-matches(hand,a),p=a.mode==='wild'?1/3:1/6;
  if(need<=0)return 1;if(need>n)return 0;
  let q=0;for(let k=need;k<=n;k++)q+=choose(n,k)*p**k*(1-p)**(n-k);
  return Math.min(1,q);
}
const highest=(xs,score)=>xs.reduce((a,b)=>a===undefined||score(b)>score(a)?b:a,undefined);
function ruleDecision(v,params){
  const {hand,n,rule,last}=v, {theta_challenge:theta,target_raise:target,max_extra_raise:extra}=params;
  const available=legal(rule,n,last).filter(a=>a.type==='bid'), probability=a=>truth(hand,n,a);
  let candidates=[],act;
  const bestFace=mode=>highest(mode==='wild'?[2,3,4,5,6]:[1,2,3,4,5,6],f=>matches(hand,bid(1,f,mode)));
  if(!last){
    if(rule==='classic'){candidates=available.filter(a=>a.count===(n>=2?3:1));act=highest(candidates,probability);}
    else{candidates=['wild','exact'].map(m=>bid(3,bestFace(m),m));act=highest(candidates,a=>matches(hand,a)+n*(a.mode==='wild'?1/3:1/6)-3);}
  }else if(probability(last)<theta||!available.length){act=challenge;}
  else{
    if(rule==='classic'){
      const next=available.find(a=>classicId(a)===classicId(last)+1);if(next)candidates.push(next);
      for(let q=last.count+1;q<=last.count+extra;q++){const a=highest(available.filter(a=>a.count===q),probability);if(a)candidates.push(a);}
    }else{
      function add(a){if(a.count>=3&&available.some(b=>same(a,b))&&!candidates.some(b=>same(a,b)))candidates.push(a);}
      if(last.mode==='exact')add(bid(last.count,last.face===1?2:Math.min(6,last.face+1),'exact'));
      else if(last.face<6)add(bid(last.count,last.face+1,'wild'));
      for(let dc=1;dc<=extra;dc++)add(bid(Math.min(10,last.count+dc),bestFace(last.mode),last.mode));
      const other=last.mode==='wild'?'exact':'wild';
      add(bid(Math.max(3,other==='exact'?Math.ceil(last.count/2):last.count*2),bestFace(other),other));
    }
    const meets=candidates.filter(a=>probability(a)>=target);
    if(meets.length)act=meets.sort(rule==='classic'?(a,b)=>classicId(a)-classicId(b):(a,b)=>a.count-b.count||a.face-b.face||probability(b)-probability(a))[0];
    else{const best=highest(candidates,probability);act=best&&probability(best)>=.35?best:challenge;}
  }
  return {action:act, rule_trace:{opening:!last,challenge_threshold:theta,raise_target:target,
    candidate_truth:candidates.map(action=>({action,probability:probability(action)})).sort((a,b)=>b.probability-a.probability).slice(0,3)}};
}
function encode(v) {
  const {hand,last,seat,history}=v,vec=[...counts(hand),0,0];
  vec.push(...(last?[last.mode==='wild'?0:1,last.count/10,last.face/6,1]:[0,0,0,0]),1,seat/2,1);
  const recent=history.slice(-3);vec.push(...Array(4*(3-recent.length)).fill(0));
  for(const row of recent){const a=row.action;vec.push(a.mode==='wild'?0:1,a.count/10,a.face/6,row.seat/2);}
  return vec.map(Math.fround);
}
function ppo(v,w) {
  const x=encode(v),prefix='features_extractor.';
  const linear=(a,k)=>w[k+'.weight'].map((r,i)=>r.reduce((s,b,j)=>s+b*a[j],w[k+'.bias'][i]));
  const norm=(a,k)=>{const m=a.reduce((s,f)=>s+f,0)/a.length,sd=Math.sqrt(a.reduce((s,f)=>s+(f-m)**2,0)/a.length+1e-5);return a.map((f,i)=>(f-m)/sd*w[k+'.weight'][i]+w[k+'.bias'][i]);};
  const silu=a=>a.map(x=>x/(1+Math.exp(-x)));
  let h=silu(linear(norm(x,prefix+'norm'),prefix+'inp'));
  for(const k of ['block1','block2']){
    const p=prefix+k+'.',y=linear(silu(linear(h,p+'fc1')),p+'fc2');h=norm(h.map((x,i)=>x+y[i]),p+'ln');
  }
  h=linear(silu(h),prefix+'out.1');h=linear(h,'mlp_extractor.policy_net.0').map(Math.tanh);h=linear(h,'mlp_extractor.policy_net.2').map(Math.tanh);
  const logits=linear(h,'action_net'), actions=legal(v.rule,v.n,v.last).filter(a=>ppoId(a)>=0).sort((a,b)=>ppoId(a)-ppoId(b));
  // Original and projected Classic both use the exact legal-mask intersection.
  const max=Math.max(...actions.map(a=>logits[ppoId(a)]));
  const ps=actions.map(a=>Math.exp(logits[ppoId(a)]-max)),sum=ps.reduce((s,x)=>s+x,0);
  return actions.map((action,i)=>({action,probability:ps[i]/sum})).sort((a,b)=>b.probability-a.probability);
}
function decide(v,opponent,assets,rng=Math.random) {
  if(opponent==='probabilistic'||opponent==='tuned')return ruleDecision(v,opponent==='tuned'?assets.tuned:{theta_challenge:.25,target_raise:.60,max_extra_raise:2});
  if(opponent!=='learned')throw Error('Incompatible opponent');
  const dist=ppo(v,assets.ppo);
  return {action:dist[0].action,policy_top:dist.slice(0,3),policy_kind:'greedy'};
}
function compatible(rule,n){return ['classic','hong-kong'].includes(rule)&&n===5?['tuned','probabilistic','learned']:[];}
function auto(rule,n){return compatible(rule,n).length?'tuned':null;}
class Round {
  #hands;#seat;#history=[];#trace=[];#last=null;#ended=false;#outcome=null;#actual=null;#start;#human;#assets;#rng;
  constructor({rule='classic',n=5,opponent='auto',humanSeat,starter,hands,rng=Math.random},assets){
    if(!['classic','hong-kong'].includes(rule)||n!==5)throw Error('Unavailable rules');
    opponent=opponent==='auto'?auto(rule,n):opponent;
    if(!compatible(rule,n).includes(opponent))throw Error('Incompatible opponent');
    this.rule=rule;this.n=n;this.opponent=opponent;this.#assets=assets;this.#rng=rng;
    this.#human=humanSeat??Math.floor(rng()*2);this.#seat=starter??(rule==='classic'?0:Math.floor(rng()*2));
    this.#start=this.#seat===this.#human?'you':'agent';
    this.#hands=hands||Array.from({length:2},()=>Array.from({length:n},()=>Math.floor(rng()*6)+1).sort((a,b)=>a-b));
    this.#advance();
  }
  #view(){return {rule:this.rule,n:this.n,hand:[...this.#hands[this.#seat]],seat:this.#seat,last:this.#last,history:this.#history.map(r=>({...r}))};}
  #apply(action,trace={}){
    if(!legal(this.rule,this.n,this.#last).some(a=>same(a,action)))throw Error('Illegal move');
    const player=this.#seat===this.#human?'you':'agent';
    this.#trace.push({player,action,hand:[...this.#hands[this.#seat]],previous_bid_truth:truth(this.#hands[this.#seat],this.n,this.#last),chosen_bid_truth:truth(this.#hands[this.#seat],this.n,action),...trace});
    this.#history.push({player,seat:this.#seat,action});
    if(action.type==='challenge'){
      this.#actual=this.#hands.reduce((s,h)=>s+matches(h,this.#last),0);
      const winner=this.#actual>=this.#last.count?1-this.#seat:this.#seat;
      this.#outcome=winner===this.#human?'win':'loss';this.#ended=true;
    }else {this.#last=action;this.#seat=1-this.#seat;if(this.#trace.length>=200){this.#ended=true;this.#outcome='unfinished';this.#actual=this.#hands.reduce((s,h)=>s+matches(h,action),0);}}
  }
  #advance(){if(!this.#ended&&this.#seat!==this.#human){const {action,...trace}=decide(this.#view(),this.opponent,this.#assets,this.#rng);this.#apply(action,trace);}}
  move(a){if(this.#ended||this.#seat!==this.#human)throw Error('Round is not awaiting your move');this.#apply(a);this.#advance();return this.state();}
  state(){const s={rule:this.rule,dice:this.n,mode:this.opponent,done:this.#ended,outcome:this.#outcome,hand:[...this.#hands[this.#human]],last_bid:this.#last,start:this.#start,history:this.#history.map(({player,action})=>({player,action})),legal:this.#ended?[]:legal(this.rule,this.n,this.#last),your_bid_truth:truth(this.#hands[this.#human],this.n,this.#last)};
    return this.#ended?{...s,agent_hand:[...this.#hands[1-this.#human]],replay:this.#trace,actual_count:this.#actual}:s;}
}
const api={Round,legal,truth,ruleDecision,ppo,decide,rank,face,classicId,fromClassic,ppoId,same,compatible,auto,encode,matches};
if(typeof module!=='undefined')module.exports=api;else root.Liar=api;
})(typeof globalThis!=='undefined'?globalThis:this);
