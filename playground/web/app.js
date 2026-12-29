const $=id=>document.getElementById(id);
let state, session, busy=false, wins=0, losses=0;
const pct=x=>x==null?'—':(100*x).toFixed(1)+'%';
const desc=a=>a.type==='challenge'?'Challenge':a.count+' × '+a.face+' · '+(a.mode==='wild'?'Wild':'Exact');
const node=(tag,cls,text)=>{const e=document.createElement(tag);if(cls)e.className=cls;if(text!==undefined)e.textContent=text;return e};
const dice=(id,values)=>{$(id).replaceChildren(...values.map(v=>{let d=node('span','die'+(v?'':' hidden'),v?String.fromCodePoint(0x2680+v-1):'?');d.setAttribute('aria-label',v?'Die '+v:'Hidden die');return d;}))};
async function request(path,data){const response=await fetch(path,data?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)}:{});const result=await response.json();if(!response.ok)throw Error(result.error||'Request failed');return result;}
function populate(element, values, previous){element.replaceChildren(...values.map(v=>new Option(v,v)));if(values.includes(previous))element.value=previous}
function setChoices(){
  if(!state)return;
  const bids=state.legal.filter(a=>a.type==='bid'), mode=$('mode');
  for(const opt of mode.options)opt.disabled=!bids.some(a=>a.mode===opt.value);
  if(mode.selectedOptions[0]?.disabled){const available=[...mode.options].find(o=>!o.disabled);if(available)mode.value=available.value}
  const selected=bids.filter(a=>a.mode===mode.value), oldCount=Number($('count').value),oldFace=Number($('face').value);
  populate($('count'),[...new Set(selected.map(a=>a.count))],oldCount);
  populate($('face'),selected.filter(a=>a.count===Number($('count').value)).map(a=>a.face),oldFace);
  ['mode','count','face','bid'].forEach(id=>$(id).disabled=busy||state.done||!selected.length);
  $('challenge').disabled=busy||state.done||!state.legal.some(a=>a.type==='challenge');
  $('new').disabled=busy;
}
function render(){
  $('opponent-title').textContent=state.mode==='learned'?'Learned PPO':state.mode==='tuned'?'Tuned probability rule':'Probability rule';
  dice('your-hand',state.hand);dice('opponent-hand',state.agent_hand||Array(5).fill(null));
  $('current-bid').textContent=state.last_bid?desc(state.last_bid):'Open the bidding';
  $('turn-label').textContent=state.done?({win:'YOU WIN',loss:'AGENT WINS',unfinished:'UNFINISHED'}[state.outcome]):'YOUR TURN';
  $('result-note').textContent=state.done?(state.outcome==='unfinished'?'Action cap reached':state.actual_count+' matching dice at reveal'):(state.last_bid?'Dice-only estimate that bid is true: '+pct(state.your_bid_truth):'Choose a legal opening bid');
  $('hint').textContent=state.done?'Review the revealed hands and decisions below, or start another round.':'Only legal options are selectable. Challenge to reveal both hands.';
  $('history').replaceChildren(...[...state.history].reverse().map(r=>{const e=node('div','history-row');e.append(node('span','',r.player==='you'?'You':'Agent'),node('b','',desc(r.action)));return e}));
  $('review').hidden=!state.done;
  if(state.done){
    $('replay').replaceChildren(...state.replay.map((r,i)=>{
      const row=node('div','replay-row'), left=node('div'),right=node('div');
      left.append(node('div','eyebrow',(i+1)+' · '+(r.player==='you'?'YOU':'AGENT')),node('div','action',desc(r.action)),node('div','muted','Hand: '+r.hand.join(' · ')),node('div','muted','Previous bid truth: '+pct(r.previous_bid_truth)),node('div','muted','Chosen bid truth: '+pct(r.chosen_bid_truth)));
      if(r.policy_top){right.append(node('div','eyebrow','TOP LEGAL POLICY ACTIONS'));r.policy_top.forEach(q=>{const p=node('div','prob'),b=node('div','bar'),fill=node('i');fill.style.width=pct(q.probability);b.append(fill);p.append(node('span','',desc(q.action)),node('span','',pct(q.probability)),b);right.append(p)})}
      if(r.rule_trace){const t=r.rule_trace;right.append(node('div','eyebrow','PROBABILITY RULE'),node('div','muted',t.opening?'Opening bid from strongest expected matching face.':'Challenge threshold '+pct(t.challenge_threshold)+' · Raise target '+pct(t.raise_target)));for(const q of t.candidate_truth){right.append(node('div','prob',desc(q.action)+' · '+pct(q.probability)))}}
      row.append(left,right);return row;
    }));
  }else $('replay').replaceChildren();
  setChoices();
}
async function perform(path,data){
  if(busy)return;busy=true;setChoices();
  try{const next=await request(path,data);if(path==='/api/move'&&next.done||path==='/api/new'&&next.done){if(next.outcome==='win')wins++;if(next.outcome==='loss')losses++;$('wins').textContent=wins;$('losses').textContent=losses}state=next;session=next.session;render()}
  catch(e){$('hint').textContent=e.message}
  finally{busy=false;setChoices()}
}
function newRound(){perform('/api/new',{opponent:$('opponent').value})}
function move(action){perform('/api/move',{session,action})}
$('new').onclick=newRound;$('mode').onchange=setChoices;$('count').onchange=setChoices;
$('challenge').onclick=()=>move({type:'challenge'});
$('bid').onclick=()=>move({type:'bid',mode:$('mode').value,count:Number($('count').value),face:Number($('face').value)});
function evidenceTable(results, label){
  const wrap=node('div','evidence-scroll'),table=node('table'),head=node('tr'), keys=Object.keys(Object.values(results)[0]);
  head.append(...[label,...keys].map(v=>node('th','',v)));table.append(head);
  for(const [name,stats] of Object.entries(results)){const row=node('tr');row.append(node('td','',name));for(const key of keys){const m=stats[key],cell=node('td','',pct(m.win_rate));cell.title=m.wins+' wins / '+m.games+' rounds; '+m.unfinished+' unfinished; '+m.illegal_actions+' illegal actions';row.append(cell)}table.append(row)}wrap.append(table);return wrap;
}
function showEvidence(evidence, checkpoint, heldout, ruleFit){
  if(!evidence?.snapshots?.length)return;
  $('evidence-note').textContent='Paired deals with swapped seats; fixed evaluation seed '+evidence.evaluation_seed+'. Raw win rates include unfinished rounds in the denominator. '+(checkpoint?'Playing '+checkpoint+'.':'');
  const keys=Object.keys(evidence.snapshots[0].matchups),table=node('table'),head=node('tr');
  head.append(...['PPO steps',...keys].map(v=>node('th','',v)));table.append(head);
  for(const s of evidence.snapshots){const row=node('tr');row.append(node('td','',s.steps.toLocaleString()));for(const k of keys){let m=s.matchups[k];const cell=node('td','',pct(m.win_rate));cell.title=m.wins+' wins / '+m.games+' rounds; '+m.unfinished+' unfinished; '+m.illegal_actions+' illegal actions';row.append(cell)}table.append(row)}
  const wrap=node('div','evidence-scroll');wrap.append(table);$('evidence').replaceChildren(wrap);
  if(heldout){$('evidence').append(node('h3','section-label','Independent evaluation'),node('p','muted','Separate deal seed '+heldout.seed+'; '+heldout.games_per_matchup+' rounds per matchup.'),evidenceTable(heldout.results,'Opponent policy'));}
  if(ruleFit){$('evidence').append(node('h3','section-label','Rule parameter search'),node('p','muted','Separate test seed '+ruleFit.test_seed+'. The tuned rule is not a neural model.'),evidenceTable(ruleFit.heldout,'Rule policy'));}
}
(async()=>{try{const config=await request('/api/config');if(config.learned){$('opponent').prepend(new Option('Learned PPO','learned'));$('opponent').value='learned'}if(config.rule_fit){$('opponent').prepend(new Option('Tuned probability rule','tuned'));$('opponent').value='tuned'}showEvidence(config.evidence,config.checkpoint,config.heldout,config.rule_fit);newRound()}catch(e){$('hint').textContent=e.message}})();
