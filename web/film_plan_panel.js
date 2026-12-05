import { el } from './ui.js';
import { uiText } from './localization.js';

const widget = (node, key) => node?.widgets?.find(w => w.name === key);
const text = {
    title:'Scenario from description',
    idea:'Film idea', count:'New scenes (1–16)',
    seconds:'New scenes duration, s',
    generate:'Generate scenario', apply:'Validate & apply',
    close:'Close', prompt:'Action, camera and sound',
};
function button(parent, label, action) {
    const b=el('button','lf-button',label);b.type='button';b.onclick=action;parent.append(b);return b;
}
function field(parent,label,type,value,min,max) {
    const wrap=el('label','lf-plan-field'),input=el(type==='textarea'?'textarea':'input');
    if(type!=='textarea')input.type=type;
    if(min!==undefined){input.min=min;input.max=max;input.step=type==='number'&&min===.1?'.1':'1';}
    input.value=value;input.setAttribute('aria-label',label);wrap.append(el('span','',label),input);parent.append(wrap);return input;
}

function draftCards(result, count) {
    // Validated cards also contain the native duration and durable RefMod aliases.
    // A model's plain-text suffix must not hide an already validated scenario.
    const source = result.review?.valid === true
        ? {scenes:result.review.scenes}
        : JSON.parse(String(result.draft||'').trim().replace(/^```(?:json)?\s*|\s*```$/gi,''));
    if(!Array.isArray(source.scenes)||source.scenes.length!==count)throw Error('Invalid cards');
    if(source.scenes.some(card=>!card||typeof card.prompt!=='string'))throw Error('Edit structured fields in the raw JSON');
    return source.scenes;
}

export function setupFilmPlanner({api,app,node,getState,getAssistant,queueTask,buildContexts,applyScenes,report,busy}) {
    const dialog=el('div','lf-draft-dialog lf-plan-dialog');dialog.hidden=true;
    const card=el('div','lf-draft-card lf-plan-card'),form=el('div','lf-plan-form');
    card.append(el('strong','lf-plan-title',text.title));
    const note=el('div','lf-muted');card.append(note);
    const idea=field(form,text.idea,'textarea',''),count=field(form,text.count,'number',5,1,16),
        seconds=field(form,text.seconds,'number',25,.1,3600);
    const status=el('div','lf-plan-status');status.setAttribute('aria-live','polite');
    const results=el('div','lf-plan-results'),rawWrap=el('details','lf-plan-raw');
    rawWrap.append(el('summary','','JSON · edit response'));
    const raw=field(rawWrap,'JSON draft','textarea','');
    results.append(rawWrap);
    const actions=el('div','lf-draft-actions');
    let pending=null,disposed=false,cards=[],rawEdited=false,rawModel=null;
    const signature=()=>JSON.stringify(getState());
    const formSignature=()=>JSON.stringify([idea.value,Number(count.value),Number(seconds.value)]);
    const validPending=p=>!disposed&&p===pending&&p.signature===signature()&&p.form===formSignature();
    const open=el('button','lf-button lf-plan-open',text.title);open.type='button';
    open.onclick=()=>{
        const state=getState();
        note.textContent=state.cursor
            ? `${state.cursor} saved scenes. Only pending cards will be replaced.`
            : 'Review and edit the cards before applying. Run the film separately.';
        dialog.hidden=false;
    };
    const generate=button(actions,text.generate,async()=>{
        const assistant=getAssistant(),request=widget(assistant,'request'),state=getState();
        if(!state.name?.trim()){report('Set a project name first.');return;}
        if(!assistant||!request){report('Add the optional LongForge Prompt Assistant and Video & Continuity nodes.');return;}
        if(assistant.mode!==0){report('The Prompt Assistant node is bypassed or muted. Enable it (Ctrl+B / Ctrl+M) first.');return;}
        if(busy()||assistant._lfRequestBusy){report('Wait for the current task to finish.');return;}
        if(!idea.value.trim()||idea.value.length>12000){status.textContent='Write an idea, up to 12000 characters.';return;}
        const n=Number(count.value),s=Number(seconds.value);
        if(!Number.isInteger(n)||n<1||n>16||!Number.isFinite(s)||s<.1||s>3600){status.textContent='Check the scene count and duration.';return;}
        const id=(Date.now()*1000+Math.floor(Math.random()*1000))%Number.MAX_SAFE_INTEGER;
        const own={request_id:id,assistantId:String(assistant.id),signature:signature(),form:formSignature(),ready:false,context:null};
        pending=own;node._lfPendingFilmPlan=own;generate.disabled=true;apply.disabled=true;cards=[];rawEdited=false;rawModel=null;raw.value='';
        status.textContent='Checking references…';
        let submitted=false;
        try{
            const contexts=await buildContexts(n,idea.value.trim(),id);
            if(!validPending(own))throw Error('The scene, text or references changed. Generate a new draft for it.');
            own.context={kind:'film_plan',request_id:id,project_node_id:String(node.id),project:state.name,
                head_revision:state.head_revision,saved_scenes:state.cursor,count:n,seconds:s,idea:idea.value.trim(),contexts};
            assistant._lfRequestBusy=true;
            assistant._lfPlanRequestId=id;
            request.value=JSON.stringify(own.context);request.callback?.(request.value);
            status.textContent='The assistant is planning. Film generation is not running.';
            const queued=await (queueTask ? queueTask(assistant) : app.queuePrompt(0,1,[String(assistant.id)]));
            if(queued===false)throw Error('The prompt-draft task was not queued.');
            submitted=true;
        }catch(error){fail(error);}
        finally{
            request.value='{}';request.callback?.(request.value);
            if(!submitted){assistant._lfRequestBusy=false;delete assistant._lfTask;}
            app.graph?.setDirtyCanvas(true,true);
        }
    });
    function cardDraft(){
        return {scenes:cards.map(c=>({name:c.name.value,prompt:c.prompt.value,duration_seconds:Number(c.seconds.value)}))};
    }
    function collect(){
        if(rawEdited||!cards.length)return raw.value;
        return JSON.stringify(cardDraft());
    }
    const apply=button(actions,text.apply,async()=>{
        const own=pending;
        if(busy()){report('Wait for the current task to finish.');return;}
        if(!own?.ready||!validPending(own)){status.textContent='Project or settings changed. Generate a new scenario.';apply.disabled=true;return;}
        const draft=collect();apply.disabled=true;
        try{
            const response=await api.fetchApi('/longforge_unified/validate_film_plan',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({draft,context:own.context})});
            const review=await response.json();if(!response.ok)throw Error(review.error||response.status);
            if(!validPending(own)||collect()!==draft)throw Error('The scene or draft changed during validation. Review and apply again.');
            if(!review.valid){status.textContent=uiText(review.message);return;}
            applyScenes(review.scenes);pending=null;node._lfPendingFilmPlan=null;dialog.hidden=true;
            report(`Scenario applied: ${review.scenes.length} scenes, ${review.actual_seconds.toFixed(3)} s. Edit the cards, then run the film.`);
        }catch(error){status.textContent=uiText(String(error));}
        finally{apply.disabled=!pending?.ready||!validPending(pending);}
    });
    apply.disabled=true;
    button(actions,text.close,()=>{dialog.hidden=true;});
    card.append(form,status,results,actions);dialog.append(card);
    for(const event of ['pointerdown','keydown','wheel'])dialog.addEventListener(event,e=>e.stopPropagation());
    for(const input of [idea,count,seconds])input.addEventListener('input',()=>{apply.disabled=true;});
    function syncRawCards(){
        if(!rawEdited)return;
        rawModel=null;
        try{
            const value=JSON.parse(raw.value);
            if(!value||!Array.isArray(value.scenes)||value.scenes.length!==cards.length||
                value.scenes.some(c=>!c||typeof c.prompt!=='string'))throw Error('Edit structured fields in JSON.');
            rawModel=value;
            value.scenes.forEach((c,i)=>{cards[i].name.value=c.name||'';cards[i].prompt.value=c.prompt;cards[i].seconds.value=c.duration_seconds??'';});
        }catch{status.textContent='The JSON has unsynchronized or invalid fields. Repair it in JSON before applying.';}
        for(const c of cards)for(const f of [c.name,c.prompt,c.seconds])f.disabled=!rawModel;
    }
    raw.addEventListener('input',()=>{rawEdited=true;syncRawCards();apply.disabled=!pending?.ready||!validPending(pending);});
    rawWrap.addEventListener('toggle',()=>{
        if(rawEdited){syncRawCards();return;}
        if(rawWrap.open&&cards.length)raw.value=JSON.stringify(cardDraft(),null,2);
    });
    function receive(result){
        const own=pending;if(disposed||!own||result.request_id!==own.request_id)return;
        const assistant=getAssistant();if(assistant&&String(assistant.id)===own.assistantId){assistant._lfRequestBusy=false;delete assistant._lfTask;}
        generate.disabled=false;own.ready=true;
        if(!validPending(own)){status.textContent='This response is stale. Generate a new scenario.';apply.disabled=true;return;}
        results.replaceChildren();cards=[];rawEdited=false;rawModel=null;raw.value=result.draft||'';
        try{
            draftCards(result,own.context.count).forEach((item,i)=>{
                const part=el('div','lf-plan-scene');
                part.append(el('strong','',`Scene ${own.context.saved_scenes+i+1}`));
                const name=field(part,'Name','text',item.name||`Scene ${own.context.saved_scenes+i+1}`);
                const value=item.duration_seconds??result.review?.scenes?.[i]?.duration_seconds ?? (own.context.seconds/own.context.count);
                const duration=field(part,'New duration, s','number',Number(Number(value).toFixed(3)),.1,3600);
                duration.step='any';
                const prompt=field(part,text.prompt,'textarea',item.prompt||'');
                cards.push({name,seconds:duration,prompt});results.append(part);
                for(const [f,key] of [[name,'name'],[duration,'duration_seconds'],[prompt,'prompt']])f.addEventListener('input',()=>{
                    if(rawEdited){
                        if(!rawModel)return;
                        rawModel.scenes[i][key]=key==='duration_seconds'?Number(f.value):f.value;
                    }
                    raw.value=JSON.stringify(rawEdited?rawModel:cardDraft(),null,2);
                    apply.disabled=!validPending(own);
                });
            });
            rawWrap.open=false;
        }catch{rawWrap.open=true;}
        results.append(rawWrap);
        status.textContent=uiText(result.review?.message||'Review the draft before applying.')+
            (result.review?.actual_seconds!=null?`\nRequested: ${own.context.seconds} s. H3 grid: ${result.review.actual_seconds.toFixed(3)} s.`:'')+
            `\nImages inspected: ${result.review?.vision_inspected?.length||0}. Audio was not inspected.`;
        apply.disabled=false;dialog.hidden=false;
    }
    function fail(error){
        if(!pending||pending.ready)return;
        const assistant=getAssistant();if(assistant&&String(assistant.id)===pending.assistantId){assistant._lfRequestBusy=false;delete assistant._lfTask;}
        status.textContent=uiText(String(error||'generation interrupted'));pending=null;node._lfPendingFilmPlan=null;generate.disabled=false;apply.disabled=true;
    }
    return{element:dialog,button:open,receive,fail,dispose(){disposed=true;pending=null;node._lfPendingFilmPlan=null;dialog.remove();}};
}
