import {el} from './ui.js';
import {uiText} from './localization.js';

export function setupRunReport({api, project}) {
    const element=el('div','lf-draft-dialog lf-chain-dialog');element.hidden=true;
    element.setAttribute('role','dialog');element.setAttribute('aria-label',uiText('Run report'));
    element.setAttribute('aria-modal','true');
    const card=el('div','lf-draft-card lf-chain-card'),top=el('div','lf-draft-top');
    const title=el('strong','','Run report'),body=el('pre','lf-run-report-text');
    const controls=el('div','lf-draft-actions');
    let serial=0,disposed=false,abort=null;
    const button=(label,callback)=>{const b=el('button','lf-button',label);b.type='button';b.onclick=callback;return b;};
    function reset(){serial++;abort?.abort();element.hidden=true;}
    async function open(){
        if(disposed)return;
        const name=project(),own=++serial;abort?.abort();abort=new AbortController();
        title.textContent=uiText('Run report')+' · '+name;body.textContent=uiText('Loading…');element.hidden=false;
        card.tabIndex=-1;card.focus?.();
        try{
            const response=await api.fetchApi('/longforge_unified/run_report?'+new URLSearchParams({name}),{signal:abort.signal});
            const data=await response.json();
            if(disposed||own!==serial||project()!==name)return;
            if(!response.ok)throw Error(data.error||'Could not read the run report');
            body.textContent=String(data.text||'No automatic-run report exists for this project yet.');
        }catch(error){if(!disposed&&own===serial&&project()===name&&!abort.signal.aborted)body.textContent=String(error);}
    }
    controls.append(button('Refresh',open),button('Close',reset));
    top.append(title);card.append(top,body,controls);element.append(card);
    for(const event of ['pointerdown','wheel'])element.addEventListener(event,e=>e.stopPropagation());
    element.addEventListener('keydown',e=>{e.stopPropagation();if(e.key==='Escape')reset();});
    element.onclick=e=>{if(e.target===element)reset();};
    return {element,open,reset,dispose(){disposed=true;reset();element.remove();}};
}
