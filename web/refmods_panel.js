import { uiText } from "./localization.js";
import { roleEditor } from './reference_tools.js';
import { el } from './ui.js';

const widget = (node, key) => node?.widgets?.find(w => w.name === key);
export const REFMOD_FIELDS = ['enabled','library_state','policy','max_total_tokens','reference_fps','advanced_settings'];
export function readRefmodSettings(node) {
    if (!node || node.mode !== 0) return {enabled:false};
    return Object.fromEntries(REFMOD_FIELDS.map(key => [key,widget(node,key)?.value]));
}
export function nativeCounts(markers) {
    return Object.fromEntries([['image','Picture'],['video','Video'],['audio','Audio']].map(([kind,label]) =>
        [kind,markers.filter(m => m.startsWith(`<${label} `)).length]));
}
async function json(api, path, options) {
    const response = await api.fetchApi(path, options);
    const value = await response.json();
    if (!response.ok) throw Error(value.error || response.status);
    return value;
}
export async function fetchRefmodMap(api, data) {
    return json(api,'/longforge_unified/refmods/map',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)});
}
function button(parent, text, callback) {
    const b = el('button','lf-button',text); b.type='button'; b.onclick=callback; parent.append(b); return b;
}
function parsed(value) {
    const data = typeof value==='string' ? JSON.parse(value) : value;
    if (!Array.isArray(data)) throw Error('Invalid RefMod row list.');
    return data;
}
function inputControl(parent,label,value,change,{type='number',min=0,max=1,step=.05,options=null}={}) {
    const wrap=el('label','lf-refmod-control'); wrap.append(el('span','',label));
    const input=options?el('select'):el('input');
    if(options)for(const option of options){const o=el('option','',option);o.value=option;input.append(o);}
    else {input.type=type;if(type==='number'){input.min=min;input.max=max;input.step=step;}}
    input.setAttribute('aria-label',uiText(label));
    if(type==='checkbox')input.checked=!!value;else input.value=value;
    input.onchange=()=>{const v=type==='checkbox'?input.checked:type==='number'?Number(input.value):input.value;
        if(type==='number'&&(!Number.isFinite(v)||v<min||v>max))return;
        change(v);};
    wrap.append(input);parent.append(wrap);return input;
}
const directions=['constant','concept_at_start','concept_at_middle','concept_at_end','concept_at_ends'];
const shapes=['linear','ease','sigmoid','tanh','quadratic','cubic','exponential','stair','elastic','bump','dip'];
export function advancedEditor(value,changed) {
    const details=el('details','lf-refmod-advanced');details.append(el('summary','','Advanced controls · optional'));
    const fields=el('div','lf-refmod-controls');
    let state={};
    try{state=JSON.parse(value||'{}');}catch{state={};}
    const defaults={retention:1,curve_direction:'constant',curve_shape:'linear',curve_value:1,
        step_enabled:false,step_direction:'constant',step_shape:'linear',step_value:1,
        override:false,scramble_seed:-1,scramble_mode:'shuffle',scramble_keep:1,append_description:false,max_members:0,graph_preset:''};
    state={...defaults,...state};
    const specs=[['graph_preset','Saved curve preset · blank off',{type:'text'}],['retention','Retention'],['curve_direction','Frame curve direction',{type:'text',options:directions}],
        ['curve_shape','Frame curve shape',{type:'text',options:shapes}],['curve_value','Frame curve value'],
        ['step_enabled','Enable sampling step curve',{type:'checkbox'}],
        ['step_direction','Step curve direction',{type:'text',options:directions}],
        ['step_shape','Step curve shape',{type:'text',options:shapes}],['step_value','Step curve value'],
        ['override','Use saved configuration',{type:'checkbox'}],
        ['scramble_seed','Scramble seed · -1 off',{min:-1,max:Number.MAX_SAFE_INTEGER,step:1}],
        ['scramble_mode','Scramble mode',{type:'text',options:['shuffle','subset','legacy_subset']}],
        ['scramble_keep','Subset count',{min:1,max:20480,step:1}],
        ['append_description','Append descriptions to scene prompt',{type:'checkbox'}],
        ['max_members','Reference count cap · 0 off',{min:0,max:20480,step:1}]];
    for(const [key,label,opts]of specs)inputControl(fields,label,state[key],v=>{state[key]=v;changed(JSON.stringify(state));},opts);
    details.append(fields,el('div','lf-muted','Frame curves modify the saved reference timeline. Step curves vary its strength while sampling and disable Native Cache for that scene. 8 files × up to 256 members; token and VRAM costs still apply.'));
    return details;
}
function rowEditor(api, changed) {
    const element=el('div','lf-refmod-rows'), rows=el('div','lf-refmod-list'), actions=el('div','lf-refmod-actions');
    const status=el('div','lf-muted');
    let value=[], files=[], serial=0, disposed=false;const expanded=new Set();
    function update() { changed(value.map(r => ({...r}))); render(); }
    function render() {
        rows.replaceChildren();
        value.forEach((row,i) => {
            const line=el('div','lf-refmod-row');
            const select=el('select'); select.setAttribute('aria-label',uiText(`RefMod file ${i+1}`));
            const options=[...files];
            if(row.file && !options.some(f=>f.file===row.file)) options.unshift({file:row.file,name:'Unavailable · '+row.file,members:[]});
            for(const f of options){const o=el('option','',`${f.name} · ${f.tokens??'?'} tokens`);o.value=f.file;select.append(o);}
            select.value=row.file||'';
            select.onchange=()=>{row.file=select.value;update();};
            const alias=el('input');alias.value=row.alias||'';alias.placeholder=uiText('Alias');alias.setAttribute('aria-label',uiText(`RefMod alias ${i+1}`));
            alias.onchange=()=>{row.alias=alias.value.trim();update();};
            const strength=el('input');strength.type='number';strength.min='0';strength.max='1';strength.step='.05';strength.value=row.strength??1;
            strength.setAttribute('aria-label',uiText(`RefMod strength ${i+1}`));
            strength.onchange=()=>{const n=Number(strength.value);if(Number.isFinite(n)&&n>=0&&n<=1){row.strength=n;update();}else{status.textContent=uiText('Strength must be 0–1.');}};
            const components=el('select');components.setAttribute('aria-label',uiText(`RefMod components ${i+1}`));
            for(const c of ['ALL','VISUAL','AUDIO']){const o=el('option','',c);o.value=c;components.append(o);}components.value=row.components||'ALL';
            components.onchange=()=>{row.components=components.value;update();};
            const labeled=(label,input)=>{const wrap=el('label','lf-refmod-row-field');wrap.append(el('span','',label),input);return wrap;};
            line.append(labeled('File',select),labeled('Alias',alias),labeled('Strength',strength),labeled('Parts',components));
            button(line,'Remove',()=>{value.splice(i,1);update();});
            const extra=el('details','lf-refmod-advanced');extra.open=expanded.has(i);extra.addEventListener('toggle',()=>{if(extra.open)expanded.add(i);else expanded.delete(i);});extra.append(el('summary','','Components, copies & axis'));
            const fields=el('div','lf-refmod-controls');
            inputControl(fields,`Enabled ${i+1}`,row.enabled!==false,v=>{row.enabled=v;update();},{type:'checkbox'});
            inputControl(fields,`Visual strength ${i+1}`,row.visual_strength??1,v=>{row.visual_strength=v;update();});
            inputControl(fields,`Audio strength ${i+1}`,row.audio_strength??1,v=>{row.audio_strength=v;update();});
            inputControl(fields,`Copies ${i+1}`,row.copies??1,v=>{row.copies=v;update();},{min:1,max:10,step:1});
            const alternate=el('select');alternate.setAttribute('aria-label',uiText(`Axis B file ${i+1}`));
            const none=el('option','','Axis disabled');none.value='';alternate.append(none);
            for(const file of files){const option=el('option','',file.name);option.value=file.file;alternate.append(option);}
            if(row.alternate&&!files.some(file=>file.file===row.alternate)){const option=el('option','',row.alternate);option.value=row.alternate;alternate.append(option);}
            alternate.value=row.alternate||'';alternate.onchange=()=>{row.alternate=alternate.value;update();};fields.append(alternate);
            inputControl(fields,`Axis A −1 / B +1 · ${i+1}`,row.axis??-1,v=>{row.axis=v;update();},{min:-1,max:1,step:.05});
            const member=el('input');member.setAttribute('aria-label',uiText(`Member indexes ${i+1}`));
            member.placeholder=uiText('All members · or 0,2,5');member.value=row.members?.join(',')??'';
            member.onchange=()=>{const raw=member.value.trim();const list=raw?raw.split(',').map(v=>Number(v.trim())):null;
                if(list&&(list.some(n=>!Number.isInteger(n)||n<0||n>255)||new Set(list).size!==list.length)){status.textContent=uiText('Member indexes must be unique integers 0–255.');return;}
                row.members=list;update();};fields.append(member);
            const info=files.find(file=>file.file===row.file);
            const inspect=el('pre','lf-refmod-map');inspect.textContent=uiText(info?.members?.map(m=>`${m.member}: ${m.kind} · ${m.name} · ${m.tokens} tokens
${m.metadata?.description||''}`).join('\n')||'Refresh library to inspect members.');
            extra.append(fields,inspect,roleEditor(row,update)); const container=el('div','lf-refmod-entry');container.append(line,extra);rows.append(container);
        });
        add.disabled=value.length>=8||!files.length;
    }
    const refresh=button(actions,'Refresh library',async()=>{
        const own=++serial;refresh.disabled=true;status.textContent=uiText('Reading reference headers…');
        try { const result=await json(api,'/longforge_unified/refmods');if(disposed||own!==serial)return;
            files=result.files||[];status.textContent=uiText(`${files.length} saved file(s).${result.errors?.length?` ${result.errors.length} incompatible file(s): ${result.errors[0].error}`:''}`);render();
        }catch(error){if(!disposed&&own===serial)status.textContent=uiText(String(error));}
        finally{if(!disposed&&own===serial)refresh.disabled=false;}
    });
    const add=button(actions,'Add reference',()=>{
        if(value.length>=8||!files.length)return;
        let i=value.length+1;while(value.some(r=>r.alias===`ref${i}`))i++;
        value.push({file:files[0].file,alias:`ref${i}`,strength:1,components:'ALL'});update();
    });
    element.append(actions,rows,status);render();
    return {element,restore(data){try{value=parsed(data||[]).map(r=>({...r}));status.textContent=uiText('Refresh to list models/refmods and output/refmods.');}catch(error){value=[];status.textContent=uiText(String(error));}render();},
        refresh:()=>refresh.onclick(),dispose(){disposed=true;serial++;}};
}
export function setupRefmodLibrary(node,app,api) {
    const state=widget(node,'library_state');
    if(!state||node._lfRefmodPanel)return;
    node._lfRefmodPanel=true;
    state.hidden=true;state.type='hidden';state.computeSize=()=>[0,-4];
    const details=el('details','lf-panel lf-refmods');details.append(el('summary','','Saved references · optional'));
    function fitLibrary(){
        const height=details.open?Math.min(460,Math.max(280,Number(node.size?.[1]||580)-200)):85;
        details.style.height=height+'px';details.style.maxHeight=height+'px';
    }
    const resized=node.onResize;node.onResize=function(){const result=resized?.apply(this,arguments);fitLibrary();return result;};
    const editor=rowEditor(api,value=>{state.value=JSON.stringify(value);state.callback?.(state.value);app.graph?.setDirtyCanvas(true,true);});
    details.append(editor.element,el('div','lf-muted','Use {refmod:alias} for selected file members; alias_1, alias_2… address individual members. No LoRA training or voice-cloning guarantee.'));
    for(const e of ['pointerdown','keydown','wheel'])details.addEventListener(e,event=>event.stopPropagation());
    const dom=node.addDOMWidget('refmod_library','div',details,{serialize:false,getMinHeight:()=>details.open?280:85,getMaxHeight:()=>460});dom.serialize=false;
    details.addEventListener('toggle',()=>{fitLibrary();if(node.computeSize&&node.setSize)node.setSize([node.size[0],Math.max(node.size[1],node.computeSize()[1])]);app.graph?.setDirtyCanvas(true,true);});
    const advanced=widget(node,'advanced_settings');
    let advancedPanel=null;
    if(advanced){advanced.hidden=true;advanced.type='hidden';advanced.computeSize=()=>[0,-4];}
    node._lfRestoreRefmods=()=>{editor.restore(state.value);advancedPanel?.remove();
        if(advanced){advancedPanel=advancedEditor(advanced.value,v=>{advanced.value=v;advanced.callback?.(v);app.graph?.setDirtyCanvas(true,true);});details.append(advancedPanel);}};
    node._lfRestoreRefmods();
    fitLibrary();
    const removed=node.onRemoved;node.onRemoved=function(){editor.dispose();return removed?.apply(this,arguments);};
}
export function setupSceneRefmods({api,getScene,getIndex,getSettings,getContext,changed}) {
    const element=el('details','lf-refmods lf-scene-refmods');element.append(el('summary','','References for this scene · labels, audio and RefMods'));
    const controls=el('div','lf-refmod-actions'), mode=el('select');mode.setAttribute('aria-label',uiText('Scene RefMod mode'));
    for(const m of ['INHERIT','OFF','CUSTOM']){const o=el('option','',m==='INHERIT'?'Use library defaults':m==='OFF'?'No RefMods in this scene':'Choose for this scene');o.value=m;mode.append(o);}
    const status=el('div','lf-muted'), map=el('pre','lf-refmod-map');
    let serial=0,disposed=false;
    const editor=rowEditor(api,value=>{const scene=getScene();if(!scene)return;scene.refmods={mode:'CUSTOM',rows:value};changed();serial++;map.textContent=uiText('Selection changed. Check mapping again.');});
    async function mapping(inspect = false) {
        const scene=getScene(),index=getIndex(),config=getSettings(),context=getContext();
        const signature=JSON.stringify([scene,index,config,context]);
        const result=await fetchRefmodMap(api,{settings:config,scene,index,...context,...(inspect ? {inspect_references:true} : {})});
        if(disposed||signature!==JSON.stringify([getScene(),getIndex(),getSettings(),getContext()]))throw Error('The scene or reference settings changed. Check mapping again.');
        return result;
    }
    const check=button(controls,'Check mapping',async()=>{
        const own=++serial;check.disabled=true;
        try{const result=await mapping(true);if(disposed||own!==serial)return;
            map.textContent=uiText([...(result.reference_usage||[]),...(result.groups||[]).map(g=>`{refmod:${g.alias}} = ${g.markers.join(', ')} · selected file members`),
                ...result.mapping.map(m=>`{refmod:${m.alias}} = ${m.marker} · ${m.name}`)].join('\n')||'No saved RefMods in this scene.');
            status.textContent=uiText(`${result.tokens} saved reference tokens. Ordinary references add their own cost.`);
        }catch(error){if(!disposed&&own===serial)status.textContent=uiText(String(error));}
        finally{if(!disposed)check.disabled=false;}
    });
    controls.prepend(mode);element.append(controls,editor.element,status,map);
    mode.onchange=()=>{const scene=getScene();if(!scene)return;
        scene.refmods={mode:mode.value,rows:scene.refmods?.rows||[]};changed();restore();};
    function restore() {
        serial++;check.disabled=false;mode.value=getScene()?.refmods?.mode||'INHERIT';
        editor.element.hidden=mode.value!=='CUSTOM';editor.restore(getScene()?.refmods?.rows||[]);
        status.textContent=uiText(mode.value==='OFF'?'Saved RefMods are off for this scene.':getSettings()?.enabled?'REF2VA saved references are enabled. Changes need regeneration.':'RefMod Library is disabled or disconnected. Enable it to use saved references.');
        map.textContent=uiText('Check mapping for exact reference labels.');
    }
    return {element,restore,mapping,signature:()=>JSON.stringify([getScene()?.refmods,getSettings(),getContext()]),
        dispose(){disposed=true;serial++;editor.dispose();}};
}
