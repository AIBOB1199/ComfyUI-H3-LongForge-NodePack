import { uiText } from "./localization.js";
import { el } from './ui.js';
export const ROLES=['Generic','Character','Place','Style','Pose','Custom'];
export function roleEditor(item,changed){
    const details=el('details','lf-reference-role');details.append(el('summary','','Prompt role · optional'));
    const fields=el('div','lf-role-fields'),role=el('select');role.setAttribute('aria-label',uiText('Reference role'));
    for(const name of ROLES){const option=el('option','',name);option.value=name;role.append(option);}role.value=item.role||'Generic';
    role.onchange=()=>{item.role=role.value;changed();};fields.append(role);
    for(const [key,label,limit] of [['group','Character group · same name = same subject',64],['label','Short label',160],['keep','Preserve these traits',1000],['drop','Ignore or change these traits',1000]]){
        const wrap=el('label','',label),input=el(key==='keep'||key==='drop'?'textarea':'input');
        input.value=item[key]||'';input.maxLength=limit;input.setAttribute('aria-label',uiText(label));
        input.onchange=()=>{item[key]=input.value.trim();changed();};wrap.append(input);fields.append(wrap);
    }
    details.append(fields,el('div','lf-muted','Used by Generate draft. Character groups share a Subject number. These labels do not change H3 conditioning.'));
    return details;
}
export function parsePreset(text){
    const data=JSON.parse(text);
    if(data?.format!=='longforge-reference-preset'||data.version!==1||!Array.isArray(data.media)||data.media.length>64)throw Error('Select a LongForge reference preset (version 1).');
    const media=data.media.map(value=>{
        if(!value||typeof value!=='object'||!['picture','video','audio'].includes(value.kind)||typeof value.file!=='string'||!value.file||value.file.length>1024||value.file.includes('..')||value.file.startsWith('/')||value.file.includes('\\')||value.file.includes(':'))throw Error('Preset contains an invalid relative media path or type.');
        if(value.enabled!==undefined&&typeof value.enabled!=='boolean')throw Error('Preset enabled flags must be true or false.');
        const row={kind:value.kind,file:value.file,enabled:value.enabled!==false,audio_mode:value.audio_mode||'paired',audio_timing:value.audio_timing||'clip',offset_frames:value.offset_frames??0,max_edge:value.max_edge??0};
        if(!['paired','off','standalone','audio_only'].includes(row.audio_mode)||!['clip','follow','lock','bgm'].includes(row.audio_timing)||(['lock','bgm'].includes(row.audio_timing)&&row.kind!=='audio')||(row.audio_timing==='follow'&&!['audio','video'].includes(row.kind)))throw Error('Preset contains invalid audio settings.');
        for(const key of ['offset_frames','max_edge'])if(!Number.isInteger(row[key])||row[key]<0)throw Error('Preset contains invalid numeric settings.');
        row.trim={start:Number(value.trim?.start||0),end:Number(value.trim?.end||0)};
        if(!Object.values(row.trim).every(n=>Number.isFinite(n)&&n>=0)||row.trim.end&&row.trim.end<=row.trim.start)throw Error('Preset contains an invalid trim.');
        row.role=value.role||'Generic';if(!ROLES.includes(row.role))throw Error('Preset contains an unknown role.');
        for(const [key,limit] of [['group',64],['label',160],['keep',1000],['drop',1000]]){row[key]=value[key]||'';if(typeof row[key]!=='string'||row[key].length>limit)throw Error('Preset role text is too long.');}
        return row;
    });
    if(typeof(data.prompt??'')!=='string'||(data.prompt||'').length>200000)throw Error('Invalid preset prompt.');
    return {media,prompt:data.prompt||''};
}
export function modal(title){
    const overlay=el('div','lf-panel lf-dialog-overlay'),dialog=el('div','lf-dialog'),bar=el('div','lf-toolbar'),close=el('button','','Close');
    close.setAttribute('aria-label',uiText('Close dialog'));bar.append(el('strong','',title),close);dialog.append(bar);overlay.append(dialog);document.body.append(overlay);
    let cleanup=()=>{};const dispose=()=>{cleanup();overlay.remove();};close.onclick=dispose;
    overlay.addEventListener('pointerdown',e=>{e.stopPropagation();if(e.target===overlay)dispose();});
    overlay.addEventListener('keydown',e=>{e.stopPropagation();if(e.key==='Escape')dispose();});overlay.addEventListener('wheel',e=>e.stopPropagation());
    return {dialog,dispose,onClose(fn){cleanup=fn;}};
}
export function trimViewer(item,url,changed){
    const view=modal(item.file.split('/').pop()),media=el(item.kind==='picture'?'img':item.kind,'lf-trim-player');media.src=url;
    if(item.kind!=='picture'){media.controls=true;media.preload='metadata';}
    view.dialog.append(media);view.onClose(()=>{if(media.pause){media.pause();media.removeAttribute('src');media.load();}});
    if(item.kind==='picture')return view;
    const controls=el('div','lf-media-trim'),status=el('div','lf-muted'),inputs={};
    for(const [key,title]of [['start','Start · seconds'],['end','End · seconds · 0 = full']]){
        const wrap=el('label','',title),field=el('input');field.type='number';field.min='0';field.step='.01';field.value=item.trim?.[key]||0;field.setAttribute('aria-label',uiText(title));inputs[key]=field;wrap.append(field);controls.append(wrap);
        const use=el('button','','Use playhead');use.onclick=()=>{field.value=media.currentTime.toFixed(2);};wrap.append(use);
    }
    const range=el('input');range.type='range';range.min='0';range.max='0';range.step='.01';range.setAttribute('aria-label',uiText('Video playhead'));
    range.oninput=()=>{media.currentTime=Number(range.value);};
    media.onloadedmetadata=()=>{if(Number.isFinite(media.duration)){range.max=media.duration;status.textContent=uiText(`${media.duration.toFixed(2)} seconds`);}};
    let loop=false;media.ontimeupdate=()=>{range.value=media.currentTime;if(loop&&Number(inputs.end.value)>0&&media.currentTime>=Number(inputs.end.value)){media.pause();loop=false;}};
    const play=el('button','','Play selected range');play.onclick=()=>{media.currentTime=Number(inputs.start.value);loop=true;media.play().catch(e=>{status.textContent=uiText(String(e));});};
    const apply=el('button','lf-primary','Apply trim');apply.onclick=()=>{
        const start=Number(inputs.start.value),end=Number(inputs.end.value);
        if(![start,end].every(n=>Number.isFinite(n)&&n>=0)||end&&end<=start||Number.isFinite(media.duration)&&(start>=media.duration||end>media.duration+.02)){status.textContent=uiText('Start must precede End and stay inside the file. End = 0 uses the rest.');return;}
        if((end||(Number.isFinite(media.duration)?media.duration:0))-start>15.1&&item.audio_timing!=='follow'&&!['lock','bgm'].includes(item.audio_timing)){status.textContent=uiText('H3 reference clips are limited to about 15 seconds. Shorten the selection.');return;}
        item.trim={start,end};changed();view.dispose();
    };
    view.dialog.append(controls,range,status,play,apply);return view;
}
