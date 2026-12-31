import { setupAssistantContext } from './assistant_context.js';
import { uiText } from "./localization.js";
import { el } from './ui.js';
import { bindWidget } from './widget_helpers.js';
import { setupHQControls } from './hq_controls.js?v=809.2';
import { syncRTXWidgetSockets } from './rtx_export.js';
const widget = (node, name) => node?.widgets?.find(w => w.name === name);
function show(w, visible) {
    if (!w) return;
    w._lfOriginal ??= {type:w.type, computeSize:w.computeSize};
    w.type = visible ? w._lfOriginal.type : 'hidden';
    w.computeSize = visible ? w._lfOriginal.computeSize : () => [0,-4];
    w.hidden = !visible;
    if (w.options) w.options.advanced = false;
}
function bind(node, names, fn) {
    for (const name of names) bindWidget(widget(node,name), fn);
}
export const ASSISTANT_FIELDS=['backend','local_model','mmproj','server_url','server_model','vision','max_images','tail_frames','shots','shot_briefs','max_length','temperature','instruction_mode','custom_instructions','context_story','context_references','context_tail'];
export function assistantSignature(node){return JSON.stringify(ASSISTANT_FIELDS.map(k=>[k,widget(node,k)?.value]));}
export function setupAssistant(node){
    if(node._lfAssistantNativeReady)return;node._lfAssistantNativeReady=true;
    node._lfAssistantSignature=()=>assistantSignature(node);
    setupAssistantContext(node);
    const preview=node.addWidget('button','preview_sent_context',null,()=>node._lfPreviewContext(),{serialize:false});
    preview.serialize=false;preview.label='Preview sent context';
    const custom=widget(node,'custom_instructions');
    if(custom?.options){custom.options.getMinHeight=()=>90;custom.options.getMaxHeight=()=>140;}
    const briefs=widget(node,'shot_briefs');
    if(briefs?.options){briefs.options.getMinHeight=()=>90;briefs.options.getMaxHeight=()=>140;}
    function refresh(){
        const backend=widget(node,'backend')?.value||'NATIVE',vision=widget(node,'vision')?.value===true;
        show(widget(node,'unload_after_draft'),backend==='NATIVE');
        show(widget(node,'local_model'),['LOCAL','GGUF','TRANSFORMERS'].includes(backend));
        show(widget(node,'mmproj'),(backend==='GGUF'||backend==='LOCAL'&&String(widget(node,'local_model')?.value).toLowerCase().endsWith('.gguf'))&&vision);
        for(const name of ['server_url','server_model'])show(widget(node,name),['OLLAMA','SERVER'].includes(backend));
        show(widget(node,'max_images'),vision);
        show(widget(node,'tail_frames'),vision&&widget(node,'context_tail')?.value!==false);
        for(const name of ['context_references','context_tail'])show(widget(node,name),vision);
        show(widget(node,'custom_instructions'),widget(node,'instruction_mode')?.value!=='BUILTIN');
        show(widget(node,'shot_briefs'),Number(widget(node,'shots')?.value||0)>0);
        if(node.computeSize&&node.setSize)node.setSize([Math.max(410,node.size[0]),Math.max(300,node.computeSize()[1])]);
        node.graph?.setDirtyCanvas(true,true);
    }
    bind(node,['backend'],()=>{
        const backend=widget(node,'backend')?.value;
        const url=widget(node,'server_url');
        if(backend==='SERVER'&&url?.value==='http://127.0.0.1:11434')url.value='http://127.0.0.1:8080/v1';
        if(backend==='OLLAMA'&&url?.value==='http://127.0.0.1:8080/v1')url.value='http://127.0.0.1:11434';
        refresh();
    });
    bind(node,['vision','shots','local_model','instruction_mode','context_tail'],refresh);node._lfOptionsRefresh=refresh;refresh();
}
export function setupHQOptions(node){
    setupHQControls(node, {show, bind, translate:uiText});
}
export function setupExportOptions(node){
    bind(node,['container','codec','audio_bitrate'],()=>{
        const container=widget(node,'container'),codec=widget(node,'codec'),bitrate=widget(node,'audio_bitrate');
        if(container?.value==='WEBM'&&!['VP9','AV1'].includes(codec?.value))codec.value='VP9';
        if(codec?.value==='H264'&&widget(node,'bit_depth')?.value==='10')widget(node,'bit_depth').value='8';
        if(bitrate) bitrate.options.values = container?.value==='MKV' ? ['192k','320k','FLAC'] : ['192k','320k'];
        if(bitrate?.value==='FLAC'&&container?.value!=='MKV')bitrate.value='320k';
        node.graph?.setDirtyCanvas(true,true);
    });
    function refreshLoop(){
        const mode=widget(node,'loop_mode')?.value;
        show(widget(node,'loop_seconds'),mode==='CROSSFADE'||mode==='BEST MATCH');
        show(widget(node,'loop_audio'),!!mode&&mode!=='OFF');
        const color=widget(node,'color_drift')?.value;
        for(const name of ['color_strength','color_reference_scene'])show(widget(node,name),!!color&&color!=='OFF');
        syncRTXWidgetSockets(node);
        // Grow only: a saved 7.4 node (540×280) must still fit the visible rows.
        const need=node.computeSize?.()?.[1];
        if(need&&node.size&&node.size[1]<need)node.setSize?.([node.size[0],need]);
        node.graph?.setDirtyCanvas(true,true);
    }
    bind(node,['loop_mode','color_drift'],refreshLoop);node._lfOptionsRefresh=refreshLoop;refreshLoop();
}
export function setupSourceVideo(node,app,api){
    const box=el('div','lf-panel lf-source-panel'),bar=el('div','lf-toolbar');
    const add=el('button','lf-primary','Upload source video'),info=el('div','lf-muted','Source video becomes Scene 1. Choose IMPORT VIDEO in an empty project.');
    const preview=el('video','lf-source-player');preview.controls=true;preview.playsInline=true;preview.preload='metadata';preview.hidden=true;
    const input=el('input');input.type='file';input.accept='video/*,.mkv,.mov,.avi,.webm';input.hidden=true;
    bar.append(add);box.append(bar,info,preview,input);
    let serial=0,disposed=false;
    const value=()=>widget(node,'video_file');
    async function refresh(){
        const own=++serial,file=value()?.value;
        preview.pause();preview.removeAttribute('src');preview.hidden=true;
        if(!file||file==='SELECT VIDEO'){info.textContent=uiText('Upload a video, enable Source Video, then IMPORT VIDEO. Use a new project name.');return;}
        const parts=file.split('/'),filename=parts.pop(),path='/view?'+new URLSearchParams({filename,subfolder:parts.join('/'),type:'input'});preview.src=api.apiURL?api.apiURL(path):path;preview.hidden=false;
        try{
            const response=await api.fetchApi('/longforge_unified/source_info?'+new URLSearchParams({file}));const data=await response.json();
            if(disposed||own!==serial)return;
            if(!response.ok)throw Error(data.error||'Could not inspect source');
            info.textContent=uiText(`${data.width} × ${data.height} · ${Number(data.seconds).toFixed(2)} s · ${data.has_audio?'with audio':'encoded silence'} · normalized to 24 FPS`);
        }catch(error){if(!disposed&&own===serial)info.textContent=uiText(String(error));}
    }
    async function upload(files){
        const file=files[0];if(!file)return;const own=++serial;add.disabled=true;
        try{
            info.textContent=uiText(`Uploading ${file.name}…`);const data=new FormData();data.append('image',file);data.append('type','input');data.append('subfolder','longforge_sources');
            const response=await api.fetchApi('/upload/image',{method:'POST',body:data});if(!response.ok)throw Error('Source upload failed');const result=await response.json();
            if(disposed||own!==serial)return;const name=[result.subfolder,result.name].filter(Boolean).join('/');
            value().options.values=[...new Set([...(value().options.values||[]),name])];value().value=name;widget(node,'enabled').value=true;
            value().callback?.(name);app.graph?.setDirtyCanvas(true,true);await refresh();
        }catch(error){if(!disposed)info.textContent=uiText(String(error));}finally{add.disabled=false;input.value='';}
    }
    add.onclick=()=>input.click();input.onchange=()=>upload([...input.files]);
    box.ondragover=e=>{e.preventDefault();e.stopPropagation();};box.ondrop=e=>{e.preventDefault();e.stopPropagation();upload([...e.dataTransfer.files]);};
    for(const event of ['pointerdown','keydown','wheel'])box.addEventListener(event,e=>e.stopPropagation());
    bind(node,['video_file'],refresh);node._lfOptionsRefresh=refresh;
    const dom=node.addDOMWidget('source_panel','div',box,{serialize:false,getMinHeight:()=>240});dom.serialize=false;
    const previous=node.onRemoved;node.onRemoved=function(){disposed=true;serial++;preview.pause();preview.removeAttribute('src');return previous?.apply(this,arguments);};
    refresh();
}
