import { el } from './ui.js';
import { uiText } from './localization.js';

export function playheadFrame(time, frames) {
    if(!Number.isFinite(time)||time<0||!Number.isInteger(frames)||frames<1)return null;
    // Browsers can truncate media timestamps to microseconds after a seek.
    // Allow 4.2 microseconds at a frame boundary, not a visible-frame shift.
    return Math.min(frames-1,Math.floor(time*24+1e-4));
}

export function setupFrameCut({api,video,getState,busy,accept,report}) {
    const element=el('div','lf-cut-controls'),button=el('button','lf-button','Continue here'),status=el('span','lf-muted');
    button.type='button';button.disabled=true;element.hidden=true;element.append(button,status);
    let disposed=false,working=false;
    const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
    const update=()=>{
        if(disposed)return;
        const state=getState();element.hidden=state.method!=='LAST FRAME'||!state.preview?.take||video.hidden||video.readyState<1;
        button.disabled=working||busy()||!state.preview?.take||video.hidden||video.readyState<1;
        status.textContent='The point snaps back to the H3 grid; the original take is kept.';
    };
    const post=async body=>{
        const response=await api.fetchApi('/longforge_unified/last_frame_cut',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)});
        const result=await response.json();if(!response.ok)throw Error(result.error||response.status);return result;
    };
    button.onclick=async()=>{
        const state=getState(),frame=playheadFrame(video.currentTime,state.preview?.visible_frames);
        if(working||busy()||state.method!=='LAST FRAME'||frame===null||!state.preview?.take)return;
        working=true;update();video.pause();
        const body={name:state.name,revision:state.revision,scene:state.scene,frame,take:state.preview.take,
            continuation_method:'LAST FRAME',required_source_frames:state.required_source_frames,next_audio:state.next_audio};
        try{
            const proposal=await post(body);
            if(disposed||!same(state,getState()))throw Error('The saved film changed. Refresh the project and choose the frame again.');
            if(proposal.unchanged){report('This is the ordinary film endpoint. Add a + Scene card, write its prompt and run GENERATE NEXT.');return;}
            const question=`Keep scene ${state.scene} through frame ${proposal.frame+1} (${proposal.time_seconds.toFixed(3)} s)? Video and audio are shortened together. Trim In stays in place. Trim Out is limited to the new end. ${proposal.later_scenes?`The next ${proposal.later_scenes} scenes become pending. `:''}The original film remains in Saved chains.`;
            video.currentTime=proposal.time_seconds;
            if(!window.confirm(question))return;
            if(disposed||!same(state,getState()))throw Error('The saved film changed. Refresh the project and choose the frame again.');
            const result=await post({...body,apply:true,confirm:proposal.token});
            if(!disposed)accept(state,result);
        }catch(error){if(!disposed)report(uiText(String(error)));}
        finally{working=false;update();}
    };
    for(const event of ['loadedmetadata','emptied'])video.addEventListener(event,update);
    return{element,update,dispose(){disposed=true;for(const event of ['loadedmetadata','emptied'])video.removeEventListener(event,update);}};
}
