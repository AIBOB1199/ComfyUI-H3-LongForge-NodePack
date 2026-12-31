import { uiText } from "./localization.js";
import { el, icon } from "./ui.js";
import { roleEditor, parsePreset, modal, trimViewer } from "./reference_tools.js";
export function setupMediaLoader(node, app, api) {
    const state = node.widgets.find(w => w.name === "media_state");
    state.hidden = true; state.type = "hidden"; state.computeSize = () => [0,-4];
    const box = document.createElement("div"); box.className = "lf-panel lf-media";
    const header = document.createElement("div"); header.className = "lf-toolbar";
    const title = document.createElement("strong"); title.textContent = uiText("Reference media");
    const add = document.createElement("button"); add.textContent = uiText("+ Add files"); add.className = "lf-primary";
    const exportPreset=el('button','','Save preset'),loadPreset=el('button','','Load preset');
    header.append(title, add, exportPreset, loadPreset);
    const hint = document.createElement("div"); hint.className = "lf-muted";
    hint.textContent = uiText("Drop files to add them. Drag ⠿ to reorder, or use ↑ / ↓. Select a card in Project → References for this scene → Check mapping for its actual labels, audio range and inactive sources.");
    const status = document.createElement("div"); status.className = "lf-muted";
    const list = document.createElement("div"); list.className = "lf-media-list";
    box.append(header, hint, status, list);
    const input = document.createElement("input"); input.type = "file"; input.multiple = true;
    input.accept = "image/*,video/*,audio/*,.mkv,.mov,.webm,.flac,.m4a"; input.hidden = true; box.append(input);
    let items = [], epoch = 0, uploading = false, opened=null, labelSerial=0;
    const views = new Map(), reorderType = 'application/x-longforge-media-order';
    let dragged = null, marker = null, pointerY = null, scrollFrame = 0;
    function clearTarget() {
        marker?.removeAttribute('data-insert');
        marker = null;
        pointerY = null;
        if (scrollFrame) cancelAnimationFrame(scrollFrame);
        scrollFrame = 0;
    }
    function endDrag() {
        views.get(dragged)?.card.removeAttribute('data-reordering');
        dragged = null;
        clearTarget();
    }
    function move(item, to) {
        const from = items.indexOf(item);
        if (from < 0 || to < 0 || to >= items.length || from === to) return;
        const view = views.get(item), focus = document.activeElement;
        items.splice(from, 1);
        items.splice(to, 0, item);
        const next = views.get(items[to + 1])?.card ?? null;
        // Move the actual card, keeping its media player and editor state.
        if (typeof list.moveBefore === 'function') list.moveBefore(view.card, next);
        else list.insertBefore(view.card, next);
        save();
        refreshOrder();
        if (focus === view.up || focus === view.down) {
            const button = focus.disabled ? (focus === view.up ? view.down : view.up) : focus;
            button.focus({preventScroll:true});
        }
    }
    function slotAt(y) {
        for (let i = 0; i < items.length; i++) {
            const r = views.get(items[i]).card.getBoundingClientRect();
            if (y < (r.top + r.bottom) / 2) return i;
        }
        return items.length;
    }
    function drawTarget(y) {
        marker?.removeAttribute('data-insert');
        marker = null;
        const from = items.indexOf(dragged), slot = slotAt(y);
        if (from < 0 || slot === from || slot === from + 1) return;
        marker = views.get(items[Math.min(slot, items.length - 1)]).card;
        marker.setAttribute('data-insert', slot === items.length ? 'after' : 'before');
    }
    function scrollAtEdge() {
        scrollFrame = 0;
        if (!dragged || pointerY === null) return;
        const {top, bottom} = list.getBoundingClientRect();
        const edge = Math.min(48, (bottom - top) / 4);
        if (edge <= 0 || pointerY < top || pointerY > bottom) return;
        const velocity = pointerY < top + edge ? (pointerY - top - edge) / edge :
            pointerY > bottom - edge ? (pointerY - bottom + edge) / edge : 0;
        if (!velocity) return;
        const before = list.scrollTop;
        list.scrollTop += Math.sign(velocity) * Math.max(1, Math.round(Math.abs(velocity) * 16));
        if (list.scrollTop === before) return;
        drawTarget(pointerY);
        scrollFrame = requestAnimationFrame(scrollAtEdge);
    }
    const activeCounts = (values = items) => {
        const counts = {picture:0, video:0, audio:0};
        for (const item of values) if (item.enabled !== false) {
            if (["lock","bgm"].includes(item.audio_timing)) continue;
            if (Object.hasOwn(counts, item.kind) && !(item.kind === "video" && item.audio_mode === "audio_only")) counts[item.kind]++;
            if (item.kind === "video" && ["standalone","audio_only"].includes(item.audio_mode)) counts.audio++;
        }
        return counts;
    };
    const limitError = (values = items) => {
        if (values.filter(i => i.enabled !== false && ["lock","bgm"].includes(i.audio_timing)).length > 1)
            return "Choose only one enabled Lock track or Background mix.";
        const counts = activeCounts(values);
        if (counts.picture > 9) return "H3 accepts at most 9 enabled image references.";
        if (counts.video > 3) return "H3 accepts at most 3 enabled video references.";
        if (counts.audio > 3) return "H3 accepts at most 3 enabled audio references, including Separate audio from videos.";
        return "";
    };
    const save = () => {
        state.value = JSON.stringify(items); state.callback?.(state.value); app.graph?.setDirtyCanvas(true,true);
        // Video & Continuity · Aspect ratio = From reference follows the first video/image here.
        for (const other of app.graph?._nodes || []) other._lfReferenceMediaChanged?.(node);
    };
    const kindOf = file => {
        const ext = file.name.split(".").pop().toLowerCase();
        if (file.type.startsWith("image/") || ["png","jpg","jpeg","webp","bmp","tif","tiff"].includes(ext)) return "picture";
        if (file.type.startsWith("audio/") || ["wav","mp3","flac","ogg","m4a","aac","opus"].includes(ext)) return "audio";
        if (file.type.startsWith("video/") || ["mp4","mov","mkv","webm","avi","m4v"].includes(ext)) return "video";
        throw new Error(`Unsupported media type: ${file.name}`);
    };
    const stopPlayers = () => list.querySelectorAll("video,audio").forEach(p => { p.pause(); p.removeAttribute("src"); p.load(); });
    async function upload(files) {
        if (uploading) return;
        uploading = true;
        const started = epoch;
        add.disabled = true;
        try {
            for (const file of files) {
                const kind = kindOf(file);
                const limit = kind === "picture" ? 9 : 3;
                if (activeCounts()[kind] >= limit) throw new Error(`Disable or remove a reference first: at most ${limit} ${kind} references.`);
                status.textContent = uiText(`Uploading ${file.name}…`);
                const data = new FormData(); data.append("image",file); data.append("type","input"); data.append("subfolder","longforge_media");
                const response = await api.fetchApi("/upload/image", {method:"POST", body:data});
                if (!response.ok) throw new Error(`Upload failed (${response.status}): ${file.name}`);
                const saved = await response.json();
                if (started !== epoch) return;
                items.push({kind, file:[saved.subfolder,saved.name].filter(Boolean).join("/"), enabled:true,
                    audio_mode:"paired", audio_timing:"clip", offset_frames:0, trim:{start:0,end:kind === "video" ? 15 : 0}, max_edge:kind === "video" ? 1024 : 0});
                save(); render();
            }
        } catch (error) { status.textContent = uiText(String(error)); }
        finally { uploading = false; add.disabled = false; input.value = ""; }
    }
    // Current frontends keep graph.links in a Map; older ones use an object.
    const graphLink=id=>{if(id==null)return undefined;const links=app.graph?.links;return links?.get?.(id)??links?.[id];};
    const linkedReferences=()=>{
        const graph=app.graph?._nodes||[],same=(a,b)=>a!=null&&b!=null&&String(a)===String(b);
        return graph.find(n=>n.comfyClass==='LongForgeReferences'&&(n.inputs||[]).some(i=>i.name==='reference_bundle'&&same(graphLink(i.link)?.origin_id,node.id)));
    };
    const linkedProject=()=>{
        const graph=app.graph?._nodes||[],same=(a,b)=>a!=null&&b!=null&&String(a)===String(b);
        const bundle=linkedReferences();
        const render=graph.find(n=>n.comfyClass==='LongForgeRender'&&(n.inputs||[]).some(i=>i.name==='media'&&same(graphLink(i.link)?.origin_id,bundle?.id)));
        const input=(render?.inputs||[]).find(i=>i.name==='job');return graph.find(n=>same(n.id,graphLink(input?.link)?.origin_id));
    };
    const currentPrompt=()=>{const p=linkedProject();try{const scenes=JSON.parse(p?.widgets?.find(w=>w.name==='scene_data')?.value||'[]'),index=Number(p?.widgets?.find(w=>w.name==='selected_scene')?.value||1)-1;return scenes[index]?.prompt||'';}catch{return '';}};
    exportPreset.onclick=()=>{
        const data={format:'longforge-reference-preset',version:1,media:items,prompt:currentPrompt()};
        const url=URL.createObjectURL(new Blob([JSON.stringify(data,null,2)],{type:'application/json'})),link=el('a');link.href=url;link.download='LongForge_reference_preset.json';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
    };
    const presetInput=el('input');presetInput.type='file';presetInput.accept='.json';presetInput.hidden=true;box.append(presetInput);loadPreset.onclick=()=>presetInput.click();
    presetInput.onchange=async()=>{
        const own=epoch,file=presetInput.files[0];presetInput.value='';if(!file)return;
        try{
            if(file.size>2000000)throw Error('Preset is too large.');const data=parsePreset(await file.text());if(own!==epoch)return;
            const error=limitError(data.media);if(error)throw Error(error);
            opened?.dispose();opened=modal('Load reference preset');const dialog=opened.dialog;
            dialog.append(el('div','lf-muted',`${data.media.length} references. This replaces the current reference list. Source media files must already exist in ComfyUI input.`));
            const label=el('label','','Also restore the saved scene prompt'),check=el('input');check.type='checkbox';check.disabled=!data.prompt||!linkedProject();label.prepend(check);dialog.append(label);
            const preview=el('textarea');preview.value=data.prompt;preview.readOnly=true;preview.rows=5;dialog.append(preview);
            const apply=el('button','lf-primary','Load preset'),message=el('div','lf-muted');dialog.append(apply,message);
            apply.onclick=async()=>{
                apply.disabled=true;
                try{
                    const mediaBefore=state.value,projectBefore=linkedProject();
                    const projectNameBefore=projectBefore?.widgets?.find(w=>w.name==='project_name')?.value;
                    const sceneBefore=projectBefore?.widgets?.find(w=>w.name==='selected_scene')?.value;
                    const storyBefore=projectBefore?.widgets?.find(w=>w.name==='scene_data')?.value;
                    let missing=0;
                    for(const item of data.media){if(item.enabled===false)continue;const parts=item.file.split('/'),filename=parts.pop(),query=new URLSearchParams({filename,subfolder:parts.join('/'),type:'input'});const response=await api.fetchApi('/view?'+query,{method:'HEAD'});if(!response.ok){item.enabled=false;missing++;}}
                    if(own!==epoch){opened?.dispose();return;}
                    const current=linkedProject();
                    if(state.value!==mediaBefore||current!==projectBefore||current?.widgets?.find(w=>w.name==='project_name')?.value!==projectNameBefore||current?.widgets?.find(w=>w.name==='selected_scene')?.value!==sceneBefore||current?.widgets?.find(w=>w.name==='scene_data')?.value!==storyBefore)throw Error('The project, scene or references changed while checking files. Load the preset again.');
                    if(check.checked){const p=linkedProject();if(!p)throw Error('The connected project changed.');const raw=p.widgets.find(w=>w.name==='scene_data'),selected=Number(p.widgets.find(w=>w.name==='selected_scene')?.value||1)-1,scenes=JSON.parse(raw.value||'[]');if(!scenes[selected]||scenes[selected].imported)throw Error('Choose an editable scene before restoring its prompt.');scenes[selected].prompt=data.prompt;raw.value=JSON.stringify(scenes);raw.callback?.(raw.value);p._lfRestore?.();}
                    items=data.media;save();render();opened.dispose();if(missing)status.textContent=uiText(`${missing} missing source file(s) disabled. Upload them again before enabling.`);
                }catch(error){message.textContent=uiText(String(error));apply.disabled=false;}
            };
        }catch(error){status.textContent=uiText(String(error));}
    };
    add.onclick = () => input.click(); input.onchange = () => upload([...input.files]);
    const hasType = (e, type) => Array.from(e.dataTransfer?.types || []).includes(type);
    box.addEventListener("dragover",e => {
        if (!hasType(e,'Files')) return;
        e.preventDefault(); e.stopPropagation(); box.setAttribute("data-drag", "true");
    });
    box.addEventListener("dragleave", () => box.removeAttribute("data-drag"));
    box.addEventListener("drop",e => {
        if (!hasType(e,'Files')) return;
        e.preventDefault(); e.stopPropagation(); box.removeAttribute("data-drag");
        const files = Array.from(e.dataTransfer.files || []);
        if (files.length) upload(files);
    });
    list.addEventListener('dragover',e => {
        if (!dragged || !hasType(e,reorderType)) return;
        e.preventDefault(); e.stopPropagation();
        e.dataTransfer.dropEffect = 'move';
        pointerY = e.clientY;
        drawTarget(pointerY);
        if (!scrollFrame) scrollFrame = requestAnimationFrame(scrollAtEdge);
    });
    list.addEventListener('dragleave',e => {
        if (dragged && !list.contains(e.relatedTarget)) clearTarget();
    });
    list.addEventListener('drop',e => {
        if (!dragged || !hasType(e,reorderType)) return;
        e.preventDefault(); e.stopPropagation();
        const item = dragged, from = items.indexOf(item), slot = slotAt(e.clientY);
        endDrag();
        move(item, slot - Number(from < slot));
    });
    box.addEventListener("keydown",e => e.stopPropagation());
    box.addEventListener("pointerdown",e => e.stopPropagation());
    box.addEventListener("wheel",e => e.stopPropagation());
    function render() {
        fitPanel();
        endDrag(); stopPlayers(); list.replaceChildren(); views.clear();
        const counts = activeCounts();
        status.textContent = uiText(`${counts.picture}/9 images · ${counts.video}/3 videos · ${counts.audio}/3 audio`);
        if (!items.length) { const empty=document.createElement("div");empty.className="lf-empty";empty.append(icon("upload"),el("span", "", "Drop reference files here\nImages · Videos · Audio"));list.append(empty); }
        items.forEach(item => {
            const card = document.createElement("div"); card.className = "lf-media-card";
            const bar = document.createElement("div"); bar.className = "lf-toolbar";
            const enabled = document.createElement("input"); enabled.type = "checkbox"; enabled.checked = item.enabled !== false; enabled.title=uiText("Use this reference");
            enabled.onchange = () => {
                const previous = item.enabled !== false;
                item.enabled = enabled.checked;
                const error = limitError();
                if (error) {
                    item.enabled = previous;
                    enabled.checked = previous;
                    status.textContent = uiText(error);
                    return;
                }
                save(); render();
            };
            const label = document.createElement("span"); label.className="lf-file-label";
            const grip = el('span','lf-media-grip','⠿');
            grip.draggable = items.length > 1;
            grip.title = uiText('Drag to reorder');
            grip.setAttribute('aria-hidden','true');
            grip.addEventListener('dragstart',e => {
                if (!grip.draggable || !e.dataTransfer) { e.preventDefault(); return; }
                endDrag();
                e.dataTransfer.setData(reorderType,'move');
                e.dataTransfer.effectAllowed = 'move';
                dragged = item;
                card.setAttribute('data-reordering','true');
                e.stopPropagation();
            });
            grip.addEventListener('dragend',endDrag);
            bar.append(grip,enabled,label);
            const reorderButton = (text,delta) => {
                const button=document.createElement("button"); button.textContent=uiText(text);
                button.type = 'button';
                button.title=uiText(delta ? (delta < 0 ? "Move earlier" : "Move later") : "Remove reference");
                button.setAttribute('aria-label',button.title);
                button.onclick=() => {
                    const index = items.indexOf(item);
                    if (index < 0) return;
                    if (delta) move(item,index+delta);
                    else { items.splice(index,1); save();render(); }
                };
                bar.append(button);
                return button;
            };
            const up = reorderButton('↑',-1), down = reorderButton('↓',1);
            reorderButton('×',0);
            card.append(bar);
            const parts=item.file.split("/"), filename=parts.pop();
            const query=new URLSearchParams({filename,subfolder:parts.join("/"),type:"input"});
            const player=document.createElement(item.kind === "picture" ? "img" : item.kind);
            player.src=api.apiURL ? api.apiURL(`/view?${query}`) : `/view?${query}`;
            player.className="lf-media-preview";
            if (item.kind === 'picture') player.draggable = false;
            if(item.kind !== "picture") { player.controls=true;player.preload="metadata"; }
            card.append(player);
            const inspect=el('button','','Open / trim');inspect.onclick=()=>{opened?.dispose();opened=trimViewer(item,player.src,()=>{save();render();});};bar.append(inspect);
            const metadata = el("div", "lf-source-info");
            const describe = () => {
                const width = player.videoWidth || player.naturalWidth, height = player.videoHeight || player.naturalHeight;
                const dimensions = width && height ? `${width} × ${height}` : "";
                const duration = Number.isFinite(player.duration) ? `${player.duration.toFixed(2)} s` : "";
                metadata.textContent = uiText([dimensions,duration].filter(Boolean).join(" · "));
            };
            player.addEventListener(item.kind === "picture" ? "load" : "loadedmetadata", describe);
            player.addEventListener("error", () => { metadata.textContent = uiText("Browser preview unavailable. The source can still be loaded for generation."); });

            if(item.kind !== "picture") {
                const controls=document.createElement("div");controls.className="lf-media-trim";
                for(const [label,key,initial] of [["Start · s","start",0],["End · s · 0 = full","end",0]]) {
                    const wrapper=document.createElement("label");wrapper.textContent=uiText(label);
                    const field=document.createElement("input");field.type="number";field.min="0";field.step="0.1";field.value=item.trim?.[key] ?? initial;
                    field.onchange=() => { item.trim ??= {};item.trim[key]=Math.max(0,Number(field.value)||0);save(); };wrapper.append(field);controls.append(wrapper);
                }
                if(item.kind === "video") {
                    const audio=document.createElement("select");audio.title=uiText("Video soundtrack");
                    for(const [value,text] of [["paired","Paired audio"],["off","No audio"],["standalone","Separate audio"],["audio_only","Audio only"]]) { const o=document.createElement("option");o.value=value;o.textContent=uiText(text);audio.append(o); }
                    audio.value=item.audio_mode ?? "paired";audio.onchange=() => {
                        const previous=item.audio_mode ?? "paired";
                        item.audio_mode=audio.value;
                        const error=limitError();
                        if(error) {
                            item.audio_mode=previous;
                            audio.value=previous;
                            status.textContent=uiText(error);
                            return;
                        }
                        save();render();
                    };controls.append(audio);
                    const edge=document.createElement("label");edge.textContent=uiText("Max edge · px · 0 = original");
                    const size=document.createElement("input");size.type="number";size.min="0";size.step="32";size.value=item.max_edge ?? 0;
                    size.onchange=() => { item.max_edge=Math.max(0,Number(size.value)||0);save(); };edge.append(size);controls.append(edge);
                    // Follow scenes: each scene receives the part of this video at its own film position.
                    const useLabel = el("label", "lf-audio-timing", "Video use");
                    const use = el("select"); use.title = uiText("Video use");
                    for (const [value,text] of [["clip","Reference clip"],["follow","Follow scenes · REF2VA"]]) {
                        const option = el("option", "", text); option.value = value; use.append(option);
                    }
                    use.value = item.audio_timing === "follow" ? "follow" : "clip";
                    use.onchange = () => {
                        item.audio_timing = use.value;
                        // The upload default End = 15 s would cut a following video; follow the whole file instead.
                        if (use.value === "follow" && Number(item.trim?.end) === 15 && !Number(item.trim?.start)) item.trim = {...(item.trim || {}), end:0};
                        save(); render();
                    };
                    useLabel.append(use); controls.append(useLabel);
                    if (item.audio_timing === "follow") {
                        const offsetLabel = el("label", "", "Extra offset · frames");
                        const offset = el("input"); offset.type = "number"; offset.min = "0"; offset.step = "1"; offset.value = item.offset_frames || 0;
                        offset.setAttribute("aria-label", uiText("Extra video offset in frames"));
                        offset.onchange = () => { item.offset_frames = Math.max(0,Math.round(Number(offset.value)||0)); offset.value=item.offset_frames; save(); };
                        offsetLabel.append(offset); controls.append(offsetLabel);
                        controls.append(el("div", "lf-track-hint", "Follows the saved film position: each scene gets the part of this video under its new frames, sized to an H3 reference length (it may reach up to 16 overlap frames back). The whole file may be longer than 15 s; each scene's part is at most one scene long. Paired audio follows the same range. Applies from Scene 1; Before scenes do not use it. After the source ends, later scenes get no video reference from it. End = 0 uses the whole file."));
                    }
                }
                if (item.kind === "audio") {
                    const timingLabel = el("label", "lf-audio-timing", "Audio use");
                    const timing = el("select"); timing.title = uiText("Audio use");
                    for (const [value,text] of [["clip","Reference clip"],["follow","Follow scenes · REF2VA"],["lock","Lock track (1:1) · Freeze audio"],["bgm","Background mix (1:1) · Export only"]]) {
                        const option = el("option", "", text); option.value = value; timing.append(option);
                    }
                    timing.value = item.audio_timing || "clip";
                    timing.onchange = () => {
                        const old = item.audio_timing || "clip";
                        item.audio_timing = timing.value;
                        const error = limitError();
                        if (error) {
                            timing.value = item.audio_timing = old;
                            status.textContent = uiText(error);
                            return;
                        }
                        save(); render();
                    };
                    timingLabel.append(timing); controls.append(timingLabel);
                    if (item.audio_timing === "follow" || item.audio_timing === "lock" || item.audio_timing === "bgm") {
                        const offsetLabel = el("label", "", "Extra offset · frames");
                        const offset = el("input"); offset.type = "number"; offset.min = "0"; offset.step = "1"; offset.value = item.offset_frames || 0;
                        offset.setAttribute("aria-label", uiText("Extra audio offset in frames"));
                        offset.onchange = () => { item.offset_frames = Math.max(0,Math.round(Number(offset.value)||0)); offset.value=item.offset_frames; save(); };
                        offsetLabel.append(offset); controls.append(offsetLabel);
                        const hintText = item.audio_timing === "lock"
                            ? "REF2VA · HARD · Sound Release off · Hourglass bypass. Conditions H3 with fixed audio. AUTO exports the saved 48 kHz track from Scene 1. Lip sync depends on the model."
                            : item.audio_timing === "bgm"
                            ? "REF2VA. AUTO mixes the saved track under generated audio on export only. Loud foreground sounds lower the music level."
                            : "Follows the saved film position. With Preserve audio overlap on, only the new audio range is supplied; the saved prefix carries the overlap. Applies to every scene from Scene 1; Before scenes do not use it. End = 0 uses the remaining track; a short tail becomes silence. H3 generates the final sound.";
                        controls.append(el("div", "lf-track-hint", hintText));
                    }
                }
                card.append(controls);
            }
            card.append(metadata,roleEditor(item,save));
            list.append(card);
            views.set(item,{card,label,player,filename,up,down});
        });
        refreshOrder();
    }
    function refreshOrder() {
        const numbering = {picture:0,video:0,audio:0}, labels=[];
        items.forEach((item,index) => {
            const {label,player,filename,up,down} = views.get(item);
            const lane = item.kind === 'video' && item.audio_mode === 'audio_only' ? 'audio' : item.kind;
            const n = item.enabled === false ? 'off' : ['lock','bgm'].includes(item.audio_timing) ? item.audio_timing : ++numbering[lane];
            label.textContent = uiText(`Bundle ${lane} input ${n} · ${filename}`);
            label.title = filename;
            if (item.kind === 'picture') player.alt = label.textContent;
            up.disabled = index === 0;
            down.disabled = index === items.length - 1;
            if (item.enabled !== false) labels.push([label,filename]);
        });
        const serial=++labelSerial,ownEpoch=epoch,snapshot=state.value;
        const refsNode=linkedReferences();
        const allow_audio=refsNode?.widgets?.find(w=>w.name==='use_reference_audio')?.value!==false;
        api.fetchApi('/longforge_unified/media_labels',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({state:snapshot,allow_audio})})
            .then(async response=>{const data=await response.json();if(!response.ok)throw Error(data.error||response.status);return data;})
            .then(data=>{if(serial!==labelSerial||ownEpoch!==epoch||state.value!==snapshot)return;
                labels.forEach(([label,file],i)=>{label.textContent=(data.labels[i]?.join(' · ')||'No active bundle marker')+' · '+file;});})
            .catch(error=>{if(serial===labelSerial&&ownEpoch===epoch)labels.forEach(([label])=>label.title=String(error));});
    }
    node._lfRestoreMedia = () => {
        epoch++;let restored=null;
        try { restored=JSON.parse(state.value||"[]"); } catch { restored=null; }
        // A damaged list never becomes the working list: adding a file would otherwise fail.
        if(!Array.isArray(restored)){items=[];render();status.textContent=uiText("Invalid media list. Reload the workflow.");return;}
        items=restored;try { render(); } catch {
            items=[];render();status.textContent=uiText("Invalid media list. Reload the workflow.");
        }
    };
    function fitPanel() {
        // Bound the DOM panel as well as its widget; Vue measures natural content.
        const height = Math.max(460, node.size[1] - 80);
        box.style.height = height + 'px'; box.style.maxHeight = height + 'px';
    }
    const w=node.addDOMWidget("media_panel","div",box,{serialize:false,getMinHeight:()=>460,getMaxHeight:()=>Math.max(460,node.size[1]-80)});w.serialize=false;
    const resized=node.onResize;
    node.onResize=function(...args){const result=resized?.apply(this,args);fitPanel();return result;};
    const removed=node.onRemoved;node.onRemoved=function(){epoch++;endDrag();opened?.dispose();stopPlayers();return removed?.apply(this,arguments);};
    node._lfRestoreMedia();
}
