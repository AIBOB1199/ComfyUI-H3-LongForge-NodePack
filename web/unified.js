import { uiText } from "./localization.js";
import { setupAssistant, setupHQOptions, setupExportOptions, setupSourceVideo, assistantSignature } from './options.js?v=809.2';
import { bindWidget, restoreWidgetBindings, flushWidgetBindings } from './widget_helpers.js';
import { localizeDefinition, localizeNode, minimumNodeWidth } from './presentation.js';
import { VIDEO_FIELDS, validVideoValue, repairVideoData as migrateVideoData } from "./audio_settings.js";
import { fixRTXSocketLayout, prepareRTXPrompt } from './rtx_export.js';
import { setupMediaLoader } from "./media_panel.js";
import { setupSeamLab } from "./seam_lab.js";
import { setupBridgePanel, bridgedSelection } from "./bridge_panel.js";
import { setupRefmodLibrary, setupSceneRefmods, readRefmodSettings, nativeCounts, fetchRefmodMap, REFMOD_FIELDS } from './refmods_panel.js';
import { setupFilmPlanner } from './film_plan_panel.js';
import { setupFrameCut } from './frame_cut_panel.js';
import { setupRetake } from './retake_panel.js';
import { setupExportTrim } from './export_trim_panel.js';
import { createSceneThumbnails } from './scene_thumbnails.js';
import { CACHE_FIELDS, repairCacheData } from './cache_settings.js';
import { setupProjectCheck, reviewChange } from "./project_check.js";
import { setupRunReport } from './run_report_panel.js';
import { submitAssistant } from './assistant_queue.js';
import { ASPECTS, MP_PIXELS, FROM_REFERENCE, megapixelSize, megapixelSizeForRatio, nearestAspect, sizingReference } from './resolution.js';
import { app } from "../../scripts/app.js";
import { api } from "../../scripts/api.js";
import { el, icon, playerControls, setupRenderPanel } from "./ui.js";
import { restoreMerge, restoredBefores, resolveSource, chainState, cleanupPlan, cleanupRequest, queueTargets, executesNode, promptExecutes, mergePlannedScenes, supportsAutoExport } from "./project_history.js";

if (typeof document !== "undefined" && document.head) {
    const style = document.createElement("link"); style.rel = "stylesheet";
    style.href = new URL("./panels.css?v=809", import.meta.url).href; document.head.append(style);
}

const widget = (node, name) => node?.widgets?.find(w => w.name === name);
const nodes = () => app.graph?._nodes ?? [];
const dirty = () => app.graph?.setDirtyCanvas(true, true);

function assistantDependencies(assistant) {
    const dependencies=new Set([String(assistant.id)]),pending=[];
    let request={};try{request=JSON.parse(widget(assistant,'request')?.value||'{}');}catch{}
    if(request.kind!=='context_preview'&&(widget(assistant,'backend')?.value||'NATIVE')==='NATIVE')pending.push(sourceNode(assistant,'text_model'));
    if(widget(assistant,'vision')?.value===true)pending.push(sourceNode(assistant,'video_vae'));
    while(pending.length){
        const node=pending.pop();if(!node||dependencies.has(String(node.id)))continue;
        dependencies.add(String(node.id));
        for(const input of node.inputs||[])pending.push(sourceNode(node,input.name));
    }
    return dependencies;
}
async function queueAssistantTask(assistant) {
    if(assistant.inputs?.some(i=>i.name==='request'&&i.link!=null))throw Error('Disconnect the assistant request input before using Draft, Scenario or Context preview.');
    for (const n of nodes()) { flushWidgetBindings(n); n._lfFlush?.(); }
    const ids=[String(assistant.id)];
    return submitAssistant(app,api,ids,prompt=>nodes().every(n=>!n._lfConfirmRun||n._lfConfirmRun(ids,prompt)));
}
function renderBranchIds(root) {
    const ids=new Set(),pending=[root];
    while(pending.length){
        const node=pending.pop();if(!node||ids.has(String(node.id)))continue;
        ids.add(String(node.id));
        for(const input of node.inputs||[])pending.push(sourceNode(node,input.name));
    }
    return ids;
}
function finishAssistantTask(assistant, detail, eventName) {
    const task=assistant._lfTask;if(!task)return;
    assistant._lfRequestBusy=false;delete assistant._lfTask;delete assistant._lfPlanRequestId;
    if(assistant._lfContextRequest?.request_id===task.request_id)assistant._lfContextError?.(detail.exception_message||eventName);
    for(const project of nodes())if(project.comfyClass==='LongForgeProject'){
        for(const [key,callback] of [['_lfPendingDraft','_lfDraftError'],['_lfPendingFilmPlan','_lfFilmPlanError']]){
            const pending=project[key];
            if(pending?.request_id===task.request_id&&pending.assistantId===String(assistant.id))
                project[callback]?.(detail.exception_message||eventName);
        }
    }
}
// Only consume the result owned by the current assistant request. Both the
// native node callback and the raw API event may deliver the same output.
function assistantTaskActive(assistant, task) {
    return Boolean(task && assistant._lfTask === task && assistant._lfRequestBusy && nodes().includes(assistant));
}
function receiveAssistantResult(assistant, task, output) {
    if (!assistantTaskActive(assistant, task)) return false;
    const field = task.kind === 'context_preview' ? 'longforge_context'
        : task.kind === 'film_plan' ? 'longforge_film_plan' : 'longforge_draft';
    const result = output?.[field]?.[0];
    if (!result || result.request_id !== task.request_id ||
        String(result.project_node_id) !== task.project_node_id ||
        (task.scene_index != null && result.scene_index !== task.scene_index)) return false;
    const project = nodes().find(n => n.comfyClass === 'LongForgeProject' && String(n.id) === task.project_node_id);
    if (!project) return false;
    if (task.kind === 'context_preview') {
        const pending = assistant._lfContextRequest;
        if (pending?.request_id !== task.request_id || pending.projectNode !== project || !assistant._lfReceiveContext) return false;
        assistant._lfReceiveContext(result);
    } else {
        const plan = task.kind === 'film_plan';
        const pending = project[plan ? '_lfPendingFilmPlan' : '_lfPendingDraft'];
        const receive = project[plan ? '_lfReceiveFilmPlan' : '_lfReceiveDraft'];
        if (pending?.request_id !== task.request_id || pending.assistantId !== String(assistant.id) ||
            pending.ready || !receive) return false;
        receive(result);
    }
    // Existing receivers clear their own pending state; finish only this task.
    if (assistant._lfTask === task) { assistant._lfRequestBusy = false; delete assistant._lfTask; }
    if (assistant._lfPlanRequestId === task.request_id) delete assistant._lfPlanRequestId;
    return true;
}
// Bound both the HTTP read and JSON decoding. A broken queue endpoint must
// not hold the history recovery loop, including when a fetch never settles.
async function fetchTaskJSON(path, timeout = 3500) {
    const controller = new AbortController();
    let timer;
    try {
        return await Promise.race([
            (async () => {
                const response = await api.fetchApi(path, {signal:controller.signal, cache:'no-store'});
                return response.ok ? await response.json() : null;
            })(),
            new Promise(resolve => { timer = setTimeout(() => { controller.abort(); resolve(null); }, timeout); }),
        ]);
    } catch { return null; }
    finally { clearTimeout(timer); }
}
function queuePromptIds(queue) {
    if (!Array.isArray(queue?.queue_running) || !Array.isArray(queue?.queue_pending)) return null;
    const rows = [...queue.queue_running, ...queue.queue_pending];
    if (rows.some(row => !Array.isArray(row) || typeof row[1] !== 'string')) return null;
    return new Set(rows.map(row => row[1]));
}
function historyFailure(entry) {
    if (entry?.status?.status_str !== 'error') return null;
    const failure = entry.status.messages?.findLast?.(row => Array.isArray(row) &&
        ['execution_error', 'execution_interrupted'].includes(row[0]));
    return {name:failure?.[0] || 'execution_error', detail:failure?.[1] || {exception_message:'Check ComfyUI execution history.'}};
}
async function recoverAssistantResult(assistant, task) {
    const history = await fetchTaskJSON(`/history/${encodeURIComponent(task.prompt_id)}`);
    if (!assistantTaskActive(assistant, task)) return 'finished';
    if (!history || typeof history !== 'object' || Array.isArray(history)) return 'unavailable';
    const entry = history[task.prompt_id];
    const failure = historyFailure(entry);
    if (failure) {
        finishAssistantTask(assistant, failure.detail, failure.name);
        return 'finished';
    }
    if (receiveAssistantResult(assistant, task, entry?.outputs?.[String(assistant.id)])) return 'finished';
    return entry?.status?.completed === true ? 'terminal_missing' : 'missing';
}

function renderProject(renderer) { return sourceNode(renderer, 'job'); }
function renderProjectMatches(renderer, project) {
    return typeof project === 'string' && widget(renderProject(renderer), 'project_name')?.value === project;
}
function renderTaskActive(renderer, task) {
    return Boolean(task && renderer._lfRenderTask === task && renderer._lfRendering && nodes().includes(renderer));
}
function renderFinished(renderer, id) { return renderer._lfRenderFinishedIds?.has(String(id)) || false; }
function rememberRenderFinished(renderer, id) {
    if (id == null) return;
    const recent = renderer._lfRenderFinishedIds ??= new Set();
    recent.add(String(id));
    // Ignore delayed duplicate results without retaining unbounded run IDs.
    while (recent.size > 32) recent.delete(recent.values().next().value);
}
function beginRenderTask(renderer, detail) {
    if (!renderProjectMatches(renderer, detail.project) || !detail.prompt_id) return;
    const id = String(detail.prompt_id);
    if (renderFinished(renderer, id)) return;
    if (renderer._lfRenderTask?.prompt_id !== id) {
        rememberRenderFinished(renderer, renderer._lfRenderTask?.prompt_id);
        renderer._lfRenderTask = {prompt_id:id, project:detail.project};
        renderer._lfRenderPhase?.(detail);
        reconcileAssistantQueue({soon:true});
        return;
    }
    renderer._lfRenderPhase?.(detail);
    reconcileAssistantQueue();
}
function receiveRenderResult(renderer, result, promptId) {
    if (!result || !renderProjectMatches(renderer, result.project)) return false;
    const id = promptId ?? result._lf_prompt_id;
    const task = renderer._lfRenderTask;
    if (promptId != null && result._lf_prompt_id != null && String(promptId) !== String(result._lf_prompt_id)) return false;
    if (id != null && renderFinished(renderer, id)) return false;
    if (task && (id == null || String(id) !== task.prompt_id || task.project !== result.project)) return false;
    rememberRenderFinished(renderer, id);
    delete renderer._lfRenderTask;
    renderer._lfRenderResult?.(result);
    if (result.head) for (const n of nodes()) if (n.comfyClass === 'LongForgeProject' && widget(n, 'project_name')?.value === result.project) {
        if (result.kind === 'seam_lab') n._lfReceiveSeams?.(result);
        else if (result.kind === 'retake') n._lfRefreshPreview?.();
        else if (result.kind === 'preview') n._lfPreviewResult?.(result);
        else n._lfProgress?.(result.head);
    }
    return true;
}
function finishRenderTask(renderer, task, detail, name) {
    if (!renderTaskActive(renderer, task)) return;
    rememberRenderFinished(renderer, task.prompt_id);
    delete renderer._lfRenderTask;
    if (name === 'execution_interrupted') renderer._lfRenderInterrupted?.();
    else renderer._lfRenderError?.(detail.exception_message);
    if (renderProjectMatches(renderer, task.project)) {
        const project = renderProject(renderer);
        project?._lfSeamError?.(detail.exception_message || name);
        // A failed/cancelled run may already have committed a scene.
        project?._lfSyncHead?.();
    }
}
async function recoverRenderResult(renderer, task) {
    const history = await fetchTaskJSON(`/history/${encodeURIComponent(task.prompt_id)}`);
    if (!renderTaskActive(renderer, task)) return 'finished';
    if (!history || typeof history !== 'object' || Array.isArray(history)) return 'unavailable';
    const entry = history[task.prompt_id], failure = historyFailure(entry);
    if (failure) {
        finishRenderTask(renderer, task, failure.detail, failure.name);
        return 'finished';
    }
    const result = entry?.outputs?.[String(renderer.id)]?.longforge?.[0];
    if (result && result.project === task.project && entry?.status?.completed === true) {
        if (renderProjectMatches(renderer, task.project)) {
            if (receiveRenderResult(renderer, result, task.prompt_id)) return 'finished';
        } else {
            // The editor now belongs to a different project: never restore its
            // state from the old result, but release its obsolete busy flag.
            rememberRenderFinished(renderer, task.prompt_id);
            delete renderer._lfRenderTask;
            renderer._lfRenderInterrupted?.();
            return 'finished';
        }
    }
    return entry?.status?.completed === true ? 'terminal_missing' : 'missing';
}

let assistantQueueCheck = null, assistantQueueChecking = false;
// /queue returns every pending prompt with its whole workflow. A long render is
// confirmed there once and then checked less often; queue events restore the
// short interval, so only a lost event waits for the longer one.
const TASK_POLL_MIN = 1500, TASK_POLL_MAX = 30000;
// taskPollDelay is for the next timer; taskPollArmed is what the waiting timer was set with.
let taskPollDelay = TASK_POLL_MIN, taskPollArmed = 0, taskPollSoon = false;
function watchedTasks() {
    const result = [];
    for (const node of nodes()) {
        if (assistantTaskActive(node, node._lfTask) && node._lfTask.prompt_id)
            result.push({node, task:node._lfTask, active:assistantTaskActive, recover:recoverAssistantResult,
                finish:(n,t,detail,name) => finishAssistantTask(n,detail,name), label:'assistant'});
        if (renderTaskActive(node, node._lfRenderTask) && node._lfRenderTask.prompt_id)
            result.push({node, task:node._lfRenderTask, active:renderTaskActive, recover:recoverRenderResult,
                finish:finishRenderTask, label:'render'});
    }
    return result;
}
function reconcileAssistantQueue({soon = false} = {}) {
    if (soon) {
        taskPollSoon = true;
        taskPollDelay = TASK_POLL_MIN;
        // Replace only a long timer. Repeated events must not postpone a quick one.
        if (assistantQueueCheck !== null && taskPollArmed > TASK_POLL_MIN) {
            clearTimeout(assistantQueueCheck);
            assistantQueueCheck = null;
        }
    }
    if (assistantQueueCheck !== null || assistantQueueChecking || !watchedTasks().length) return;
    taskPollArmed = taskPollDelay;
    assistantQueueCheck = setTimeout(async () => {
        assistantQueueCheck = null;
        assistantQueueChecking = true;
        taskPollSoon = false;
        let waiting = true;
        try {
            const watched = watchedTasks();
            // A missing/unreachable queue is UNKNOWN, not an empty queue.
            // Start history reads independently and use the queue only for
            // deciding whether a missing result is a confirmed removal.
            const queue = fetchTaskJSON('/queue').then(queuePromptIds);
            await Promise.all(watched.map(async ({node,task,active,recover,finish,label}) => {
                const recovered = await recover(node, task);
                if (!active(node, task) || recovered === 'finished') return;
                const ids = await queue;
                if (!active(node, task)) return;
                if (recovered !== 'terminal_missing' && (ids === null || ids.has(String(task.prompt_id)))) {
                    if (ids === null) waiting = false;
                    task.missingChecks = 0; task.historyFailures = 0; return;
                }
                waiting = false;
                if (recovered === 'unavailable') {
                    task.historyFailures = (task.historyFailures || 0) + 1;
                    task.missingChecks = 0;
                    if (task.historyFailures < 8) return;
                    finish(node, task, {exception_message:`Could not retrieve the ${label} result from ComfyUI history. Check the connection and history before running again.`}, 'history_unavailable');
                    return;
                }
                task.historyFailures = 0;
                task.missingChecks = (task.missingChecks || 0) + 1;
                if (task.missingChecks < 3) return;
                finish(node, task, {exception_message:`The ${label} task ended and no matching result was found in history.`}, 'queue_removed');
            }));
        } catch { /* A missing queue response never cancels an actual task. */ }
        finally {
            assistantQueueChecking = false;
            taskPollDelay = waiting && !taskPollSoon ? Math.min(TASK_POLL_MAX, taskPollDelay * 2) : TASK_POLL_MIN;
            reconcileAssistantQueue();
        }
    }, taskPollDelay);
}

// Scope readable guide typography to our workflow notes, leaving other notes alone.
function styleInstructionNote(node) {
    if (node?.type !== "MarkdownNote" || node.properties?.longforge_guide !== true) return;
    for (const w of node.widgets ?? []) w.element?.classList?.add("lf-guide-note");
}
function scrollInstructionNote(event) {
    if(event.ctrlKey||event.metaKey||!event.deltaY)return;
    const content=event.target?.closest?.('.comfy-markdown-content');
    const note=content?.closest('.lg-node[data-node-id]');
    if(!note||app.graph?.getNodeById(note.dataset.nodeId)?.properties?.longforge_guide!==true)return;
    if(content.scrollHeight>content.clientHeight+1)event.stopPropagation();
}
function configureGuideStyles(data) {
    const selectors = (data.nodes ?? []).filter(n => n.type === 'MarkdownNote' && n.properties?.longforge_guide === true)
        .map(n => `.lg-node[data-node-id="${CSS.escape(String(n.id))}"]`);
    let style = document.getElementById('longforge-guide-styles');
    if (!style) { style = document.createElement('style'); style.id = 'longforge-guide-styles'; document.head.append(style); }
    const rule = (children, body) => selectors.length ? selectors.flatMap(s => children.map(c => `${s} ${c}`)).join(',') + '{' + body + '}' : '';
    style.textContent = rule(['p', 'li'], 'font-size:14px!important;line-height:1.5!important;margin-bottom:10px!important;') +
        rule(['h1'], 'font-size:23px!important;line-height:1.3!important;margin:12px 0!important;') +
        rule(['h2'], 'font-size:18px!important;line-height:1.35!important;') +
        rule(['code'], 'font-size:12px!important;white-space:pre-wrap!important;overflow-wrap:anywhere;') +
        rule(['.widget-markdown'], 'height:max(60px,calc(var(--node-height) - 54px))!important;max-height:max(60px,calc(var(--node-height) - 54px))!important;min-height:0!important;overflow:hidden;') +
        rule(['.comfy-markdown-content'], 'height:100%!important;max-height:100%!important;min-height:0!important;overflow-y:auto;overscroll-behavior:contain;');
}

// One pack palette. Header is the brighter bar, body stays dark so widgets remain readable.
const NODE_THEME = {
    LongForgeSourceVideo:    { color: "#1e3a4c", bgcolor: "#0f1720" },
    LongForgeExportSettings: { color: "#164e3f", bgcolor: "#0d1816" },
    LongForgeProject:        { color: "#134e4a", bgcolor: "#0d151c" },
    LongForgePromptAssistant:{ color: "#1e3a5f", bgcolor: "#0f1722" },
    LongForgeVideoSettings:  { color: "#1d3b4f", bgcolor: "#0f161f" },
    LongForgeSampling:       { color: "#27374d", bgcolor: "#101620" },
    LongForgeH3NativeCache:  { color: "#1b4332", bgcolor: "#0e1815" },
    LongForgeHQFinish:       { color: "#52411d", bgcolor: "#191610" },
    LongForgeMediaLoader:    { color: "#1e3a4c", bgcolor: "#0f1720" },
    LongForgeReferences:     { color: "#1e3a4c", bgcolor: "#0f1720" },
    LongForgeRefMods:        { color: "#3b2854", bgcolor: "#15111d" },
    LongForgeRefModCreate:   { color: "#3b2854", bgcolor: "#15111d" },
    LongForgeRender:         { color: "#164e3f", bgcolor: "#0d1816" },
};
function paintLongForgeNode(node) {
    const theme = NODE_THEME[node?.comfyClass];
    if (!theme) return;
    node.color = theme.color;
    node.bgcolor = theme.bgcolor;
    if ("boxcolor" in node) node.boxcolor = theme.color;
}
function visible(w, show) {
    if (!w) return;
    if (!w._lfOriginal) w._lfOriginal = { type: w.type, computeSize: w.computeSize };
    w.type = show ? w._lfOriginal.type : "hidden";
    w.computeSize = show ? w._lfOriginal.computeSize : () => [0, -4];
    // Restoring the widget type can reapply the frontend's old hidden flag.
    w.hidden = !show;
    if (w.options) w.options.advanced = false;
}
function wrap(w, fn) {
    bindWidget(w, fn);
}
function bindControlVisibility(node) {
    for (const name of ["action", "run_mode", "export_when_done", "pipeline", "continuity_mode", "audio_continuity", "lora_name", "use_reference_audio", "mode", "profile", "cache_method"])
        wrap(widget(node, name), refreshVisibility);
    if (node.comfyClass === "LongForgeRender") {
        node._lfMetadataRefresh ??= () => sourceNode(node, "job")?._lfRefreshPreview?.();
        wrap(widget(node, "metadata_mode"), node._lfMetadataRefresh);
    }
}
function fitControls(node) {
    if (!["LongForgeVideoSettings", "LongForgeH3NativeCache", "LongForgeReferences", "LongForgeRender"].includes(node.comfyClass)) return;
    const height = node.computeSize?.()[1];
    if (Number.isFinite(height) && height > node.size[1]) node.setSize([node.size[0], height]);
}
function message(text) {
    app.extensionManager?.toast?.add({ severity: "info", summary: "LongForge", detail: text, life: 6500 });
}
const SAMPLING_FIELDS = ["steps", "sampler", "scheduler", "denoise", "cfg", "seed", "increment_seed", "shift_video", "shift_audio"];
const FILM_DEFAULTS = {"film_method": "OFF", "film_network": "3D", "film_mp": 2.0, "film_denoise": 0.8, "film_steps": "2", "film_start": 0.6, "film_faces": "off", "film_sharpness": 1, "film_quality": "max", "film_seed": 42, "film_tile_tokens": 0, "film_sampler": "euler", "film_attention": "sparse", "film_join": "stepped", "film_chunking": true, "film_tiling": true, "film_codec": "auto", "film_rate": "source", "film_interpolate": "off", "film_cache": false, "film_style": "", "film_live_ic": false, "film_dit": "AUTO", "film_upscaler": "AUTO", "film_lora": "AUTO"};
const HQ_FIELDS = ["mode", "model_name", "scale", "target_width", "target_height", "precision", "temporal_chunking",
    "refine_steps", "refine_denoise", "refine_sampler", "refine_scheduler", "refine_cfg", "refine_memory", "tile_size", "refine_chunk_tokens", "memory_budget_mb", "reencode_endpoints", "target_megapixels", "refine_audio", ...Object.keys(FILM_DEFAULTS)];
const STUDIO_FIELDS = ['enabled','name','kind','mode','max_edge','max_frames','max_seconds','pool_size','latent_frames',
    'max_total_tokens','description','operation','layout','refinement_steps','background_retention','motion_only',
    'multiplier','budget_policy','resize_basis','subfolder','overwrite','save_layout','concept_type','preset','pool_width',
    'preview','preview_index','preview_strength','visual_preview','advanced_settings','save_curve_preset'];
const CACHE_CUSTOM_FIELDS = ["video_threshold", "audio_threshold", "max_consecutive", "start_percent", "end_percent", "warmup", "video_budget", "audio_budget"];
const BLOCK_FIELDS = ["block_threshold", "block_start_percent", "block_end_percent", "block_max_consecutive",
    "block_cache_device", "block_metric_stride", "allow_veda"];
function repairVideoData(info) {
    return migrateVideoData(info, SIZE_PRESETS, LENGTH_PRESETS);
}
function warnVideoRecovery(invalid) {
    if (invalid.length) message(uiText(`Some saved video settings were already invalid (${invalid.join(", ")}). Defaults were restored for those fields. Review resolution, duration and continuity before running.`));
}
function saveWidgetValues(node, info) {
    // Keep positional and named restoration equivalent, including hidden fields.
    // UI-only controls must not leave null slots inside widgets_values.
    const ordered = node.comfyClass === "LongForgeVideoSettings"
        ? VIDEO_FIELDS.map(k => widget(node, k)).filter(Boolean) : node.comfyClass === 'LongForgeHQFinish'
        ? HQ_FIELDS.map(k => widget(node, k)).filter(Boolean) : node.comfyClass === 'LongForgeRefModCreate'
        ? STUDIO_FIELDS.map(k => widget(node,k)).filter(Boolean) : (node.widgets ?? []).filter(w => w.serialize !== false);
    const entries = ordered.map(w => {
        const value = w.value;
        return [w.name, value != null && typeof value === "object" ? JSON.parse(JSON.stringify(value)) : value ?? null];
    });
    info.widgets_values = entries.map(([, value]) => value);
    info.widgets_values_named = Object.fromEntries(entries);
}
function repairSamplingData(info) {
    const positional = info.widgets_values ?? [];
    const fields = positional.length === 10
        ? [...SAMPLING_FIELDS.slice(0, 6), "control_after_generate", ...SAMPLING_FIELDS.slice(6)] : SAMPLING_FIELDS;
    const saved = { ...Object.fromEntries(fields.map((key, i) => [key, positional[i]])), ...(info.widgets_values_named ?? {}) };
    let repaired = false;
    if (typeof saved.increment_seed !== "boolean") {
        saved.increment_seed = typeof saved.control_after_generate === "boolean" ? saved.control_after_generate : true;
        repaired = true;
    }
    info.widgets_values_named = Object.fromEntries(SAMPLING_FIELDS.filter(key => saved[key] !== undefined).map(key => [key, saved[key]]));
    info.widgets_values = SAMPLING_FIELDS.map(key => saved[key]);
    info.properties ??= {};
    info.properties.longforge_sampling_schema = 3;
    return repaired;
}
function linkById(id) {
    const links = app.graph?.links;
    return links?.get?.(id) ?? links?.[id];
}
function upstreamIds(node) {
    return (node?.inputs ?? []).map((input, slot) => typeof node.getInputLink === "function" ? node.getInputLink(slot) : linkById(input.link))
        .filter(Boolean).map(link => String(link.origin_id));
}
// True when this queue request executes a LongForge Render bound to the given project. `prompt` is
// the API graph about to be submitted (bypass/mute already resolved by ComfyUI); without it the
// editor graph is walked conservatively.
function runsProjectRender(project, targets, prompt = null) {
    return nodes().some(n => {
        if (n.comfyClass !== 'LongForgeRender') return false;
        const job = prompt?.[String(n.id)]?.inputs?.job;
        const bound = prompt ? Array.isArray(job) && String(job[0]) === String(project.id)
            : sourceNode(n, 'job') === project || executesNode(project, [String(n.id)], {nodes, upstream: upstreamIds});
        return bound && (prompt ? promptExecutes(n.id, targets, prompt)
            : executesNode(n, targets, {nodes, upstream: upstreamIds}));
    });
}
function sourceNode(node, inputName) {
    const index = node?.inputs?.findIndex(i => i.name === inputName) ?? -1;
    if (index < 0) return undefined;
    // Current frontends deprecate input.link; keep the old path for older releases.
    let link = typeof node.getInputLink === "function" ? node.getInputLink(index) : linkById(node.inputs[index].link);
    const visited = new Set();
    while (link) {
        const source = nodes().find(n => String(n.id) === String(link.origin_id));
        if (!source || visited.has(String(source.id))) return undefined;
        if (source.type !== 'Reroute' && source.comfyClass !== 'Reroute') return source;
        if (source.mode === 2) return undefined;
        visited.add(String(source.id));
        // A frontend reroute has exactly one input; it never selects another slot.
        link = typeof source.getInputLink === 'function' ? source.getInputLink(0)
            : linkById(source.inputs?.[0]?.link);
    }
    return undefined;
}
// Reference inputs as the executor receives them: a bypassed node forwards its matching input
// (for example a bypassed ImageScale passes its source image on), a muted node provides nothing.
function mediaSource(node, inputName) {
    const index = node?.inputs?.findIndex(i => i.name === inputName) ?? -1;
    // A muted or bypassed References node does not run, so none of its inputs reach the Render.
    if (index < 0 || node.mode === 2 || node.mode === 4) return undefined;
    return resolveSource(node, index, {
        nodeById: id => nodes().find(n => String(n.id) === String(id)),
        linkOf: (target, slot) => typeof target.getInputLink === "function" ? target.getInputLink(slot) : linkById(target.inputs?.[slot]?.link),
    });
}
// Picture size of a Media item as players show it (display rotation and EXIF applied).
const mediaSizes = new Map();
function mediaDimensions(item) {
    const key = `${item.kind}:${item.file}`;
    if (mediaSizes.has(key)) return mediaSizes.get(key);
    const parts = item.file.split('/'), filename = parts.pop();
    const query = new URLSearchParams({filename, subfolder: parts.join('/'), type: 'input'});
    const url = api.apiURL ? api.apiURL(`/view?${query}`) : `/view?${query}`;
    const promise = new Promise((resolve, reject) => {
        const picture = item.kind === 'picture', media = document.createElement(picture ? 'img' : 'video');
        const done = () => { clearTimeout(timer); if (!picture) { media.removeAttribute('src'); media.load?.(); } };
        const timer = setTimeout(() => { done(); reject(new Error('Could not read the reference size. Choose an aspect ratio instead.')); }, 15000);
        media.addEventListener(picture ? 'load' : 'loadedmetadata', () => {
            const width = media.videoWidth || media.naturalWidth, height = media.videoHeight || media.naturalHeight;
            done();
            if (width && height) resolve([width, height]); else reject(new Error('The reference has no picture size.'));
        }, {once: true});
        media.addEventListener('error', () => { done(); reject(new Error('The browser cannot read this reference. Choose an aspect ratio instead.')); }, {once: true});
        if (!picture) { media.preload = 'metadata'; media.muted = true; }
        media.src = url;
    });
    mediaSizes.set(key, promise);
    promise.catch(() => mediaSizes.delete(key));
    return promise;
}
function draftFrameGuidance(sceneIndex, sceneCount, videoNode, refs = nodes().find(n => n.comfyClass === "LongForgeReferences")) {
    if (!refs || refs.mode !== 0) return "none";
    const active = key => mediaSource(refs, key)?.mode === 0;
    const first = sceneIndex === 1 && active("first_frame");
    const last = active("last_frame") &&
        (widget(videoNode, "last_frame_usage")?.value === "EVERY SCENE" || sceneIndex === sceneCount);
    return first && last ? "both" : first ? "first" : last ? "last" : "none";
}
function draftMarkers(sceneIndex, sceneCount, pipeline, videoNode, refs = nodes().find(n => n.comfyClass === "LongForgeReferences")) {
    if (!refs || refs.mode !== 0) return [];
    if (pipeline === "FL2VA") {
        const guidance = draftFrameGuidance(sceneIndex, sceneCount, videoNode, refs);
        return guidance === "both" ? ["<Picture 1>", "<Picture 2>"] :
            guidance === "none" ? [] : ["<Picture 1>"];
    }
    const staticOn = sceneIndex === 1 || widget(videoNode, "reference_policy")?.value === "EVERY SCENE";
    const library = mediaSource(refs, "reference_bundle");
    let entries = [];
    try { entries = library?.mode === 0 ? JSON.parse(widget(library, "media_state")?.value || "[]") : []; }
    catch { /* Invalid media state will be reported by its own node on Run. */ }
    const items = (Array.isArray(entries) ? entries : []).filter(i => i && i.enabled !== false);
    const present = (prefix, n) => mediaSource(refs, `${prefix}_${n}`)?.mode === 0;
    const images = new Set(items.filter(i => i.kind === "picture").map((_, i) => i));
    const videos = new Set(items.filter(i => i.kind === "video").map((_, i) => i));
    for (let i = 0; i < 9; i++) if (present("ref_images.ref_image", i)) images.add(i);
    for (let i = 0; i < 3; i++) if (present("ref_videos.ref_video", i)) videos.add(i);
    const allowAudio = widget(refs, "use_reference_audio")?.value !== false;
    const output = [];
    // Follow scenes video (and its soundtrack) survives FIRST SCENE policy, like Follow audio.
    const followVideos = items.filter(i => i.kind === "video").filter(i => i.audio_timing === "follow").length;
    if (staticOn) for (let i = 0; i < Math.min(9, images.size); i++) output.push(`<Picture ${i+1}>`);
    for (let i = 0; i < Math.min(3, staticOn ? videos.size : followVideos); i++) output.push(`<Video ${i+1}>`);
    if (allowAudio) {
        const paired = new Set();
        items.filter(i => i.kind === "video").forEach((item,i) => {
            if ((staticOn || item.audio_timing === "follow") && (item.audio_mode ?? 'paired') === 'paired') paired.add(i);
        });
        const standalone = new Set();
        items.filter(i => (i.kind === "audio" && !["lock","bgm"].includes(i.audio_timing)) || i.kind === "video" && i.audio_mode === "standalone").forEach((item,i) => {
            if (staticOn || item.audio_timing === "follow") standalone.add(i);
        });
        if (staticOn) for (let i = 0; i < 3; i++) {
            if (videos.has(i) && present("ref_video_audios.ref_video_audio", i)) paired.add(i);
            if (present("ref_audios.ref_audio", i)) standalone.add(i);
        }
        for (let i = 0; i < paired.size + standalone.size; i++) output.push(`<Audio ${i+1}>`);
    }
    return output;
}
function refreshVisibility() {
    for (const n of nodes()) {
        if (n.comfyClass === "LongForgeProject") {
            visible(widget(n, "run_mode"), !["EXPORT FILM", "PREVIEW SELECTED", "SEAM LAB", "IMPORT VIDEO", "REPLACE SELECTED", "HQ SELECTED", "HQ SAVED FILM", "BRIDGE", "RETAKE MOMENT"].includes(widget(n, "action")?.value));
            visible(widget(n, 'export_when_done'), supportsAutoExport(widget(n, 'action')?.value, n._lfBeforeSelected?.()));
            n._lfRefreshPlan?.();
        }
        if (n.comfyClass === "LongForgeRender") {
            const project = sourceNode(n, "job");
            const action = widget(project ?? {}, "action")?.value;
            const pureExport = ["EXPORT FILM", "SEAM LAB"].includes(action);
            const autoExport = widget(project ?? {}, 'export_when_done')?.value === true &&
                supportsAutoExport(action, project?._lfBeforeSelected?.());
            const exporting = pureExport || autoExport;
            for (const name of ["export_crf", "repair_video_seams", "fade_film_edges", "encoding_speed"]) visible(widget(n, name), exporting);
            // HQ SELECTED writes its standalone MP4 with this CRF.
            if (widget(project ?? {}, "action")?.value === "HQ SELECTED") visible(widget(n, "export_crf"), true);
            visible(widget(n, "repair_audio_seams"), exporting && Boolean(n.properties?.longforge_advanced_export));
            visible(widget(n, "diagnostic_wavs"), (autoExport || widget(project ?? {}, "action")?.value === "EXPORT FILM") && Boolean(n.properties?.longforge_advanced_export));
            visible(widget(n, "seam_request"), false);
            visible(widget(n, "advanced_export_audio"), exporting);
            if (widget(n, "advanced_export_audio")) widget(n, "advanced_export_audio").label =
                uiText(n.properties?.longforge_advanced_export ? "Hide advanced audio export" : "Advanced audio export");
            visible(widget(n, "preview_new_scene"), !pureExport && widget(project ?? {}, "action")?.value !== "PREVIEW SELECTED");
        }
        if (n.comfyClass === "LongForgeVideoSettings") {
            const ref = widget(n, "pipeline")?.value === "REF2VA";
            visible(widget(n, "ref_image_size"), ref);
            visible(widget(n, "reference_policy"), ref);
            visible(widget(n, "last_frame_usage"), !ref);
            n._lfRefreshSettings?.();
        }
        if (n.comfyClass === "LongForgeHQFinish") {
            n._lfOptionsRefresh?.();
        }
        if (n.comfyClass === "LongForgeH3NativeCache") {
            const method = widget(n, "cache_method")?.value ?? "OUTPUT";
            const custom = method === "OUTPUT" && widget(n, "profile")?.value === "CUSTOM";
            visible(widget(n, "profile"), method === "OUTPUT");
            for (const name of CACHE_CUSTOM_FIELDS) visible(widget(n, name), custom);
            for (const name of BLOCK_FIELDS)
                visible(widget(n, name), method === "BLOCK");
        }
        if (n.comfyClass === "LongForgeReferences") {
            const consumers = nodes().filter(other => other.comfyClass === "LongForgeRender" && sourceNode(other, "media") === n);
            const ref = !consumers.length || consumers.some(other => widget(sourceNode(other, "video_settings") ?? {}, "pipeline")?.value === "REF2VA");
            visible(widget(n, "reference_aliases_toggle"), ref);
            visible(widget(n, "use_reference_audio"), ref);
            visible(widget(n, "aliases"), ref && Boolean(n._lfAliasesOpen));
        }
    }
    for (const n of nodes()) { localizeNode(n); fitControls(n); }
    setTimeout(() => { for (const n of nodes()) fitControls(n); dirty(); }, 0);
    dirty();
}
function setupAliases(node) {
    const raw = widget(node, "aliases");
    if (!raw) return;
    raw.label = uiText("Reference names");
    const aliasField = raw.element ?? raw.inputEl;
    if (aliasField) aliasField.placeholder = uiText("Optional: hero=image1\nIn a scene: {hero} walks along the shore.\nWithout aliases: <Picture 1>, <Video 1>, <Audio 1>.");
    const toggle = node.addWidget("button", "reference_aliases_toggle", null, () => {
        node._lfAliasesOpen = !node._lfAliasesOpen;
        node.properties ??= {};
        node.properties.longforge_aliases_open = node._lfAliasesOpen;
        updateLabel(); refreshVisibility();
        if (node.computeSize && node.setSize) node.setSize([node.size[0], node.computeSize()[1]]);
    }, { serialize: false });
    toggle.serialize = false;
    function updateLabel() { toggle.label = uiText(node._lfAliasesOpen ? "Hide reference names" : "Reference names · optional"); }
    node._lfRestoreAliases = () => {
        const used = String(raw.value ?? "").split("\n").some(line => line.trim() && !line.trim().startsWith("#"));
        node._lfAliasesOpen = node.properties?.longforge_aliases_open ?? used;
        updateLabel();
    };
    node._lfRestoreAliases(); visible(raw, Boolean(node._lfAliasesOpen));
}
const SIZE_PRESETS = {
    "Custom": null,
    "Landscape · 736 × 416": [736,416], "Portrait · 416 × 736": [416,736],
    "Landscape · 1056 × 608": [1056,608], "Portrait · 608 × 1056": [608,1056],
    "Landscape · 1344 × 768": [1344,768], "Portrait · 768 × 1344": [768,1344],
    "Landscape · 1920 × 1088": [1920,1088], "Portrait · 1088 × 1920": [1088,1920],
    "Square · 1024 × 1024": [1024,1024], "4:3 · 1024 × 768": [1024,768], "3:4 · 768 × 1024": [768,1024],
};
const LENGTH_PRESETS = Object.fromEntries([["Custom frames", null], ...[73,124,158,243,362].map(f => [`${(f/24).toFixed(2)} s · ${f}F`, f])]);
function setupVideoSettings(node) {
    // Optional inputs may be appended by the frontend; use one stable field order.
    node.widgets.sort((a, b) => {
        const index = w => VIDEO_FIELDS.includes(w.name) ? VIDEO_FIELDS.indexOf(w.name) : VIDEO_FIELDS.length;
        return index(a) - index(b);
    });
    const advanced = node.addWidget("button", "advanced_audio", null, () => {
        node.properties ??= {};
        node.properties.longforge_advanced_audio = !node.properties.longforge_advanced_audio;
        refresh(); dirty();
        if (node.computeSize && node.setSize) node.setSize([node.size[0], node.computeSize()[1]]);
    }, {serialize: false});
    advanced.serialize = false;
    const add = (name, values, callback) => {
        const w = node.addWidget("combo", name, values[0], callback, {values, serialize:false});
        w.serialize = false; return w;
    };
    const linked = key => node.inputs?.some(i => i.name === key && i.link != null);
    const size = add("Resolution", ["Megapixels", ...Object.keys(SIZE_PRESETS)], value => {
        const pair = SIZE_PRESETS[value];
        if (pair && !linked("width") && !linked("height")) {
            widget(node,"width").value = pair[0]; widget(node,"height").value = pair[1];
        }
        remember("resolution", value);
        if (value === 'Megapixels') syncMP();
        refresh(false); dirty();
    });
    const mp = node.addWidget('number','Target megapixels',.25,applyMP,{min:.01,max:16,step:.01,precision:3,serialize:false});
    mp.serialize=false;
    const aspect=add('Aspect ratio',[...Object.keys(ASPECTS),FROM_REFERENCE],applyMP);
    function syncMP() {
        const width=Number(widget(node,'width')?.value),height=Number(widget(node,'height')?.value);
        const saved=node.properties?.longforge_video_controls||{};
        if (saved.mp_width===width&&saved.mp_height===height&&Number.isFinite(saved.megapixels)&&(ASPECTS[saved.aspect_ratio]||saved.aspect_ratio===FROM_REFERENCE)) {
            mp.value=saved.megapixels;aspect.value=saved.aspect_ratio;
        } else {
            mp.value=width*height/MP_PIXELS;aspect.value=nearestAspect(width,height);
        }
    }
    // Aspect ratio · From reference: the exact proportions of the first enabled video (else image)
    // in the Media Loader connected through References to this node's Render.
    let referenceSerial = 0;
    function referenceLoader() {
        const renderer = nodes().find(n => n.comfyClass === 'LongForgeRender' && sourceNode(n, 'video_settings') === node);
        const refs = renderer ? sourceNode(renderer, 'media') : null;
        const loader = refs ? mediaSource(refs, 'reference_bundle') : null;
        return loader?.comfyClass === 'LongForgeMediaLoader' && loader.mode === 0 ? loader : null;
    }
    const savedScenes = () => {
        const renderer = nodes().find(n => n.comfyClass === 'LongForgeRender' && sourceNode(n, 'video_settings') === node);
        return Number(sourceNode(renderer ?? {}, 'job')?._lfSavedScenes?.() || 0);
    };
    async function applyReference(explicit) {
        const serial = ++referenceSerial, megapixels = Number(mp.value);
        try {
            const loader = referenceLoader();
            if (!loader) throw new Error('From reference needs LongForge Media Loader → References → Render connected to this node.');
            const item = sizingReference(widget(loader, 'media_state')?.value);
            if (!item) throw new Error('From reference: add an enabled video or image to the Media Loader first.');
            const [sourceWidth, sourceHeight] = await mediaDimensions(item);
            if (serial !== referenceSerial || aspect.value !== FROM_REFERENCE || size.value !== 'Megapixels' || linked('width') || linked('height')) return;
            const [width, height] = megapixelSizeForRatio(megapixels, sourceWidth / sourceHeight);
            const w = widget(node, 'width'), h = widget(node, 'height'), changed = w.value !== width || h.value !== height;
            const name = item.file.split('/').pop();
            if (changed && !explicit && savedScenes() > 0) {
                message(uiText(`Resolution kept at ${w.value}×${h.value}: this film already has saved scenes. Reselect From reference to apply ${width}×${height} for ${name}.`));
                return;
            }
            w.value = width; h.value = height;
            remember('resolution','Megapixels');remember('megapixels',megapixels);remember('aspect_ratio',FROM_REFERENCE);
            remember('mp_width',width);remember('mp_height',height);remember('reference_file',item.file);
            if (changed) message(uiText(`Resolution ${width}×${height} (${megapixels} MP) in the proportions of ${name}, ${sourceWidth}×${sourceHeight}.` +
                (savedScenes() > 0 ? ' Saved scenes keep their size: remake Scene 1 at the new size, or change it back before GENERATE NEXT.' : '')));
        } catch (error) {
            if (serial !== referenceSerial) return;
            if (explicit) {
                message(uiText(error.message));
                aspect.value = nearestAspect(Number(widget(node,'width')?.value) || 1, Number(widget(node,'height')?.value) || 1);
                remember('aspect_ratio', aspect.value);
            }
        }
        refresh(false); dirty();
    }
    node._lfReferenceMediaChanged = loader => {
        if (size.value === 'Megapixels' && aspect.value === FROM_REFERENCE && referenceLoader() === loader) applyReference(false);
    };
    function applyMP() {
        if (linked('width')||linked('height')) { syncMP(); return; }
        if (aspect.value === FROM_REFERENCE) { applyReference(true); return; }
        try {
            const [width,height]=megapixelSize(Number(mp.value),aspect.value);
            widget(node,'width').value=width;widget(node,'height').value=height;
            remember('resolution','Megapixels');remember('megapixels',Number(mp.value));remember('aspect_ratio',aspect.value);
            remember('mp_width',width);remember('mp_height',height);
        } catch(error) { message(uiText(error.message));syncMP(); }
        refresh(false);dirty();
    }
    const historyChoices = {"Off": 0, "1.00 s · 24F": 24, "2.00 s · 48F": 48, "4.00 s · 96F": 96, "Custom frames": null};
    const history = add("Audio history", Object.keys(historyChoices), value => {
        if (historyChoices[value] != null && !linked("audio_history_frames")) widget(node, "audio_history_frames").value = historyChoices[value];
        node.properties ??= {};
        node.properties.longforge_video_controls ??= {};
        node.properties.longforge_video_controls.audio_history = value;
        refresh(false); dirty();
    });
    const length = add("Scene duration", Object.keys(LENGTH_PRESETS), value => {
        if (LENGTH_PRESETS[value] && !linked("frames")) widget(node,"frames").value = LENGTH_PRESETS[value];
        remember("duration", value);
        refresh(false); dirty();
    });
    const durationHint=el('div','lf-panel lf-duration-hint');
    const durationWidget=node.addDOMWidget('duration_hint','div',durationHint,{serialize:false,getMinHeight:()=>100,getMaxHeight:()=>140});durationWidget.serialize=false;
    function remember(key, value) {
        node.properties ??= {};
        node.properties.longforge_video_controls ??= {};
        node.properties.longforge_video_controls[key] = value;
    }
    // Save hooks omit these controls from both serialized value representations.
    for (const [helper, before] of [[size, "width"], [mp,"width"], [aspect,"width"], [length, "frames"], [advanced, "audio_history_frames"], [history, "audio_history_frames"]]) {
        if (!widget(node, before) || node.widgets.indexOf(helper) < 0) continue;
        node.widgets.splice(node.widgets.indexOf(helper), 1);
        node.widgets.splice(node.widgets.indexOf(widget(node, before)), 0, helper);
    }
    function refresh(infer=true) {
        const w = widget(node,"width"), h = widget(node,"height"), f = widget(node,"frames");
        if (!w || !h || !f) return;
        if (infer) {
            const choices = node.properties?.longforge_video_controls ?? {};
            size.value = choices.resolution === 'Megapixels' ? 'Megapixels' : choices.resolution === "Custom" ? "Custom"
                : Object.keys(SIZE_PRESETS).find(k => SIZE_PRESETS[k]?.[0] === w.value && SIZE_PRESETS[k]?.[1] === h.value) ?? "Custom";
            length.value = choices.duration === "Custom frames" ? "Custom frames"
                : Object.keys(LENGTH_PRESETS).find(k => LENGTH_PRESETS[k] === f.value) ?? "Custom frames";
        }
        const ah = widget(node, "audio_history_frames");
        const overlap = widget(node, "overlap_frames");
        const continuityMode = widget(node, "continuity_mode")?.value ?? "MANUAL";
        const lastFrame = widget(node, "continuation_method")?.value === "LAST FRAME";
        const jobs = nodes().filter(renderer => renderer.comfyClass === 'LongForgeRender' &&
            sourceNode(renderer, 'video_settings') === node).map(renderer => sourceNode(renderer, 'job'));
        const actions = jobs.map(job => widget(job, 'action')?.value);
        const bridgeActive = actions.includes('BRIDGE');
        if (infer) {
            const choices = node.properties?.longforge_video_controls ?? {};
            history.value = choices.audio_history === "Custom frames" ? "Custom frames"
                : Object.keys(historyChoices).find(k => historyChoices[k] === ah?.value) ?? (ah?.value ? "Custom frames" : "Off");
        }
        if (infer) syncMP();
        size.disabled = linked("width") || linked("height"); length.disabled = linked("frames");
        mp.disabled=aspect.disabled=size.disabled;
        visible(mp,size.value==='Megapixels');visible(aspect,size.value==='Megapixels');
        history.disabled = linked("audio_history_frames");
        size.label = uiText(size.disabled ? "Resolution · connected inputs" : "Resolution");
        length.label = uiText(length.disabled ? "Scene duration · connected frames" : "Scene duration");
        history.label = uiText("Extra audio history");
        if (overlap) {
            overlap.disabled = (!bridgeActive && continuityMode !== "MANUAL") || linked("overlap_frames");
            overlap.label = uiText(bridgeActive ? 'Bridge left overlap · frames' : continuityMode === "MANUAL"
                ? (linked("overlap_frames") ? "Overlap · connected input" : "Overlap · frames")
                : `Overlap · selected by ${continuityMode}`);
            if (lastFrame && !bridgeActive) overlap.label = uiText(continuityMode === "MANUAL" ? "Hidden audio context · frames" : `Hidden context · ${continuityMode}`);
        }
        visible(w, size.value === "Custom" && !linked("width")); visible(h, size.value === "Custom" && !linked("height"));
        const secondsMode=widget(node,"duration_mode")?.value==="NEW SECONDS";
        visible(length,!secondsMode);visible(f,!secondsMode&&length.value==="Custom frames"&&!linked("frames"));
        visible(widget(node,"new_seconds"),secondsMode);
        const context=Number(overlap?.value||22),frames=Number(f.value),seconds=Number(widget(node,'new_seconds')?.value||5);
        const initial=secondsMode?5+Math.max(0,Math.floor((seconds*24-5)/17+.5))*17:frames;
        const added=secondsMode?Math.max(1,Math.floor(seconds*24/17+.5))*17:frames-context;
        durationHint.textContent=uiText(bridgeActive
            ? `Bridge: one new connecting scene. Requested visible duration ≈ ${(added/24).toFixed(2)} s; the final duration may round slightly. Both video ends are protected. Left overlap: ${context}F; the right overlap comes from the saved right scene.`
            : continuityMode==='MANUAL'
            ? `First scene: ${(initial/24).toFixed(2)} s. Continuation: ${(added/24).toFixed(2)} s new + ${(context/24).toFixed(2)} s hidden context. H3 grid: 5 + 17k.`
            : `First scene: ${(initial/24).toFixed(2)} s. ${secondsMode?`New part ≈ ${(added/24).toFixed(2)} s; context added automatically.`:'New visible duration depends on the selected overlap.'} H3 grid: 5 + 17k.`);
        durationHint.textContent += `\n${w.value} × ${h.value} · ${(w.value*h.value/MP_PIXELS).toFixed(3)} MP (1 MP = 1024² px)`;
        const mode = widget(node, "audio_continuity")?.value ?? "HARD";
        const geiru = widget(node, "geiru_drop");
        const seamSupported = (widget(node, "continuation_method")?.value ?? "PROTECTED") === "PROTECTED" &&
            (!jobs.length || jobs.some((job, index) => {
                const action = actions[index];
                if (!action || action === 'GENERATE NEXT' || action === 'REGENERATE LAST') return true;
                return ['REGENERATE SELECTED', 'VARY SELECTED'].includes(action) && !Number(widget(job, 'before_scene')?.value);
            }));
        visible(geiru, seamSupported);
        visible(widget(node, "sound_release"), seamSupported && mode === "HARD" && (geiru?.value === true || linked("geiru_drop")));
        if (seamSupported && geiru?.value === true) {
            durationHint.textContent += "\n" + uiText("Geiru Drop shortens the preceding scene by 17 frames at the join.");
        }
        const showAdvanced = Boolean(node.properties?.longforge_advanced_audio);
        advanced.label = uiText(showAdvanced ? "Hide advanced audio" : "Advanced audio");
        visible(advanced, mode !== "OFF");
        visible(history, !bridgeActive && showAdvanced && mode !== "OFF");
        visible(ah, !bridgeActive && showAdvanced && mode !== "OFF" && history.value === "Custom frames" && !linked("audio_history_frames"));
        visible(widget(node, "audio_soft_steps"), showAdvanced && mode === "SOFT");
        const softWidth = widget(node, "audio_soft_steps");
        const shortSoft = mode === "SOFT" && Number(softWidth?.value) === 8 && continuityMode === "MANUAL" &&
            Number(overlap?.value) === 5 && !linked("overlap_frames") && !linked("audio_soft_steps");
        advanced.label = uiText(shortSoft ? "SOFT 200 ms · use 22F" : (showAdvanced ? "Hide advanced audio" : "Advanced audio"));
        if (softWidth) softWidth.label = uiText(shortSoft ? "SOFT · use 22F" : "Soft audio · latent tokens");
        fitControls(node);
        for (const projectNode of nodes()) projectNode._lfUpdateFrameCut?.();
        setTimeout(() => fitControls(node), 0);
    }
    node._lfRefreshSettings = refresh;
    for (const key of ["width","height","frames","continuity_mode","audio_continuity","overlap_frames","audio_soft_steps","duration_mode","new_seconds","continuation_method","geiru_drop"]) wrap(widget(node,key), () => refresh(true));
    refresh();
}


function setupRefmodStudio(node) {
    if(node._lfStudioRefresh)return;
    const operation=widget(node,'operation');
    if(operation){node.widgets.splice(node.widgets.indexOf(operation),1);node.widgets.splice(1,0,operation);}
    const description=widget(node,'description');
    if(description?.options){description.options.getMinHeight=()=>90;description.options.getMaxHeight=()=>140;}
    function refresh() {
        const action=widget(node,'operation')?.value||'CREATE';
        const kind=widget(node,'kind')?.value||'IMAGES';
        const visual=kind!=='AUDIO',audio=kind==='AUDIO'||kind==='MIXED';
        const compressed=visual&&widget(node,'mode')?.value==='COMPRESSED';
        const create=new Set(['name','kind','mode','max_total_tokens','description','subfolder','overwrite','save_layout','concept_type','preset']);
        if(visual)for(const key of ['max_edge','resize_basis','layout','multiplier'])create.add(key);
        if(kind==='VIDEO'||kind==='MIXED'){create.add('max_frames');if(compressed)create.add('motion_only');}
        if(audio)create.add('max_seconds');
        if(compressed)for(const key of ['pool_size','pool_width','latent_frames','refinement_steps'])create.add(key);
        if(node.inputs?.some(i=>['mask','mask_list'].includes(i.name)&&i.link!=null))create.add('background_retention');
        create.add('budget_policy');
        const selected=action==='CREATE'?create:action==='REPACK'?new Set(['name','subfolder','overwrite','save_layout']):
            action==='INSPECT'?new Set(['preview',...(widget(node,'preview')?.value!=='off'?['preview_index','visual_preview']:[]),
                ...(widget(node,'preview')?.value==='compare_strength'?['preview_strength']:[])]):
            action==='CURVE GRAPH'?new Set(['name','save_curve_preset']):new Set();
        selected.add('enabled');selected.add('operation');
        if(!node.inputs?.some(i=>i.name==='selected_refmods'&&i.link!=null)&&['FIX CONFIG','CURVE GRAPH'].includes(action))selected.add('advanced_settings');
        for(const w of node.widgets||[])if(w.serialize!==false)visible(w,selected.has(w.name));
        if(node.computeSize&&node.setSize)node.setSize([node.size[0],Math.max(360,node.computeSize()[1])]);
        dirty();
    }
    node._lfStudioRefresh=refresh;
    for(const key of ['operation','kind','mode','preview'])wrap(widget(node,key),refresh);
    refresh();
}

function applyRunSettings(settings, projectNode) {
    if (!settings || typeof settings !== "object") return false;
    const renderer = nodes().find(n => n.comfyClass === "LongForgeRender" && sourceNode(n, "job") === projectNode);
    const videoNode = renderer ? sourceNode(renderer, "video_settings") : null;
    const sampNode = renderer ? sourceNode(renderer, "sampling") : null;
    const hqNode = renderer ? sourceNode(renderer, "hq_settings") : null;
    const refmodNode = renderer ? sourceNode(renderer, 'refmods') : null;
    let applied = false;
    if (refmodNode && settings.refmods) {
        for (const key of REFMOD_FIELDS) {
            const w = widget(refmodNode,key);
            if (w && settings.refmods[key] !== undefined) {w.value=settings.refmods[key];applied=true;}
        }
        refmodNode._lfRestoreRefmods?.();
    }
    if (videoNode && settings.video) {
        const restored = {widgets_values_named: settings.video};
        repairVideoData(restored);
        const video = restored.widgets_values_named;
        for (const key of VIDEO_FIELDS) {
            const w = widget(videoNode, key);
            if (w && video[key] !== undefined && validVideoValue(key, video[key])) {
                w.value = video[key];
                applied = true;
            }
        }
        videoNode._lfRefreshSettings?.();
    }
    if (sampNode && settings.sampling) {
        for (const key of SAMPLING_FIELDS) {
            const w = widget(sampNode, key);
            if (!w || settings.sampling[key] === undefined) continue;
            w.value = settings.sampling[key];
            applied = true;
        }
    }
    if (hqNode && settings.hq) {
        for (const key of HQ_FIELDS) {
            const w = widget(hqNode, key);
            if (!w || settings.hq[key] === undefined) continue;
            w.value = settings.hq[key];
            applied = true;
        }
    }
    refreshVisibility();
    dirty();
    return applied;
}

function setupEditor(node) {
    const raw = widget(node, "scene_data");
    visible(widget(node, "run_stamp"), false);
    node._lfFlush = () => {
        raw.value = JSON.stringify(scenes.length ? scenes : [emptyScene()]);
        raw.callback?.(raw.value);
        writeBefores();
        if (widget(node, "action")?.value === "BRIDGE") node._lfBridgePanel?.flush();
        const stamp = widget(node, "run_stamp");
        if (stamp) stamp.value = Date.now() % 2147483647;
        node.setDirtyCanvas?.(true, true);
    };
    visible(raw, false);
    visible(widget(node, "selected_scene"), false);
    // 7.7 Before N: cards in front of Scene 1 (Before 1 is right before Scene 1).
    const beforeRaw = widget(node, "before_data"), beforeNumber = widget(node, "before_scene");
    visible(beforeRaw, false); visible(beforeNumber, false);
    visible(widget(node, "retake_data"), false);
    visible(widget(node, "bridge_data"), false);
    const writeBefores = () => {
        if (beforeRaw) { beforeRaw.value = JSON.stringify(befores); beforeRaw.callback?.(beforeRaw.value); }
        if (beforeNumber) { beforeNumber.value = beforeSel; beforeNumber.callback?.(beforeNumber.value); }
    };
    const box = document.createElement("div");
    box.className = "lf-panel lf-project";
    for (const event of ["pointerdown", "keydown", "wheel"]) box.addEventListener(event, e => e.stopPropagation());

    const row = () => { const r = document.createElement("div"); r.style.cssText = "display:flex;gap:6px;align-items:center;"; box.append(r); return r; };
    const button = (parent, label, callback) => {
        const b = document.createElement("button"); b.textContent = uiText(label); b.type = "button";
        b.className = "lf-button";
        b.onclick = callback; parent.append(b); return b;
    };
    const projects = row(); projects.className = "lf-toolbar";
    const heading = el("div", "lf-brand");
    heading.append(el("strong", "", "Scene studio"), el("span", "", "Write · Generate · Review")); projects.append(heading);
    const info = document.createElement("div"); info.style.cssText = "display:none;line-height:18px;color:#a9d4b6;";
    info.hidden = true; info.className = "lf-project-info"; info.setAttribute("aria-live", "polite");
    let selected = 0, cursor = 0, scenes = [], requestSerial = 0, editorRevision = 0, savedHead = null, seamLab = null;
    let befores = [], beforeCursor = 0, beforeSel = 0, beforeSeconds = 0, beforeThumbs = new Map(), beforeThumbSerial = 0;
    const card = () => beforeSel ? befores[beforeSel - 1] : scenes[selected];
    const beforeName = k => `Before ${k}`;
    const savedSelection = () => beforeSel ? beforeSel <= beforeCursor : selected < cursor;
    node._lfBeforeSelected = () => beforeSel > 0;
    node._lfBeforeSel = () => beforeSel;
    node._lfBeforeCursor = () => beforeCursor;
    node._lfSavedScenes = () => cursor;
    node._lfRefreshBeforeSeconds = () => node._lfSyncHead?.();
    async function loadBeforeThumbnails(head) {
        const serial = ++beforeThumbSerial; beforeThumbs = new Map();
        if (!head?.before?.cursor) return;
        try {
            const params = new URLSearchParams({name: name(), revision: head.revision});
            const response = await api.fetchApi(`/longforge_unified/before_thumbnails?${params}`);
            const data = await response.json();
            if (!response.ok || serial !== beforeThumbSerial || head.revision !== savedHead?.revision) return;
            beforeThumbs = new Map((data.scenes || []).filter(r => r.image).map(r => [r.before, r]));
            renderSceneList();
        } catch { /* decorative */ }
    }
    let clearingScenes = false;
    const sceneThumbnails = createSceneThumbnails({
        fetchPage: async ({project, revision, start, limit}, signal) => {
            const params = new URLSearchParams({name:project, revision, start:String(start), limit:String(limit)});
            const response = await api.fetchApi(`/longforge_unified/scene_thumbnails?${params}`, {signal});
            const data = await response.json();
            if (!response.ok) throw new Error(data.error || 'Cannot load scene miniatures');
            return data;
        },
        changed: () => renderSceneList(),
        stale: () => node._lfSyncHead?.(),
    });
    const emptyScene = () => ({ name: "Scene 1", prompt: "" });
    // Imported cards describe saved source footage, not generation prompts.
    // Without that source take (New film, or the film cleared from Scene 1)
    // they become editable drafts; other cards are kept unchanged.
    const releaseImportedCards = () => {
        scenes = scenes.map((scene, index) => scene?.imported === true
            ? { ...scene, name: `Scene ${index + 1}`, prompt: "", imported: false } : scene);
    };
    const name = () => String(widget(node, "project_name")?.value ?? "");
    const commit = () => { editorRevision++; raw.value = JSON.stringify(scenes); raw.callback?.(raw.value); writeBefores(); const stamp = widget(node, "run_stamp"); if (stamp) stamp.value = Date.now() % 2147483647; dirty(); };
    // Server operations refer to the project/draft visible when they started.
    // A late response must not replace another project or a newly edited draft.
    // storyEpoch changes when the card list is replaced as a whole (workflow load, Open project,
    // restore, Delete film/all). Edits, + Scene and selection keep it. storyLoadedAt is the head
    // revision the list was last loaded from. storyRequests counts Restore/Recover requests in
    // flight; storyMismatch blocks generation when a restored chain could not be merged.
    let storyEpoch = 0, storyLoadedAt = null, storyRequests = 0, storyMismatch = "";
    // A list loaded from disk or reset to empty matches the saved film again; a programmatic
    // scene_data replacement (_lfRestore) does not prove that, so it keeps a pending block.
    const replaceStory = (revision = null, aligned = true) => { storyEpoch++; storyLoadedAt = revision; if (aligned) storyMismatch = ""; };
    const historyView = () => ({ name: name(), revision: editorRevision, serial: requestSerial, selected, before: beforeSel,
        epoch: storyEpoch, head: savedHead?.revision ?? null });
    const sameHistoryView = view => view.name === name() && view.revision === editorRevision &&
        view.serial === requestSerial && view.selected === selected && view.before === beforeSel;
    // A Restore/Recover response that arrives after the user edited cards: the same card list
    // (no reload or other restore meanwhile) and the same film on disk can take the restored
    // saved prefix with the user's later cards kept, exactly as an immediate response would.
    const lateMergeAllowed = (view, result) => view.name === name() && view.epoch === storyEpoch &&
        [view.head, result?.head?.revision ?? null].includes(savedHead?.revision ?? null);
    // Otherwise the cursor on disk no longer matches the cards: block generation until Open project.
    node._lfStoryBlocked = () => storyRequests > 0 ? uiText("Wait until the saved chain is restored, then Run again.") : storyMismatch;
    const markStoryMismatch = text => { storyMismatch = uiText(text); message(storyMismatch); node._lfSyncHead?.(); };
    // A request that failed without an answer may still have changed the film on disk.
    async function checkUnansweredStoryRequest(view, text) {
        try {
            const response = await api.fetchApi(`/longforge_unified/project?name=${encodeURIComponent(view.name)}`);
            const data = await response.json();
            if (response.ok && (data.head?.revision ?? null) === view.head) return;
        } catch { /* unknown: stay safe */ }
        if (view.name === name() && view.epoch === storyEpoch) markStoryMismatch(text);
    }
    const acceptHistoryResponse = view => {
        if (sameHistoryView(view)) return true;
        // The disk operation may have finished for this same project. Refresh
        // its head without replacing prompts edited during the request.
        if (view.name === name()) node._lfSyncHead?.();
        message(uiText(`The saved-project operation finished for "${view.name}". The editor changed meanwhile; its current draft was preserved.`));
        return false;
    };
    function setHead(head, beforeStatus = null) {
        savedHead = head; cursor = head?.cursor ?? 0;
        beforeCursor = head?.before?.cursor ?? 0;
        if (beforeStatus && Number.isFinite(beforeStatus.seconds)) beforeSeconds = beforeStatus.seconds;
        if (!beforeCursor) beforeSeconds = 0;
        if (beforeSel > befores.length) beforeSel = befores.length;
        sceneThumbnails.setHead(name(), head);
        loadBeforeThumbnails(head);
        info.hidden = !head; newFilm.hidden = false;
        info.style.display = head ? "" : "none"; newFilm.style.display = "";
        const film = head ? (head.end_frame-(head.source_padding_frames||0)) / 24 : 0;
        info.textContent = uiText(head ? `Saved ${cursor} scenes` + (beforeCursor ? ` + ${beforeCursor} Before` : "") +
            ` · film ${(film + (beforeCursor ? beforeSeconds : 0)).toFixed(2)} s` : "");
        seamLab?.updateHead();
    }
    let openSerial = 0;
    async function readProject() {
        if (scenes.some(s => (s.prompt || "").trim()) && !window.confirm(uiText(`Load saved project "${name()}" and replace the editor draft?`))) return;
        const requestedName = name(), serial = ++requestSerial, revision = editorRevision, opening = ++openSerial;
        openProject.disabled = true; openProject.textContent = uiText("Opening…");
        try {
            const response = await api.fetchApi(`/longforge_unified/project?name=${encodeURIComponent(requestedName)}`);
            const result = await response.json(); if (!response.ok) throw new Error(result.error ?? response.status);
            if (requestedName !== name() || serial !== requestSerial || revision !== editorRevision) return;
            if (!result.head) {
                setHead(null); render();
                recoverBtn.hidden = !(result.recoverable ?? result.legacy);
                message(uiText(result.broken ? result.broken
                    : result.legacy ? "Saved scenes were found without an active film. Click Recover project, or choose one in Saved chains."
                    : `Saved project "${requestedName}" was not found. Your draft is unchanged. To start a new film: GENERATE NEXT → Run.`));
                return;
            }
            if (!Array.isArray(result.story) || result.story.length < result.head.cursor ||
                result.story.some(scene => !scene || typeof scene.prompt !== "string")) {
                throw new Error("Could not read the saved scene list. Your draft is unchanged.");
            }
            recoverBtn.hidden = !(result.can_recover ?? result.recoverable);
            befores = Array.isArray(result.before?.story) ? result.before.story : (result.head.before?.story ?? []);
            beforeSel = 0;
            setHead(result.head, result.before);
            replaceStory(result.head.revision);
            scenes = result.story; commit();
            selected = Math.min(cursor, Math.max(0, scenes.length - 1));
            applyRunSettings(result.settings, node);
            render();
            if (result.before?.broken) message(uiText(`Before scenes: ${result.before.broken}`));
            else message(uiText(result.broken ? `Project loaded, but ${result.broken}`
                : `Project loaded · ${result.head.cursor} saved scene(s)` + (beforeCursor ? ` + ${beforeCursor} Before` : "") + (result.settings ? " · video/sampling restored" : "")));
            noticeSavedContinuation(requestedName, serial);
        } catch (error) {
            if (requestedName === name() && serial === requestSerial && revision === editorRevision) message(uiText(String(error)));
        } finally {
            // Other history requests may supersede this result; the button still recovers.
            if (opening === openSerial) { openProject.disabled = false; openProject.textContent = uiText("Open project"); }
        }
    }
    // A scene saved just before a stop (head not yet moved) is offered, never adopted silently.
    async function noticeSavedContinuation(requestedName, serial) {
        try {
            const response = await api.fetchApi(`/longforge_unified/chains?name=${encodeURIComponent(requestedName)}`);
            const data = await response.json();
            if (!response.ok || requestedName !== name() || serial !== requestSerial) return;
            const longer = (data.chains || []).filter(c => c.extends_active).sort((a, b) => b.scenes - a.scenes)[0];
            if (longer) message(uiText(`A saved continuation with ${longer.scenes} scene(s) is not part of the active film (for example after an interrupted run). Open Saved chains to restore it without generating.`));
        } catch { /* optional hint */ }
    }
    const openProject = button(projects, "Open project", () => readProject());
    const runReport = setupRunReport({api,project:name});
    button(projects,'Run report',()=>runReport.open());
    openProject.title = uiText("Load saved scenes for project_name. You do not need this button to start your first film.");
    // Saved scenes become editor rows; later editor drafts are kept when they exist.
    // Restore and Recover share this: a response that arrives after the user edited cards is
    // merged the same way (the edited cards stay after the saved prefix, the selection follows
    // its card); if the card list was replaced meanwhile, generation waits for Open project.
    function applyRestoredStory(result, view) {
        const late = !sameHistoryView(view);
        if (late && !lateMergeAllowed(view, result)) {
            if (view.name === name() && (storyLoadedAt === null || storyLoadedAt !== (result.head?.revision ?? null)))
                markStoryMismatch("The saved film was restored on disk while this editor was reloaded or replaced. Its cards no longer match the saved scenes: click Open project before generating. Nothing was generated or deleted.");
            else if (view.name === name()) node._lfSyncHead?.();
            return null;
        }
        const merged = restoreMerge(result, scenes);
        const kept = late && !beforeSel ? merged.map(selected) : -1;
        requestSerial++; replaceStory(result.head?.revision ?? null);
        recoverBtn.hidden = !(result.can_recover ?? result.recoverable);
        // Recover may bring back a Before branch that the editor never loaded.
        // Fill missing positions, keeping local prompts and pending cards intact.
        if (result.head?.before?.cursor > befores.length) {
            const saved = restoredBefores(result);
            befores = [...befores, ...saved.slice(befores.length, result.head.before.cursor)];
        }
        setHead(result.head, result.before); scenes = merged.scenes; commit();
        selected = kept >= 0 ? kept : Math.max(0, Math.min((result.head?.cursor || 1) - 1, scenes.length - 1));
        return {late};
    }
    const recoverBtn = button(projects, "Recover project", async () => {
        if (historyBusy()) { message(uiText("Wait for this project's render to finish.")); return; }
        if (!window.confirm(uiText(`Rebuild the active film of "${name()}" from its last valid head, or from the longest verified saved chain? No scene is generated or deleted.`))) return;
        const view = historyView();
        let answered = false;
        storyRequests++;
        try {
            const response = await api.fetchApi("/longforge_unified/adopt_rc1", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({name: view.name})});
            const result = await response.json(); answered = true;
            if (!response.ok) throw new Error(result.error ?? response.status);
            if (view.name !== name()) return;
            const applied = applyRestoredStory(result, view);
            if (!applied) return;
            render();
            message(uiText((result.head?.review_before ? "Check the Before scenes in Saved chains. " : "") + `Project recovered · ${result.head?.cursor ?? 0} saved scene(s). Other versions remain in Saved chains.` +
                (applied.late ? " Cards edited meanwhile were kept after the saved scenes." : "")));
        } catch (error) {
            message(uiText(String(error)));
            if (!answered) await checkUnansweredStoryRequest(view, "Recover project did not answer, and the film on disk may have changed. Click Open project before generating.");
        } finally { storyRequests--; }
    });
    recoverBtn.hidden = true;
    recoverBtn.title = uiText("Verify saved scene checksums and recover a missing or damaged film pointer. Saved scene files are not changed.");
    const chainsBtn = button(projects, "Saved chains", () => openChains());
    chainsBtn.title = uiText("List film versions saved on disk (older chains after regeneration, reset or interruption) and restore one without generating. Before scene versions of the current Scene 1 are listed separately");
    const checkDialog = setupProjectCheck({projects, button, name, busy: () => historyBusy(), message});
    const reviewedAction = (view, action) => reviewChange(view, action,
        () => sameHistoryView(view) && view.head === (savedHead?.revision ?? null) && !historyBusy(), message);
    const gcBtn = button(projects, "Clean unused", async () => {
        if (historyBusy()) { message(uiText("Wait for this project's render to finish before cleaning it.")); return; }
        const view = historyView();
        const post = body => api.fetchApi("/longforge_unified/gc", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify(body)});
        try {
            const preview = await post({name: view.name, apply:false});
            const listed = await preview.json();
            if (!preview.ok) throw new Error(listed.error ?? preview.status);
            if (!sameHistoryView(view)) return;
            if (listed.damaged?.length) {
                message("Cleanup paused. " + listed.damaged[0].error + " Run Check project."); return;
            }
            const plan = cleanupPlan(listed);
            if (plan.nothing) { message(uiText(plan.nothing)); return; }
            if (plan.leftoverQuestion && !window.confirm(uiText(plan.leftoverQuestion))) return;
            const includeChains = !!plan.chainQuestion && window.confirm(uiText(plan.chainQuestion))
                && window.confirm(uiText("Last chance. Permanently delete these saved chains?"));
            if (!plan.leftovers && !plan.partial && !listed.stale_previews && !includeChains) { message(uiText("Nothing was deleted. Saved chains were kept.")); return; }
            const response = await post({name: view.name, ...cleanupRequest(listed, includeChains)});
            const result = await response.json();
            if (!response.ok) throw new Error(result.error ?? response.status);
            message(uiText(`Removed ${result.count} take(s)${result.partial_files ? ` and ${result.partial_files} temporary file(s)` : ""}.` + (!includeChains && plan.chains ? " Saved chains were kept." : "") + (result.stale_previews ? " Removed " + result.stale_previews + " old edit preview file(s)." : "") + plan.damaged));
        } catch (error) { message(uiText(String(error))); }
    });
    gcBtn.title = uiText("Delete leftover single takes outside the active film, old single Before takes included. Saved multi-scene chains and linked Before chains are kept unless you confirm them separately");
    const deleteFilm = button(projects, "Delete film", async () => {
        const projectName = name();
        if (!projectName.trim()) { message(uiText("Set a project name first.")); return; }
        if (historyBusy()) { message(uiText("Wait for this project's render to finish before deleting it.")); return; }
        const view = historyView();
        const plan = await reviewedAction(view, "delete_film");
        if (!plan || !window.confirm(uiText(`Delete the entire film "${projectName}" from disk? Takes, previews and exports go away.\n${plan.summary}`))) return;
        if (!window.confirm(uiText("Last chance. Delete this film completely?"))) return;
        videoPreview.pause(); videoPreview.removeAttribute("src"); videoPreview.load(); thumb.removeAttribute("src");
        try {
            const response = await api.fetchApi("/longforge_unified/delete_film", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify(plan.body)});
            const result = await response.json();
            if (!response.ok) throw new Error(result.error ?? response.status);
            if (!acceptHistoryResponse(view)) return;
            requestSerial++; replaceStory(); befores = []; beforeSel = 0; setHead(null); scenes = [emptyScene()]; selected = 0; commit(); render();
            message(uiText(`Deleted "${projectName}".`));
        } catch (error) { message(uiText(String(error))); }
    });
    deleteFilm.title = uiText("Remove this project folder from ComfyUI/output");
    const newFilm = button(projects, "New film", async () => {
        const projectName = name();
        if (historyBusy()) { message(uiText("Wait for this project's render to finish before resetting it.")); return; }
        const view = historyView();
        const plan = await reviewedAction(view, "reset_film");
        if (!plan || !window.confirm(uiText(`Reset "${projectName}" and start from scene 1? Old takes stay on disk.\n${plan.summary}`))) return;
        try {
            const response = await api.fetchApi("/longforge_unified/reset_film", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify(plan.body)});
            const result = await response.json();
            if (!response.ok) throw new Error(result.error ?? response.status);
            if (!acceptHistoryResponse(view)) return;
        } catch (error) { message(uiText(String(error))); return; }
        requestSerial++; openProject.disabled = false; openProject.textContent = uiText("Open project");
        widget(node, "action").value = "GENERATE NEXT";
        releaseImportedCards();
        selected = 0; setHead(null); commit(); render(); refreshVisibility();
        message(uiText(`"${projectName}" reset. GENERATE NEXT → Run.`));
    });
    newFilm.hidden = false;
    newFilm.style.display = "";
    newFilm.title = uiText("Clear the saved head for this name so GENERATE NEXT starts scene 1 again. Before cards stay as pending cards");
    box.append(info);
    const navigation = row();
    const select = document.createElement("select");
    select.style.cssText = "flex:1;min-width:0;padding:6px;background:#30343a;color:#eee;border:1px solid #666;";
    navigation.append(select);
    const addScene = button(navigation, "+ Scene", () => {
        widget(node, "action").value = "GENERATE NEXT"; refreshVisibility();
        scenes.push({ name: `Scene ${scenes.length + 1}`, prompt: "" }); selected = scenes.length - 1; beforeSel = 0; commit(); render();
    });
    const addBefore = button(navigation, "+ Before", () => {
        widget(node, "action").value = "GENERATE BEFORE"; refreshVisibility();
        befores.push({ name: beforeName(befores.length + 1), prompt: "" }); beforeSel = befores.length; commit(); render();
        if (!cursor) message(uiText("Before scenes continue backwards from a saved Scene 1. Generate Scene 1 first, then GENERATE BEFORE → Run."));
    });
    addBefore.title = uiText("Add a scene in front of the film. Before 1 leads into Scene 1, Before 2 into Before 1. GENERATE BEFORE makes them nearest first.");
    const addBridge = button(navigation, 'Bridge', () => {
        if (beforeSel || selected + 1 >= cursor || historyBusy()) return;
        widget(node, 'action').value = 'BRIDGE';
        refreshVisibility(); render();
        node._lfBridgePanel?.element.querySelector('textarea')?.focus();
    });
    const remove = button(navigation, "Delete", async () => {
        if (beforeSel) {
            const k = beforeSel;
            if (k <= beforeCursor) {
                if (historyBusy()) { message(uiText("Wait for this project's render to finish before editing saved history.")); return; }
                const text = k === beforeCursor ? `Remove ${beforeName(k)} from the film? It becomes a pending card again.`
                    : `Remove ${beforeName(k)} and every earlier Before scene (${beforeName(k)}–${beforeName(beforeCursor)}) from the film? They become pending cards again.`;
                if (!window.confirm(uiText(text + " The saved files stay on disk."))) return;
                const view = historyView();
                try {
                    const response = await api.fetchApi("/longforge_unified/before_truncate", {method:"POST", headers:{"Content-Type":"application/json"},
                        body: JSON.stringify({name: view.name, keep: k - 1, revision: savedHead?.revision})});
                    const result = await response.json();
                    if (!response.ok) throw new Error(result.error ?? response.status);
                    if (!acceptHistoryResponse(view)) return;
                    setHead(result.head || null, result.before); commit(); render();
                    message(uiText(k === 1 ? "No Before scene is saved now. GENERATE BEFORE → Run makes them again." : `The film now starts with ${beforeName(k - 1)}.`));
                } catch (error) {
                    message(uiText(String(error)));
                    if (String(error).toLowerCase().includes("film changed")) node._lfSyncHead?.();
                }
                return;
            }
            befores.splice(k - 1, 1);
            befores = befores.map((item, i) => /^Before \d+$/.test(item.name || "") ? {...item, name: beforeName(i + 1)} : item);
            beforeSel = befores.length ? Math.min(k, befores.length) : 0;
            commit(); render(); return;
        }
        if (selected < cursor) {
            if (historyBusy()) { message(uiText("Wait for this project's render to finish before editing saved history.")); return; }
            const keep = selected;
            const text = keep === 0
                ? `Clear all saved scenes of "${name()}" from the active film?`
                : `Remove scene ${selected + 1} and every scene after it from the film? Scene ${selected} stays.`;
            if (!window.confirm(uiText(text))) return;
            const view = historyView();
            try {
                const response = await api.fetchApi("/longforge_unified/truncate", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({name: view.name, keep_cursor: keep, revision: savedHead?.revision})});
                const result = await response.json();
                if (!response.ok) throw new Error(result.error ?? response.status);
                if (!acceptHistoryResponse(view)) return;
                setHead(result.head || null);
                if (!result.head) releaseImportedCards();
                selected = Math.min(selected, Math.max(0, (result.head?.cursor || 1) - 1));
                commit();
                render();
                message(uiText(keep === 0 ? "Saved scenes cleared. GENERATE NEXT → Run to make scene 1 again." : `Film now ends at scene ${keep}.`));
            } catch (error) {
                message(uiText(String(error)));
                if (String(error).toLowerCase().includes("film changed")) node._lfSyncHead?.();
            }
            return;
        }
        if (scenes.length > 1) scenes.splice(selected, 1);
        else scenes = [emptyScene()];
        selected = Math.min(selected, Math.max(0, scenes.length - 1)); commit(); render();
    });
    const removeAll = button(navigation, "Delete all", async () => {
        if (historyBusy() || app.processingQueue || [node._lfPendingDraft, node._lfPendingFilmPlan].some(p => p && !p.ready)) {
            message(uiText("Wait for the current task to finish before deleting all scenes.")); return;
        }
        const question = `Delete all ${scenes.length} scene card(s)` + (befores.length ? ` and ${befores.length} Before card(s)` : "") + `, including any hidden by search, and start at Scene 1?` +
            " Scene names, prompts and scene settings will be cleared and the active film reset." +
            " Saved takes, previews and exports stay on disk; Saved chains can restore them.";
        const view = historyView();
        const plan = view.name.trim() ? await reviewedAction(view, "reset_film") : {summary:""};
        if (!plan || !window.confirm(uiText(question + "\n" + plan.summary))) return;
        clearingScenes = true; removeAll.disabled = true;
        try {
            if (view.name.trim()) {
                const response = await api.fetchApi("/longforge_unified/reset_film", {method:"POST", headers:{"Content-Type":"application/json"},
                    body:JSON.stringify(plan.body)});
                const result = await response.json();
                if (!response.ok) throw new Error(result.error ?? response.status);
                if (!acceptHistoryResponse(view)) return;
            }
            // Invalidate late project loads and drafts before replacing the whole list.
            requestSerial++; node._lfPendingDraft = null;
            draftDialog.hidden = true; applyDraft.disabled = true;
            filmPlanner.element.hidden = true;
            openProject.disabled = false; openProject.textContent = uiText("Open project");
            befores = []; beforeSel = 0; replaceStory();
            setHead(null); scenes = [emptyScene()]; selected = 0; search.value = "";
            widget(node, "action").value = "GENERATE NEXT";
            commit(); render(); refreshVisibility();
            message(uiText("All scene cards cleared. Write Scene 1 to start again. Saved files remain on disk."));
        } catch (error) { message(uiText(String(error))); }
        finally { clearingScenes = false; removeAll.disabled = false; }
    });
    removeAll.classList.add("lf-delete-all");
    removeAll.title = uiText("Delete every scene card and Before card and restart at Scene 1. Saved files remain on disk.");
    const previewRow = row(); previewRow.className = "lf-preview-toolbar";
    let previewSerial = 0, previewData = null;
    const previewStatus = document.createElement("span");
    previewStatus.className = "lf-preview-status"; previewStatus.setAttribute("aria-live", "polite");
    const mediaUrl = ref => {
        if (!ref?.file) return "";
        const parts = ref.file.split("/"), filename = parts.pop();
        const query = new URLSearchParams({filename, subfolder: parts.join("/"), type: ref.type ?? "temp"});
        return api.apiURL ? api.apiURL(`/view?${query}`) : `/view?${query}`;
    };
    const previewButton = button(previewRow, "Preview scene", async () => {
        if (!savedSelection()) return;
        if (previewData?.preview) {
            showPreview(previewData.preview); return;
        }
        const renderNode = nodes().find(n => n.comfyClass === "LongForgeRender" && sourceNode(n, "job") === node);
        if (!renderNode || !app.queuePrompt) { message(uiText("Connect this project to a LongForge output node to preview a saved scene.")); return; }
        if (app.processingQueue) { message(uiText("Wait for the current queue submission to finish, then try Preview scene again.")); return; }
        const action = widget(node, "action"), previous = action.value, requestedName = name();
        action.value = "PREVIEW SELECTED"; refreshVisibility(); previewButton.disabled = true;
        try {
            const queued = await app.queuePrompt(0, 1, [String(renderNode.id)]);
            if (queued !== false) previewStatus.textContent = uiText("Preview queued — decoding this scene only…");
        } catch (error) { message(uiText(String(error))); }
        finally {
            if (name() === requestedName && action.value === "PREVIEW SELECTED") action.value = previous;
            previewButton.disabled = !savedSelection(); refreshVisibility();
        }
    });
    previewRow.append(previewStatus);
    const audioWindowStatus = el("span", "lf-audio-window"); audioWindowStatus.hidden = true; previewRow.append(audioWindowStatus);
    const sceneDiagnostics = el("div", "lf-scene-diagnostics"); sceneDiagnostics.hidden = true; previewRow.append(sceneDiagnostics);
    const previewArea = document.createElement("div"); previewArea.className = "lf-preview-area";

    const thumb = document.createElement("img"), videoPreview = document.createElement("video");
    thumb.className = "lf-contact-sheet"; videoPreview.className = "lf-scene-video";
    thumb.alt = uiText("Selected scene: beginning, middle and end");
    videoPreview.preload = "metadata"; videoPreview.setAttribute("aria-label", uiText("Selected scene preview"));
    thumb.hidden = videoPreview.hidden = true;
    const previewEmpty = document.createElement("div"); previewEmpty.className = "lf-preview-empty";
    previewEmpty.textContent = uiText("Generate this scene to see it here.");
    previewArea.append(thumb, videoPreview, previewEmpty);
    const viewer = el("div", "lf-viewer");
    const viewerHeading = el("div", "lf-field-heading"); viewerHeading.append(icon("film"), el("strong", "", "Scene preview"));
    const dimensions = el("span", "lf-viewer-dimensions"); viewerHeading.append(dimensions);
    videoPreview.addEventListener("loadedmetadata", () => {
        dimensions.textContent = uiText(videoPreview.videoWidth && videoPreview.videoHeight ? `${videoPreview.videoWidth} × ${videoPreview.videoHeight}` : "");
    });
    videoPreview.addEventListener("emptied", () => { dimensions.textContent = uiText(""); });
    const playback = playerControls(videoPreview, viewer, (text, mediaError = false) => {
        previewStatus.textContent = uiText(text);
        if (mediaError) { previewData = null; node._lfUpdateFrameCut?.(); }
    });
    const frameCut=setupFrameCut({api,video:videoPreview,busy:historyBusy,getState:()=>{
        const renderer=nodes().find(n=>n.comfyClass==='LongForgeRender'&&sourceNode(n,'job')===node);
        const videoNode=renderer?sourceNode(renderer,'video_settings'):null;
        const manual=(widget(videoNode,'continuity_mode')?.value||'MANUAL')==='MANUAL';
        const required=(manual?Number(widget(videoNode,'overlap_frames')?.value||22):5)+
            (widget(videoNode,'audio_continuity')?.value!=='OFF'?Number(widget(videoNode,'audio_history_frames')?.value||0):0);
        return {name:name(),revision:savedHead?.revision,scene:selected+1,preview:beforeSel?null:previewData,
            method:widget(videoNode,'continuation_method')?.value||'PROTECTED',required_source_frames:required,
            next_audio:{mode:widget(videoNode,'audio_continuity')?.value||'HARD',continuity_mode:widget(videoNode,'continuity_mode')?.value||'MANUAL',
                context_frames:Number(widget(videoNode,'overlap_frames')?.value||22),soft_steps:Number(widget(videoNode,'audio_soft_steps')?.value||4)},
            editor:JSON.stringify(historyView())};
    },report:message,accept:(view,result)=>{
        if(view.name!==name())return;
        if(view.editor!==JSON.stringify(historyView())){node._lfSyncHead?.();return;}
        setHead(result.head);
        if(scenes.length<=cursor)scenes.push({name:`Scene ${cursor+1}`,prompt:''});
        selected=cursor;
        widget(node,'action').value='GENERATE NEXT';commit();render();refreshVisibility();
        message('Point saved. Review the next card prompt → GENERATE NEXT → Run. Continuation uses one decoded frame. The original film is available in Saved chains.');
    }});
    const retake = setupRetake({video:videoPreview, getState:() => ({
        name:name(), revision:savedHead?.revision, scene:selected+1, preview:beforeSel ? null : previewData
    }), busy:() => historyBusy() || app.processingQueue, report:message, refresh:() => refreshScenePreview(),
    undo:async body => {
        const res = await api.fetchApi('/longforge_unified/retake_undo', {method:'POST',
            headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
        if (!res.ok) throw Error((await res.json()).error || res.status);
    }, submit:async spec => {
        const renderer = nodes().find(n => n.comfyClass === 'LongForgeRender' && sourceNode(n, 'job') === node);
        const action = widget(node, 'action'), input = widget(node, 'retake_data');
        if (!renderer || !input) throw Error('Connect Render and reload the complete 8.0 node pack.');
        const previous = action.value;
        try {
            input.value = JSON.stringify(spec);
            action.value = 'RETAKE MOMENT';
            const queued = await app.queuePrompt(0, 1, [String(renderer.id)]);
            if (queued === false) throw Error('Retake was not queued.');
        } finally {
            input.value = '{}';
            if (action.value === 'RETAKE MOMENT') action.value = previous;
            refreshVisibility();
        }
    }});
    const exportTrim = setupExportTrim({api, video:videoPreview, busy:() => historyBusy() || app.processingQueue,
        getState:() => ({name:name(), revision:savedHead?.revision, scene:selected + 1, preview:beforeSel ? null : previewData}),
        report:message, accept:(_state, result) => {
            previewData = {...previewData, export_trim:result.export_trim, export_trim_error:null};
        }});
    node._lfUpdateFrameCut=()=>{frameCut.update();exportTrim.update(); retake.update();};
    viewer.append(viewerHeading, previewArea, playback.element, previewRow);
    viewer.append(frameCut.element);
    viewer.append(exportTrim.element);
    previewButton.title = uiText("Show a saved preview, or decode only this scene if the preview is not cached.");
    function showPreview(ref) {
        previewEmpty.hidden = true; thumb.hidden = true; videoPreview.hidden = false; videoPreview.src = mediaUrl(ref); playback.update();
    }
    async function refreshScenePreview(showVideo=false) {
        const serial = ++previewSerial, index = selected + 1, requestedName = name(), beforeIndex = beforeSel;
        audioWindowStatus.hidden = true; audioWindowStatus.textContent = uiText("");
        sceneDiagnostics.hidden = true; sceneDiagnostics.replaceChildren();
        previewData = null; thumb.hidden = videoPreview.hidden = true; previewEmpty.hidden = false;
        frameCut.update();
        exportTrim.update(); retake.update();
        videoPreview.pause?.(); videoPreview.removeAttribute?.("src"); videoPreview.load?.(); playback.update();
        previewButton.disabled = !savedSelection();
        if (!savedSelection()) {
            previewStatus.textContent = uiText("Not generated yet");
            previewEmpty.textContent = uiText(beforeIndex ? "This Before scene will appear here after GENERATE BEFORE.\nThe prompt stays editable while you work."
                : "Your scene will appear here after generation.\nThe prompt stays editable while you work.");
            return;
        }
        previewEmpty.textContent = uiText("This scene is saved.\nClick Preview scene to load its video.");
        previewStatus.textContent = uiText("Loading scene…");
        try {
            const renderer = nodes().find(n => n.comfyClass === "LongForgeRender" && sourceNode(n, "job") === node);
            const mode = widget(renderer ?? {}, "metadata_mode")?.value ?? "RECOVERY";
            const params = new URLSearchParams({name: requestedName, index: String(beforeIndex || index), metadata_mode: mode});
            if (savedHead?.revision) params.set("revision", savedHead.revision);
            const response = await api.fetchApi(beforeIndex ? `/longforge_unified/before_scene?${params}` : `/longforge_unified/scene?${params}`);
            const data = await response.json();
            if (serial !== previewSerial || requestedName !== name() || selected + 1 !== index || beforeSel !== beforeIndex) return;
            if (!response.ok) throw new Error(data.error ?? "Cannot read the selected scene");
            if (data.damaged) {
                previewStatus.textContent = uiText(data.error || "This saved scene file is damaged.");
                previewEmpty.textContent = uiText("This saved scene file is damaged.\nUse Recover project or Saved chains.");
                previewButton.disabled = true;
                return;
            }
            if (data.missing) {
                previewStatus.textContent = uiText("Not generated yet");
                previewEmpty.textContent = uiText("Scene is not saved. GENERATE NEXT → Run.");
                previewButton.disabled = true;
                return;
            }
            previewData = data;
            frameCut.update();
            exportTrim.update(); retake.update();
            if (data.audio_reference_windows?.length) {
                audioWindowStatus.hidden = false;
                audioWindowStatus.textContent = uiText(data.audio_reference_windows.map(w => `${w.slot}: ${w.start_seconds.toFixed(2)}–${w.end_seconds.toFixed(2)} s${w.padded_samples ? " · silence padded" : ""}`).join("\n"));
                audioWindowStatus.title = uiText("Source audio windows supplied to H3. Protected overlap is already carried by saved latents.");
            }
            const diagnostics = data.diagnostics;
            if (diagnostics) {
                const continuity = diagnostics.continuity || {};
                const nativeCache = diagnostics.native_cache;
                const rows = [];
                if (continuity.mode) rows.push([
                    "Continuity",
                    `${continuity.mode} · ${Number(continuity.selected_frames || 0)}F${continuity.risk ? ` · ${continuity.risk}` : ""}`,
                ]);
                if (nativeCache) {
                    const effective = nativeCache.profile === "AUTO" ? ` → ${nativeCache.effective_profile}` : "";
                    const method = nativeCache.method === "BLOCK" ? "BLOCK · " : "";
                    rows.push(["Native cache", `${method}${nativeCache.profile}${effective} · reused ${nativeCache.reused}/${nativeCache.calls}`]);
                }
                if (diagnostics.audio_continuity) rows.push(["Audio continuity", `${diagnostics.audio_continuity}${diagnostics.audio_transition ? ` · ${diagnostics.audio_transition.soft_steps * 25} ms` : ""}`]);
                rows.push(["Audio history", `${Number(diagnostics.effective_audio_history_frames || 0)}F${diagnostics.audio_history_suppressed ? " · safety-disabled" : ""}`]);
                for (const [label, value] of rows) {
                    const row = el("div"); row.append(el("span", "", label), el("strong", "", value)); sceneDiagnostics.append(row);
                }
                sceneDiagnostics.hidden = false;
            }
            if (data.thumbnail) { thumb.src = mediaUrl(data.thumbnail); thumb.hidden = false; previewEmpty.hidden = true; }
            if (data.preview) showPreview(data.preview);
            const edited = typeof data.prompt === "string" && data.prompt && data.prompt !== (card()?.prompt ?? "");
            previewStatus.textContent = uiText(`${Number(data.start_seconds ?? 0).toFixed(2)}–${Number(data.end_seconds ?? 0).toFixed(2)} s · ${data.preview ? "preview ready" : "click Preview scene to decode"}${edited ? " · prompt edited — regenerate to apply" : ""}`);
            if (edited) selectedBadge.textContent = uiText("Edited");
        } catch (error) {
            if (serial === previewSerial) {
                previewStatus.textContent = uiText(String(error));
                if (String(error).toLowerCase().includes("film changed")) node._lfSyncHead?.();
            }
        }
    }
    node._lfRefreshPreview = () => refreshScenePreview();
    node._lfPreviewResult = result => {
        if (result.project !== name()) return;
        if (result.before) {
            loadBeforeThumbnails(savedHead);
            if (result.before !== beforeSel) return;
            refreshScenePreview().then(() => { if (previewData?.preview) showPreview(previewData.preview); });
            return;
        }
        sceneThumbnails.setHead(name(), savedHead, true);
        if (beforeSel || result.scene !== selected + 1) return;
        refreshScenePreview().then(() => { if (previewData?.preview) showPreview(previewData.preview); });
    };
    const textarea = document.createElement("textarea"); textarea.className = "lf-prompt";
    textarea.placeholder = uiText("Selected scene prompt. Use VIDEO / SOUND / MUSIC sections or a complete native H3 prompt.");
    textarea.setAttribute("aria-label", uiText("Selected scene prompt"));
    textarea.addEventListener("keydown", e => e.stopPropagation());
    textarea.addEventListener("pointerdown", e => e.stopPropagation());
    textarea.addEventListener("input", () => { if (card()) { card().prompt = textarea.value; commit(); } });
    const draftDialog = el("div", "lf-draft-dialog"); draftDialog.hidden = true;
    const draftCard = el("div", "lf-draft-card");
    const draftTitle = el("strong", "", "Prompt Assistant · selected scene");
    const draftStatus = el("span", "lf-muted", "The local text model writes a draft; your prompt stays unchanged.");
    const draftTop = el("div", "lf-draft-top"); draftTop.append(draftTitle, draftStatus);
    const draftCompare = el("div", "lf-draft-compare");
    const draftSource = document.createElement("textarea"); draftSource.readOnly = true; draftSource.setAttribute("aria-label", uiText("Original prompt"));
    const draftResult = document.createElement("textarea"); draftResult.setAttribute("aria-label", uiText("Generated draft"));
    const draftCol = (name, field) => { const div = el("label", "lf-draft-col"); div.append(el("strong", "", name), field); return div; };
    draftCompare.append(draftCol("Original idea", draftSource), draftCol("Generated draft · editable", draftResult));
    const draftActions = el("div", "lf-draft-actions");
    const nextDraftPrompt = () => beforeSel ? (beforeSel === 1 ? scenes[0] : befores[beforeSel - 2])?.prompt ?? '' : '';
    const draftMatches=p=>Boolean(p?.ready&&beforeSel===p.before&&(beforeSel||selected+1)===p.scene_index&&name()===p.project&&
        card()===p.card&&(card()?.prompt??'')===p.original&&nextDraftPrompt()===p.nextPrompt&&sceneRefmods.signature()===p.referenceSignature&&
        assistantSignature(nodes().find(n=>String(n.id)===p.assistantId))===p.assistantSignature);
    const applyDraft = button(draftActions, "Validate & apply", async () => {
        const pending = node._lfPendingDraft;
        if (!draftMatches(pending)) {
            draftStatus.textContent = uiText("The scene, text or references changed. Generate a new draft for it."); return;
        }
        if (!draftResult.value.trim()) { draftStatus.textContent = uiText("Draft is empty."); return; }
        const text = draftResult.value.trim(); applyDraft.disabled = true;
        try {
            const response = await api.fetchApi("/longforge_unified/validate_draft", {method:"POST",
                headers:{"Content-Type":"application/json"}, body:JSON.stringify({draft:text, context:pending.context})});
            const review = await response.json(); if (!response.ok) throw new Error(review.error || response.status);
            if (node._lfPendingDraft !== pending || !draftMatches(pending) || draftResult.value.trim() !== text) {
                draftStatus.textContent = uiText("The scene or draft changed during validation. Review and apply again."); return;
            }
            if (!review.valid) { draftStatus.textContent = uiText(review.message); return; }
            let appliedText=review.draft;
            for(const saved of pending.savedMap||[]) appliedText=appliedText.split(saved.marker).join(`{refmod:${saved.alias}}`);
            card().prompt = appliedText; commit(); render(); draftDialog.hidden = true;
            node._lfPendingDraft = null; message(uiText("Draft applied. A previously saved scene needs regeneration to use this prompt."));
        } catch (error) { draftStatus.textContent = uiText(String(error)); }
        finally { applyDraft.disabled = !draftMatches(node._lfPendingDraft) || !draftResult.value.trim(); }
    });
    applyDraft.disabled = true;
    button(draftActions, "Close", () => { draftDialog.hidden = true; });
    draftCard.append(draftTop, draftCompare, draftActions); draftDialog.append(draftCard);
    for (const field of [draftSource, draftResult]) for (const event of ["pointerdown", "keydown", "wheel"])
        field.addEventListener(event, e => e.stopPropagation());
    node._lfReceiveDraft = result => {
        const pending = node._lfPendingDraft;
        if (!pending || pending.request_id !== result.request_id || pending.scene_index !== result.scene_index) return;
        const assistant = nodes().find(n => String(n.id) === pending.assistantId);
        if (assistant) {assistant._lfRequestBusy = false;delete assistant._lfTask;}
        draftButton.disabled = false;
        pending.ready = true;
        draftResult.value = result.draft || "";
        const matches = draftMatches(pending);
        draftStatus.textContent = uiText(matches
            ? `${result.review?.message || "Review the draft before applying."} Attempts: ${result.review?.attempts || 1}. Allowed labels: ${pending.context.available_markers.join(", ") || "none"}. ${result.review?.valid === false ? "Edit the draft or generate again; it has not been applied." : `Inspected ${result.review?.vision_inspected?.length||0} image(s). Audio was not inspected.`}`
            : "The selected scene or its text changed. Generate a new draft before applying.");
        applyDraft.disabled = !draftResult.value.trim() || !matches;
        if (pending.context.timing_estimated && matches) draftStatus.textContent += pending.before
            ? ' The Before window is estimated from the next scene and continuity settings.'
            : ' Future AUTO window is estimated conservatively until the preceding scene is saved.';
        draftDialog.hidden = false;
    };
    draftResult.addEventListener("input", () => { applyDraft.disabled = !draftMatches(node._lfPendingDraft) || !draftResult.value.trim(); });
    node._lfDraftError = error => {
        const pending=node._lfPendingDraft;
        if (!pending || pending.ready) return;
        const assistant = nodes().find(n => String(n.id) === pending.assistantId);
        if (assistant) {assistant._lfRequestBusy = false;delete assistant._lfTask;}
        draftStatus.textContent = uiText(`Draft failed: ${String(error || "generation interrupted")}`);
        applyDraft.disabled = true;
        draftButton.disabled = false;
        node._lfPendingDraft = null;
    };
    box.append(textarea);
    const chainDialog = el("div", "lf-draft-dialog lf-chain-dialog"); chainDialog.hidden = true;
    const chainCard = el("div", "lf-draft-card lf-chain-card");
    const chainTop = el("div", "lf-draft-top");
    const chainStatus = el("span", "lf-muted", "");
    chainTop.append(el("strong", "", "Saved chains"), chainStatus);
    const chainList = el("div", "lf-chain-list"); chainList.setAttribute("role", "list");
    const chainActions = el("div", "lf-draft-actions");
    const chainRefresh = button(chainActions, "Refresh", () => openChains());
    button(chainActions, "Close", () => { chainDialog.hidden = true; });
    chainRefresh.className = "lf-button";
    chainCard.append(chainTop, chainList, chainActions); chainDialog.append(chainCard);
    for (const event of ["pointerdown", "keydown", "wheel"]) chainDialog.addEventListener(event, e => e.stopPropagation());
    let chainSerial = 0;
    async function openChains() {
        const view = historyView(), serial = ++chainSerial;
        chainDialog.hidden = false; chainList.replaceChildren();
        chainStatus.textContent = uiText("Reading saved scene headers… Nothing is generated or deleted here.");
        try {
            const response = await api.fetchApi(`/longforge_unified/chains?name=${encodeURIComponent(view.name)}`);
            const data = await response.json(); if (!response.ok) throw new Error(data.error ?? response.status);
            if (serial !== chainSerial || view.name !== name()) return;
            renderChains(data, view);
            renderBeforeChains(view, serial);
        } catch (error) { if (serial === chainSerial) chainStatus.textContent = uiText(String(error)); }
    }
    async function renderBeforeChains(view, serial) {
        if (!savedHead?.cursor) return;
        try {
            const response = await api.fetchApi(`/longforge_unified/before_chains?name=${encodeURIComponent(view.name)}`);
            const data = await response.json(); if (!response.ok) throw new Error(data.error ?? response.status);
            if (serial !== chainSerial || view.name !== name() || !data.chains?.length) return;
            chainList.append(el("div", "lf-before-chain-title", "Before scenes of the active Scene 1"));
            const when = value => value ? new Date(value * 1000).toLocaleString() : "unknown time";
            for (const chain of data.chains) {
                const row = el("div", "lf-chain-row"); row.setAttribute("role", "listitem");
                const head = el("div", "lf-chain-head");
                head.append(el("strong", "", `${chain.befores} Before scene(s) · ${Number(chain.seconds || 0).toFixed(2)} s`),
                    el("span", chain.active ? "lf-chain-state lf-chain-state--active" : "lf-chain-state", chain.active ? "Active"
                        : chain.shared === data.active_before && chain.befores > data.active_before ? "Adds earlier Before scenes" : "Saved version"));
                row.append(head, el("div", "lf-muted", `Earliest “${chain.label || "Before"}” · saved ${when(chain.created_at)}`));
                for (const item of (chain.prompts || []).slice(0, 3)) row.append(el("div", "lf-chain-prompt", `B${item.before}. ${item.label}: ${item.prompt || "(no prompt)"}`));
                if (!chain.active) {
                    const restore = button(row, "Restore these Before scenes", async () => {
                        if (historyBusy()) { chainStatus.textContent = uiText("Wait for this project's render to finish."); return; }
                        if (!window.confirm(uiText(`Make these ${chain.befores} Before scene(s) active? Nothing is generated or deleted. Their saved prompts replace the editor's Before 1–${chain.befores} cards.`))) return;
                        const editorView = historyView();
                        let answered = false;
                        storyRequests++;
                        try {
                            const response = await api.fetchApi("/longforge_unified/before_restore", {method:"POST", headers:{"Content-Type":"application/json"},
                                body: JSON.stringify({name: view.name, take: chain.take, revision: data.head?.revision ?? null})});
                            const result = await response.json(); answered = true;
                            if (!response.ok) throw new Error(result.error ?? response.status);
                            if (view.name !== name()) return;
                            const late = !sameHistoryView(editorView);
                            chainDialog.hidden = true;
                            if (late && !lateMergeAllowed(editorView, result)) {
                                markStoryMismatch("Before scenes were restored on disk while this editor was reloaded or replaced. Click Open project before generating. Nothing was generated or deleted.");
                                return;
                            }
                            // Saved Before 1–N come from the chain; later Before cards (edited meanwhile too) stay.
                            requestSerial++;
                            befores = restoredBefores(result, befores);
                            if (!late) beforeSel = 0;
                            setHead(result.head, result.before); commit(); render();
                            message(uiText(`Before scenes restored · ${result.head?.before?.cursor ?? 0} saved. The previous version stays in Saved chains.` +
                                (late ? " Cards edited meanwhile were kept." : "")));
                        } catch (error) {
                            chainStatus.textContent = uiText(String(error));
                            if (!answered) await checkUnansweredStoryRequest(editorView, "Restoring Before scenes did not answer, and the film on disk may have changed. Click Open project before generating.");
                        } finally { storyRequests--; }
                    });
                    restore.className = "lf-button lf-chain-restore";
                }
                chainList.append(row);
            }
        } catch (error) { if (serial === chainSerial) chainStatus.textContent += " " + uiText(String(error)); }
    }
    function renderChains(data, view) {
        chainList.replaceChildren();
        const others = data.chains.filter(c => !c.active);
        chainStatus.textContent = uiText((data.head_error ? data.head_error + " " : "") + (others.length
            ? `${others.length} other saved version(s). Active film: ${data.active_scenes} scene(s). Restoring changes only which chain is active.`
            : data.active_scenes ? "No other saved version. The active film is the only chain on disk." : "No restorable chain was found."));
        const when = value => value ? new Date(value * 1000).toLocaleString() : "unknown time";
        for (const chain of data.chains) {
            const row = el("div", "lf-chain-row"); row.setAttribute("role", "listitem");
            const head = el("div", "lf-chain-head");
            const state = chainState(chain, data.active_scenes);
            head.append(el("strong", "", `${chain.scenes} scene(s) · ${Number(chain.end_seconds || 0).toFixed(2)} s`), el("span", chain.active ? "lf-chain-state lf-chain-state--active" : "lf-chain-state", state));
            const detail = el("div", "lf-muted", `Last scene “${chain.label || "Scene"}” · saved ${when(chain.created_at)}${chain.last_active_at && !chain.active ? ` · was the active film ${when(chain.last_active_at)}` : ""}`);
            if (chain.checksum_known === false) detail.textContent += " · No historical checksum";
            row.append(head, detail);
            for (const item of (chain.different_scenes || []).slice(0, 3)) row.append(el("div", "lf-chain-prompt", `${item.scene}. ${item.label}: ${item.prompt || "(no prompt)"}`));
            if (!chain.active) {
                const restore = button(row, "Restore this chain", () => restoreChain(chain, data, view));
                restore.className = "lf-button lf-chain-restore";
            }
            chainList.append(row);
        }
        for (const item of [...(data.incomplete || []), ...(data.damaged || [])]) {
            const row = el("div", "lf-chain-row lf-chain-row--warning");
            row.append(el("strong", "", item.name || item.file || item.take?.file || "Saved take"), el("div", "lf-muted", item.error || "Cannot be read"));
            chainList.append(row);
        }
    }
    async function restoreChain(chain, data, view) {
        if (historyBusy()) { chainStatus.textContent = uiText("Wait for this project's render to finish."); return; }
        const keep = data.head ? ` The current active film (${data.active_scenes} scene(s)) stays on disk and appears in this list.` : "";
        if (!window.confirm(uiText(`Make this ${chain.scenes}-scene chain the active film of "${view.name}"? No scene is generated or deleted. Saved prompts come from this chain. New and edited pending drafts stay after it; an unchanged leading run of already restored cards is not queued twice.${keep}`))) return;
        const editorView = historyView();   // the editor state at the moment of the decision
        let answered = false;
        storyRequests++;   // generation waits for the answer: the cursor on disk may change first
        try {
            const response = await api.fetchApi("/longforge_unified/restore_chain", {method:"POST", headers:{"Content-Type":"application/json"},
                body: JSON.stringify({name: view.name, take: chain.take, revision: data.head?.revision ?? null})});
            const result = await response.json(); answered = true;
            if (!response.ok) throw new Error(result.error ?? response.status);
            if (view.name !== name()) return;
            chainDialog.hidden = true;
            // A late answer keeps cards edited meanwhile after the restored saved scenes.
            const applied = applyRestoredStory(result, editorView);
            if (!applied) return;
            applyRunSettings(result.settings, node); render();
            message(uiText(`Saved chain restored · ${result.head.cursor} scene(s). The previous active film stays in Saved chains.` +
                (applied.late ? " Cards edited while it was restoring were kept after the saved scenes." : "")));
        } catch (error) {
            chainStatus.textContent = uiText(String(error));
            if (!answered) await checkUnansweredStoryRequest(editorView, "Restore did not answer, and the film on disk may have changed. Click Open project before generating.");
        } finally { storyRequests--; }
    }
    // Remaking a middle scene drops later saved scenes from the active film: ask once per Run.
    node._lfConfirmRun = (targets = null, prompt = null) => {
        const action = widget(node, "action")?.value;
        const before = beforeState();
        // While a restore is answering, or after one could not be merged, the saved cursor and the
        // cards may disagree: a generation would remake the wrong scene. Saved-film outputs are fine.
        const blocked = node._lfStoryBlocked?.();
        if (blocked && node.mode === 0 &&
                !["EXPORT FILM", "HQ SAVED FILM", "PREVIEW SELECTED", "SEAM LAB"].includes(action) && runsProjectRender(node, targets, prompt)) {
            message(blocked);
            return false;
        }
        if (action === 'RETAKE MOMENT' && node.mode === 0 && runsProjectRender(node, targets, prompt) &&
                (!widget(node, 'retake_data')?.value || widget(node, 'retake_data').value === '{}')) {
            message(uiText('Mark the interval and click Generate retake in the Retake panel.'));
            return false;
        }
        if (action === 'BRIDGE' && node.mode === 0 && runsProjectRender(node, targets, prompt)) {
            const error = node._lfBridgePanel?.problem();
            if (error) { message(uiText(error)); return false; }
            node._lfBridgePanel?.capture();
            return true;
        }
        if (before.selected && node.mode === 0 && ["REGENERATE SELECTED", "VARY SELECTED", "REPLACE SELECTED"].includes(action)) {
            if (!runsProjectRender(node, targets, prompt)) return true;
            if (action === "REPLACE SELECTED") {
                message(uiText("REPLACE SELECTED is not available for Before scenes. Use REGENERATE SELECTED or VARY SELECTED: earlier Before scenes then become pending."));
                return false;
            }
            if (before.selected >= before.saved) return true;
            return window.confirm(uiText(`${action === "VARY SELECTED" ? "Vary" : "Regenerate"} Before ${before.selected}? Saved Before ${before.selected + 1}–Before ${before.saved} leave the active film and become pending. They stay on disk and can be restored with Saved chains.`));
        }
        const loseBefores = before.saved > 0 && node.mode === 0 && (
            (!before.selected && ["REGENERATE SELECTED", "VARY SELECTED", "REPLACE SELECTED"].includes(action) && selected === 0) ||
            (action === "REGENERATE LAST" && cursor === 1));
        if (loseBefores && runsProjectRender(node, targets, prompt) && !remakeScene()) {
            return window.confirm(uiText(`Remake Scene 1? The ${before.saved} saved Before scene(s) continue the current Scene 1, so they leave the active film and become pending. Their files stay on disk.`));
        }
        const scene = remakeScene();
        if (!scene) return true;
        // Only a run that actually executes this project's Render can change its film
        // (Generate draft, Preview, other outputs and other projects are not asked).
        if (!runsProjectRender(node, targets, prompt)) return true;
        const all = widget(node, "run_mode")?.value === "ALL PENDING";
        const resume=all&&widget(node,'export_when_done')?.value===true
            ? ' A matching unfinished automatic run resumes at its next scene instead of repeating saved scenes. Changed settings start a new remake.' : '';
        const prefix=resume?'For a new remake, saved scenes':'Saved scenes';
        const lost = scene === 1 && before.saved ? ` The ${before.saved} saved Before scene(s) also become pending.` : "";
        return window.confirm(uiText(`${action === "VARY SELECTED" ? "Vary" : "Regenerate"} scene ${scene} of ${cursor}? ${prefix} ${scene + 1}–${cursor} leave the active film${all ? " and are generated again afterwards" : " and become pending"}. They stay on disk and can be restored with Saved chains.${lost}${resume}`));
    };
    // Before-card state is read through accessors: this guard is also evaluated standalone.
    const beforeState = () => ({selected: node._lfBeforeSel?.() ?? 0, saved: node._lfBeforeCursor?.() ?? 0});
    const remakeScene = () => {
        const action = widget(node, "action")?.value;
        if (beforeState().selected && action !== "REGENERATE LAST") return 0;
        if (node.mode !== 0 || !["REGENERATE SELECTED", "VARY SELECTED", "REGENERATE LAST"].includes(action)) return 0;
        const scene = action === "REGENERATE LAST" ? cursor : selected + 1;
        return cursor && scene < cursor ? scene : 0;
    };
    node._lfNeedsRunCheck = () => {
        const action = widget(node, "action")?.value, before = beforeState();
        return action === 'BRIDGE' || action === 'RETAKE MOMENT' || remakeScene() > 0 || !!node._lfStoryBlocked?.() || ((before.selected > 0 || before.saved > 0) &&
            ["REGENERATE SELECTED", "VARY SELECTED", "REPLACE SELECTED", "REGENERATE LAST"].includes(action));
    };
    const help = document.createElement("div"); help.className = "lf-help";

    node._lfRefreshPlan = () => {
        const action = widget(node, "action")?.value;
        const bridgeActive = action === 'BRIDGE';
        const retakeActive = action === 'RETAKE MOMENT';
        retake.setActive(retakeActive, viewer);
        promptPane.hidden = bridgeActive || retakeActive;
        editing.classList.toggle('lf-bridge-view', bridgeActive);
        editing.classList.toggle('lf-retake-view', retakeActive);
        // Before cards have their own references and RefMods too (render() shows the panel for them).
        sceneRefmods.element.hidden = bridgeActive || retakeActive;
        addBridge.disabled = beforeSel > 0 || selected + 1 >= cursor || historyBusy();
        addBridge.title = uiText(addBridge.disabled
            ? 'Select a saved numbered scene with another saved scene after it. Bridge needs at least two saved scenes.'
            : `Generate a connecting scene after Scene ${selected + 1}. Choose the saved right scene and write a separate prompt in Bridge.`);
        const all = widget(node, "run_mode")?.value === "ALL PENDING";
        const pendingBefores = Math.max(0, befores.length - beforeCursor);
        node._lfBridgePanel?.update(action === 'BRIDGE');
        if (action === 'BRIDGE') {
            help.textContent = uiText('Select the saved left scene, choose the right scene and write the prompt in the Bridge panel. Run generates one connecting fragment.');
            return;
        }
        if (action === 'RETAKE MOMENT') {
            help.textContent = uiText('Select a saved numbered scene, open Preview scene, mark the frames and click Generate retake in the Retake panel.');
            return;
        }
        if (action === "GENERATE BEFORE") {
            const auto = widget(node, 'export_when_done')?.value === true;
            help.textContent = uiText(!cursor ? "GENERATE BEFORE needs a saved Scene 1. Generate Scene 1 first (GENERATE NEXT → Run)."
                : !pendingBefores && auto && befores.length ? "All Before cards are saved. Run exports the whole saved film."
                : !pendingBefores ? "Every Before card is saved: Run generates nothing. Add one with + Before, or select a Before card and use REGENERATE SELECTED / VARY SELECTED."
                : all ? `Run generates ${pendingBefores} Before scene(s) nearest first (${beforeName(beforeCursor + 1)} → ${beforeName(befores.length)}). Each one ends exactly where the scene after it begins; the hidden ending is removed on export.`
                : `Run generates ${beforeName(beforeCursor + 1)}. It ends where ${beforeCursor ? beforeName(beforeCursor) : "Scene 1"} begins; the hidden ending is removed on export.`);
            if (auto && pendingBefores && cursor) help.textContent += uiText(' The whole saved film exports when all Before cards are saved. A matching retry continues at the first unsaved Before.');
            return;
        }
        if (beforeSel && ["REGENERATE SELECTED", "VARY SELECTED", "REPLACE SELECTED", "HQ SELECTED", "PREVIEW SELECTED"].includes(action)) {
            const label = beforeName(beforeSel);
            help.textContent = uiText(action === "REPLACE SELECTED" ? `REPLACE SELECTED is not available for Before scenes. Use REGENERATE SELECTED or VARY SELECTED on ${label}.`
                : action === "PREVIEW SELECTED" ? `Run previews ${label} without generating or changing the film.`
                : action === "HQ SELECTED" ? `HQ = process saved ${label} with HQ Finish into a separate clip. The active film stays unchanged.`
                : `${action === "VARY SELECTED" ? "Vary = last seed plus 1" : "Regenerate = same seed as last time"}. Remakes ${label}${all ? " and every earlier Before scene" : "; earlier saved Before scenes become pending"}.`);
            return;
        }
        if (action === "PREVIEW SELECTED") help.textContent = uiText("Run previews the selected saved scene without generating or changing the film.");
        else if(action==='HQ SELECTED')help.textContent=uiText(`HQ = process saved scene ${selected+1} with HQ Finish. Creates a separate full-scene HQ clip; the active film and its export trims stay unchanged. Saved base video, audio and seed are reused. No base generation.`);
        else if(action==='HQ SAVED FILM')help.textContent=uiText('HQ = process every saved scene with the current HQ Finish settings. Publishes one uniform HQ film only after all scenes succeed; original takes stay in Saved chains. Base continuation and export trims are preserved. Saved Before scenes are processed too and stay joined to the new HQ Scene 1. Then use EXPORT FILM.');
        else if (action === "EXPORT FILM") help.textContent = uiText("Run exports the entire saved film without generating new scenes. Saved Before scenes come first, the earliest at the start.");
        else if (action === "IMPORT VIDEO") help.textContent = uiText("Run imports the selected source into Scene 1 of an empty project. Write the continuation in Scene 2, then GENERATE NEXT.");
        else if (action === "SEAM LAB") help.textContent = uiText("Open Seam Lab below to build and compare saved join previews without generating new scenes. Before joins can be previewed; they have no alternative takes.");
        else if (action === "REPLACE SELECTED") {
            help.textContent = uiText(`Replace = remake only scene ${selected + 1} (last seed + 1) and keep every later scene. EXPERIMENTAL: the saved latent ending is pinned; inspect the visual and audio joins. Needs the same scene length and overlap as the saved scene. The old takes stay available in Saved chains.`);
        } else if (action === "VARY SELECTED") {
            help.textContent = uiText(all
                ? `Vary = last seed of scene ${selected + 1} plus 1, then remake that scene and every scene after it.`
                : `Vary = last seed of scene ${selected + 1} plus 1. Only this scene is remade. Earlier scenes stay. Later scenes need GENERATE NEXT.`);
        } else if (action?.startsWith("REGENERATE")) {
            const from = action === "REGENERATE LAST" ? "the last saved scene" : `scene ${selected + 1}`;
            help.textContent = uiText(all
                ? `Regenerate = same seed as last time. Remakes ${from} and every scene after it.`
                : `Regenerate = same seed as last time. Remakes only ${from}. Later scenes need GENERATE NEXT.`);
        } else help.textContent = uiText(all
            ? "Run generates all remaining scenes in order. Each scene is saved immediately; after a failure, the next Run resumes from the unfinished scene. When every scene is saved, Run generates nothing."
            : "Run generates the next unsaved scene. When every scene is saved, Run generates nothing: add a scene, or use REGENERATE SELECTED / VARY SELECTED to remake one.");
        // Remaking Scene 1 sends the saved Before scenes back to pending (they continue Scene 1).
        const remakesSceneOne = beforeCursor > 0 && (action === "REGENERATE LAST" ? cursor === 1
            : selected === 0 && ["REGENERATE SELECTED", "VARY SELECTED", "REPLACE SELECTED"].includes(action));
        if (remakesSceneOne) help.textContent += " " + uiText(`The ${beforeCursor} saved Before scene(s) continue Scene 1, so they become pending.`);
        if (widget(node, 'export_when_done')?.value === true && supportsAutoExport(action, beforeSel > 0))
            help.textContent+=' '+uiText('Export when done: export automatically after every scene card is saved. A failed scene stops export. Open Run report for timings and errors.');
    };
    box.append(help);
    const workspace = document.createElement("div"); workspace.className = "lf-workspace";
    const sidebar = document.createElement("div"); sidebar.className = "lf-sidebar";
    const search = document.createElement("input"); search.className = "lf-search"; search.placeholder = uiText("Find a scene…"); search.type = "search";
    const sceneList = document.createElement("div"); sceneList.className = "lf-scene-list";
    sceneList.setAttribute("role", "listbox"); sceneList.setAttribute("aria-label", uiText("Scenes"));
    search.addEventListener("keydown", e => e.stopPropagation());
    search.addEventListener("input", () => renderSceneList());
    const sceneActions = el("div", "lf-scene-actions"); sceneActions.append(addScene, addBefore, addBridge, removeAll);
    sidebar.append(el("div", "lf-section-label", "SCENES"), search, sceneList, sceneActions); addScene.className = "lf-primary";
    const main = document.createElement("div"); main.className = "lf-main";
    const promptHeading = document.createElement("div"); promptHeading.className = "lf-prompt-heading";
    const sceneName = document.createElement("input"); sceneName.placeholder = uiText("Scene name"); sceneName.setAttribute("aria-label", uiText("Scene name"));
    const selectedBadge = el("span", "lf-scene-badge");
    sceneName.addEventListener("keydown", e => e.stopPropagation());
    sceneName.addEventListener("change", () => { if(card()) { card().name = sceneName.value.trim() || (beforeSel ? beforeName(beforeSel) : `Scene ${selected+1}`); commit(); renderSceneList(); } });
    promptHeading.append(sceneName, selectedBadge, remove);
    const promptPane = el("div", "lf-prompt-pane");
    const promptLabel = el("div", "lf-field-heading"); promptLabel.append(el("strong", "", "Scene prompt"), el("span", "", "VIDEO / SOUND / MUSIC"));
    const findAssistant = () => nodes().find(n => n.comfyClass === "LongForgePromptAssistant" && n.mode === 0) || nodes().find(n => n.comfyClass === "LongForgePromptAssistant");
    const safeParseMediaState = raw => { try { const parsed = JSON.parse(raw || "[]"); return Array.isArray(parsed) ? parsed : []; } catch { return []; } };
    const draftButton = button(promptLabel, "Generate draft", async () => {
        const previewAssistant=node._lfContextOnly;const contextOnly=!!previewAssistant;delete node._lfContextOnly;
        if (!beforeSel && scenes[selected]?.imported === true) {
            message(uiText("This card describes the imported source video. Write continuation prompts in the following scenes."));
            return;
        }
        const assistant = contextOnly?previewAssistant:findAssistant();
        const renderer=nodes().find(n=>n.comfyClass==='LongForgeRender'&&sourceNode(n,'job')===node);
        const videoNode = (renderer?sourceNode(renderer,'video_settings'):null) || nodes().find(n => n.comfyClass === "LongForgeVideoSettings");
        const refsNode=renderer?sourceNode(renderer,'media'):null;
        if (!assistant || !videoNode) { message(uiText("Add the optional LongForge Prompt Assistant and Video & Continuity nodes.")); return; }
        if (!contextOnly && (widget(assistant,"backend")?.value||"NATIVE")==="NATIVE") {
            const textModel = sourceNode(assistant, "text_model");
            if (!textModel) { message(uiText("Connect a generation-capable ComfyUI text model (for example Gemma 4) to Prompt Assistant → text_model.")); return; }
            if (textModel.mode !== 0) { message(uiText(`Select a generation-capable text model (for example Gemma 4) in “${textModel.title || "Load CLIP"}” and enable that node (Ctrl+B), or choose another assistant backend.`)); return; }
        }
        if (!textarea.value.trim()) { message(uiText("Write a short idea for this scene before generating a draft.")); return; }
        if (!app.queuePrompt || historyBusy() || assistant._lfRequestBusy) { message(uiText("Wait for the current task to finish.")); return; }
        const request = widget(assistant, "request");
        if (!request) { message(uiText("The Prompt Assistant node is missing its request input.")); return; }
        const request_id = (Date.now() * 1000 + Math.floor(Math.random() * 1000)) % Number.MAX_SAFE_INTEGER;
        const beforeNumber = beforeSel, scene_index = beforeNumber || selected + 1;
        const originalScene=card(), originalText=textarea.value, originalProject=name(), originalNext=nextDraftPrompt();
        draftButton.disabled=true;
        let savedMap, mappedRefs;
        try { mappedRefs=await sceneRefmods.mapping(); savedMap=mappedRefs.mapping; }
        catch(error) {message(uiText(String(error)));draftButton.disabled=false;return;}
        if (beforeSel!==beforeNumber || (beforeSel||selected+1)!==scene_index || card()!==originalScene ||
                textarea.value!==originalText || name()!==originalProject || nextDraftPrompt()!==originalNext) {
            message(uiText('The selected scene changed. Generate a new draft.'));draftButton.disabled=false;return;
        }
        const context = {
            request_id, project_node_id: String(node.id), project: name(), scene_index,
            pipeline: widget(videoNode, "pipeline")?.value || "FL2VA",
            frame_guidance: beforeNumber ? 'none' : draftFrameGuidance(scene_index, scenes.length, videoNode, refsNode),
            frames: mappedRefs.timing.frames,
            timing_input: mappedRefs.timing_input,
            timing_estimated: mappedRefs.timing.estimated,
            brief: textarea.value, previous_prompt: beforeNumber ? '' : scenes[selected - 1]?.prompt || "",
            available_markers: [...(mappedRefs.native_markers ?? draftMarkers(scene_index, scenes.length, widget(videoNode, "pipeline")?.value, videoNode, refsNode)),...savedMap.map(m=>m.marker)],
            reference_map:savedMap.map(m=>`{refmod:${m.alias}} = ${m.marker} (${m.name})`).join('\n'),
        };
        if (beforeNumber) Object.assign(context, {direction:'before', next_prompt:originalNext.slice(0, 10000),
            next_window:mappedRefs.timing.next_window});
        const mediaNode=refsNode?mediaSource(refsNode,'reference_bundle'):null;
        context.allow_audio=widget(refsNode,'use_reference_audio')?.value!==false;
        context.media_state=mediaNode?.mode===0?String(widget(mediaNode,'media_state')?.value||'[]'):'[]';
        context.native_slots=mappedRefs.native_slots||{};context.overridden_slots=[];context.frame_files=[];
        if(context.pipeline==='REF2VA'){
            for(const [prefix,kind,limit]of [['ref_image','image',9],['ref_video','video',3],['ref_audio','audio',3]]){
                const group=kind==='image'?'ref_images':kind==='video'?'ref_videos':'ref_audios';
                for(let i=0;i<limit;i++){
                    const source=refsNode?mediaSource(refsNode,`${group}.${prefix}_${i}`):null;if(source?.mode!==0)continue;
                    const slot=`${kind}${i+1}`;context.overridden_slots.push(slot);
                    const file=kind==='image'?widget(source,'image')?.value:null,marker=context.native_slots[slot];
                    if(file&&marker)context.frame_files.push({file,marker});
                }
            }
        }
        context.roles=[];const count={picture:0,video:0,audio:0};
        for(const item of safeParseMediaState(context.media_state).filter(i=>i.enabled!==false)){
            if(['lock','bgm'].includes(item.audio_timing))continue;
            const kind=item.kind==='video'&&item.audio_mode==='audio_only'?'audio':item.kind;
            const slot=`${kind==='picture'?'image':kind}${++count[kind]}`,marker=context.native_slots[slot];
            if(marker&&!context.overridden_slots.includes(slot))context.roles.push({marker,role:item.role||'Generic',group:item.group||'',label:item.label||'',keep:item.keep||'',drop:item.drop||''});
            if(item.kind==='video'&&item.audio_mode==='standalone')count.audio++;
        }
        context.roles.push(...savedMap.map(m=>({marker:m.marker,role:m.role||'Generic',group:m.group||'',label:m.label||'',keep:m.keep||'',drop:m.drop||''})));
        context.refmod_settings=readRefmodSettings(renderer?sourceNode(renderer,'refmods'):null);context.scene=originalScene;
        context.native_counts=mappedRefs.native_counts ?? {image:context.available_markers.filter(x=>x.startsWith('<Picture ')).length-savedMap.filter(x=>x.kind==='image').length,
            video:context.available_markers.filter(x=>x.startsWith('<Video ')).length-savedMap.filter(x=>x.kind==='video').length,
            audio:context.available_markers.filter(x=>x.startsWith('<Audio ')).length-savedMap.filter(x=>x.kind==='audio').length};
        for(const [key,marker] of [['first_frame','<Picture 1>'],['last_frame',context.frame_guidance==='both'?'<Picture 2>':'<Picture 1>']]){
            const source=refsNode?mediaSource(refsNode,key):null;const file=source?.mode===0?widget(source,'image')?.value:null;
            if(file&&context.pipeline==='FL2VA'&&context.available_markers.includes(marker)&&((key==='first_frame'&&['first','both'].includes(context.frame_guidance))||(key==='last_frame'&&['last','both'].includes(context.frame_guidance))))context.frame_files.push({file,marker});
        }
        context.shots=Number(widget(assistant,'shots')?.value||0);context.shot_briefs=String(widget(assistant,'shot_briefs')?.value||'');
        if(contextOnly){
            context.kind='context_preview';
            assistant._lfContextRequest={request_id,signature:assistantSignature(assistant),projectNode:node,editor:JSON.stringify(historyView()),references:sceneRefmods.signature(),currentReferences:()=>sceneRefmods.signature()};
            assistant._lfRequestBusy=true;request.value=JSON.stringify(context);request.callback?.(request.value);
            try{const queued=await queueAssistantTask(assistant);if(queued===false)throw Error('Context preview was not queued.');}catch(error){assistant._lfContextError?.(String(error));}
            finally{request.value='{}';request.callback?.(request.value);draftButton.disabled=false;}return;
        }
        node._lfPendingDraft = {request_id, scene_index, before:beforeNumber, card:originalScene, nextPrompt:originalNext,
            assistantId:String(assistant.id), project: name(), original: textarea.value,
            assistantSignature:assistantSignature(assistant),
            pipeline: context.pipeline, referenceCount: context.available_markers.length, context, savedMap,
            referenceSignature:sceneRefmods.signature(), ready: false};
        draftSource.value = textarea.value; draftResult.value = ""; draftStatus.textContent = uiText("Generating a draft… Film generation is not running.");
        applyDraft.disabled = true; draftDialog.hidden = false; draftButton.disabled = true;
        assistant._lfRequestBusy = true;
        request.value = JSON.stringify(context); request.callback?.(request.value);
        let submitted = false;
        try {
            const queued = await queueAssistantTask(assistant);
            if (queued === false) throw new Error("The prompt-draft task was not queued.");
            submitted = true;
            if (node._lfPendingDraft?.request_id===request_id && !node._lfPendingDraft.ready) draftStatus.textContent = uiText("Draft queued. Wait for the text model…");
        } catch (error) { node._lfDraftError(error); }
        finally {
            request.value = "{}"; request.callback?.(request.value);
            if (!submitted) { assistant._lfRequestBusy = false; draftButton.disabled = false; }
            dirty();
        }
    });
    draftButton.title = uiText("Generate an editable H3 prompt draft with the selected assistant backend.");
    promptPane.append(promptLabel,textarea);
    const editing = el("div", "lf-edit-grid"); editing.append(promptPane, viewer);
    main.append(promptHeading, editing);
    const sceneRefmods=setupSceneRefmods({api,getScene:card,getIndex:()=>beforeSel ? 1 : selected,
        getSettings:()=>{
            const renderer=nodes().find(n=>n.comfyClass==='LongForgeRender'&&sourceNode(n,'job')===node);
            return readRefmodSettings(renderer?sourceNode(renderer,'refmods'):null);
        },getContext:()=>{
            const renderer=nodes().find(n=>n.comfyClass==='LongForgeRender'&&sourceNode(n,'job')===node);
            const videoNode=renderer?sourceNode(renderer,'video_settings'):null;
            const mediaNode=renderer?sourceNode(renderer,'media'):null;
            const pipeline=widget(videoNode,'pipeline')?.value||'FL2VA';
            const library=mediaSource(mediaNode ?? {},'reference_bundle');
            const guidance = beforeSel ? 'none' : draftFrameGuidance(selected+1,scenes.length,videoNode,mediaNode);
            const native_media={enabled:mediaNode?.mode===0,
                bundle_enabled:library?.mode===0,
                media_state:library?.mode===0 ? widget(library,'media_state')?.value||'[]' : '[]',
                reference_policy:widget(videoNode,'reference_policy')?.value||'EVERY SCENE',
                frame_guidance:guidance,
                // Dynamic slots may add an unused input while the map is in flight.
                // Fingerprint actual connections, not transient empty placeholders.
                sources:(mediaNode?.inputs||[]).filter(input=>input.link!=null).map(input=>{
                    const source=mediaSource(mediaNode,input.name);
                    return [input.name,input.link,source?.id,source?.mode,
                        (source?.widgets||[]).filter(w=>w.serialize!==false).map(w=>[w.name,w.value])];
                })};
            for(const [group,prefix,limit] of [['ref_images','ref_image',9],['ref_videos','ref_video',3],
                ['ref_video_audios','ref_video_audio',3],['ref_audios','ref_audio',3]]) {
                native_media[group]=Array.from({length:limit},(_,i)=>i).filter(i=>{
                    const source=mediaSource(mediaNode ?? {},`${group}.${prefix}_${i}`);
                    return source?.mode===0;
                });
            }
            const direction = beforeSel ? {before:true} : {};
            return {...direction,pipeline,allow_audio:widget(mediaNode,'use_reference_audio')?.value!==false,
                timing:{...direction,project:name(),head_revision:savedHead?.revision||null,index:beforeSel ? beforeSel-1 : selected,
                    story:(beforeSel ? befores : scenes).map(s=>Object.hasOwn(s,'duration_seconds')?{duration_seconds:s.duration_seconds}:{}),
                    video:Object.fromEntries(VIDEO_FIELDS.map(k=>[k,widget(videoNode,k)?.value]).filter(([,v])=>v!==undefined))},
                frames:Number(widget(videoNode,'frames')?.value||158),
                frame_guidance:guidance,
                previous_prompt:beforeSel ? '' : scenes[selected-1]?.prompt||'',
                native_media,
                counts:nativeCounts(draftMarkers(selected+1,scenes.length,pipeline,videoNode,mediaNode))};
        },changed:commit});
    main.append(sceneRefmods.element);
    function plannerGraph(){
        const renderer=nodes().find(n=>n.comfyClass==='LongForgeRender'&&sourceNode(n,'job')===node);
        const videoNode=renderer?sourceNode(renderer,'video_settings'):null;
        const refsNode=renderer?sourceNode(renderer,'media'):null;
        const assistant=findAssistant();
        return {renderer,videoNode,refsNode,assistant};
    }
    function plannerState(){
        const {videoNode,assistant}=plannerGraph();
        // Include connected source configuration and links as well as scalar settings.
        const {renderer}=plannerGraph(),refs=renderer?sourceNode(renderer,'media'):null;
        const connected=new Set(),pending=[videoNode,assistant,refs,renderer?sourceNode(renderer,'refmods'):null].filter(Boolean);
        while(pending.length){const n=pending.pop();if(connected.has(n))continue;connected.add(n);
            for(const input of n.inputs||[]){const source=sourceNode(n,input.name);if(source)pending.push(source);}}
        const graph=[...connected].map(n=>[
            n.id,n.comfyClass,n.mode,(n.widgets||[]).filter(w=>w.name!=='request'&&w.serialize!==false).map(w=>[w.name,w.value]),
            (n.inputs||[]).map(i=>[i.name,i.link])]);
        return {name:name(),head_revision:savedHead?.revision||null,cursor,editor:JSON.stringify(scenes),editor_revision:editorRevision,
            video:videoNode?.id,assistant:assistant?.id,graph};
    }
    async function plannerContexts(count,idea,request_id){
        const {renderer,videoNode,refsNode,assistant}=plannerGraph();
        if(!renderer||renderer.mode!==0||!videoNode||videoNode.mode!==0)throw Error('Add the optional LongForge Prompt Assistant and Video & Continuity nodes.');
        if((widget(assistant,'backend')?.value||'NATIVE')==='NATIVE'){
            const model=sourceNode(assistant,'text_model');
            if(!model||model.mode!==0)throw Error('Connect a generation-capable ComfyUI text model (for example Gemma 4) to Prompt Assistant → text_model.');
        }
        const contexts=[],pipeline=widget(videoNode,'pipeline')?.value||'FL2VA',total=cursor+count;
        const library=mediaSource(refsNode??{},'reference_bundle');
        const media_state=library?.mode===0?String(widget(library,'media_state')?.value||'[]'):'[]';
        const settings=readRefmodSettings(sourceNode(renderer,'refmods'));
        for(let i=0;i<count;i++){
            const index=cursor+i,scene=scenes[index]||{prompt:''};
            const guidance=draftFrameGuidance(index+1,total,videoNode,refsNode);
            const native_media={enabled:refsNode?.mode===0,media_state,
                reference_policy:widget(videoNode,'reference_policy')?.value||'EVERY SCENE',frame_guidance:guidance};
            for(const [group,prefix,limit]of [['ref_images','ref_image',9],['ref_videos','ref_video',3],['ref_video_audios','ref_video_audio',3],['ref_audios','ref_audio',3]])
                native_media[group]=Array.from({length:limit},(_,k)=>k).filter(k=>mediaSource(refsNode??{},`${group}.${prefix}_${k}`)?.mode===0);
            const mapped=await fetchRefmodMap(api,{settings,scene,index,pipeline,native_media,
                allow_audio:widget(refsNode,'use_reference_audio')?.value!==false,counts:nativeCounts(draftMarkers(index+1,total,pipeline,videoNode,refsNode))});
            const saved=mapped.mapping||[];
            const autoContinuity=(widget(videoNode,'continuity_mode')?.value||'MANUAL')!=='MANUAL';
            const plannedContext=autoContinuity?5:Number(widget(videoNode,'overlap_frames')?.value||22);
            const context={request_id,project:name(),scene_index:index+1,pipeline,frame_guidance:guidance,frames:158,
                brief:idea,previous_prompt:i===0?(scenes[index-1]?.prompt||''):'',context_frames:plannedContext,
                timing_estimated:autoContinuity,
                required_source_frames:plannedContext+(widget(videoNode,'audio_continuity')?.value!=='OFF'?Number(widget(videoNode,'audio_history_frames')?.value||0):0),
                available_markers:[...(mapped.native_markers||[]),...saved.map(m=>m.marker)],
                reference_map:saved.map(m=>`{refmod:${m.alias}} = ${m.marker} (${m.name})`).join('\n'),
                saved_aliases:saved.map(m=>({marker:m.marker,alias:m.alias})),
                allow_audio:widget(refsNode,'use_reference_audio')?.value!==false,
                media_state:refsNode?.mode===0?media_state:'[]',native_slots:mapped.native_slots||{},
                overridden_slots:[],frame_files:[],roles:[],refmod_settings:settings,scene,native_counts:nativeCounts(mapped.native_markers||[])};
            // Match vision inputs and role labels to the actual native/saved map for this card.
            if(pipeline==='REF2VA')for(const [group,prefix,kind,limit]of [['ref_images','ref_image','image',9],['ref_videos','ref_video','video',3],['ref_audios','ref_audio','audio',3]])
                for(let k=0;k<limit;k++){
                    const source=mediaSource(refsNode??{},`${group}.${prefix}_${k}`);if(source?.mode!==0)continue;
                    const slot=`${kind}${k+1}`,marker=context.native_slots[slot];context.overridden_slots.push(slot);
                    const file=kind==='image'?widget(source,'image')?.value:null;if(file&&marker)context.frame_files.push({file,marker});
                }
            const counters={picture:0,video:0,audio:0};
            for(const item of safeParseMediaState(context.media_state).filter(item=>item.enabled!==false)){
                if(['lock','bgm'].includes(item.audio_timing))continue;
                const kind=item.kind==='video'&&item.audio_mode==='audio_only'?'audio':item.kind;
                const slot=`${kind==='picture'?'image':kind}${++counters[kind]}`,marker=context.native_slots[slot];
                if(marker&&!context.overridden_slots.includes(slot))context.roles.push({marker,role:item.role||'Generic',group:item.group||'',label:item.label||'',keep:item.keep||'',drop:item.drop||''});
                if(item.kind==='video'&&item.audio_mode==='standalone')counters.audio++;
            }
            context.roles.push(...saved.map(m=>({marker:m.marker,role:m.role||'Generic',group:m.group||'',label:m.label||'',keep:m.keep||'',drop:m.drop||''})));
            for(const [key,marker]of [['first_frame','<Picture 1>'],['last_frame',guidance==='both'?'<Picture 2>':'<Picture 1>']]){
                const frame=mediaSource(refsNode??{},key),file=frame?.mode===0?widget(frame,'image')?.value:null;
                if(pipeline==='FL2VA'&&file&&context.available_markers.includes(marker)&&((key==='first_frame'&&['first','both'].includes(guidance))||(key==='last_frame'&&['last','both'].includes(guidance))))context.frame_files.push({file,marker});
            }
            contexts.push(context);
        }
        return contexts;
    }
    const filmPlanner=setupFilmPlanner({api,app,node,queueTask:queueAssistantTask,getState:plannerState,getAssistant:()=>plannerGraph().assistant,
        buildContexts:plannerContexts,busy:historyBusy,report:message,applyScenes:cards=>{
            // Pending cards beyond the scenario are never dropped silently.
            const extra=Math.max(0,scenes.length-cursor-cards.length);
            const keep=extra>0&&!window.confirm(uiText(`The scenario has ${cards.length} card(s), but ${extra} more pending card(s) follow it. `+
                `OK removes those ${extra} pending card(s). Cancel keeps them after the scenario.`));
            scenes=mergePlannedScenes(scenes,cursor,cards,!keep);
            selected=Math.min(cursor,scenes.length-1);widget(node,'action').value='GENERATE NEXT';commit();render();refreshVisibility();
        }});
    sidebar.insertBefore(filmPlanner.button,search);
    node._lfReceiveFilmPlan=result=>filmPlanner.receive(result);
    node._lfFilmPlanError=error=>filmPlanner.fail(error);
    workspace.append(sidebar, main);
    // Retain the internal selector for old extension hooks, but use scene cards in the panel.
    select.hidden = true; select.style.display = "none";
    seamLab = setupSeamLab({getName:name, getHead:() => savedHead,
        getEditorSignature: () => JSON.stringify(historyView()),
        refreshHead: () => node._lfSyncHead?.(),
        submit: async request => {
            const renderer = nodes().find(n => n.comfyClass === "LongForgeRender" && sourceNode(n, "job") === node);
            if (!renderer || renderer._lfRendering) throw new Error("Wait for the current render, then open Seam Lab again.");
            const hidden = widget(renderer, "seam_request"), action = widget(node, "action");
            if (!hidden) throw new Error("Reload ComfyUI after installing the complete LongForge node pack.");
            const previousAction = action.value;
            try {
                action.value = "SEAM LAB"; action.callback?.(action.value);
                hidden.value = JSON.stringify(request); hidden.callback?.(hidden.value);
                const stamp = widget(node, "run_stamp"); if (stamp) stamp.value = Date.now()%2147483647;
                const queued = await app.queuePrompt(0, 1, [String(renderer.id)]);
                if (queued === false) throw new Error("Seam preview task was not queued.");
            } finally { hidden.value = "{}"; action.value = previousAction; action.callback?.(action.value); dirty(); }
        },
        activate: (result, scene) => {
            // Restore the selected take's generation fields; keep other editor ideas.
            if (scenes[scene-1] && result.story?.[scene-1]) {
                const card = scenes[scene-1], saved = result.story[scene-1];
                card.prompt = saved.prompt;
                card.refmods = saved.refmods;
                if (Object.hasOwn(saved, 'duration_seconds')) card.duration_seconds = saved.duration_seconds;
                else delete card.duration_seconds;
            }
            setHead(result.head); selected = scene-1; commit(); render();
            const later = result.restorable_later_scenes;
            message(uiText(later ? `Saved take selected. This take already has a saved chain with ${later.scenes} scene(s): open Saved chains to restore it without generating, or continue with GENERATE NEXT.`
                : "Saved take selected. Continue with GENERATE NEXT to rebuild later scenes. The previous version stays in Saved chains."));
        }});
    node._lfReceiveSeams = result => seamLab.receive(result);
    node._lfSeamError = error => seamLab.fail(error);
    node._lfBridgePanel = setupBridgePanel({getWidget: () => widget(node, 'bridge_data'),
        getHead: () => savedHead, getScenes: () => scenes, getSelected: () => selected + 1,
        beforeSelected: () => beforeSel > 0, changed: dirty,
        getDraftState: () => { node.properties ??= {}; return node.properties.longforge_bridge_draft ??= {}; }});
    main.prepend(node._lfBridgePanel.element);
    box.replaceChildren(projects, info, workspace, help, seamLab.element, select, draftDialog, chainDialog,filmPlanner.element,runReport.element,checkDialog);
    function acceptBridgeHead(head) {
        const result = node._lfBridgePanel.accept(head);
        if (!result) return;
        if (result.invalid) {
            message(uiText('Bridge was saved, but the scene list could not be updated. Click Open project to load the new chain.'));
            return;
        }
        const action = widget(node, 'action');
        const idle = result.known && !result.edited && !beforeSel && selected + 1 === result.left && action?.value === 'BRIDGE';
        scenes = result.scenes;
        selected = idle ? result.scene - 1 : bridgedSelection(selected + 1, result.left, result.right) - 1;
        if (!idle || result.draftSaved) message(uiText(`Bridge saved as scene ${result.scene}.`
            + (result.edited ? ' Cards edited during generation were kept.' : '')
            + (result.draftSaved ? ' Your new Bridge draft is kept; reopen Bridge to continue editing it.' : '')));
        if (action?.value === 'BRIDGE') action.value = 'PREVIEW SELECTED';
        commit();
        refreshVisibility();
        return true;
    }
    function historyBusy() {
        return clearingScenes || nodes().some(n => n.comfyClass === "LongForgeRender" && sourceNode(n, "job") === node && n._lfRendering);
    }
    let dragFrom = null;
    function moveScene(from, to) {
        if (historyBusy() || from < cursor || from < 0 || from >= scenes.length) return;
        const [scene] = scenes.splice(from, 1);
        if (to > from) to -= 1;
        to = Math.max(cursor, Math.min(to, scenes.length));
        scenes.splice(to, 0, scene);
        selected = to; commit(); render();
    }
    function renderSceneList() {
        sceneList.replaceChildren();
        const query = search.value.toLowerCase().trim();
        // Film order: the earliest Before scene first, Before 1 right above Scene 1.
        for (let k = befores.length; k >= 1; k--) {
            const scene = befores[k - 1];
            if (query && !`b${k} ${beforeName(k)} ${scene.name} ${scene.prompt}`.toLowerCase().includes(query)) continue;
            const item = document.createElement("button"); item.className = "lf-scene-item lf-before-item";
            item.setAttribute("aria-selected", String(beforeSel === k)); item.setAttribute("role", "option");
            const title = el("strong", "", scene.name || beforeName(k));
            const badge = el("span", "", k <= beforeCursor ? "Saved" : k === beforeCursor + 1 ? "Next" : "Pending");
            const number = el("span", "lf-scene-number lf-before-number", `B${k}`);
            const visual = el('span', 'lf-scene-visual'); visual.append(number);
            const miniature = k <= beforeCursor ? beforeThumbs.get(k) : null;
            if (miniature) {
                const image = document.createElement('img');
                image.className = 'lf-scene-miniature'; image.alt = ''; image.loading = 'lazy'; image.decoding = 'async';
                image.onload = () => visual.classList.add('lf-has-miniature');
                image.onerror = () => { image.remove(); visual.classList.remove('lf-has-miniature'); };
                image.src = mediaUrl(miniature.image); visual.append(image);
            }
            const caption = el("div", "lf-scene-caption"); caption.append(title, badge);
            item.append(visual, caption);
            item.title = uiText(`${beforeName(k)} · leads into ${k > 1 ? beforeName(k - 1) : "Scene 1"}`);
            item.onclick = () => { beforeSel = k; commit(); render(); };
            sceneList.append(item);
        }
        scenes.forEach((scene, i) => {
            if (query && !`${i+1} ${scene.name} ${scene.prompt}`.toLowerCase().includes(query)) return;
            const item = document.createElement("button"); item.className = "lf-scene-item";
            item.setAttribute("aria-selected", String(!beforeSel && i === selected)); item.setAttribute("role", "option");
            const title = document.createElement("strong"); title.textContent = uiText(`${String(i+1).padStart(2,"0")}  ${scene.name || "Scene"}`);
            const badge = document.createElement("span"); badge.textContent = uiText(i < cursor ? "Saved" : i === cursor ? "Next" : "Pending");
            const number = el("span", "lf-scene-number", String(i+1).padStart(2,"0"));
            const visual = el('span', 'lf-scene-visual'); visual.append(number);
            const miniature = i < cursor ? sceneThumbnails.get(i + 1) : null;
            if (miniature) {
                const image = document.createElement('img');
                image.className = 'lf-scene-miniature'; image.alt = '';
                image.loading = 'lazy'; image.decoding = 'async';
                image.onload = () => visual.classList.add('lf-has-miniature');
                image.onerror = () => { image.remove(); visual.classList.remove('lf-has-miniature'); };
                image.src = mediaUrl(miniature.image);
                image.dataset.take = miniature.take;
                visual.append(image);
            }
            title.textContent = uiText(scene.name || "Scene");
            const caption = el("div", "lf-scene-caption"); caption.append(title, badge);
            item.append(visual, caption); item.onclick = () => { selected = i; if (beforeSel) { beforeSel = 0; commit(); } render(); };
            item.draggable = i >= cursor && !query && !historyBusy();
            if (item.draggable) {
                item.title = uiText("Drag to reorder this pending scene");
                item.addEventListener("dragstart", e => {
                    dragFrom = i; item.classList.add("lf-scene-item--dragging");
                    e.dataTransfer.effectAllowed = "move"; e.dataTransfer.setData("text/plain", String(i));
                });
                item.addEventListener("dragend", () => { dragFrom = null; item.classList.remove("lf-scene-item--dragging"); });
            }
            item.addEventListener("dragover", e => {
                if (dragFrom == null || i < cursor || historyBusy()) return;
                e.preventDefault(); e.dataTransfer.dropEffect = "move";
                const before = e.clientY < item.getBoundingClientRect().top + item.getBoundingClientRect().height / 2;
                item.classList.toggle("lf-scene-item--drop-before", before);
                item.classList.toggle("lf-scene-item--drop-after", !before);
            });
            item.addEventListener("dragleave", () => item.classList.remove("lf-scene-item--drop-before", "lf-scene-item--drop-after"));
            item.addEventListener("drop", e => {
                e.preventDefault(); item.classList.remove("lf-scene-item--drop-before", "lf-scene-item--drop-after");
                if (dragFrom == null || i < cursor) return;
                const before = e.clientY < item.getBoundingClientRect().top + item.getBoundingClientRect().height / 2;
                moveScene(dragFrom, before ? i : i + 1);
            });
            sceneList.append(item);
        });
    }
    function render(showVideo=false) {
        select.replaceChildren();
        if (beforeSel > befores.length) beforeSel = befores.length;
        remove.textContent = uiText(!beforeSel && scenes.length === 1 && cursor === 0 ? "Clear" : "Delete");
        remove.disabled = beforeSel ? false : !scenes.length;
        remove.title = uiText(beforeSel ? (beforeSel <= beforeCursor ? "Remove this saved Before scene and every earlier Before scene from the film"
                : "Remove this pending Before card from the list")
            : selected < cursor
            ? "Remove this saved scene and every scene after it from the film"
            : "Remove this pending scene from the list");
        const number = widget(node, "selected_scene"); if (number) number.value = selected + 1;
        scenes.forEach((scene, i) => {
            const option = document.createElement("option"); option.value = i;
            option.textContent = uiText(`${i+1}. ${scene.name || "Scene"}${i < cursor ? " · saved" : i === cursor ? " · next" : ""}`);
            select.append(option);
        });
        select.value = String(selected);
        const prompt = card()?.prompt ?? "";
        if (textarea.value !== prompt) textarea.value = prompt;
        textarea.disabled = beforeSel ? false : (!scenes.length || scenes[selected]?.imported===true);
        textarea.placeholder = uiText(beforeSel ? `${beforeName(beforeSel)} prompt. This scene happens before ${beforeSel > 1 ? beforeName(beforeSel - 1) : "Scene 1"} and must lead into its first frames.`
            : "Selected scene prompt. Use VIDEO / SOUND / MUSIC sections or a complete native H3 prompt.");

        if (document.activeElement !== sceneName) sceneName.value = card()?.name ?? "";
        sceneName.disabled = beforeSel ? false : !scenes.length;
        const saved = savedSelection(), next = beforeSel ? beforeSel === beforeCursor + 1 : selected === cursor;
        selectedBadge.textContent = uiText((beforeSel ? `B${beforeSel} · ` : "") + (saved ? "Saved" : next ? "Next" : "Pending"));
        selectedBadge.setAttribute("data-saved", String(saved));
        renderSceneList(); node._lfRefreshPlan();
        sceneRefmods.element.hidden = widget(node, 'action')?.value === 'BRIDGE';
        sceneRefmods.restore();
        const autoExport = widget(node, "export_when_done");
        const showAuto = supportsAutoExport(widget(node, "action")?.value, beforeSel > 0);
        if (autoExport && autoExport.hidden === showAuto) refreshVisibility();
        refreshScenePreview(showVideo);
    }
    select.onchange = () => { selected = Number(select.value); render(); };
    node._lfEditorSignature=()=>JSON.stringify(historyView());
    node._lfPreviewAssistantContext=assistant=>{
        if(assistant?.mode!==0)return;
        if(widget(node,'action')?.value==='BRIDGE'){
            message(uiText('Bridge uses a separate manual prompt. Prompt Assistant does not yet prepare a draft or context for both saved endpoints.'));
            return;
        }
        node._lfContextOnly=assistant;draftButton.click();delete node._lfContextOnly;
    };
    const dom = node.addDOMWidget("scene_editor", "div", box, { serialize: false, getMinHeight: () => 580 });
    dom.serialize = false;
    node._lfFitEditor = () => {
        if (node.setSize && node.size) node.setSize([node.size[0], Math.max(node.size[1], 755)]);
    };
    // The DOM widget's container owns the available height. Fill that rectangle
    // instead of subtracting a fixed header allowance from the node height.
    box.style.height = '100%';
    box.style.maxHeight = '100%';
    node._lfFitEditor();
    node._lfRestore = () => {
        replaceStory(null, false);
        try {
            const data = JSON.parse(raw.value);
            if (!Array.isArray(data) || data.some(scene => !scene || typeof scene.prompt !== "string")) throw new Error("Invalid scenes");
            scenes = data.length ? data : [emptyScene()];
            if (!data.length) commit();
            selected = Math.max(0, Number(widget(node, "selected_scene")?.value ?? 1) - 1);
        } catch { scenes = []; message(uiText("Invalid scene data. Open a saved project or reload the workflow.")); }
        try {
            const data = JSON.parse(beforeRaw?.value || "[]");
            if (!Array.isArray(data) || data.some(item => !item || typeof item.prompt !== "string")) throw new Error("Invalid Before cards");
            befores = data;
            beforeSel = Math.max(0, Math.min(befores.length, Number(beforeNumber?.value ?? 0) || 0));
        } catch { befores = []; beforeSel = 0; message(uiText("Invalid Before scene data. Open the saved project or reload the workflow.")); }
        selected = Math.min(selected, Math.max(0, scenes.length - 1)); render(); visible(raw, false);
    };
    node._lfSyncHead = async () => {
        const requestedName = name(), serial = ++requestSerial;
        try {
            const response = await api.fetchApi(`/longforge_unified/project?name=${encodeURIComponent(requestedName)}`);
            const result = await response.json();
            if (response.ok && requestedName === name() && serial === requestSerial) {
                recoverBtn.hidden = !(result.can_recover ?? result.recoverable ?? result.legacy);
                if (result.broken && node._lfBrokenShown !== result.broken) { node._lfBrokenShown = result.broken; message(uiText(result.broken)); }
                // Loading a workflow or MP4 must preserve its draft and settings.
                // Open project is the explicit operation that restores disk state.
                acceptBridgeHead(result.head);
                setHead(result.head, result.before);
                if (result.before?.broken && node._lfBeforeBrokenShown !== result.before.broken) {
                    node._lfBeforeBrokenShown = result.before.broken; message(uiText(`Before scenes: ${result.before.broken}`));
                }
                render();
            }
        } catch { /* A draft remains usable if no backend connection is available. */ }
    };
    node._lfProgress = head => {
        // Bridge can reach the editor first via progress or project sync, then
        // again via the render result. Keep the card that the first merge selected,
        // even between the user's click and the first keystroke. Still refresh the
        // head and preview below. A different revision gets normal selection rules.
        const repeatBridge = head?.bridge?.source_revision && head.revision &&
            head.revision === savedHead?.revision &&
            head.bridge.source_revision === savedHead?.bridge?.source_revision;
        const bridged = acceptBridgeHead(head) || repeatBridge;
        requestSerial++; openProject.disabled = false; openProject.textContent = uiText("Open project");
        const wasViewingPending = selected >= cursor;
        // An import replaces only card 1; prompts typed while it encoded are kept.
        if(head?.story?.[0]?.imported && widget(node,'action')?.value==='IMPORT VIDEO'){scenes=[head.story[0],...scenes.slice(1)];raw.value=JSON.stringify(scenes);}
        const wasViewingPendingBefore = beforeSel > beforeCursor;
        setHead(head);
        if (head?.before?.cursor) node._lfRefreshBeforeSeconds?.();
        if (widget(node, "action")?.value === "GENERATE BEFORE") {
            if (!bridged && wasViewingPendingBefore && document.activeElement !== textarea && document.activeElement !== sceneName)
                beforeSel = Math.max(1, Math.min(beforeCursor, befores.length));
        } else if (!bridged && !beforeSel && wasViewingPending && !String(widget(node, "action")?.value).startsWith("REGENERATE") && widget(node,'action')?.value!=='VARY SELECTED' && widget(node,'action')?.value!=='REPLACE SELECTED' && document.activeElement !== textarea && document.activeElement !== sceneName) selected = Math.min(Math.max(0, cursor-1), Math.max(0, scenes.length-1));
        render(true);
    };
    wrap(widget(node, "project_name"), () => {
        runReport.reset(); replaceStory();
        requestSerial++; openProject.disabled = false; openProject.textContent = uiText("Open project"); recoverBtn.hidden = true; setHead(null); render();
        // Read the saved head (drafts are kept) so remaking a saved scene still asks first.
        node._lfSyncHead?.();
    });
    const removed = node.onRemoved;
    node.onRemoved = function () {
        runReport.dispose();
        requestSerial++; previewSerial++;
        sceneThumbnails.dispose();
        node._lfPendingDraft = null;
        filmPlanner.dispose();frameCut.dispose();exportTrim.dispose();retake.dispose();
        videoPreview.pause?.(); videoPreview.removeAttribute?.("src"); videoPreview.load?.();
        thumb.removeAttribute?.("src");
        seamLab?.dispose();
        sceneRefmods.dispose();
        return removed?.apply(this, arguments);
    };
    node._lfRestore();
}

app.registerExtension({
    name: "LongForge.Unified.Controls",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        localizeDefinition(nodeData);
        if (nodeData.name.startsWith("LongForge")) {
            const serialized = nodeType.prototype.onSerialize;
            nodeType.prototype.onSerialize = function (info) {
                serialized?.apply(this, arguments);
                saveWidgetValues(this, info);
            };
        }
        if (nodeData.name === 'LongForgeH3NativeCache') {
            const configured = nodeType.prototype.onConfigure;
            nodeType.prototype.onConfigure = function(info) {
                const values = repairCacheData(info);
                const result = configured?.apply(this, arguments);
                for (const key of CACHE_FIELDS) {
                    const control = widget(this, key);
                    if (control) control.value = values[key];
                }
                refreshVisibility();
                return result;
            };
        }
        if(['LongForgeHQFinish','LongForgeSourceVideo','LongForgeExportSettings'].includes(nodeData.name)){
            const created=nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated=function(){const r=created?.apply(this,arguments);
                if(nodeData.name==='LongForgeHQFinish')setupHQOptions(this);
                else if(nodeData.name==='LongForgeSourceVideo')setupSourceVideo(this,app,api);
                else setupExportOptions(this);return r;};
            const configured=nodeType.prototype.onConfigure;
            nodeType.prototype.onConfigure=function(info){const r=configured?.apply(this,arguments);
                if(nodeData.name==='LongForgeHQFinish')for(const [index,key] of HQ_FIELDS.entries()){
                    const w=widget(this,key),value=info?.widgets_values_named?.[key]??info?.widgets_values?.[index];
                    if(w&&value!==undefined)w.value=value;
                    else if(w&&key==='target_megapixels')w.value=0;
                    else if(w&&key==='refine_audio')w.value='FROZEN';
                    else if(w&&Object.hasOwn(FILM_DEFAULTS,key))w.value=FILM_DEFAULTS[key];
                }
                if(nodeData.name==='LongForgeExportSettings')for(const [key,index,value]of [['loop_mode',6,'OFF'],['loop_seconds',7,1],['loop_audio',8,'CROSSFADE'],['color_drift',9,'OFF'],['color_strength',10,0.5],['color_reference_scene',11,1],['audio_master',12,'AUTO'],['audio_bitrate',13,'192k'],['audio_mastering',14,'OFF']]){
                    const w=widget(this,key);if(w)w.value=info?.widgets_values_named?.[key]??info?.widgets_values?.[index]??value;
                }
                this._lfOptionsRefresh?.();return r;};
        }
        if (nodeData.name === "LongForgeMediaLoader") {
            const created = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () { const r = created?.apply(this, arguments); setupMediaLoader(this, app, api); return r; };
            const configured = nodeType.prototype.onConfigure;
            nodeType.prototype.onConfigure = function () { const r = configured?.apply(this, arguments); this._lfRestoreMedia?.(); return r; };
        }
        if(nodeData.name==='LongForgeRefModCreate') {
            const created=nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated=function(){const r=created?.apply(this,arguments);setupRefmodStudio(this);return r;};
            const configured=nodeType.prototype.onConfigure;
            nodeType.prototype.onConfigure=function(info){
                const values=info.widgets_values||[];
                const fields=values.length<=11?STUDIO_FIELDS.slice(0,11):
                    ['CREATE','INSPECT','REPACK','FIX CONFIG','CURVE GRAPH'].includes(values[1]) &&
                    ['IMAGES','VIDEO','AUDIO','MIXED'].includes(values[3])?
                    ['enabled','operation',...STUDIO_FIELDS.filter(k=>!['enabled','operation'].includes(k))]:STUDIO_FIELDS;
                const named={...Object.fromEntries(fields.map((key,i)=>[key,values[i]])),...info.widgets_values_named};
                const r=configured?.apply(this,arguments);
                for(const [key,value]of Object.entries(named)){const w=widget(this,key);if(w&&value!==undefined)w.value=value;}
                if(named.operation===undefined)widget(this,'operation').value='CREATE';
                this._lfStudioRefresh?.();return r;
            };
            const connections=nodeType.prototype.onConnectionsChange;
            nodeType.prototype.onConnectionsChange=function(){const r=connections?.apply(this,arguments);setTimeout(()=>this._lfStudioRefresh?.(),0);return r;};
        }
        if (nodeData.name === 'LongForgeRefMods') {
            const created=nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated=function(){const r=created?.apply(this,arguments);setupRefmodLibrary(this,app,api);return r;};
            const configured=nodeType.prototype.onConfigure;
            nodeType.prototype.onConfigure=function(){const r=configured?.apply(this,arguments);this._lfRestoreRefmods?.();return r;};
        }
        if (["LongForgeRender", "LongForgeReferences", "LongForgeVideoSettings"].includes(nodeData.name)) {
            const connectionsChanged = nodeType.prototype.onConnectionsChange;
            nodeType.prototype.onConnectionsChange = function () {
                const r = connectionsChanged?.apply(this, arguments);
                setTimeout(() => { this._lfRefreshSettings?.(); refreshVisibility(); }, 0);
                return r;
            };
        }
        if (nodeData.name === "LongForgeVideoSettings") {
            const created = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () { const r = created?.apply(this, arguments); setupVideoSettings(this); return r; };
            const configured = nodeType.prototype.onConfigure;
            nodeType.prototype.onConfigure = function (info) {
                const invalid = repairVideoData(info);
                const r = configured?.apply(this, arguments);
                for (const key of VIDEO_FIELDS) {
                    const w = widget(this, key);
                    if (w) w.value = info.widgets_values_named[key];
                }
                this._lfRefreshSettings?.(); refreshVisibility(); warnVideoRecovery(invalid);
                return r;
            };
        }
        if (nodeData.name === "LongForgeSampling") {
            const configured = nodeType.prototype.onConfigure;
            nodeType.prototype.onConfigure = function (info) {
                const repaired = repairSamplingData(info);
                const r = configured?.apply(this, arguments);
                for (const key of SAMPLING_FIELDS) {
                    const w = widget(this, key);
                    if (w && info.widgets_values_named[key] !== undefined) w.value = info.widgets_values_named[key];
                }
                if (repaired) message(uiText("Repaired legacy sampling fields. Check shift_video and shift_audio: the original values may have shifted."));
                return r;
            };
        }
        if (nodeData.name === "LongForgeProject") {
            const created = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () { const r = created?.apply(this, arguments); setupEditor(this); return r; };
            const configured = nodeType.prototype.onConfigure;
            nodeType.prototype.onConfigure = function (info) { const r = configured?.apply(this, arguments);
                const w=widget(this,'export_when_done');if(w)w.value=info?.widgets_values_named?.export_when_done??info?.widgets_values?.[6]??false;
                this._lfRestore?.(); this._lfFitEditor?.(); refreshVisibility(); return r; };
        }
        if (nodeData.name === "LongForgePromptAssistant") {
            const created = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const r = created?.apply(this, arguments);
                visible(widget(this, "request"), false);setupAssistant(this);return r;
            };
            const configured = nodeType.prototype.onConfigure;
            nodeType.prototype.onConfigure = function () {
                const r = configured?.apply(this, arguments);
                const request = widget(this, "request"); if (request) request.value = "{}";
                visible(request, false);this._lfOptionsRefresh?.();return r;
            };
            const executed = nodeType.prototype.onExecuted;
            nodeType.prototype.onExecuted = function (msg) {
                const r = executed?.apply(this, arguments);
                receiveAssistantResult(this, this._lfTask, msg);
                return r;
            };
        }
        if (nodeData.name === "LongForgeReferences") {
            const created = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () { const r = created?.apply(this, arguments); setupAliases(this); return r; };
            const configured = nodeType.prototype.onConfigure;
            nodeType.prototype.onConfigure = function () { const r = configured?.apply(this, arguments); this._lfRestoreAliases?.(); refreshVisibility(); return r; };
        }
        if (nodeData.name === "LongForgeRender") {
            const configured = nodeType.prototype.onConfigure;
            nodeType.prototype.onConfigure = function (info) {
                const r = configured?.apply(this, arguments);
                const mode = info.widgets_values_named?.metadata_mode ?? info.widgets_values?.[6] ?? "RECOVERY";
                if (widget(this, "metadata_mode")) widget(this, "metadata_mode").value = ["RECOVERY", "NONE"].includes(mode) ? mode : "RECOVERY";
                const seamRequest = widget(this, "seam_request"); if (seamRequest) seamRequest.value = "{}";
                visible(seamRequest, false);
                return r;
            };
            const created = nodeType.prototype.onNodeCreated;
            nodeType.prototype.onNodeCreated = function () {
                const r = created?.apply(this, arguments);
                visible(widget(this, "seam_request"), false);
                const advanced = this.addWidget("button", "advanced_export_audio", null, () => {
                    this.properties ??= {};
                    this.properties.longforge_advanced_export = !this.properties.longforge_advanced_export;
                    advanced.label = uiText(this.properties.longforge_advanced_export ? "Hide advanced audio export" : "Advanced audio export");
                    refreshVisibility();
                    if (this.computeSize && this.setSize) this.setSize([this.size[0], this.computeSize()[1]]);
                }, {serialize: false});
                advanced.serialize = false;
                advanced.label = uiText("Advanced audio export");
                setupRenderPanel(this); return r;
            };
            const executed = nodeType.prototype.onExecuted;
            nodeType.prototype.onExecuted = function (message) {
                const r = executed?.apply(this, arguments);
                receiveRenderResult(this, message.longforge?.[0]);
                return r;
            };
        }
    },
    async beforeConfigureGraph(data) {
        configureGuideStyles(data);
        for(const group of data.groups??[])if(group.title)group.title=uiText(group.title);
        let repaired = false;
        // Repair the empty external loader shipped in the preceding release.
        const external = (data.nodes ?? []).filter(n => n.type === "MiniMaxH3MediaLoader");
        if (external.length) {
            try {
                const response = await api.fetchApi("/object_info/MiniMaxH3MediaLoader");
                const available = await response.json();
                if (response.ok && !available.MiniMaxH3MediaLoader) for (const node of external) {
                    const state = node.widgets_values_named?.media_state ?? node.widgets_values?.[0] ?? "[]";
                    if (JSON.parse(state).length === 0) {
                        node.type = "LongForgeMediaLoader"; node.properties = {"Node name for S&R":node.type};
                        node.widgets_values = ["[]"]; node.widgets_values_named = {media_state:"[]"};
                        node.title = uiText("REFERENCE MEDIA · LongForge");
                    }
                }
            } catch { /* Leave nonempty/unknown external states unchanged. */ }
        }
        const graphs = [data, ...(data.definitions?.subgraphs ?? [])];
        for (const graph of graphs) fixRTXSocketLayout(graph);
        for (const graph of graphs) for (const node of graph.nodes ?? []) {
            if (node.type === 'LongForgeH3NativeCache') repairCacheData(node);
            if (node.type === "LongForgeVideoSettings") warnVideoRecovery(repairVideoData(node));
            if (node.type === "LongForgeSampling") repaired = repairSamplingData(node) || repaired;
            if (node.type === "LongForgeReferences") {
                const aliases = node.widgets_values_named?.aliases ?? node.widgets_values?.[0] ?? "";
                const enabled = node.widgets_values_named?.use_reference_audio ?? node.widgets_values?.[1] ?? true;
                node.widgets_values = [aliases, enabled];
                node.widgets_values_named = {aliases, use_reference_audio: enabled};
            }
        }
        if (repaired) message(uiText("Repaired legacy sampling fields. Check shift_video and shift_audio: the original values may have shifted."));
    },
    nodeCreated(node) {
        styleInstructionNote(node);
        if (node.comfyClass === 'LongForgeRTXSettings') visible(widget(node, 'config'), false);
        if (!String(node.comfyClass).startsWith("LongForge")) return;
        // A loaded workflow's configure() restores the saved size after this.
        minimumNodeWidth(node);
        paintLongForgeNode(node);
        bindControlVisibility(node);
        setTimeout(refreshVisibility, 0);
    },
    setup() {
        if (!app._lfRTXPromptWrapped && typeof app.graphToPrompt === 'function') {
            app._lfRTXPromptWrapped = true;
            const graphToPrompt = app.graphToPrompt.bind(app);
            app.graphToPrompt = async (...args) => prepareRTXPrompt(await graphToPrompt(...args));
        }
        document.addEventListener('wheel',scrollInstructionNote,{capture:true,passive:true});
        if(!api._lfAssistantQueueWrapped&&api.queuePrompt){
            api._lfAssistantQueueWrapped=true;
            const queue=api.queuePrompt.bind(api);
            api.queuePrompt=async function(...args){
                const captured=[];
                for(const assistant of nodes())if(assistant.comfyClass==='LongForgePromptAssistant'&&assistant._lfRequestBusy){
                    let request;try{request=JSON.parse(args[1]?.output?.[String(assistant.id)]?.inputs?.request||'{}');}catch{continue;}
                    if(!request.request_id)continue;
                    const task={request_id:request.request_id,project_node_id:String(request.project_node_id),
                        kind:request.kind,scene_index:request.scene_index,dependencies:assistantDependencies(assistant),prompt_id:null,events:[]};
                    assistant._lfTask=task;captured.push([assistant,task]);
                }
                const response=await queue(...args);
                for(const [assistant,task]of captured)if(assistant._lfTask===task){
                    task.prompt_id=response?.prompt_id;
                    const early=task.events.find(e=>String(e.detail.prompt_id)===String(task.prompt_id));
                    task.events=[];
                    if(early)finishAssistantTask(assistant,early.detail,early.name);
                }
                // The status/finished event can precede the queue HTTP response.
                reconcileAssistantQueue({soon:true});
                return response;
            };
        }
        if (!app._lfQueueWrapped && app.queuePrompt) {
            app._lfQueueWrapped = true;
            const original = app.queuePrompt.bind(app);
            app.queuePrompt = async function (...args) {
                // Commit pending control refreshes before inspecting project history.
                for (const n of nodes()) flushWidgetBindings(n);
                for (const n of nodes()) n._lfFlush?.();
                const targets = queueTargets(args[2]);
                let prompt = null;
                if (nodes().some(n => n._lfNeedsRunCheck?.())) {
                    try { prompt = (await app.graphToPrompt?.())?.output ?? null; } catch { prompt = null; }
                }
                for (const n of nodes()) if (n._lfConfirmRun && !n._lfConfirmRun(targets, prompt)) return false;
                return original.apply(this, args);
            };
        }
    },
    async afterConfigureGraph() {
        for (const n of nodes()) {
            styleInstructionNote(n);
            paintLongForgeNode(n);
            restoreWidgetBindings(n);
            if (String(n.comfyClass).startsWith("LongForge")) bindControlVisibility(n);
            n._lfRestore?.();
            n._lfSyncHead?.();
            n._lfRefreshSettings?.();
            localizeNode(n);
        }
        refreshVisibility();
    },
});
api.addEventListener("longforge.progress", event => {
    for (const node of nodes()) if (node.comfyClass === "LongForgeProject" && widget(node, "project_name")?.value === event.detail.project) node._lfProgress?.(event.detail.head);
});
api.addEventListener('status', () => reconcileAssistantQueue({soon:true}));
// New frontends can filter node.onExecuted for direct API submissions. Route
// our own matching response explicitly, without changing other nodes/routes.
api.addEventListener('executed', event => {
    const detail = event.detail || {};
    for (const assistant of nodes()) {
        if (assistant.comfyClass !== 'LongForgePromptAssistant' || String(assistant.id) !== String(detail.node)) continue;
        const task = assistant._lfTask;
        if (!task?.prompt_id || String(task.prompt_id) !== String(detail.prompt_id)) continue;
        receiveAssistantResult(assistant, task, detail.output);
    }
    for (const renderer of nodes()) if (renderer.comfyClass === 'LongForgeRender' && String(renderer.id) === String(detail.node)) {
        receiveRenderResult(renderer, detail.output?.longforge?.[0], detail.prompt_id);
    }
});

// Execution feedback stays on the matching output node, including older graphs.
api.addEventListener("longforge.phase", event => {
    for (const n of nodes()) if (n.comfyClass === "LongForgeRender" && String(n.id) === String(event.detail.node)) beginRenderTask(n, event.detail);
});
api.addEventListener("progress", event => {
    for (const n of nodes()) if (n.comfyClass === "LongForgeRender" && String(n.id) === String(event.detail.node)) n._lfRenderSampling?.(event.detail);
});
for (const eventName of ["execution_error", "execution_interrupted"]) api.addEventListener(eventName, event => {
    for(const assistant of nodes())if(assistant.comfyClass==='LongForgePromptAssistant'&&assistant._lfRequestBusy){
        const task=assistant._lfTask,detail=event.detail||{};if(!task)continue;
        if(detail.prompt_id!=null){
            if(task.prompt_id!=null){
                if(String(detail.prompt_id)===String(task.prompt_id))finishAssistantTask(assistant,detail,eventName);
            }else if(detail.node_id==null||task.dependencies.has(String(detail.node_id))){
                task.events.push({detail,name:eventName});
            }
        }else if(detail.node_id!=null&&task.dependencies.has(String(detail.node_id))){
            finishAssistantTask(assistant,detail,eventName);
        }
    }
    for (const n of nodes()) if (n.comfyClass === "LongForgeProject") {
        // A Seam Lab request runs this project's Render branch: the renderer and every node
        // it reads (VAE loaders, settings). An unrelated task's error (a Prompt Assistant
        // draft) must not cancel it; an error inside that branch must always release it.
        const renderer = nodes().find(r => r.comfyClass === "LongForgeRender" && sourceNode(r, "job") === n);
        // Tracked renders are handled below, only by their exact prompt ID.
        if (renderer?._lfRenderTask) continue;
        if (event.detail.node_id != null && !renderBranchIds(renderer).has(String(event.detail.node_id))) continue;
        n._lfSeamError?.(event.detail.exception_message || eventName);
        // A scene can already be committed when Stop interrupts its preview.
        // Synchronize the saved Bridge before another Run can repeat the request.
        if (renderer?._lfRendering && n._lfBridgePanel?.hasPending()) n._lfSyncHead?.();
    }
    for (const n of nodes()) if (n.comfyClass === "LongForgeRender" && n._lfRendering) {
        const task = n._lfRenderTask;
        if (task) {
            if (event.detail.prompt_id != null && String(event.detail.prompt_id) === task.prompt_id)
                finishRenderTask(n, task, event.detail, eventName);
            continue;
        }
        if (event.detail.node_id != null && String(n.id) !== String(event.detail.node_id)) continue;
        if (eventName === "execution_interrupted") n._lfRenderInterrupted?.(); else n._lfRenderError?.(event.detail.exception_message);
    }
});
