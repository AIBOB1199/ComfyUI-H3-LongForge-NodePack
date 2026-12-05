import { uiText } from './localization.js';

export const NODE_TITLES = {
    LongForgeProject:'LongForge · Project',
    LongForgePromptAssistant:'LongForge · Prompt Assistant',
    LongForgeVideoSettings:'LongForge · Video & Continuity',
    LongForgeSampling:'LongForge · Sampling',
    LongForgeSemanticBridge:'LongForge · Semantic Bridge',
    LongForgeH3NativeCache:'LongForge · Native Cache',
    LongForgeHQFinish:'LongForge · HQ Finish',
    LongForgeMediaLoader:'LongForge · Media',
    LongForgeReferences:'LongForge · References',
    LongForgeRefMods:'LongForge · RefMod Library',
    LongForgeRefModCreate:'LongForge · RefMod Studio',
    LongForgeRender:'LongForge · Render & Export',
    LongForgeSourceVideo:'LongForge · Source Video',
    LongForgeExportSettings:'LongForge · Export',
    LongForgeInterpolationLoader:'LongForge · Interpolation',
    LongForgeH3RefModMaskList:'LongForge · RefMod Masks',
    LongForgeH3RefModBundleSave:'LongForge · Save RefMod Bundle',
    LongForgeH3RefModTextEncode:'LongForge · RefMod Text Encode',
    LongForgeH3RefModSave:'LongForge · Save RefMod',
    LongForgeH3RefModMasterExtract:'LongForge · Create RefMod Master',
    LongForgeH3RefModInspect:'LongForge · Inspect RefMod',
    LongForgeH3RefModAudioExtract:'LongForge · Extract Audio RefMod',
    LongForgeH3RefModExtract:'LongForge · Extract RefMod',
    LongForgeH3RefModFolderLoader:'LongForge · RefMod Folder',
    LongForgeH3RefModsLoader:'LongForge · Load RefMods',
    LongForgeH3RefModsAxis:'LongForge · RefMod Axis',
    LongForgeH3RefModApply:'LongForge · Apply RefMods',
    LongForgeH3RefModStepCurve:'LongForge · RefMod Step Curve',
    LongForgeH3RefModConfig:'LongForge · RefMod Config',
    LongForgeH3RefModContinuumBridge:'LongForge · RefMod Continuum Bridge',
    LongForgeH3RefModBridgeDisarm:'LongForge · Disarm RefMod Bridge',
};
const STUDIO_RUN_LABEL = 'Run Studio action';
const FIELDS = {
    project_name:'Project name', action:'Action', run_mode:'Scenes per run',
    scene_data:'Scene data', selected_scene:'Scene', run_stamp:'Run stamp', export_when_done:'Export when done',
    loop_mode:'Loop export (experimental)', loop_seconds:'Loop transition (s)', loop_audio:'Loop audio',
    color_drift:'Color drift', color_strength:'Color drift strength', color_reference_scene:'Color reference scene',
    job:'Job', text_model:'Text model', request:'Request',
    max_length:'Max tokens', temperature:'Temperature', backend:'Backend',
    local_model:'Local model', mmproj:'GGUF vision projector',
    server_url:'Server URL', server_model:'Server model',
    vision:'Vision', max_images:'Image budget', tail_frames:'Continuity frames',
    instruction_mode:'Writing instructions', custom_instructions:'Custom instructions',
    context_story:'Include adjacent prompt', context_references:'Include reference pictures', context_tail:'Include continuity frames',
    shots:'Shots (0 = auto)', shot_briefs:'Shot ideas', draft:'Draft',
    pipeline:'Pipeline', width:'Width', height:'Height', frames:'Window frames',
    overlap_frames:'Overlap frames', continuity_mode:'Context mode',
    continuation_method:'Continuation', audio_continuity:'Audio continuity',
    audio_history_frames:'Audio history frames', audio_soft_steps:'SOFT audio tokens',
    geiru_drop:'Geiru Drop · 17 frames', sound_release:'Sound Release',
    reference_policy:'Reference policy', ref_image_size:'Reference image size',
    last_frame_usage:'Last frame', duration_mode:'Duration mode',
    new_seconds:'New duration (s)', video_settings:'Video settings',
    steps:'Steps', sampler:'Sampler', scheduler:'Scheduler',
    denoise:'Denoise', cfg:'CFG', seed:'Seed', increment_seed:'Increment seed per scene',
    shift_video:'Video shift', shift_audio:'Audio shift', sampling:'Sampling',
    adapter:'Adapter · models/semantic_bridge', token_scope:'Token scope',
    model:'Model', enabled:'Enabled', enable:'Enable',
    profile:'Profile', video_threshold:'Video threshold',
    cache_method:'Cache method', block_threshold:'BLOCK threshold', block_metric_stride:'BLOCK metric stride',
    block_start_percent:'BLOCK window start', block_end_percent:'BLOCK window end',
    block_max_consecutive:'BLOCK max reuses', block_cache_device:'BLOCK storage',
    allow_veda:'BLOCK + VEDA (experimental)',
    console_report:'Console report', reference_fps:'Ref FPS',
    audio_threshold:'Audio threshold', max_consecutive:'Max skips',
    start_percent:'Window start', end_percent:'Window end', warmup:'Warmup',
    video_budget:'Video budget', audio_budget:'Audio budget', report:'Report',
    mode:'Mode', model_name:'Model name', scale:'Scale',
    target_width:'Exact width', target_height:'Exact height', precision:'Precision',
    temporal_chunking:'Temporal chunks', refine_steps:'Refine steps',
    refine_denoise:'Refine denoise', refine_sampler:'Refine sampler',
    refine_scheduler:'Refine scheduler', refine_cfg:'Refine CFG',
    refine_memory:'Refine memory', tile_size:'Tile size (px)',
    refine_chunk_tokens:'Chunk tokens', memory_budget_mb:'Memory budget (MB)',
    reencode_endpoints:'HQ endpoints', target_megapixels:'Target MP', refine_audio:'Refine audio', refiner_model:'Refiner model',
    hq_settings:'HQ settings', media_state:'Media list',
    media:'Media', aliases:'Aliases', use_reference_audio:'Reference audio',
    first_frame:'First frame', last_frame:'Last frame',
    refmods:'RefMod', selected_refmods:'Selected', library_state:'RefMod list',
    max_total_tokens:'Total token budget', policy:'Policy',
    export_crf:'Export CRF', preview_new_scene:'Scene previews',
    repair_video_seams:'Repair video', repair_audio_seams:'Repair clicks',
    fade_film_edges:'Film edges', encoding_speed:'Encode speed',
    metadata_mode:'Metadata', diagnostic_wavs:'WAV diagnostics', seam_request:'Seam request',
    video_vae:'Video VAE', audio_vae:'Audio VAE', audio:'Audio', video:'Video',
    source_video:'Source video', video_file:'Video file', fit:'Canvas fit',
    container:'Container', codec:'Codec', encoder:'Encoder',
    bit_depth:'Bit depth', browser_preview:'Browser preview',
    interpolation_factor:'Interpolation', interpolation_model:'Interpolation model',
    export_settings:'Export settings', name:'File name', kind:'Source kind',
    max_edge:'Max edge (px)', max_frames:'Frame limit', max_seconds:'Duration limit (s)',
    pool_size:'Pool height', pool_width:'Pool width', latent_frames:'Latent frames',
    description:'Description', operation:'Operation', layout:'Layout',
    refinement_steps:'Refinement steps', identity:'Refinement steps',
    background_retention:'Background weight', motion_only:'Motion differences',
    multiplier:'Multiplier', budget_policy:'Budget policy', resize_basis:'Resize basis',
    subfolder:'Subfolder', overwrite:'Overwrite', save:'Save',
    save_layout:'Save layout', concept_type:'Concept type', preset:'Preset',
    preview:'Preview', preview_index:'Member index', preview_strength:'Preview strength',
    visual_preview:'Visual preview', advanced_settings:'Configuration',
    save_curve_preset:'Curve preset', mask:'Mask', mask_list:'Mask list',
    images:'Images', refs:'References', vae:'VAE', av_encoder:'AV encoder',
    mods:'RefMod bundle', mod:'RefMod', prompt:'Prompt', conditioning:'Conditioning',
    positive:'Positive', negative:'Negative', clip:'CLIP',
    folder:'Folder', max_files:'File limit', ref_resolution:'Ref resolution',
    retention:'Retention', strength:'Strength', copies:'Copies',
    components:'Components', visual_strength:'Visual strength', audio_strength:'Audio strength',
    curve_direction:'Curve direction', curve_shape:'Curve shape', curve_value:'Curve value',
    override:'Override', debug_grid:'Curve graph', info:'Info',
    graph_preset:'Curve preset', step_curve_direction:'Step direction',
    step_curve_shape:'Step shape', step_curve_value:'Step value',
    ref_fps:'Ref FPS', scramble_seed:'Scramble seed',
    scramble_mode:'Scramble mode', subset_count:'Subset count',
    max_tokens:'Token limit', merge:'Merge', append_descriptions:'Append descriptions',
    reference_bundle:'Source bundle', folder_refs:'Folder refs',
    library_file:'RefMod file', image_preview:'Image preview', audio_preview:'Audio preview',
    source:'Source', result:'Result', text:'Text', masks:'Masks',
    references:'References', ref_images:'Images', ref_videos:'Videos',
    ref_video_audios:'Video audio', ref_audios:'Audio', file:'File',
    saved_path:'Saved path', saved_paths:'Saved paths', reference_map:'Reference map',
    filename_prefix:'Filename prefix', pool_h:'Pool height', pool_w:'Pool width',
    audio_max_seconds:'Audio duration (s)', audio_max_tokens:'Audio token limit',
    audio_budget_policy:'Audio budget policy', audio_concept_type:'Audio concept',
    refs_image:'Image refs', refs_video:'Video refs', refs_bundle:'Source bundle',
    extraction_preset:'Extraction preset', details:'Details', index:'Index',
    H3_REF_MODS:'RefMod bundle', max_items:'Item limit', count:'Count',
    show_info:'Show info', prompt_hint:'Prompt hint',
    scramble_keep:'Subset count', save_preset_as:'Save preset',
    status:'Status', trigger:'Trigger', preview_mode:'Preview mode', sage_attention:'SageAttention',
    allow_compile:'Allow compile',
    unet_name:'H3 model', clip_name:'Text encoder', vae_name:'VAE',
    weight_dtype:'Weight dtype', type:'Type', device:'Device',
    lora_name:'LoRA', strength_model:'LoRA strength', image:'Image',
};
export function fieldLabel(name, fallback=name) {
    if(FIELDS[name])return FIELDS[name];
    const nested=/^ref_(images|videos|video_audios|audios)\.ref_(image|video|video_audio|audio)_(\d+)$/.exec(name);
    if(nested)return ({image:'Image',video:'Video',video_audio:'Video audio',audio:'Audio'}[nested[2]])+' '+(Number(nested[3])+1);
    const match=/^(mod_(?:a_|b_)?|strength_|copies_|value_|components_|visual_strength_|audio_strength_|ref_image_|ref_video_|ref_audio_|mask_)(\d+)$/.exec(name);
    if(match){const key=match[1].slice(0,-1);const titles={mod:'RefMod',mod_a:'RefMod A',mod_b:'RefMod B',value:'Axis A/B',ref_image:'Image',ref_video:'Video',ref_audio:'Audio'};
        return (FIELDS[key]??titles[key]??uiText(key))+' '+match[2];}
    return uiText(fallback);
}
export function localizeDefinition(data) {
    if(!NODE_TITLES[data.name])return;
    data.display_name=NODE_TITLES[data.name];
    if(data.description)data.description=uiText(data.description);
    for(const group of Object.values(data.input??{}))for(const [name,input]of Object.entries(group)){
        const options=input?.[1];if(!options||typeof options!=='object')continue;
        const old=options.display_name??name;
        options.display_name=data.name==='LongForgeRefModCreate'&&name==='enabled'?STUDIO_RUN_LABEL:fieldLabel(name,old);
        if(options.tooltip)options.tooltip=uiText(options.tooltip);
    }
    // Output slot names stay as defined by the server (links, API and other
    // extensions use them); localizeNode only sets display labels.
}
// A label is replaced only when it is unset, the field name, the static English
// label or a legacy RU/EN caption. Live labels written by the pack itself
// ("Overlap · selected by AUTO…", "SOFT · use 22F", …) and user renames stay.
function staticLabel(name, label) {
    return label == null || label === '' || label === name || label === fieldLabel(name, name) || uiText(label) !== label;
}
function slotLabel(slot) {
    return staticLabel(slot.name, slot.label) ? fieldLabel(slot.name, slot.label ?? slot.name) : slot.label;
}
export function minimumNodeWidth(node) {
    // Only for newly created nodes: a loaded workflow keeps its saved sizes.
    if(NODE_TITLES[node?.comfyClass] && node.size?.[0]<340)node.setSize?.([340,node.size[1]]);
}
export function localizeNode(node) {
    const rtx=node?.comfyClass==='LongForgeRTXSettings';
    if(!rtx && !NODE_TITLES[node?.comfyClass] && !node?.properties?.longforge_ui)return;
    if(node.title)node.title=uiText(node.title);
    for(const widget of node.widgets??[]){
        widget.label=node.comfyClass==='LongForgeRefModCreate'&&widget.name==='enabled'?STUDIO_RUN_LABEL:slotLabel(widget);
        const element=widget.element??widget.inputEl;   // inputEl only on pre-1.x frontends
        if(element?.matches?.('textarea,input')){
            if(!element.placeholder||element.placeholder===widget.name)element.placeholder=widget.label;
            element.setAttribute('aria-label',widget.label);
        }
    }
    for(const input of node.inputs??[]){
        input.label=rtx&&input.name==='frames'&&staticLabel(input.name,input.label)
            ? 'Frame Generation' : slotLabel(input);
    }
    for(const output of node.outputs??[])output.label=slotLabel(output);
}
