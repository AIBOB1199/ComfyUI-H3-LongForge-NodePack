// Cache schema migration. Old BLOCK presets become explicit numeric settings.
export const CACHE_DEFAULTS = {
    profile:'BALANCED', console_report:true, video_threshold:.075, audio_threshold:.05,
    max_consecutive:1, start_percent:.15, end_percent:.84, warmup:3,
    video_budget:.075, audio_budget:.05, cache_method:'OUTPUT',
    block_threshold:.12, block_start_percent:.08, block_end_percent:.95,
    block_max_consecutive:2, block_cache_device:'cpu', allow_veda:false, block_metric_stride:8,
};
export const CACHE_FIELDS = Object.keys(CACHE_DEFAULTS);
const LEGACY_FIELDS = [...CACHE_FIELDS.slice(0,11), 'block_profile', ...CACHE_FIELDS.slice(11,-1)];
const LEGACY_PRESETS = {
    SAFE:[.05,.15,.85,1], BALANCED:[.08,.10,.90,2], FAST:[.12,.08,.95,2],
};
export function repairCacheData(info) {
    const values = Array.isArray(info.widgets_values) ? info.widgets_values : [];
    const named = info.widgets_values_named ?? {};
    const legacy = Object.hasOwn(named,'block_profile') || typeof values[11] === 'string';
    const fields = legacy ? LEGACY_FIELDS : CACHE_FIELDS;
    const saved = {...Object.fromEntries(fields.map((key,i)=>[key,values[i]])), ...named};
    const result = Object.fromEntries(CACHE_FIELDS.map(key=>[key,saved[key] ?? CACHE_DEFAULTS[key]]));
    const preset = legacy && Object.hasOwn(LEGACY_PRESETS,saved.block_profile) ? LEGACY_PRESETS[saved.block_profile] : null;
    if (preset) [result.block_threshold,result.block_start_percent,result.block_end_percent,
        result.block_max_consecutive] = preset;
    info.widgets_values_named = result;
    info.widgets_values = CACHE_FIELDS.map(key=>result[key]);
    return result;
}
