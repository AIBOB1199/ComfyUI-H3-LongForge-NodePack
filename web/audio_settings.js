// Pure schema migration, shared by loading a workflow and opening a project.
export const VIDEO_DEFAULTS = {
    pipeline: "FL2VA", width: 736, height: 416, frames: 158, overlap_frames: 22,
    continuity_mode: "MANUAL", audio_continuity: "HARD", audio_history_frames: 0,
    reference_policy: "FIRST SCENE", ref_image_size: "match", last_frame_usage: "LAST SCENE",
    audio_soft_steps: 4, duration_mode: "WINDOW FRAMES", new_seconds: 5, continuation_method: "PROTECTED",
    geiru_drop: false, sound_release: false,
};
export const VIDEO_FIELDS = Object.keys(VIDEO_DEFAULTS);
const V80_FIELDS = VIDEO_FIELDS.slice(0,15);
const V51_FIELDS = VIDEO_FIELDS.slice(0,12);
const V37_FIELDS = VIDEO_FIELDS.slice(0, 6).concat("preserve_audio", VIDEO_FIELDS.slice(7, 11));
const LEGACY_FIELDS = V37_FIELDS.filter(k => k !== "continuity_mode");
export function validVideoValue(key, value) {
    if (["geiru_drop", "sound_release"].includes(key)) return typeof value === "boolean";
    if (["width", "height"].includes(key)) return Number.isInteger(value) && value >= 32 && value <= 16384 && value % 32 === 0;
    if (["frames", "overlap_frames"].includes(key)) return Number.isInteger(value) && value >= 5 && value <= 1000000 && (value - 5) % 17 === 0;
    if (key === "audio_history_frames") return Number.isInteger(value) && value >= 0 && value <= 1000000 && value % 3 === 0;
    if (key === "audio_soft_steps") return [4, 8].includes(value);
    if (key === "new_seconds") return typeof value === "number" && Number.isFinite(value) && value >= .1 && value <= 3600;
    const choices = {duration_mode:["WINDOW FRAMES","NEW SECONDS"], continuation_method:["PROTECTED","GUIDE","LAST FRAME"],pipeline:["FL2VA", "REF2VA"], continuity_mode:["MANUAL", "AUTO BALANCED", "AUTO SAFE"],
        audio_continuity:["OFF", "HARD", "SOFT"], reference_policy:["FIRST SCENE", "EVERY SCENE"],
        ref_image_size:["match", "max"], last_frame_usage:["LAST SCENE", "EVERY SCENE"]};
    return choices[key]?.includes(value) ?? false;
}
export function repairVideoData(info, sizePresets = {}, lengthPresets = {}) {
    const values = Array.isArray(info.widgets_values) ? info.widgets_values : [];
    const sparse = values.length >= 11 && (values[1] == null || Object.hasOwn(sizePresets, values[1]))
        && (values[4] == null || Object.hasOwn(lengthPresets, values[4]));
    const compact = sparse ? values.filter((_, i) => i !== 1 && i !== 4) : values;
    const fields = compact.length >= V80_FIELDS.length ? VIDEO_FIELDS
        : compact.length >= V51_FIELDS.length ? V51_FIELDS : compact.length >= V37_FIELDS.length ? V37_FIELDS : LEGACY_FIELDS;
    const positional = Object.fromEntries(fields.map((k, i) => [k, compact[i]]));
    const named = {...(info.widgets_values_named ?? {})};
    if (named.audio_continuity === undefined && positional.audio_continuity === undefined) {
        const legacy = named.preserve_audio ?? positional.preserve_audio;
        if (typeof legacy === "boolean") named.audio_continuity = legacy ? "HARD" : "OFF";
    }
    const invalid = [];
    const saved = Object.fromEntries(VIDEO_FIELDS.map(k => {
        if (validVideoValue(k, named[k])) return [k, named[k]];
        if (validVideoValue(k, positional[k])) return [k, positional[k]];
        if (named[k] !== undefined || positional[k] !== undefined) invalid.push(k);
        return [k, VIDEO_DEFAULTS[k]];
    }));
    info.widgets_values_named = saved;
    info.widgets_values = VIDEO_FIELDS.map(k => saved[k]);
    return invalid;
}
