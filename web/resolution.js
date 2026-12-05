// UI-only sizing. Workflows/API retain the original integer width and height inputs.
export const ASPECTS = {'16:9':16/9, '9:16':9/16, '1:1':1, '4:3':4/3, '3:4':3/4};
export const MP_PIXELS = 1024 * 1024;
export const FROM_REFERENCE = 'From reference';
export function megapixelSize(megapixels, aspect) {
    const ratio = ASPECTS[aspect];
    if (!ratio) throw new Error('Choose the frame aspect ratio.');
    return megapixelSizeForRatio(megapixels, ratio);
}
// Any width/height ratio, for example the exact proportions of a reference video.
export function megapixelSizeForRatio(megapixels, ratio) {
    if (typeof megapixels !== 'number' || !Number.isFinite(megapixels) || megapixels < .01 || megapixels > 16)
        throw new Error('Target megapixels must be between 0.01 and 16.');
    if (typeof ratio !== 'number' || !Number.isFinite(ratio) || ratio < 1 / 8 || ratio > 8)
        throw new Error('The reference proportions are outside 1:8 … 8:1.');
    const height = Math.sqrt(megapixels * MP_PIXELS / ratio);
    return [Math.max(32, Math.round(height * ratio / 32) * 32), Math.max(32, Math.round(height / 32) * 32)];
}
// The first enabled video (not audio-only) of a Media list, otherwise the first enabled image.
export function sizingReference(mediaState) {
    let items = [];
    try { items = JSON.parse(mediaState || '[]'); } catch { return null; }
    if (!Array.isArray(items)) return null;
    const enabled = items.filter(item => item && item.enabled !== false && typeof item.file === 'string' && item.file);
    return enabled.find(item => item.kind === 'video' && item.audio_mode !== 'audio_only')
        ?? enabled.find(item => item.kind === 'picture') ?? null;
}
export function nearestAspect(width, height) {
    return Object.keys(ASPECTS).sort((a,b) => Math.abs(Math.log(width/height/ASPECTS[a]))-Math.abs(Math.log(width/height/ASPECTS[b])))[0];
}
