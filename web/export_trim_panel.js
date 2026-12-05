import { el } from './ui.js';
import { playheadFrame } from './frame_cut_panel.js';

// Inclusive, human-facing frame numbers; the server uses [in, out).
export function trimRange(first, last, frames) {
    if (!Number.isInteger(first) || !Number.isInteger(last) || !Number.isInteger(frames) ||
            first < 1 || last < first || last > frames) return null;
    return {in_frame:first - 1, out_frame:last};
}

const clock = frame => (frame / 24).toFixed(3) + ' s';

export function setupExportTrim({api, video, getState, busy, accept, report}) {
    const element = el('details', 'lf-export-trim');
    const summary = el('summary', '', 'Trim for export');
    const body = el('div', 'lf-export-trim-body');
    const hint = el('span', 'lf-muted', 'Export only. The full scene remains the source for continuation and preview. Changing the start of Scene 1 after GENERATE BEFORE exports the Before 1 join as a cut.');
    const fields = el('div', 'lf-export-trim-fields');
    function field(label) {
        const wrap = el('label', '', label), input = el('input');
        input.type = 'number'; input.min = '1'; input.step = '1';
        input.setAttribute('aria-label', label); wrap.append(input); fields.append(wrap); return input;
    }
    const first = field('First frame · included'), last = field('Last frame · included');
    const marks = el('div', 'lf-toolbar'), actions = el('div', 'lf-toolbar');
    function button(parent, text, fn) {
        const b = el('button', 'lf-button', text); b.type = 'button'; b.onclick = fn; parent.append(b); return b;
    }
    const setIn = button(marks, 'Set In at playhead', () => {
        const frame = playheadFrame(video.currentTime, getState().preview?.visible_frames);
        if (frame === null) return;
        first.value = frame + 1;
        if (Number(last.value) < frame + 1) last.value = frame + 1;
        refreshControls();
    });
    const setOut = button(marks, 'Set Out at playhead', () => {
        const frame = playheadFrame(video.currentTime, getState().preview?.visible_frames);
        if (frame === null) return;
        last.value = frame + 1;
        if (Number(first.value) > frame + 1) first.value = frame + 1;
        refreshControls();
    });
    const status = el('span', 'lf-export-trim-status'); status.setAttribute('aria-live', 'polite');
    const apply = button(actions, 'Apply trim', () => save(false)); apply.classList.add('lf-primary');
    const reset = button(actions, 'Reset trim', () => save(true));
    body.append(hint, fields, marks, status, actions); element.append(summary, body); element.hidden = true;
    let disposed = false, working = false, identity = null, saved = null;
    const signature = state => JSON.stringify([state.name, state.revision, state.scene, state.preview?.take,
        state.preview?.visible_frames, state.preview?.export_trim, state.preview?.export_trim_error]);
    function refreshControls() {
        const state = getState(), frames = state.preview?.visible_frames;
        const selected = trimRange(Number(first.value), Number(last.value), frames);
        const blocked = working || busy() || !saved || !!state.preview?.export_trim_error;
        first.disabled = last.disabled = blocked;
        setIn.disabled = setOut.disabled = blocked || video.hidden || video.readyState < 1;
        const changed = selected && (selected.in_frame !== saved?.in_frame || selected.out_frame !== saved?.out_frame);
        apply.disabled = blocked || !selected || !changed;
        reset.disabled = blocked || !saved?.enabled;
        if (state.preview?.export_trim_error) {
            status.textContent = state.preview.export_trim_error;
        } else if (working) {
            status.textContent = 'Saving export trim…';
        } else if (selected) {
            status.textContent = `Keep ${clock(selected.in_frame)} → ${clock(selected.out_frame)} · ` +
                `${selected.out_frame - selected.in_frame} / ${frames} frames${changed ? ' · not applied' : ''}`;
        } else {
            status.textContent = `Choose first and last frames between 1 and ${frames || 1}.`;
        }
    }
    function update() {
        if (disposed) return;
        const state = getState(), data = state.preview;
        element.hidden = !data?.take || !Number.isInteger(data.visible_frames) || data.visible_frames < 1;
        const key = signature(state);
        if (identity !== key) {
            identity = key; saved = data?.export_trim || null;
            first.value = (saved?.in_frame || 0) + 1;
            last.value = saved?.out_frame || data?.visible_frames || 1;
            first.max = last.max = data?.visible_frames || 1;
            summary.textContent = saved?.enabled ? `Trim for export · ${clock(saved.kept_frames)} kept` : 'Trim for export';
            element.dataset.trimmed = String(saved?.enabled === true);
        }
        refreshControls();
    }
    async function save(clear) {
        const state = getState(), key = signature(state), data = state.preview;
        const selected = clear ? {in_frame:0, out_frame:data?.visible_frames}
            : trimRange(Number(first.value), Number(last.value), data?.visible_frames);
        if (working || busy() || !saved || !selected || !data?.take) return;
        working = true; refreshControls();
        try {
            const response = await api.fetchApi('/longforge_unified/export_trim', {method:'POST',
                headers:{'Content-Type':'application/json'}, body:JSON.stringify({name:state.name,
                    revision:state.revision, scene:state.scene, take:data.take,
                    trim_revision:saved.revision, ...selected})});
            const result = await response.json();
            if (!response.ok) throw Error(result.error || response.status);
            if (!disposed && key === signature(getState())) {
                accept(state, result); update();
                report(clear ? 'Export trim reset. The full saved scene will be exported.' :
                    'Export trim saved. Original scene and continuation are unchanged.');
            }
        } catch (error) {
            if (!disposed && key === signature(getState())) {
                report(String(error));
                // Preserve entered frame numbers after a refusal; never silently
                // retry against another tab's newer export settings.
            }
        } finally {
            working = false; if (!disposed) update();
        }
    }
    for (const input of [first, last]) input.addEventListener('input', refreshControls);
    for (const event of ['loadedmetadata', 'emptied']) video.addEventListener(event, update);
    return {element, update, dispose() {
        disposed = true;
        for (const event of ['loadedmetadata', 'emptied']) video.removeEventListener(event, update);
    }};
}
