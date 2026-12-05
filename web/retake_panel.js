import { el } from './ui.js';
import { playheadFrame } from './frame_cut_panel.js';

export function setupRetake({video, getState, busy, submit, undo, refresh, report}) {
    const element = el('section', 'lf-retake');
    element.setAttribute('aria-label', 'Retake moment');
    const heading = el('strong', '', 'Retake moment');
    const body = el('div', 'lf-retake-body');
    const hint = el('span', 'lf-muted', 'Mark the first and last frames inside the saved scene. Only the marked picture changes. The saved soundtrack is used.');
    const fields = el('div', 'lf-export-trim-fields');
    function mark(label) {
        const wrap = el('label', '', label);
        const field = el('input');
        field.type = 'number'; field.step = '1'; field.min = '2';
        const at = el('button', 'lf-button', 'Use playhead');
        at.type = 'button';
        at.onclick = () => {
            const pos = playheadFrame(video.currentTime, getState().preview?.visible_frames);
            if (pos !== null && !video.hidden && video.readyState >= 1) field.value = pos + 1;
            update();
        };
        wrap.append(field, at); fields.append(wrap);
        field.oninput = () => update();
        return {field, at};
    }
    const start = mark('First frame (included)'), end = mark('Last frame (included)');
    const timeline = el('div', 'lf-retake-range');
    timeline.setAttribute('aria-hidden', 'true'); // The numeric fields are the keyboard equivalent.
    const selection = el('span', 'lf-retake-selection');
    timeline.append(selection);
    const prompt = el('textarea');
    prompt.placeholder = 'What happens during this moment?';
    prompt.setAttribute('aria-label', 'Retake prompt'); prompt.maxLength = 16000;
    const actions = el('div', 'lf-toolbar');
    const run = el('button', 'lf-primary', 'Generate retake');
    const restore = el('button', 'lf-button', 'Undo last retake');
    run.type = restore.type = 'button';
    const message = el('span', 'lf-muted');
    message.setAttribute('aria-live', 'polite');
    actions.append(run, restore); body.append(hint, fields, timeline, prompt, message);
    element.append(heading, body, actions);
    let identity, drag = null, working = false;
    function update() {
        const s = getState(), p = s.preview;
        element.hidden = !p?.take || !p.retake_supported;
        const key = JSON.stringify([s.name, s.scene, p?.take]);
        if (p?.take && key !== identity) {
            drag = null;
            identity = key; start.field.value = ''; end.field.value = ''; prompt.value = '';
        }
        const count = p?.visible_frames || 0;
        // Phase-safe H3 windows end with one protected four-frame token.
        const maxFrame = count - 4;
        hint.textContent = maxFrame >= 2
            ? `Drag over the timeline or enter frames 2–${maxFrame} inclusive. The first visible frame and the last four frames stay fixed. The saved soundtrack is used.`
            : 'This scene has no editable interior frames.';
        const first = Number(start.field.value), last = Number(end.field.value);
        const blocked = element.hidden || working || busy();
        for (const control of [start, end]) {
            control.at.disabled = blocked || video.hidden || video.readyState < 1;
            control.field.max = Math.max(0, maxFrame); control.field.disabled = blocked;
        }
        const valid = Number.isInteger(first) && Number.isInteger(last) && first >= 2 && last >= first && last <= maxFrame;
        timeline.hidden = maxFrame < 2;
        timeline.setAttribute('data-disabled', String(blocked));
        timeline.style.setProperty('--protected-frame', `${100 / (count || 1)}%`);
        selection.hidden = !valid;
        if (valid) {
            selection.style.left = `${100 * (first - 1) / count}%`;
            selection.style.width = `${100 * (last - first + 1) / count}%`;
        }
        run.disabled = blocked || !prompt.value.trim() || !valid;
        restore.disabled = blocked || !p?.retake_count;
        message.textContent = p?.retake_count ? `Active retakes: ${p.retake_count}. Preview scene or EXPORT FILM shows the result.` : '';
    }
    function frameAt(clientX) {
        const count = getState().preview?.visible_frames || 0;
        const {left, width} = timeline.getBoundingClientRect();
        if (count < 6 || width <= 0) return null;
        const frame = Math.floor((clientX - left) / width * count) + 1;
        return Math.min(count - 4, Math.max(2, frame));
    }
    timeline.onpointerdown = event => {
        if (event.button !== 0 || drag || element.hidden || working || busy()) return;
        const frame = frameAt(event.clientX);
        if (frame === null) return;
        event.stopPropagation?.();
        drag = {id:event.pointerId, frame};
        timeline.setPointerCapture(event.pointerId);
        start.field.value = end.field.value = String(frame);
        update();
    };
    timeline.onpointermove = event => {
        if (drag?.id !== event.pointerId || element.hidden || working || busy()) return;
        const frame = frameAt(event.clientX);
        if (frame === null) return;
        start.field.value = String(Math.min(drag.frame, frame));
        end.field.value = String(Math.max(drag.frame, frame));
        update();
    };
    timeline.onpointerup = event => {
        if (drag?.id !== event.pointerId) return;
        timeline.onpointermove(event);
        drag = null;
    };
    timeline.onlostpointercapture = () => { drag = null; };
    async function act(isUndo) {
        update();
        if ((isUndo ? restore : run).disabled) return;
        const s = getState(), p = s.preview;
        const body = {name:s.name, revision:s.revision, scene:s.scene, take:p.take, edit_revision:p.retake_revision};
        working = true; update();
        try {
            if (isUndo) { await undo(body); await refresh(); }
            else {
                await submit({...body, in_frame:Number(start.field.value) - 1,
                    out_frame:Number(end.field.value), prompt:prompt.value});
                report('Retake queued. After completion, open Preview scene to review the result.');
            }
        } catch (err) { report(String(err)); }
        finally { working = false; update(); }
    }
    run.onclick = () => act(false); restore.onclick = () => act(true);
    prompt.oninput = update;
    video.addEventListener('loadedmetadata', update);
    video.addEventListener('emptied', update);
    return {element, update, setActive(active, next) {
        if (active && !element.parentElement) {
            next.before(element);
            update();
        } else if (!active && element.parentElement) {
            element.remove();
        }
    }, dispose() {
        video.removeEventListener('loadedmetadata', update);
        video.removeEventListener('emptied', update);
    }};
}
