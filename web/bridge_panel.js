import { uiText } from './localization.js';
import { el } from './ui.js';

export function readBridge(value) {
    try {
        const data = JSON.parse(value || '{}');
        return data && typeof data === 'object' && !Array.isArray(data) ? data : {};
    } catch { return {}; }
}

export function bridgeProblem(head, left, before, request) {
    if (before) return 'Select a numbered left scene for Bridge.';
    if (!head || head.cursor < 2) return 'Bridge needs at least two saved numbered scenes.';
    if (!Number.isInteger(left) || left < 1 || left >= head.cursor)
        return 'Select a saved left scene with another saved scene after it.';
    if (request.revision !== head.revision) return 'The saved film changed. Click Refresh Bridge anchors.';
    if (!Number.isInteger(request.right_scene) || request.right_scene <= left || request.right_scene > head.cursor)
        return 'Choose a saved right scene after the selected scene.';
    if (typeof request.prompt !== 'string' || !request.prompt.trim()) return 'Write the Bridge prompt before running.';
    return '';
}

// Apply the committed interval to the live cards, including pending drafts.
export function mergeBridge(head, request, scenes) {
    const info = head?.bridge;
    if (!info || typeof request?.revision !== 'string' || info.source_revision !== request.revision) return null;
    const left = info.left_scene, right = info.right_scene, card = head.story?.[left];
    if (!Number.isInteger(left) || !Number.isInteger(right) || left < 1 || right <= left || info.scene !== left + 1
        || !card || typeof card.prompt !== 'string' || !Array.isArray(scenes) || scenes.length < right) return {invalid: true};
    return {scenes: [...scenes.slice(0, left), {...card}, ...scenes.slice(right - 1)], scene: left + 1, left, right};
}

export function bridgedSelection(selected, left, right) {
    if (selected <= left) return selected;
    if (selected < right) return left + 1;
    return selected - (right - left - 1) + 1;
}

export function setupBridgePanel({getWidget, getHead, getScenes, getSelected, beforeSelected, changed,
    getDraftState = () => ({})}) {
    const element = el('section', 'lf-bridge');
    element.hidden = true;
    const title = el('strong', '', 'Bridge · a new scene between two saved scenes');
    const steps = el('p', 'lf-muted', '1. Select the saved scene on the left. 2. Choose where the new scene must end. '
        + '3. Describe the connecting action below, then Run.');
    const left = el('div', 'lf-muted');
    const right = document.createElement('select');
    right.setAttribute('aria-label', uiText('Bridge right scene'));
    const prompt = document.createElement('textarea');
    prompt.className = 'lf-bridge-prompt';
    prompt.setAttribute('aria-label', uiText('Bridge prompt'));
    prompt.placeholder = uiText('Describe the action connecting the selected scene to the right scene.');
    const rightLabel = el('label', 'lf-bridge-field');
    rightLabel.append(el('strong', '', 'Right scene · end at this saved scene'), right);
    const promptLabel = el('label', 'lf-bridge-field');
    promptLabel.append(el('strong', '', 'New connecting scene · Bridge prompt'), prompt);
    const example = el('details', 'lf-details');
    example.append(el('summary', '', 'Example with two scenes'),
        el('p', 'lf-muted', 'Scene 1 ends with a person waiting at a closed door; Scene 2 continues with them entering. '
            + 'Bridge prompt: the person checks their phone, puts it away and returns their hand to the door, ready to enter. '
            + 'The result is Scene 1 → new connecting scene → the original Scene 2. Scene numbers update automatically. '
            + 'Directly continued neighbours share the same saved boundary: add an action that returns to that state. '
            + 'The left scene’s saved tail appears again at the end of the Bridge. '
            + 'To connect different states, choose a later right scene and replace the scenes in between.'));
    const status = el('div', 'lf-muted lf-bridge-status');
    status.setAttribute('role', 'status');
    status.setAttribute('aria-live', 'polite');
    const refresh = el('button', 'lf-button', 'Refresh Bridge anchors');
    refresh.type = 'button';
    const note = el('div', 'lf-muted', 'Set the duration in Video & Continuity. Run saves one connecting scene. '
        + 'Review both joins in Seam Lab, then choose EXPORT FILM → Run to assemble the film. '
        + 'Write this prompt manually: Prompt Assistant does not yet prepare a two-ended Bridge draft. '
        + 'To return to an earlier film, open Saved chains; inspect any extra Next card before continuing. '
        + 'Each Bridge copies the saved scenes to its right; only confirmed saved-chain cleanup removes those copies.');
    const requirements = el('details', 'lf-details');
    requirements.append(el('summary', '', 'Requirements and settings'),
        el('p', 'lf-muted', 'Use saved numbered scenes in this project. The right scene needs a saved PROTECTED or GUIDE overlap. '
            + 'Reset Trim Out on the left scene and Trim In on the right scene. Continue here on the left or in the kept right part is not supported. '
            + 'Both video ends are protected. The left overlap uses Video & Continuity → Overlap, even with AUTO selected; '
            + 'the right overlap comes from the saved right scene. Extra audio history is off. '
            + 'Duration may round to a compatible frame window. Change Sampling → Seed for another result. '
            + 'Bridge uses manual EXPORT FILM; Export when done does not apply.'));
    element.append(title, steps, left, rightLabel, promptLabel, example, refresh, status, note, requirements);
    let previousLeft = null;
    let queuedScenes = null;
    let queuedRequest = null;

    function write(rebind = true) {
        const widget = getWidget();
        if (!widget) return;
        const old = readBridge(widget.value);
        widget.value = JSON.stringify({revision: rebind ? getHead()?.revision : old.revision,
            left_scene: getSelected(), right_scene: Number(right.value), prompt: prompt.value});
        widget.callback?.(widget.value);
        changed();
    }
    right.onchange = () => { write(); update(); };
    prompt.oninput = () => { write(false); update(); };
    refresh.onclick = () => { write(); update(); };

    function update() {
        element.hidden = false;
        const head = getHead(), scene = getSelected(), scenes = getScenes();
        let saved = readBridge(getWidget()?.value);
        const draft = getDraftState().value;
        if (!saved.revision && draft) {
            prompt.value = draft.prompt;
            saved = {...draft};
        }
        const options = [];
        for (let index = scene + 1; index <= (head?.cursor || 0); index++)
            options.push(new Option(uiText(`Scene ${index} · ${scenes[index - 1]?.name || ''}`), String(index)));
        const desired = saved.right_scene > scene ? saved.right_scene : scene + 1;
        right.replaceChildren(...options);
        right.value = String(desired);
        if (!right.value && options.length) right.value = options[0].value;
        left.textContent = uiText(`Left scene · start after Scene ${scene} · ${scenes[scene - 1]?.name || ''}`);
        if (document.activeElement !== prompt) prompt.value = saved.prompt || '';
        if ((!saved.revision || (previousLeft !== null && previousLeft !== scene)) && head && options.length)
            write();
        previousLeft = scene;
        const request = readBridge(getWidget()?.value);
        status.textContent = uiText(bridgeProblem(head, scene, beforeSelected(), request)
            || (request.right_scene === scene + 1
                ? `Run inserts a new scene: Scene ${scene} → Bridge → Scene ${request.right_scene}. Both saved scenes are kept. The earlier film stays in Saved chains.`
                : `Run replaces scenes ${scene + 1}–${request.right_scene - 1} with one bridge. Scene ${scene} and Scene ${request.right_scene}, and the scenes after it, are kept. The earlier film stays in Saved chains.`));
        status.dataset.state = bridgeProblem(head, scene, beforeSelected(), request) ? 'blocked' : 'ready';
    }

    return {element,
        update(active) { element.hidden = !active; if (active) update(); },
        flush() {
            write(false);
        },
        capture() {
            queuedRequest = JSON.stringify(readBridge(getWidget()?.value));
            queuedScenes = JSON.stringify(getScenes());
            delete getDraftState().value;
        },
        hasPending: () => queuedRequest !== null || !!readBridge(getWidget()?.value).revision,
        problem: () => bridgeProblem(getHead(), getSelected(), beforeSelected(), readBridge(getWidget()?.value)),
        accept(head) {
            const spec = readBridge(getWidget()?.value);
            const binding = queuedRequest === null ? spec : readBridge(queuedRequest);
            const merged = mergeBridge(head, binding, getScenes());
            if (!merged || merged.invalid) return merged;
            merged.known = queuedScenes !== null;
            merged.edited = queuedScenes !== null && queuedScenes !== JSON.stringify(getScenes());
            const requestEdited = queuedRequest !== null ? queuedRequest !== JSON.stringify(spec)
                // The server saves the prompt trimmed: compare the text, not its edge whitespace.
                : (typeof spec.prompt === 'string' && spec.prompt.trim() !== head.story[merged.left].prompt.trim())
                    || (Number.isInteger(spec.right_scene) && spec.right_scene !== merged.right);
            if (requestEdited) {
                // A newer idea is a UI draft, never the already spent server request.
                getDraftState().value = {prompt: spec.prompt || '',
                    right_scene: bridgedSelection(spec.right_scene, merged.left, merged.right)};
            }
            merged.draftSaved = requestEdited;
            queuedRequest = null;
            queuedScenes = null;
            getWidget().value = '{}';
            getWidget().callback?.('{}');
            previousLeft = null;
            return merged;
        },
    };
}
