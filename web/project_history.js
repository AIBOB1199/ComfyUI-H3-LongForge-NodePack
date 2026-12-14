// Pure helpers for saved-film history UI (Saved chains, Recover, Clean unused).
// No DOM or ComfyUI imports, so they are unit-tested directly with node --test.

// Saved scenes come from the restored chain; later editor drafts are kept when they exist.
export function restoredScenes(result, editorScenes = []) {
    return restoreMerge(result, editorScenes).scenes;
}

// The same merge, plus where each editor card ended up: map(i) is the merged index of editor
// card i, or -1 when the restored saved prefix replaced it. A Restore response that arrives
// after the user edited or selected a pending card uses it to keep that card selected.
export function restoreMerge(result, editorScenes = []) {
    const story = Array.isArray(result?.story) ? result.story : [];
    const count = Number(result?.head?.cursor ?? 0);
    // New restore responses describe the prefix that was saved before restoring.
    // Slicing at the new count replays a saved Bridge when a shorter chain is restored.
    const previous = result?.previous_cursor;
    let later, start = -1;
    if (Number.isInteger(previous) && previous >= 0) {
        later = editorScenes.slice(previous);
        const normalized = (card, index) => ({name: `Scene ${index + 1}`, prompt: "", refmods: {mode: "INHERIT"}, ...card});
        const canonical = value => Array.isArray(value) ? value.map(canonical)
            : value && typeof value === 'object' ? Object.fromEntries(Object.keys(value).sort().map(k => [k, canonical(value[k])])) : value;
        const same = (a, b, index) => JSON.stringify(canonical(normalized(a, index))) === JSON.stringify(canonical(normalized(b, index)));
        let index = previous;
        while (later.length && index < count && same(later[0], story[index], index)) { later.shift(); index++; }
        start = index;
    } else if (editorScenes.length > count) {
        later = editorScenes.slice(count); start = count;
    } else {
        later = story.slice(count);
    }
    const scenes = [...story.slice(0, count), ...later];
    const map = i => start >= 0 && Number.isInteger(i) && i >= start && i < editorScenes.length ? count + i - start : -1;
    return {scenes, map};
}

// Restoring a Before chain replaces the saved Before 1–N prompts (N = the new Before cursor).
// Editor cards after N stay, as the confirmation promises; without them the saved list is used.
export function restoredBefores(result, editorBefores = []) {
    const story = Array.isArray(result?.before?.story) ? result.before.story
        : Array.isArray(result?.head?.before?.story) ? result.head.before.story : null;
    if (!story) return editorBefores;
    const count = Math.max(0, Number(result?.head?.before?.cursor ?? story.length) || 0);
    return [...story.slice(0, count), ...(editorBefores.length > count ? editorBefores.slice(count) : story.slice(count))];
}

// --- What does the executor receive on an input? (ComfyUI frontend graphToPrompt rules) --------
// Mirrors ExecutableNodeDTO.resolveInput/resolveOutput of the ComfyUI frontend (1.57–1.58):
// a muted node (mode 2) provides nothing; a bypassed node (mode 4) forwards one of its own inputs,
// chosen by _getBypassSlotIndex for the type the consumer asked for; frontend Reroute nodes pass
// their single input on. The returned node is the real producer, or undefined when nothing arrives.
export function validConnection(a, b) {
    if (a === "" || a === "*") a = 0;
    if (b === "" || b === "*") b = 0;
    if (!a || !b || a == b) return true;
    a = String(a).toLowerCase(); b = String(b).toLowerCase();
    if (!a.includes(",") && !b.includes(",")) return a === b;
    return a.split(",").some(x => b.split(",").some(y => validConnection(x, y)));
}

export function bypassInputIndex(node, slot, type) {
    const inputs = node?.inputs ?? [];
    if (type === "*" || type === "") return inputs.length > slot ? slot : 0;
    const own = inputs[slot], output = node?.outputs?.[slot]?.type;
    if (own && validConnection(own.type, output) && validConnection(own.type, type)) return slot;
    const exact = inputs.findIndex(input => input.type === type);
    return exact !== -1 ? exact : inputs.findIndex(input => validConnection(input.type, output) && validConnection(input.type, type));
}

export function resolveSource(node, index, {nodeById, linkOf}) {
    const type = node?.inputs?.[index]?.type;
    let link = index >= 0 ? linkOf(node, index) : null;
    const seen = new Set();
    while (link) {
        const source = nodeById(link.origin_id);
        const key = `${link.origin_id}:${link.origin_slot}`;
        if (!source || seen.has(key) || source.mode === 2) return undefined;
        seen.add(key);
        let next;
        if (source.type === "Reroute" || source.comfyClass === "Reroute") next = 0;
        else if (source.mode === 4) next = bypassInputIndex(source, Number(link.origin_slot) || 0, type);
        else return source;
        if (next < 0) return undefined;
        link = linkOf(source, next);
    }
    return undefined;
}

export function chainState(chain, activeScenes) {
    if (chain.active) return "Active film";
    if (chain.extends_active) return `Continues the active film by ${chain.scenes - activeScenes} saved scene(s)`;
    if (chain.shared_scenes) return `Same as the active film through scene ${chain.shared_scenes}; differs from scene ${chain.shared_scenes + 1}`;
    return activeScenes ? "Differs from scene 1" : "Saved film version";
}

// A saved Before chain (7.7) has no scene numbers: name it by its size.
const range = c => c.kind === "before chain" ? `${c.takes} Before scene(s)`
    : c.first_scene === c.last_scene ? `scene ${c.first_scene}` : `scenes ${c.first_scene}–${c.last_scene}`;

// Two separate questions: leftovers first, saved chains only with their own explicit consent.
export function cleanupPlan(listed) {
    const chains = listed?.chains ?? [], leftovers = Number(listed?.count ?? 0), partial = Number(listed?.partial_files ?? 0);
    const damaged = listed?.damaged?.length ? ` ${listed.damaged.length} damaged file(s) are never deleted automatically.` : "";
    const stale = Number(listed?.stale_previews ?? 0);
    if (!leftovers && !chains.length && !partial && !stale) return {nothing: "No unused takes." + damaged, damaged};
    const kept = chains.length ? ` ${chains.length} saved chain(s) (${listed.chain_takes} take(s)) stay unless you also confirm the next question; they can be restored with Saved chains.` : "";
    const leftoverQuestion = leftovers || partial || stale
        ? `Delete ${leftovers} leftover take(s) — single old scenes outside the active film${partial ? ` — and ${partial} unfinished temporary file(s)` : ""}${stale ? " and " + stale + " old Retake preview file(s) (" + (listed.stale_bytes / 1048576).toFixed(1) + " MiB)" : ""}? The active film stays.${kept}`
        : null;
    const whole = listed?.no_active_film ? " This project has no active film, so this is every saved take." : "";
    const continuations = chains.filter(c => c.kind === "continuation").length;
    const resume = continuations ? ` ${continuations} of them continue the active film (for example a scene saved just before an interrupted run, or a scene removed with Delete).` : "";
    const chainQuestion = chains.length
        ? `Also permanently delete ${chains.length} saved chain(s): ${listed.chain_takes} take(s) (${chains.slice(0, 4).map(range).join(", ")}${chains.length > 4 ? ", …" : ""})?${whole}${resume} They cannot be restored afterwards. Cancel keeps them.`
        : null;
    return {leftoverQuestion, chainQuestion, leftovers, partial, chains: chains.length, damaged};
}

export function cleanupRequest(listed, includeChains) {
    return {apply: true, include_chains: !!includeChains, confirm: includeChains ? listed.confirm : listed.confirm_leftovers};
}

export function supportsAutoExport(action, beforeSelected) {
    if (action === "GENERATE NEXT" || action === "REGENERATE LAST" || action === "GENERATE BEFORE") return true;
    return !beforeSelected && ["REGENERATE SELECTED", "VARY SELECTED", "REPLACE SELECTED"].includes(action);
}

// --- Which nodes will a queue request execute? (middle-scene remake guard) ---------------------
// app.queuePrompt(number, batchCount, targets): targets is the legacy id array or the current
// {queueNodeIds: [...]} object. No targets means an ordinary full Run of every active output.
export function queueTargets(option) {
    const ids = Array.isArray(option) ? option : option?.queueNodeIds;
    return Array.isArray(ids) && ids.length ? ids.map(String) : null;
}

// Primary path: decide on the API graph the frontend is about to submit. ComfyUI has already
// removed muted nodes and routed every bypassed node to the input it forwards (by slot and type),
// so a target depends on the Render exactly when the submitted inputs lead to it.
export function promptExecutes(renderId, targets, prompt) {
    const wanted = String(renderId);
    if (!prompt || typeof prompt !== "object" || !prompt[wanted]) return false;   // muted, bypassed or absent
    if (!targets) return true;                                                      // full Run: every output
    const seen = new Set(), stack = targets.map(String);
    while (stack.length) {
        const id = stack.pop();
        if (seen.has(id)) continue;
        seen.add(id);
        if (id === wanted) return true;
        for (const value of Object.values(prompt[id]?.inputs ?? {}))
            if (Array.isArray(value) && value.length === 2 && ["string", "number"].includes(typeof value[0])) stack.push(String(value[0]));
    }
    return false;
}

// Fallback when no API graph is available (older frontends): walk the editor graph. Active nodes
// pass their inputs; a bypassed node (mode 4) forwards one of its inputs at runtime, so all of its
// inputs are followed (this can only add a question, never skip one); muted nodes stop the walk.
export function executesNode(target, targets, {nodes, upstream}) {
    if (!target || target.mode !== 0) return false;
    if (!targets) return true;
    const wanted = String(target.id), seen = new Set(), stack = [...targets];
    while (stack.length) {
        const id = String(stack.pop());
        if (seen.has(id)) continue;
        seen.add(id);
        if (id === wanted) return true;
        const node = nodes().find(n => String(n.id) === id);
        if (node && (node.mode === 0 || node.mode === 4)) stack.push(...upstream(node));
    }
    return false;
}

// Scenario from description: the planned cards replace the first pending cards.
// Pending cards after them are kept unless the user chose to remove them; the
// RefMods of a replaced card stay with its position.
export function mergePlannedScenes(scenes, cursor, cards, removeExtra) {
    const planned = cards.map((card, i) => ({...card, ...(scenes[cursor + i]?.refmods ? {refmods: scenes[cursor + i].refmods} : {})}));
    return [...scenes.slice(0, cursor), ...planned, ...(removeExtra ? [] : scenes.slice(cursor + cards.length))];
}
