// Only our assistant buttons use this path. Ordinary ComfyUI queue/batch handling stays intact.
export function assistantSubgraph(output, targetIds) {
    if (!output || typeof output !== 'object' || !Array.isArray(targetIds) || !targetIds.length)
        throw new Error('The assistant execution graph is unavailable.');
    const roots = targetIds.map(String), keep = new Set(), pending = [...roots];
    if (roots.some(id => output[id]?.class_type !== 'LongForgePromptAssistant'))
        throw new Error('Select an active LongForge Prompt Assistant.');
    output = {...output};
    for (const id of roots) {
        const inputs = {...output[id].inputs};
        const backend = inputs.backend ?? 'NATIVE';
        // Linked controls are evaluated by ComfyUI, so their model dependencies
        // must stay in the graph until the executor knows their values.
        let request;try{request=JSON.parse(inputs.request||'{}');}catch{request={};}
        if ((typeof backend === 'string' && backend !== 'NATIVE') || request.kind==='context_preview') delete inputs.text_model;
        if (inputs.vision == null || inputs.vision === false || inputs.context_references === false && inputs.context_tail === false) delete inputs.video_vae;
        output[id] = {...output[id], inputs};
    }
    while (pending.length) {
        const id = pending.pop();
        if (keep.has(id)) continue;
        const node = output[id];
        if (!node) throw new Error('An assistant dependency is missing from the execution graph.');
        keep.add(id);
        for (const value of Object.values(node.inputs || {})) {
            if (Array.isArray(value) && value.length === 2 && typeof value[0] === 'string' && Number.isInteger(value[1]))
                pending.push(value[0]);
        }
    }
    return Object.fromEntries(Object.entries(output).filter(([id]) => keep.has(id)));
}

export async function submitAssistant(app, api, ids, confirm) {
    const full = await app.graphToPrompt();
    const output = assistantSubgraph(full?.output, ids);
    if (confirm && !confirm(output)) return false;
    // A failed/ambiguous submission must never fall back to a full film Run.
    const response = await api.queuePrompt(0, {output, workflow:full.workflow});
    if (!response?.prompt_id || (response.node_errors && Object.keys(response.node_errors).length))
        throw new Error('The assistant prompt was rejected. Check its connected model and inputs.');
    return response;
}
