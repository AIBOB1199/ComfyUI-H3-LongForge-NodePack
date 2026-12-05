// Serialize the real NVIDIA widgets as parameters. The video frames are supplied
// only by the streaming exporter, not through the graph scheduler's image cache.
const slots = {
    upscale: 'RTXVideoSuperResolution',
    frames: 'RTXVideoFrameGeneration',
    hdr: 'RTXTrueHDR',
};
const link = value => Array.isArray(value) && value.length === 2;
const literal = value => typeof value === 'string' || typeof value === 'boolean' ||
    (typeof value === 'number' && Number.isFinite(value));
const setting = value => literal(value) || (value && typeof value === 'object' &&
    !Array.isArray(value) && Object.values(value).every(literal));
const conditionalExportWidgets = new Set(['loop_seconds', 'loop_audio', 'color_strength', 'color_reference_scene']);
const hiddenSockets = new WeakMap();

export function syncRTXWidgetSockets(node) {
    if (!node.inputs?.some(input => input.name === 'rtx') ||
        typeof node.removeInput !== 'function' || typeof node.addInput !== 'function') return;
    const saved = hiddenSockets.get(node) ?? new Map();
    hiddenSockets.set(node, saved);
    const widgets = new Map((node.widgets ?? []).map(widget => [widget.name, widget]));
    for (const [name, slot] of saved) {
        if (node.inputs.some(input => input.name === name)) saved.delete(name);
        else if (widgets.get(name)?.hidden === false) {
            const {name: _, type, link: _link, pos: _pos, ...options} = slot;
            node.addInput(name, type, options);
            saved.delete(name);
        }
    }
    for (let i = node.inputs.length-1; i >= 0; i--) {
        const slot = node.inputs[i];
        if (conditionalExportWidgets.has(slot.name) && slot.widget && slot.link == null &&
            widgets.get(slot.name)?.hidden === true) {
            // Some frontends recreate unconnected widget sockets on configure.
            saved.set(slot.name, {...slot});
            node.removeInput(i);
        }
    }
}

export function fixRTXSocketLayout(graph) {
    const linksByTarget = new Map();
    for (const edge of Object.values(graph.links ?? {})) {
        if (!edge || typeof edge !== 'object') continue;
        const legacy = Array.isArray(edge);
        const target = legacy ? edge[3] : edge.target_id;
        const slot = legacy ? edge[4] : edge.target_slot;
        if (target == null || !Number.isInteger(slot)) continue;
        const key = String(target);
        if (!linksByTarget.has(key)) linksByTarget.set(key, []);
        linksByTarget.get(key).push({edge, legacy, slot});
    }
    for (const node of graph.nodes ?? []) {
        const inputs = node.inputs;
        if (!Array.isArray(inputs) || !inputs.every(input => input && typeof input === 'object')) continue;
        if (node.type !== 'LongForgeRTXSettings' &&
            !(node.type === 'LongForgeExportSettings' && inputs.some(input => input.name === 'rtx'))) continue;
        const edges = linksByTarget.get(String(node.id)) ?? [];
        const used = new Set(edges.map(({slot}) => slot));
        const sockets = [], widgets = [];
        for (const [index, input] of inputs.entries()) {
            if (!input.widget) sockets.push(index);
            else if (input.link != null || used.has(index)) widgets.push(index);
        }
        // Unlinked controls already live in widgets_values. Saving them as
        // extra sockets makes hidden Loop/Color controls claim the RTX row.
        const order = [...sockets, ...widgets];
        if (order.length === inputs.length && order.every((index, i) => i === index)) continue;
        const remap = new Map(order.map((index, i) => [index, i]));
        node.inputs = order.map(index => inputs[index]);
        for (const {edge, legacy, slot} of edges) {
            if (!remap.has(slot)) continue;
            if (legacy) edge[4] = remap.get(slot);
            else edge.target_slot = remap.get(slot);
        }
    }
}

export function prepareRTXPrompt(prompt) {
    const output = prompt?.output;
    if (!output) return prompt;
    const templates = new Set((prompt.workflow?.nodes || [])
        .filter(node => node.properties?.longforge_rtx_template === true && Object.values(slots).includes(node.type))
        .map(node => String(node.id)));
    const resolved = new Set();
    for (const node of Object.values(output)) {
        if (node?.class_type !== 'LongForgeRTXSettings' || !node.inputs) continue;
        const inputs = node.inputs;
        const snapshots = {};
        let error = '';
        for (const [slot, expected] of Object.entries(slots)) {
            const edge = inputs[slot];
            delete inputs[slot];
            const enabled = inputs['enable_' + slot];
            if (enabled !== true) {
                if (enabled != null && enabled !== false) error ||= 'Use the RTX Export switches directly.';
                continue;
            }
            const id = link(edge) ? String(edge[0]) : '';
            const original = output[id];
            if (original?.class_type !== expected || edge[1] !== 0 || !original.inputs) {
                error ||= 'Connect the output of the enabled original NVIDIA node: ' + expected;
                continue;
            }
            const entries = Object.entries(original.inputs).filter(([name]) => name !== 'images');
            if (!entries.every(([,value]) => setting(value))) {
                error ||= 'Set the RTX options on ' + expected + ' itself, without external input links.';
                continue;
            }
            resolved.add(id);
            snapshots[slot] = Object.fromEntries(entries);
        }
        inputs.config = JSON.stringify(error ? {error} : snapshots);
    }
    // Delete only settings templates without any ordinary consumer. A NVIDIA
    // node also used by a separate branch remains a real dependency there.
    const used = new Set();
    for (const node of Object.values(output)) {
        for (const value of Object.values(node?.inputs || {}))
            if (link(value)) used.add(String(value[0]));
    }
    for (const id of [...templates, ...resolved]) if (!used.has(id)) delete output[id];
    return prompt;
}
