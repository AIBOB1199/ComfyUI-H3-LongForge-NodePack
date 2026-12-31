// Presentation only. Native input names and their serialized order stay stable.
export function setupHQControls(node, {show, bind, translate = value => value}) {
    const field = name => node.widgets?.find(w => w.name === name);
    const linked = name => node.inputs?.some(input => input.name === name && input.link != null);
    const properties = () => {
        node.properties ??= {};
        return node.properties.longforge_hq_controls ??= {};
    };
    const sizeFields = ['scale', 'target_width', 'target_height', 'target_megapixels'];
    const connectedSize = () => sizeFields.some(linked);
    const currentSize = () => Number(field('target_width')?.value) || Number(field('target_height')?.value)
        ? 'Exact size' : Number(field('target_megapixels')?.value) > 0 ? 'Megapixels' : 'Scale';
    const size = node.addWidget('combo', 'Output size', currentSize(), value => {
        if (connectedSize()) { refresh(); return; }
        const saved = properties();
        for (const key of sizeFields) {
            const value = Number(field(key)?.value);
            if (Number.isFinite(value) && value > 0) saved[key] = value;
        }
        field('target_width').value = value === 'Exact size' ? saved.target_width || 1024 : 0;
        field('target_height').value = value === 'Exact size' ? saved.target_height || 1024 : 0;
        field('target_megapixels').value = value === 'Megapixels' ? saved.target_megapixels || 1 : 0;
        refresh();
    }, {values:['Megapixels', 'Scale', 'Exact size'], serialize:false});
    size.serialize = false;
    const advanced = node.addWidget('button', 'Advanced HQ settings', null, () => {
        properties().advanced = !properties().advanced;
        refresh();
    }, {serialize:false});
    advanced.serialize = false;
    const page = field('film_method') && node.addWidget('combo', 'Film settings', 'Picture', () => refresh(),
        {values:['Picture', 'Processing', 'Output', 'Models'], serialize:false});
    if (page) page.serialize = false;
    // Visual ordering is independent of the canonical HQ_FIELDS save/restore order.
    const order = ['mode', 'model_name', 'Output size', 'scale', 'target_megapixels',
        'target_width', 'target_height', 'refine_steps', 'refine_denoise', 'refine_memory',
        'Advanced HQ settings', 'precision', 'temporal_chunking', 'refine_sampler',
        'refine_scheduler', 'refine_cfg', 'refine_audio', 'reencode_endpoints',
        'tile_size', 'refine_chunk_tokens', 'memory_budget_mb', 'film_method', 'Film settings'];
    const rank = name => order.includes(name) ? order.indexOf(name) : order.length;
    node.widgets.sort((a,b) => rank(a.name) - rank(b.name));
    function refresh() {
        const enabled = field('mode')?.value !== 'OFF';
        const refine = field('mode')?.value === 'UPSCALE + REFINE';
        const expanded = !!properties().advanced;
        const connected = connectedSize();
        size.value = currentSize();
        show(size, enabled && !connected);
        show(field('model_name'), enabled);
        for (const name of sizeFields) {
            const selected = name === 'scale' ? size.value === 'Scale'
                : name === 'target_megapixels' ? size.value === 'Megapixels' : size.value === 'Exact size';
            show(field(name), enabled && (connected || selected));
        }
        for (const name of ['refine_steps','refine_denoise','refine_memory']) show(field(name), refine);
        for (const name of ['precision','temporal_chunking']) show(field(name), enabled && (expanded || linked(name)));
        for (const name of ['refine_sampler','refine_scheduler','refine_cfg','refine_audio','reencode_endpoints'])
            show(field(name), refine && (expanded || linked(name)));
        const tiled = refine && field('refine_memory')?.value !== 'FULL';
        for (const name of ['refine_chunk_tokens','memory_budget_mb']) show(field(name), tiled);
        show(field('tile_size'), tiled && field('refine_memory')?.value === 'TILED');
        show(advanced, enabled);
        const film = field('film_method')?.value;
        const active = film === 'ic' || film === 'regen2k';
        const redraw = active && (linked('film_denoise') || Number(field('film_denoise')?.value) > 0);
        if (page) {
            show(page, active);
            const group = (section, names, allowed = true) => {
                for (const name of names) {
                    const w = field('film_' + name);
                    if (w) show(w, active && page.value === section && allowed);
                }
            };
            group('Picture', ['network','mp','denoise']);
            group('Picture', ['steps','faces','seed'], redraw);
            group('Picture', ['start'], redraw && (film === 'regen2k' || field('film_faces')?.value === 'on'));
            group('Picture', ['sharpness'], field('film_network')?.value === '2D');
            group('Processing', ['tile_tokens','sampler','attention','chunking','tiling'], redraw);
            group('Processing', ['join'], redraw && field('film_chunking')?.value !== false);
            group('Processing', ['cache']);
            group('Output', ['quality','codec','rate','interpolate']);
            group('Models', ['style'], redraw && film === 'regen2k');
            group('Models', ['live_ic'], redraw && film === 'ic');
            group('Models', ['dit', 'upscaler']);
            group('Models', ['lora'], redraw);
        }
        advanced.label = translate(expanded ? 'Hide advanced HQ settings' : 'Advanced HQ settings');
        if (node.computeSize && node.setSize) node.setSize([Math.max(410,node.size[0]),Math.max(90,node.computeSize()[1])]);
        node.graph?.setDirtyCanvas(true,true);
    }
    bind(node, ['mode','refine_memory','film_method','film_network','film_faces','film_denoise','film_chunking',...sizeFields], refresh);
    node._lfOptionsRefresh = refresh;
    refresh();
}
