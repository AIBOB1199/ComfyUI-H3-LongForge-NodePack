import { el, icon } from './ui.js';
import { fieldLabel } from './presentation.js';

// Labels belong to this node only. Keep prompt keys, combo values and HQ_FIELDS unchanged.
const labels = {
    mode: 'Scene HQ mode', model_name: '3D model', scale: 'Scale factor',
    target_width: 'Width · px', target_height: 'Height · px', target_megapixels: 'Target size · MP',
    precision: 'Model precision', temporal_chunking: 'Split long scenes',
    refine_steps: 'Refine steps', refine_denoise: 'Refine strength', refine_memory: 'Refine memory',
    refine_sampler: 'Refine sampler', refine_scheduler: 'Refine scheduler', refine_cfg: 'Refine CFG',
    refine_audio: 'Refine audio', reencode_endpoints: 'Re-encode first and last frames',
    tile_size: 'Tile size · px', refine_chunk_tokens: 'Chunk length · tokens',
    memory_budget_mb: 'VRAM budget · MB (0 = auto)',
    film_method: 'After export · H3', film_network: 'Film upscaler', film_mp: 'Film target · MP',
    film_denoise: 'Redraw strength', film_steps: 'Redraw steps', film_start: 'Redraw start',
    film_faces: 'Small faces', film_sharpness: '2D sharpness', film_seed: 'Redraw seed',
    film_tile_tokens: 'Tile budget · tokens (0 = auto)', film_sampler: 'Redraw sampler',
    film_attention: 'Attention', film_chunking: 'Split long films', film_join: 'Chunk transition',
    film_tiling: 'Split frames into tiles', film_cache: 'Reuse VAE encoding',
    film_quality: 'Video quality', film_codec: 'Video codec', film_rate: 'Base frame rate',
    film_interpolate: 'RTX frame generation', film_style: 'Film description',
    film_live_ic: 'IC · read each chunk', film_dit: 'Clean DiT', film_upscaler: 'Latent upscaler',
    film_lora: 'Redraw LoRA',
};
const sceneSections = ['Scene', 'Advanced'];
const sections = ['Picture', 'Processing', 'Output', 'Models'];
const sectionHints = {
    Scene: 'Change scene sizes and refinement. These settings also apply to HQ SELECTED.',
    Advanced: 'Scene precision, temporal chunks and advanced refinement options.',
    Picture: 'Film size, detail and small faces. 2 MP is about 1080p in widescreen.',
    Processing: 'Sampling, memory use and transitions between chunks.',
    Output: 'Codec, quality and frame rate for the extra file. Audio is copied.',
    Models: 'Keep AUTO or enter exact model filenames including any subfolder.',
};

// The strip is only navigation. The native controls below it own every render value.
function navigation(node, select) {
    if (!node.addDOMWidget || typeof document === 'undefined') return null;
    const box = el('div', 'lf-panel lf-hq');
    const info = el('div', 'lf-hq-info');
    info.setAttribute('role','status');
    const label = el('strong'), hint = el('span');
    info.append(icon('film'), label, hint);
    const bar = el('div', 'lf-hq-sections');
    bar.setAttribute('role','group');
    bar.setAttribute('aria-label','HQ settings');
    const buttons = [...sceneSections, ...sections].map(name => {
        const button = el('button', '', name);
        button.type = 'button';
        button.dataset.section = name;
        button.title = sectionHints[name];
        button.addEventListener('click', () => select(name));
        bar.append(button);
        return button;
    });
    box.append(info, bar);
    let height = 46;
    const widget = node.addDOMWidget('hq_navigation', 'div', box,
        {serialize:false, margin:6, getMinHeight:()=>height, getMaxHeight:()=>height});
    widget.serialize = false;
    return ({scene, film, selected, external, zero, icAuto, method}) => {
        height = film || scene ? 82 : 46;
        bar.hidden = !film && !scene;
        for (const b of buttons) {
            const section = b.dataset.section;
            b.hidden = sceneSections.includes(section) ? !scene : !film;
            b.setAttribute('aria-pressed', String(section === selected));
        }
        bar.classList.toggle('lf-hq-both', scene && film);
        const both = scene && film;
        box.classList.toggle('lf-hq-warn', !external && (both || icAuto));
        const [title, text] = external ? ['Linked inputs', 'Connected controls set the modes at run time.']
            : both ? ['Both enabled', 'For film only, set Scene HQ mode to OFF.']
            : scene ? ['Scene HQ', 'Use HQ SELECTED for a saved scene.']
            : !film ? ['HQ off', 'Choose a scene mode or upscale after export.']
            : icAuto ? ['IC faces', 'Select on to refine faces. IC skips auto.']
            : zero ? ['Upscale only', 'No redraw. The film copy keeps the audio.']
            : [method === 'ic' ? 'IC · REF2VA' : 'Regen2K · FL2VA', 'EXPORT FILM adds a copy with the same audio.'];
        if (label.textContent !== title) label.textContent = title;
        if (hint.textContent !== text) hint.textContent = text;
        info.title = title + ' · ' + text;
    };
}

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
    let editingScene = false;
    let sceneSection;
    const page = field('film_method') && node.addWidget('combo', 'Film settings', 'Picture', () => {
        editingScene = false;
        refresh();
    }, {values:sections.slice(), serialize:false});
    if (page) page.serialize = false;
    const paint = page && navigation(node, name => {
        editingScene = sceneSections.includes(name);
        if (editingScene) sceneSection = name;
        else page.value = name;
        refresh();
    });
    // Labels can be renamed on widgets and on linked sockets independently.
    // Only replace known captions. In particular, clearing an IC hint must not
    // undo a rename made while the hint was visible.
    const faceHint = 'Small faces · auto skipped in IC';
    const startHint = 'Face redraw start';
    const setLabels = (ic, icAuto) => {
        const schema = node.constructor?.nodeData?.input;
        for (const item of [...(node.widgets ?? []), ...(node.inputs ?? [])]) {
            const {name, label} = item;
            if (!Object.hasOwn(labels, name)) continue;
            const hint = name === 'film_faces' ? faceHint : name === 'film_start' ? startHint : null;
            const spec = schema?.required?.[name] ?? schema?.optional?.[name];
            const standard = !label || label === name || label === labels[name] || label === hint ||
                label === fieldLabel(name) || label === item.options?.display_name ||
                label === spec?.[1]?.display_name || translate(label) !== label;
            if (standard) {
                const useHint = hint && item === field(name) && (name === 'film_faces' ? icAuto : ic);
                const caption = useHint ? hint : labels[name];
                if (label !== caption) item.label = caption;
            }
            const input = item.element ?? item.inputEl;
            if (input?.matches?.('textarea,input')) input.setAttribute('aria-label', item.label);
        }
    };
    // Visual ordering is independent of the canonical HQ_FIELDS save/restore order.
    const order = ['mode', 'film_method', 'hq_navigation', 'model_name', 'Output size', 'scale', 'target_megapixels',
        'target_width', 'target_height', 'refine_steps', 'refine_denoise', 'refine_memory',
        'Advanced HQ settings', 'precision', 'temporal_chunking', 'refine_sampler',
        'refine_scheduler', 'refine_cfg', 'refine_audio', 'reencode_endpoints',
        'tile_size', 'refine_chunk_tokens', 'memory_budget_mb', 'Film settings',
        'film_network','film_mp','film_sharpness','film_denoise','film_steps','film_start','film_faces','film_seed',
        'film_sampler','film_attention','film_chunking','film_join','film_tiling','film_tile_tokens','film_cache',
        'film_quality','film_codec','film_rate','film_interpolate',
        'film_dit','film_upscaler','film_lora','film_style','film_live_ic'];
    const rank = name => order.includes(name) ? order.indexOf(name) : order.length;
    node.widgets.sort((a,b) => rank(a.name) - rank(b.name));
    function refresh() {
        const sceneLink = linked('mode'), filmLink = linked('film_method');
        const mode = field('mode')?.value, film = field('film_method')?.value;
        const scene = sceneLink || mode === 'UPSCALE' || mode === 'UPSCALE + REFINE';
        const active = filmLink || film === 'ic' || film === 'regen2k';
        if (!scene || !active) editingScene = false;
        if (page && !sections.includes(page.value)) page.value = 'Picture';
        const enabled = scene && (!active || !paint || editingScene);
        const refine = enabled && (sceneLink || mode === 'UPSCALE + REFINE');
        const selectedScene = sceneSection ?? (properties().advanced ? 'Advanced' : 'Scene');
        const expanded = paint ? selectedScene === 'Advanced' : !!properties().advanced;
        const basics = enabled && (!paint || !expanded);
        const connected = connectedSize();
        size.value = currentSize();
        show(size, basics && !connected);
        show(field('model_name'), basics);
        for (const name of sizeFields) {
            const selected = name === 'scale' ? size.value === 'Scale'
                : name === 'target_megapixels' ? size.value === 'Megapixels' : size.value === 'Exact size';
            show(field(name), basics && (connected || selected));
        }
        for (const name of ['refine_steps','refine_denoise','refine_memory']) show(field(name), refine && basics);
        for (const name of ['precision','temporal_chunking']) show(field(name), enabled && (expanded || linked(name)));
        for (const name of ['refine_sampler','refine_scheduler','refine_cfg','refine_audio','reencode_endpoints'])
            show(field(name), refine && (expanded || linked(name)));
        const tiled = refine && basics && (linked('refine_memory') || field('refine_memory')?.value !== 'FULL');
        for (const name of ['refine_chunk_tokens','memory_budget_mb']) show(field(name), tiled);
        show(field('tile_size'), tiled && (linked('refine_memory') || field('refine_memory')?.value === 'TILED'));
        show(advanced, enabled && !paint);
        const redraw = active && (linked('film_denoise') || Number(field('film_denoise')?.value) > 0);
        const ic = film === 'ic' && !filmLink;
        const icAuto = redraw && ic && field('film_faces')?.value === 'auto' && !linked('film_faces');
        setLabels(ic, icAuto);
        if (page) {
            show(page, active && !paint);
            paint?.({scene, film:active, method:film, external:sceneLink || filmLink, zero:!redraw, icAuto,
                selected:enabled ? selectedScene : page.value});
            const group = (section, names, allowed = true) => {
                for (const name of names) {
                    const w = field('film_' + name);
                    if (w) show(w, active && !editingScene && page.value === section && allowed);
                }
            };
            group('Picture', ['network','mp','denoise']);
            group('Picture', ['steps','faces','seed'], redraw);
            group('Picture', ['start'], redraw && (filmLink || linked('film_faces') || film === 'regen2k' || field('film_faces')?.value === 'on'));
            group('Picture', ['sharpness'], linked('film_network') || field('film_network')?.value === '2D');
            // The upscaler still makes a temporal plan at zero strength. It checks
            // the token budget before allowing a whole film in a single pass.
            const split = linked('film_chunking') || field('film_chunking')?.value !== false;
            const whole = linked('film_chunking') || field('film_chunking')?.value === false;
            group('Processing', ['chunking']);
            group('Processing', ['tile_tokens'], redraw || whole);
            group('Processing', ['sampler','attention','tiling'], redraw);
            // Windowed mode can request a whole-film trajectory even with splitting off.
            const windowed = linked('film_join') || field('film_join')?.value === 'windowed';
            group('Processing', ['join'], redraw && (split || windowed));
            group('Processing', ['cache']);
            group('Output', ['quality','codec','rate','interpolate']);
            group('Models', ['style'], redraw && (filmLink || film === 'regen2k'));
            group('Models', ['live_ic'], redraw && (filmLink || film === 'ic'));
            group('Models', ['dit', 'upscaler']);
            group('Models', ['lora'], redraw);
        }
        advanced.label = translate(expanded ? 'Hide advanced HQ settings' : 'Advanced HQ settings');
        if (node.computeSize && node.setSize) {
            const width = Math.max(410, node.size[0]), height = Math.max(90, node.computeSize()[1]);
            if (width !== node.size[0] || height !== node.size[1]) node.setSize([width, height]);
        }
        node.graph?.setDirtyCanvas(true,true);
    }
    bind(node, ['mode','refine_memory','film_method','film_network','film_faces','film_denoise','film_chunking','film_join',...sizeFields], refresh);
    const connected = node.onConnectionsChange;
    node.onConnectionsChange = function (...args) {
        const result = connected?.apply(this, args);
        queueMicrotask(() => { if (node.graph) refresh(); });
        return result;
    };
    node._lfOptionsRefresh = refresh;
    refresh();
}
