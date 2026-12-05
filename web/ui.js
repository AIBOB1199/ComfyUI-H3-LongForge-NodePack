import { uiText } from "./localization.js";
// Small, local UI primitives. No global ComfyUI styles or player libraries.
export function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = uiText(text);
    return node;
}

export function icon(name) {
    const paths = {
        play: 'M8 5l11 7-11 7V5Z', pause: 'M8 5v14M16 5v14',
        volume: 'M11 5 6 9H3v6h3l5 4V5ZM15 8a6 6 0 0 1 0 8M18 5a10 10 0 0 1 0 14',
        muted: 'M11 5 6 9H3v6h3l5 4V5ZM16 9l6 6M22 9l-6 6',
        expand: 'M9 3H3v6M15 3h6v6M3 15v6h6M21 15v6h-6',
        film: 'M4 4h16v16H4zM8 4v16M16 4v16M4 9h4M4 15h4M16 9h4M16 15h4',
        check: 'm5 12 4 4L19 6', clock: 'M12 7v5l3 2M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0Z',
        upload: 'M12 16V3m-5 5 5-5 5 5M4 15v6h16v-6',
    };
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('viewBox', '0 0 24 24'); svg.setAttribute('fill', 'none');
    svg.setAttribute('stroke', 'currentColor'); svg.setAttribute('stroke-width', '1.6');
    svg.setAttribute('stroke-linecap', 'round'); svg.setAttribute('stroke-linejoin', 'round');
    svg.setAttribute('aria-hidden', 'true');
    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    path.setAttribute('d', paths[name] || paths.film); svg.append(path); return svg;
}

const clock = seconds => {
    const s = Number.isFinite(seconds) ? Math.max(0, Math.floor(seconds)) : 0;
    return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
};

export function playerControls(video, surface, report) {
    const bar = el('div', 'lf-transport');
    const button = (label, glyph, callback) => {
        const b = el('button', 'lf-icon-button'); b.type = 'button';
        b.title = uiText(label); b.setAttribute('aria-label', uiText(label)); b.append(icon(glyph));
        b.onclick = callback; bar.append(b); return b;
    };
    const play = button('Play scene', 'play', async () => {
        if (!video.paused) video.pause();
        else try { await video.play(); } catch { report(uiText('Playback could not start. Try loading the preview again.')); }
    });
    const time = el('span', 'lf-player-time', '0:00 / 0:00');
    const seek = el('input', 'lf-seek'); seek.type = 'range'; seek.min = '0'; seek.max = '1'; seek.step = '0.01'; seek.value = '0';
    seek.setAttribute('aria-label', uiText('Seek scene'));
    seek.oninput = () => { if (Number.isFinite(video.duration)) video.currentTime = Number(seek.value); };
    bar.append(time, seek);
    const mute = button('Mute scene', 'volume', () => { video.muted = !video.muted; update(); });
    const full = button('Full screen', 'expand', async () => {
        try {
            if (document.fullscreenElement === surface) await document.exitFullscreen();
            else if (surface.requestFullscreen) await surface.requestFullscreen();
            else if (video.webkitEnterFullscreen) video.webkitEnterFullscreen();
        } catch { report(uiText('Full screen is unavailable in this browser.')); }
    });
    full.disabled = !surface.requestFullscreen && !video.webkitEnterFullscreen;
    function update() {
        const ready = !video.hidden && Number.isFinite(video.duration) && video.duration > 0;
        play.disabled = seek.disabled = mute.disabled = !ready;
        bar.hidden = video.hidden;
        const playing = !video.paused && !video.ended;
        play.replaceChildren(icon(playing ? 'pause' : 'play'));
        play.setAttribute('aria-label', uiText(playing ? 'Pause scene' : 'Play scene'));
        play.title = uiText(playing ? 'Pause scene' : 'Play scene');
        mute.replaceChildren(icon(video.muted ? 'muted' : 'volume'));
        mute.setAttribute('aria-label', uiText(video.muted ? 'Unmute scene' : 'Mute scene'));
        time.textContent = uiText(`${clock(video.currentTime)} / ${clock(video.duration)}`);
        seek.max = ready ? String(video.duration) : '1'; seek.value = String(video.currentTime || 0);
        seek.setAttribute('aria-valuetext', time.textContent);
    }
    for (const name of ['loadedmetadata', 'timeupdate', 'play', 'pause', 'ended', 'volumechange', 'emptied']) video.addEventListener(name, update);
    video.addEventListener('error', () => { if (video.getAttribute('src')) report(uiText('The browser could not play this preview.'), true); });
    video.playsInline = true; video.controls = false;
    bar.addEventListener('pointerdown', e => e.stopPropagation());
    bar.addEventListener('keydown', e => e.stopPropagation());
    update(); return {element: bar, update};
}

export function setupRenderPanel(node) {
    const box = el('div', 'lf-panel lf-render');
    for (const event of ['pointerdown', 'keydown', 'wheel']) box.addEventListener(event, e => e.stopPropagation());
    const status = el('div', 'lf-render-heading');
    const indicator = el('span', 'lf-state-indicator'); indicator.append(icon('clock'));
    const copy = el('div', 'lf-render-copy');
    const title = el('strong', '', 'Ready to render');
    const subtitle = el('span', 'lf-muted', 'Choose an action in Project & Scenes, then Run.');
    copy.append(title, subtitle); status.append(indicator, copy);
    const stats = el('div', 'lf-render-stats'); stats.hidden = true;
    const meter = el('progress', 'lf-render-meter'); meter.hidden = true;
    meter.setAttribute('aria-label', uiText('Sampling progress'));
    const details = el('details', 'lf-details'); details.hidden = true;
    details.append(el('summary', '', 'Timing details'));
    const timingGrid = el('div', 'lf-timings'); details.append(timingGrid);
    const note = el('div', 'lf-render-note', 'Scene playback lives in Project & Scenes. The finished film appears here after export.');
    const audioWindows = el('div', 'lf-audio-window'); audioWindows.hidden = true;
    const diagnostics = el('div', 'lf-render-diagnostics'); diagnostics.hidden = true;
    const recommendations = el('div', 'lf-seam-recommendations'); recommendations.hidden = true;
    box.append(status, meter, stats, diagnostics, recommendations, audioWindows, details, note);
    const w = node.addDOMWidget('render_panel', 'div', box, {serialize:false, getMinHeight:()=>255, getMaxHeight:()=>360}); w.serialize = false;
    const seconds = v => `${Number(v || 0).toFixed(1)} s`;
    function timings(t) {
        timingGrid.replaceChildren(); details.hidden = !t;
        if (!t) return;
        for (const [key, label] of [['source_read_seconds','Read'],['conditioning_seconds','Conditioning'],['sampling_seconds','Sampling'],['hq_seconds','HQ finish'],['save_seconds','Save'],['preview_seconds','Preview'],['export_seconds','Export']]) {
            if (t[key] !== undefined) timingGrid.append(el('span', '', label), el('strong', '', seconds(t[key])));
        }
    }
    function state(phase, heading, text) {
        box.setAttribute('data-state', phase); title.textContent = uiText(heading); subtitle.textContent = uiText(text);
        indicator.replaceChildren(icon(phase === 'done' ? 'check' : 'clock'));
        meter.hidden = phase !== 'running'; meter.removeAttribute('value');
    }
    node._lfRenderPhase = data => {
        node._lfRendering = true;
        state('running', data.label || 'Rendering', data.scene ? `Scene ${data.scene} · ${data.project || ''}` : 'Preparing the selected action…');
    };
    node._lfRenderSampling = data => {
        if (!node._lfRendering || !Number.isFinite(data.max) || data.max <= 0) return;
        meter.hidden = false; meter.max = data.max; meter.value = data.value;
        subtitle.textContent = uiText(`Sampling · step ${data.value} of ${data.max}`);
    };
    node._lfRenderResult = result => {
        node._lfRendering = false;
        const extra = (result.warnings || []).filter(Boolean).join(' ');
        state('done', result.kind === 'bridge' ? 'Bridge saved' : result.kind === 'hq_scene' ? 'HQ clip ready' : result.kind === 'hq_film' ? 'HQ film ready' : result.kind === 'export' ? 'Film exported' : result.kind === 'preview' ? 'Preview ready' : result.kind === 'seam_lab' ? 'Seam previews ready' : 'Scene saved', extra ? `${result.summary} · ${extra}` : result.summary);
        if (result.version) subtitle.title = uiText(`LongForge ${result.version}`);
        const head = result.head; stats.replaceChildren(); stats.hidden = !head;
        if (head) for (const [value,label] of [[String(head.cursor || 0),'Saved scenes'],[`${(((head.end_frame || 0)-(head.source_padding_frames || 0))/24).toFixed(2)} s`,'Film duration']]) {
            const stat = el('div'); stat.append(el('strong','',value),el('span','',label)); stats.append(stat);
        }
        const last = result.timings?.at(-1);
        diagnostics.replaceChildren(); diagnostics.hidden = true;
        const sceneDiagnostics = last?.diagnostics;
        if (sceneDiagnostics) {
            const continuity = sceneDiagnostics.continuity || {};
            const nativeCache = sceneDiagnostics.native_cache;
            const values = [];
            if (continuity.mode) values.push(['Continuity', `${continuity.mode} · ${Number(continuity.selected_frames || 0)}F${continuity.risk ? ` · ${continuity.risk}` : ''}`]);
            if (nativeCache) {
                const effective = nativeCache.profile === 'AUTO' ? ` → ${nativeCache.effective_profile}` : '';
                values.push(['Native cache', `${nativeCache.profile}${effective} · reused ${nativeCache.reused}/${nativeCache.calls}`]);
            }
            if (sceneDiagnostics.audio_continuity) values.push(['Audio continuity', `${sceneDiagnostics.audio_continuity}${sceneDiagnostics.audio_transition ? ` · ${sceneDiagnostics.audio_transition.soft_steps * 25} ms` : ''}`]);
            values.push(['Audio history', `${Number(sceneDiagnostics.effective_audio_history_frames || 0)}F${sceneDiagnostics.audio_history_suppressed ? ' · safety-disabled' : ''}`]);
            for (const [label, value] of values) {
                const row = el('div'); row.append(el('span', '', label), el('strong', '', value)); diagnostics.append(row);
            }
            diagnostics.hidden = false;
        }
        const diagnosticWavs = result.kind === 'export' && result.qa?.diagnostic_wavs;
        if (diagnosticWavs) {
            for (const [label, path] of [['H3 audio before repair', diagnosticWavs.before_repair],
                                          ['Export audio before AAC', diagnosticWavs.before_aac]]) {
                const name = String(path || '').split(/[\\/]/).pop();
                const row = el('div'); row.append(el('span', '', label), el('strong', '', name));
                diagnostics.append(row);
            }
            diagnostics.hidden = false;
        }
        recommendations.replaceChildren();
        const qaRecommendations = result.qa?.recommendations || [];
        recommendations.hidden = !qaRecommendations.length;
        for (const item of qaRecommendations) {
            recommendations.append(el('div', `lf-seam-${String(item.severity || 'review').toLowerCase()}`,
                `${item.severity || 'REVIEW'} · before Scene ${item.join_to_scene}: ${item.reason}. ${item.action}`));
        }
        audioWindows.hidden = !last?.audio_reference_windows?.length;
        audioWindows.textContent = uiText((last?.audio_reference_windows || []).map(w => `${w.slot}: ${w.start_seconds.toFixed(2)}–${w.end_seconds.toFixed(2)} s${w.padded_samples ? ' · silence padded' : ''}`).join('\n'));
        timings(last);
    };
    node._lfRenderError = text => { node._lfRendering = false; state('error','Render stopped',text || 'Check the ComfyUI error report. Saved scenes remain available.'); };
    node._lfRenderInterrupted = () => { node._lfRendering = false; state('idle','Rendering interrupted','Saved scenes remain available in Project & Scenes.'); };
}
