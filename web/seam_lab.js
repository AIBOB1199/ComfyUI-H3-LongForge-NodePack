import { uiText } from "./localization.js";
import { api } from "../../scripts/api.js";
import { el } from "./ui.js";

const mediaUrl = ref => {
    const parts = ref.file.replaceAll("\\", "/").split("/");
    const filename = parts.pop();
    return api.apiURL(`/view?${new URLSearchParams({filename, subfolder:parts.join("/"), type:ref.type || "output"})}`);
};

// A film has joins with two numbered scenes or one saved Before scene (7.7).
const hasJoins = head => (head?.cursor ?? 0) >= 2 || ((head?.cursor ?? 0) >= 1 && (head?.before?.cursor ?? 0) >= 1);

export function setupSeamLab({getName, getHead, submit, activate, getEditorSignature = () => null, refreshHead = () => {}}) {
    const element = el("details", "lf-seam-lab");
    element.append(el("summary", "", "Seam Lab · review scene joins"));
    const body = el("div", "lf-seam-body"), status = el("div", "lf-muted", "Generate at least two scenes, or Scene 1 and a Before scene, to review joins.");
    status.setAttribute("aria-live", "polite");
    const row = el("div", "lf-seam-actions");
    const joinSelect = document.createElement("select"); joinSelect.setAttribute("aria-label", uiText("Scene join"));
    const takeSelect = document.createElement("select"); takeSelect.setAttribute("aria-label", uiText("Alternative take"));
    const button = (label, fn) => { const b = el("button", "lf-button", label); b.type = "button"; b.onclick = fn; row.append(b); return b; };
    const buildButton = button("Build all join previews", () => queue({}));
    row.prepend(joinSelect);
    const compareButton = button("Preview alternative", () => queue({scene: Number(joinSelect.value), take:selectedTake()?.take}));
    const chooseButton = button("Use this take", async () => {
        const head = getHead(), candidate = selectedTake(), scene = Number(joinSelect.value), name = getName();
        if (!head || !candidate || busy || loadedName !== name || loadedRevision !== head.revision) return;
        if (!window.confirm(uiText(`Use this saved take for scene ${scene}? Later scenes will become pending. Saved takes remain on disk; the current version stays restorable in Saved chains.`))) return;
        const editorSignature = getEditorSignature(), token = serial;
        busy = true; updateButtons();
        try {
            const response = await api.fetchApi("/longforge_unified/activate_take", {method:"POST",
                headers:{"Content-Type":"application/json"}, body:JSON.stringify({name, revision:head.revision, scene, take:candidate.take})});
            const result = await response.json(); if (!response.ok) throw new Error(result.error || response.status);
            if (disposed || name !== getName()) return;
            if (token !== serial || head.revision !== getHead()?.revision ||
                    editorSignature !== getEditorSignature() || scene !== Number(joinSelect.value) ||
                    candidate.take_id !== selectedTake()?.take_id) {
                refreshHead(); return;
            }
            activate(result, scene);
        } catch (error) { status.textContent = uiText(String(error)); }
        finally { busy = false; updateButtons(); }
    });
    row.insertBefore(takeSelect, compareButton);
    const player = document.createElement("video"); player.controls = true; player.preload = "metadata"; player.playsInline = true;
    player.className = "lf-seam-video"; player.setAttribute("aria-label", uiText("Seam comparison player"));
    const wave = document.createElement("canvas"); wave.width = 640; wave.height = 80; wave.className = "lf-seam-wave";
    const controls = el("div", "lf-seam-actions"), metrics = el("div", "lf-muted");
    let catalogue = [], active = new Map(), alternative = null, playingVariant = "A", shown = null;
    let activeSettings = null, alternativeSettings = null;
    const sameSettings = (left, right) => left && right &&
        ["repair_audio", "repair_video", "fade_edges", "crf", "encoding_speed"].every(key => left[key] === right[key]);
    let loadedRevision = null, loadedName = null, serial = 0, busy = false, pending = null, disposed = false;
    const abButton = (label, variant) => { const b = el("button", "lf-button", label); b.type = "button"; b.onclick = () => show(variant); controls.append(b); return b; };
    const aButton = abButton("A · active film", "A"), bButton = abButton("B · alternative", "B");
    const frameButton = (label, delta) => { const b = el("button", "lf-button", label); b.type = "button";
        b.onclick = () => { player.pause(); player.currentTime = Math.max(0, Math.min(player.duration || 0, player.currentTime + delta/24)); };
        controls.append(b); };
    frameButton("−1 frame", -1); frameButton("+1 frame", 1);
    const loopLabel = el("label", "", "Loop "), loop = document.createElement("input"); loop.type = "checkbox"; loop.checked = true; loopLabel.append(loop);
    const rangeInput = (label) => { const wrap = el("label", "", label), input = document.createElement("input");
        input.type = "number"; input.min = "0"; input.step = String(1/24); input.value = "0"; input.setAttribute("aria-label", uiText(label.trim())); wrap.append(input); controls.append(wrap); return input; };
    controls.append(loopLabel);
    const from = rangeInput("Loop from (s) "), to = rangeInput("to (s) ");
    const note = el("div", "lf-muted", "Uses the continuous film audio and current export repair settings. A level jump can be an intentional sound event. An alternative ends at this scene; later scenes need regeneration after selection.");
    body.append(row, status, player, wave, controls, metrics, note); element.append(body);

    function selectedJoin() { return catalogue.find(j => j.scene === Number(joinSelect.value)); }
    function selectedTake() { return selectedJoin()?.candidates.find(c => c.take_id === takeSelect.value); }
    function updateButtons() {
        const head = getHead(), valid = hasJoins(head);
        buildButton.disabled = busy || !valid;
        compareButton.disabled = chooseButton.disabled = busy || !selectedTake() || !valid ||
            loadedRevision !== head?.revision || loadedName !== getName();
        aButton.disabled = !active.has(Number(joinSelect.value));
        bButton.disabled = !alternative || alternative.scene !== Number(joinSelect.value) || alternative.take.file !== selectedTake()?.take.file;
    }
    function stop() { player.pause(); player.removeAttribute("src"); player.load(); shown = null; metrics.textContent = uiText(""); wave.getContext("2d")?.clearRect(0,0,wave.width,wave.height); }
    function populateTakes() {
        takeSelect.replaceChildren(new Option(uiText("Choose a compatible saved take…"), ""));
        for (const take of selectedJoin()?.candidates || []) takeSelect.append(new Option(uiText(`${take.audio_continuity} · ${take.label} · ${take.take_id.slice(0,8)}${take.seed == null ? "" : ` · seed ${take.seed}`}`), take.take_id));
        alternative = null; alternativeSettings = null; updateButtons(); show("A", false);
    }
    function draw() {
        const ctx = wave.getContext("2d"); if (!ctx || !shown) return;
        const {width:w,height:h} = wave, bins = shown.waveform || [];
        ctx.clearRect(0,0,w,h); ctx.fillStyle = "#0e1d24"; ctx.fillRect(0,0,w,h);
        const scale = Math.max(.001, ...bins.flat().map(Math.abs));
        ctx.strokeStyle = "#69bbae"; ctx.beginPath();
        bins.forEach(([low,high], i) => { const x = i*w/Math.max(1,bins.length); ctx.moveTo(x,h/2-low/scale*h*.45); ctx.lineTo(x,h/2-high/scale*h*.45); }); ctx.stroke();
        const boundary = shown.boundary_seconds / shown.duration*w;
        if (shown.soft_steps) { ctx.fillStyle = "#dfb95944"; ctx.fillRect(boundary-shown.soft_steps/40/shown.duration*w,0,shown.soft_steps/40/shown.duration*w,h); }
        ctx.strokeStyle = "#eec668"; ctx.beginPath(); ctx.moveTo(boundary,0); ctx.lineTo(boundary,h); ctx.stroke();
        ctx.strokeStyle = "#eeeeee"; const x = player.currentTime/shown.duration*w; ctx.beginPath(); ctx.moveTo(x,0); ctx.lineTo(x,h); ctx.stroke();
    }
    function show(variant, keepPosition=true) {
        const clip = variant === "B" ? alternative : active.get(Number(joinSelect.value));
        if (!clip || (variant === "B" && bButton.disabled)) { if (variant === "A") stop(); return; }
        const offset = keepPosition && shown ? player.currentTime-shown.boundary_seconds : -clip.boundary_seconds;
        const resume = !player.paused && keepPosition;
        player.pause(); shown = clip; playingVariant = variant;
        from.max = to.max = String(clip.duration); from.value = "0"; to.value = String(clip.duration);
        player.onloadedmetadata = () => { if (shown !== clip || disposed) return;
            player.currentTime = Math.max(0, Math.min(clip.duration-1/24, clip.boundary_seconds+offset));
            if (resume) player.play().catch(() => {}); draw(); };
        player.src = mediaUrl(clip.preview); player.load();
        const soft = clip.soft_steps ? ` · SOFT tail ${clip.soft_steps/40*1000} ms` : "";
        const score = clip.video_diagnostics.selected_score ?? clip.video_diagnostics.native_score;
        const visual = Number.isFinite(score) ? `visual score ${score.toFixed(4)}` : "visual score unavailable";
        metrics.textContent = uiText(`${variant} · ${clip.audio_continuity}${soft} · level change ${clip.level.delta_db > 0 ? "+" : ""}${clip.level.delta_db.toFixed(2)} dB / 200 ms${clip.level.review ? " · listen to this join" : ""} · ${visual}`);
        if (clip.geiru_drop_frames) metrics.textContent += ` · Geiru Drop ${clip.geiru_drop_frames}F`;
        if (clip.sound_release) metrics.textContent += ` · Sound Release ${clip.sound_release.release_tokens * 25} ms`;
        const audio = clip.audio_diagnostics || {};
        metrics.textContent += uiText(` · click candidates ${audio.candidates || 0} / repaired ${(audio.repairs || []).length}${audio.broad_level_jump ? " · broad audio reset remains" : ""}`);
        aButton.classList.toggle("lf-primary", variant === "A"); bButton.classList.toggle("lf-primary", variant === "B"); draw();
    }
    player.addEventListener("timeupdate", () => {
        if (!shown) return;
        const start = Math.max(0, Math.min(shown.duration-1/24, Number(from.value) || 0));
        const end = Math.max(start+1/24, Math.min(shown.duration, Number(to.value) || shown.duration));
        if (loop.checked && !player.paused && player.currentTime >= end-1/48) player.currentTime = start;
        draw();
    });
    player.addEventListener("ended", () => { if (shown && loop.checked) { player.currentTime = Math.max(0, Math.min(shown.duration-1/24, Number(from.value) || 0)); player.play().catch(() => {}); } });
    player.addEventListener("error", () => { if (shown) status.textContent = uiText("Could not play the cached preview. Rebuild the join previews."); });
    wave.onclick = event => { if (!shown) return; const rect = wave.getBoundingClientRect(); player.currentTime = Math.max(0,Math.min(shown.duration, (event.clientX-rect.left)/rect.width*shown.duration)); draw(); };
    joinSelect.onchange = populateTakes;
    takeSelect.onchange = () => { alternative = null; alternativeSettings = null; updateButtons(); if (playingVariant === "B") show("A"); };
    async function refresh() {
        const head = getHead(), name = getName(), token = ++serial;
        if (!hasJoins(head)) { catalogue = []; joinSelect.replaceChildren(); takeSelect.replaceChildren(); updateButtons(); return; }
        try {
            const response = await api.fetchApi(`/longforge_unified/seams?${new URLSearchParams({name,revision:head.revision})}`);
            const data = await response.json(); if (!response.ok) throw new Error(data.error || response.status);
            if (disposed || token !== serial || name !== getName() || head.revision !== getHead()?.revision) return;
            loadedName = name; loadedRevision = head.revision; catalogue = data.joins;
            const previous = Number(joinSelect.value);
            joinSelect.replaceChildren(...catalogue.map(j => new Option(uiText(j.scene < 0
                ? `${j.label} · ${(j.boundary_frame/24).toFixed(2)} s · no alternative takes`
                : `${j.scene-1} → ${j.scene} · ${(j.boundary_frame/24).toFixed(2)} s · ${j.candidates.length} alternative(s)`), j.scene)));
            if (catalogue.some(j => j.scene === previous)) joinSelect.value = String(previous);
            populateTakes(); status.textContent = uiText(`${catalogue.length} saved join(s). Build previews to listen and compare.`);
        } catch (error) { if (token === serial && !disposed) status.textContent = uiText(String(error)); }
    }
    async function queue(extra) {
        if (busy) return;
        const head = getHead(), name = getName(); if (!hasJoins(head)) return;
        if (extra.scene && !extra.take) return;
        const request = {...extra, revision:head.revision, request_id:Date.now()*1000+Math.floor(Math.random()*1000)};
        pending = {...request, name}; busy = true; updateButtons(); status.textContent = uiText("Preparing seam previews from saved latent…");
        try { await submit(request); }
        catch (error) { fail(error); }
    }
    function fail(error) { if (!pending) return; pending = null; busy = false; status.textContent = uiText(String(error || "Seam preview interrupted.")); updateButtons(); }
    function receive(result) {
        const data = result.seam_lab;
        if (!pending || data?.request_id !== pending.request_id) return;
        const requested = pending; pending = null; busy = false;
        if (result.project !== getName() || requested.name !== getName() || data.revision !== getHead()?.revision) { updateButtons(); return; }
        let rebuildActive = false;
        if (data.candidate) {
            if (active.size && !sameSettings(activeSettings, data.settings)) {
                active.clear(); activeSettings = null; rebuildActive = true;
            }
            alternative = data.joins[0]; alternativeSettings = data.settings; updateButtons(); show("B");
        } else {
            if (alternative && !sameSettings(alternativeSettings, data.settings)) {
                alternative = null; alternativeSettings = null;
            }
            active = new Map(data.joins.map(j => [j.scene,j])); activeSettings = data.settings; updateButtons(); show("A",false);
        }
        status.textContent = uiText(`Previews ready · audio repair ${data.settings.repair_audio ? "ON" : "OFF"} · video repair ${data.settings.repair_video ? "ON" : "OFF"}. Yellow marks the join and SOFT tail.`);
        if (rebuildActive) status.textContent += uiText(" Build all join previews to compare A and B with matching settings.");
    }
    element.addEventListener("toggle", () => { if (element.open) refresh(); else player.pause(); });
    function updateHead() {
        const head = getHead();
        if (head?.revision !== loadedRevision || getName() !== loadedName) { serial++; stop(); active.clear(); alternative = null;
            activeSettings = alternativeSettings = null;
            status.textContent = uiText(hasJoins(head) ? "Film changed. Build previews for its current joins." : "Generate at least two scenes, or Scene 1 and a Before scene, to review joins.");
            if (element.open) refresh(); }
        updateButtons();
    }
    updateButtons();
    return {element, updateHead, receive, fail, dispose() { disposed = true; serial++; pending = null; stop(); }};
}
