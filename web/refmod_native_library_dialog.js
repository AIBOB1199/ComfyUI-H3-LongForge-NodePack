import { uiText } from "./localization.js";
export function openRefModLibrary(node, fetchEntries) {
    const previousFocus = document.activeElement;
    const dialog = document.createElement("dialog");
    dialog.className = "refmod-library";
    dialog.setAttribute("aria-label", uiText("RefMod library"));
    const style = document.createElement("style");
    style.textContent = `
      .refmod-library {box-sizing:border-box;width:min(1100px,96vw);height:90vh;max-height:90vh;padding:24px;border:1px solid #2e3d52;border-radius:16px;background:linear-gradient(180deg,#151d2a 0%,#0d1117 100%);color:#f1f5f9;font:13.5px/1.5 "Inter",system-ui,sans-serif;box-shadow:0 24px 70px rgba(0,0,0,.75);}
      .refmod-library::backdrop {background:rgba(5,8,12,.82);backdrop-filter:blur(6px);}
      .refmod-library .layout {height:100%;display:flex;flex-direction:column;gap:16px;min-height:0}
      .refmod-library header {display:flex;gap:12px;align-items:center;justify-content:space-between;padding-bottom:10px;border-bottom:1px solid rgba(148,163,184,.14)}
      .refmod-library h2 {margin:0;font-size:20px;font-weight:700;color:#ffffff}
      .refmod-library .controls {display:flex;gap:10px;flex-wrap:wrap}
      .refmod-library input,.refmod-library select,.refmod-library button {font:inherit;color:inherit;background:#090d12;border:1px solid #263244;border-radius:8px;padding:8px 12px}
      .refmod-library input {flex:1;min-width:180px}
      .refmod-library button {cursor:pointer;background:linear-gradient(180deg,#212b3b 0%,#19212e 100%);border-color:#334155;font-weight:500}
      .refmod-library button:focus-visible,.refmod-library input:focus-visible,.refmod-library select:focus-visible {outline:2px solid #2dd4bf;outline-offset:2px}
      .refmod-library .results {overflow:auto;min-height:0;flex:1;display:flex;flex-direction:column;gap:10px}
      .refmod-library article {padding:16px;border:1px solid #263244;border-radius:11px;background:#131922;display:grid;grid-template-columns:1fr auto;gap:8px 18px}
      .refmod-library .description,.refmod-library .path {grid-column:1/-1;color:#94a3b8;overflow-wrap:anywhere}
      .refmod-library .path {font-size:11.5px;font-family:ui-monospace,monospace;color:#64748b}
      .refmod-library .use {background:linear-gradient(135deg,#2dd4bf 0%,#0d9488 100%);border-color:#5eead4;color:#042f2e;font-weight:650}
      .refmod-library .status {color:#8b9bb0;min-height:20px;font-size:12px}
      @media(max-width:600px){.refmod-library{padding:14px}.refmod-library article{grid-template-columns:1fr}.refmod-library header{flex-wrap:wrap}}
    `;
    const make = (tag, text, className) => {
        const el = document.createElement(tag);
        if (text !== undefined) el.textContent = uiText(text);
        if (className) el.className = className;
        return el;
    };
    const layout = make("div", undefined, "layout");
    const header = make("header");
    const close = make("button", "Close");
    header.append(make("h2", "RefMod library"), close);
    const controls = make("div", undefined, "controls");
    const search = make("input");
    search.placeholder = uiText("Search name, folder or description");
    search.setAttribute("aria-label", uiText("Search RefMods"));
    const kind = make("select");
    kind.setAttribute("aria-label", uiText("Reference type"));
    for (const value of ["all", "image", "video", "audio", "bundle"]) {
        const option = make("option", value === "all" ? "All reference types" : value);
        option.value = value;
        kind.append(option);
    }
    const slot = make("select");
    slot.setAttribute("aria-label", uiText("Loader slot"));
    const widgets = (node.widgets || []).filter(w => /^mod_(?:[ab]_)?\d+$/.test(w.name));
    for (const widget of widgets) {
        const option = make("option", widget.name);
        option.value = widget.name;
        slot.append(option);
    }
    const refresh = make("button", "Refresh");
    controls.append(search, kind, slot, refresh);
    const status = make("div", "Loading library…", "status");
    status.setAttribute("role", "status");
    const results = make("div", undefined, "results");
    layout.append(header, controls, status, results);
    dialog.append(style, layout);
    document.body.append(dialog);
    let entries = [], disposed = false, controller;
    const cleanup = () => {
        if (disposed) return;
        disposed = true;
        controller?.abort();
        dialog.remove();
        previousFocus?.focus();
    };
    close.onclick = () => dialog.close();
    dialog.addEventListener("close", cleanup, {once:true});
    const render = () => {
        const query = search.value.trim().toLocaleLowerCase();
        const filtered = entries.filter(e => (kind.value === "all" || e.kind === kind.value)
            && [e.name,e.concept,e.description].join(" ").toLocaleLowerCase().includes(query));
        status.textContent = uiText(`${filtered.length} of ${entries.length} RefMods · choose a loader slot, then Use`);
        results.replaceChildren();
        for (const entry of filtered) {
            const row = make("article");
            const title = make("strong", entry.name);
            const use = make("button", "Use", "use");
            use.disabled = widgets.length === 0;
            use.onclick = () => {
                const widget = widgets.find(w => w.name === slot.value);
                const linked = node.inputs?.find(i => i.name === slot.value)?.link;
                if (linked != null) {
                    status.textContent = uiText(`${slot.value} is connected. Select an unconnected slot.`);
                    return;
                }
                if (!widget) return;
                widget.value = entry.name;
                widget.callback?.(entry.name);
                node.setDirtyCanvas?.(true, true);
                dialog.close();
            };
            const tokens = entry.tokens == null ? "tokens available after loading" : `${entry.tokens.toLocaleString()} tokens / copy`;
            row.append(title, use, make("div", `${entry.kind} · ${entry.concept} · ${tokens}`, "description"),
                make("div", entry.description || "No description saved", "description"),
                make("div", entry.path, "path"));
            results.append(row);
        }
        if (!filtered.length) results.append(make("p", "No matching RefMods. Try another search or Refresh after adding files."));
    };
    const load = async () => {
        controller?.abort();
        controller = new AbortController();
        const signal = controller.signal;
        refresh.disabled = true;
        try {
            const data = await fetchEntries(signal);
            if (disposed || signal.aborted) return;
            entries = data;
            render();
        } catch (error) {
            if (!disposed && !signal.aborted) status.textContent = uiText(`Could not load library: ${error.message}`);
        } finally {
            if (!disposed && !signal.aborted) refresh.disabled = false;
        }
    };
    search.oninput = render;
    kind.onchange = render;
    refresh.onclick = load;
    dialog.showModal();
    search.focus();
    load();
    return dialog;
}
