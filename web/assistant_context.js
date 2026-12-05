import { el } from './ui.js';
import { app } from '../../scripts/app.js';

// The node keeps its 7.3 widgets. Only an explicit preview opens this existing-style dialog.
export function setupAssistantContext(node) {
    let removed = false, modal = null;
    const notify = text => app.extensionManager?.toast?.add({severity:'info',summary:'Prompt Assistant',detail:String(text?.message || text),life:7000});
    const close = () => { modal?.remove(); modal = null; };
    node._lfReceiveContext = result => {
        const pending = node._lfContextRequest;
        if (removed || !pending || result.request_id !== pending.request_id ||
            String(result.project_node_id) !== String(pending.projectNode.id)) return;
        node._lfRequestBusy = false; delete node._lfTask; delete node._lfContextRequest;
        if (pending.signature !== node._lfAssistantSignature?.() ||
            pending.editor !== pending.projectNode._lfEditorSignature?.() ||
            pending.references !== pending.currentReferences?.()) {
            notify('Context changed while it was prepared. Preview it again.'); return;
        }
        close();
        const overlay = el('div', 'lf-panel lf-dialog-overlay');
        const content = el('div', 'lf-dialog'), header = el('div', 'lf-toolbar');
        overlay.setAttribute('role', 'dialog'); overlay.setAttribute('aria-label', 'Actual sent context');
        header.append(el('strong', '', 'Actual sent context'));
        const done = el('button', 'lf-button', 'Close'); done.type = 'button'; done.onclick = close; header.append(done);
        content.append(header, el('div', 'lf-muted', `${result.backend} · ${result.labels?.length || 0} attached frames · no LLM request sent`));
        for (const [index, src] of (result.images || []).entries()) {
            if (!/^data:image\/jpeg;base64,[A-Za-z0-9+/=]+$/.test(src)) continue;
            const figure = el('figure'), image = el('img'); image.src = src;
            image.alt = result.labels?.[index] || 'Attached picture'; image.style.maxWidth = '100%'; image.style.maxHeight = '240px';
            figure.append(image, el('figcaption', '', image.alt)); content.append(figure);
        }
        for (const [title, text] of [['System instructions',result.system],['User task',result.user]]) {
            const pre = el('pre', '', text); pre.style.whiteSpace = 'pre-wrap'; pre.style.overflowWrap = 'anywhere';
            content.append(el('strong', '', title), pre);
        }
        overlay.append(content); modal = overlay; document.body.append(overlay);
        overlay.onclick = event => { if (event.target === overlay) close(); };
        overlay.onkeydown = event => { if (event.key === 'Escape') { event.stopPropagation(); close(); } };
        done.focus(); notify('Context prepared. No LLM request was sent.');
    };
    node._lfContextError = error => { node._lfRequestBusy = false; delete node._lfContextRequest; notify(error); };
    node._lfPreviewContext = () => {
        if(node.mode!==0){notify('Enable Prompt Assistant with Ctrl+B before previewing context.');return;}
        const projects = (node.graph?._nodes || []).filter(n => n.comfyClass === 'LongForgeProject' && n.mode === 0);
        if (projects.length !== 1 || !projects[0]._lfPreviewAssistantContext) {
            notify('Use one active Project & Scenes to preview its selected scene.'); return;
        }
        projects[0]._lfPreviewAssistantContext(node);
    };
    const previous = node.onRemoved;
    node.onRemoved = function () { removed = true; close(); return previous?.apply(this, arguments); };
}
