import { api } from "../../scripts/api.js";
import { el } from "./ui.js";

async function post(route, data) {
    const response = await api.fetchApi("/longforge_unified/" + route, {
        method: "POST", headers: {"Content-Type":"application/json"}, body: JSON.stringify(data),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || response.status);
    return result;
}

export async function reviewChange(view, action, current, message) {
    try {
        const request = {name:view.name, revision:view.head};
        const plan = await post("review_action", {...request, action});
        if (!current()) throw new Error("Project changed while checking. Review it again.");
        const summary = [plan.scenes + " scenes", plan.before + " Before", plan.takes + " saved takes",
            plan.exports + " exports"].join(" · ");
        return {body:{...request,token:plan.token}, summary:(plan.broken ? "Damaged project pointer. " : "") + summary};
    } catch (error) { message(String(error)); return null; }
}

export function setupProjectCheck({projects, button, name, busy, message}) {
    const dialog = el("div", "lf-draft-dialog lf-health");
    dialog.hidden = true;
    dialog.setAttribute("role","dialog");
    dialog.setAttribute("aria-label","Check project");
    const card = el("div","lf-draft-card");
    const title = el("strong", "", "Check project");
    const summary = el("div", "lf-health-summary");
    summary.setAttribute("aria-live","polite");
    const list = el("div", "lf-health-list");
    const actions = el("div", "lf-draft-actions");
    let serial = 0, project = "";
    const full = button(actions, "Verify files", () => check(true));
    full.title = "Read all saved take and Retake files. Large projects may take a while.";
    const close = button(actions,"Close", () => { serial++; dialog.hidden = true; open.focus(); });
    const open = button(projects,"Check project", () => {
        if (busy()) { message("Wait for the current render to finish."); return; }
        project = name();
        dialog.hidden = false;
        close.focus();
        check(false);
    });
    open.title = "Check saved scenes, Before, trims and Retake files. Nothing is deleted.";
    card.append(title, summary, list, actions);
    dialog.append(card);
    return dialog;
    async function check(deep) {
        const id = ++serial;
        full.disabled = true;
        title.textContent = "Check project · " + project;
        list.replaceChildren();
        summary.textContent = deep ? "Checking saved files and checksums…" : "Reading project headers…";
        try {
            const r = await post("check_project",{name:project,full:deep});
            if (serial !== id) return;
            if (name() !== project) throw new Error("Project changed. Close this report and check again.");
            summary.textContent = (deep ? "Full check" : "Quick check") + " · " +
                (r.errors.length ? r.errors.length + " issue(s)" : "No issues detected") +
                " · " + r.warnings.length + " warning(s)";
            list.append(el("div","",r.scenes + " active scenes · " + r.before + " active Before"),
                el("div","",r.takes + " numbered takes · " + r.before_takes + " Before takes · " + r.edits + " Retake files"),
                el("div","",(r.free / 1073741824).toFixed(1) + " GiB free · " +
                    (r.stale_bytes / 1048576).toFixed(1) + " MiB of old edit previews"));
            list.append(el("div","",r.chains + " complete numbered chain(s) by header · see Saved chains"));
            if (r.seconds > 0) list.append(el("div","lf-muted",
                "Before trim: " + r.seconds.toFixed(2) + " s · about " + (r.seconds * 20e6 / 8 / 1048576).toFixed(1) +
                " MiB at 20 Mb/s (example video rate, excludes audio)."));
            list.append(el("div","lf-muted","Import audio scratch: about 14.65 MiB per source minute with audio. Latents require additional space."));
            for (const issue of r.errors) list.append(el("div","lf-health-error",issue));
            for (const warning of r.warnings) list.append(el("div","lf-health-warn",warning));
            if (!deep) list.append(el("div","lf-muted","Quick check reads headers. Use Verify files to check the saved contents."));
            if (r.stale_bytes) list.append(el("div","lf-muted","Clean unused offers to remove old edit previews."));
        } catch (error) { if (id === serial) summary.textContent = String(error); }
        finally { if (id === serial) full.disabled = false; }
    }
}
