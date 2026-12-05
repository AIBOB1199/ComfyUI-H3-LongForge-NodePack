// A widget can refresh both its own panel and connected LongForge controls.
function dispatch(widget) {
    if (!widget._lfRefreshPending) return;
    widget._lfRefreshPending = false;
    if (widget._lfOwner && !widget._lfOwner.graph) return;
    for (const refresh of widget._lfListeners) refresh();
}
export function bindWidget(widget, listener) {
    if (!widget) return;
    widget._lfListeners ??= new Set();
    if (listener) widget._lfListeners.add(listener);
    if (widget._lfCallbackProxy && widget.callback === widget._lfCallbackProxy) return;
    const original = widget.callback;
    widget.callback = widget._lfCallbackProxy = function (...args) {
        const result = original?.apply(this, args);
        if (!widget._lfRefreshPending) {
            widget._lfRefreshPending = true;
            setTimeout(() => dispatch(widget), 0);
        }
        return result;
    };
}
export function flushWidgetBindings(node) {
    for (const widget of node?.widgets ?? []) if (widget._lfListeners?.size) dispatch(widget);
}
export function restoreWidgetBindings(node) {
    for (const widget of node?.widgets ?? []) if (widget._lfListeners?.size) {
        widget._lfOwner = node;
        bindWidget(widget);
    }
}
