"""Confirm the designated Turbo loader's bypass state without inspecting filenames."""
from __future__ import annotations

TURBO_LOADER_TITLE = "07 · Turbo LoRA"
TURBO_LOADER_ROLE = "turbo_lora"
BYPASS = 4


def _is_turbo_loader(node):
    properties = node.get("properties") or {}
    title = str(node.get("title") or "").strip()
    return (
        isinstance(properties, dict) and properties.get("longforge_role") == TURBO_LOADER_ROLE
    ) or title == TURBO_LOADER_TITLE or title.startswith(TURBO_LOADER_TITLE + " ·")


def _workflow_path(workflow, render_node_id):
    nodes = workflow.get("nodes")
    links = workflow.get("links")
    if not isinstance(nodes, list) or not isinstance(links, list):
        raise ValueError("workflow nodes or links are unavailable")
    by_id = {}
    for node in nodes:
        if not isinstance(node, dict) or node.get("id") is None:
            raise ValueError("invalid workflow node")
        key = str(node["id"])
        if key in by_id:
            raise ValueError("duplicate workflow node ID")
        by_id[key] = node
    by_link = {}
    for link in links:
        if isinstance(link, (list, tuple)) and len(link) >= 6:
            key, origin, _, target, target_slot, _ = link[:6]
        elif isinstance(link, dict):
            key, origin = link.get("id"), link.get("origin_id")
            target, target_slot = link.get("target_id"), link.get("target_slot")
        else:
            raise ValueError("invalid workflow link")
        if key is None or origin is None or target is None or str(key) in by_link:
            raise ValueError("invalid or duplicate workflow link")
        by_link[str(key)] = (str(origin), str(target), target_slot)
    path, visited = [], set()
    key = str(render_node_id)
    while key in by_id:
        if key in visited:
            raise ValueError("cycle in generation model path")
        visited.add(key)
        node = by_id[key]
        path.append(node)
        inputs = node.get("inputs") or []
        if not isinstance(inputs, list) or not all(isinstance(slot, dict) for slot in inputs):
            raise ValueError("invalid workflow inputs")
        slots = [(i, slot) for i, slot in enumerate(inputs) if slot.get("name") == "model"]
        if node.get("type") == "Reroute" and not slots and len(inputs) == 1:
            slots = [(0, inputs[0])]
        if not slots:
            return path
        if len(slots) != 1:
            raise ValueError("ambiguous model input")
        slot_index, slot = slots[0]
        edge = by_link.get(str(slot.get("link")))
        if edge is None or edge[1] != key or edge[2] != slot_index:
            raise ValueError("missing or inconsistent model link")
        key = edge[0]
    raise ValueError("generation model node is missing")


def _prompt_path(prompt, render_node_id):
    path, visited = [], set()
    key = str(render_node_id)
    while key in prompt:
        if key in visited:
            raise ValueError("cycle in execution model path")
        visited.add(key)
        node = prompt[key]
        if not isinstance(node, dict) or not isinstance(node.get("inputs"), dict):
            raise ValueError("invalid execution node")
        path.append(key)
        source = node["inputs"].get("model")
        if source is None:
            return path
        if not isinstance(source, (list, tuple)) or len(source) != 2:
            raise ValueError("unknown execution model connection")
        key = str(source[0])
    raise ValueError("execution model node is missing")


def turbo_bypass_reason(prompt, render_node_id, workflow):
    """Return None only after the connected Turbo loader's bypass is confirmed.

    The full workflow retains bypassed nodes; the API prompt omits them. Compare
    both model paths so a stale snapshot cannot authorize an active loader.
    A stable role property survives renaming; older v5 workflows use the title.
    Unknown/custom graph layouts stay uncached rather than guessing a state.
    """
    prefix = "Native Cache disabled: "
    if not isinstance(workflow, dict) or not isinstance(prompt, dict) or render_node_id is None:
        return prefix + "cannot confirm 07 · Turbo LoRA bypass without the workflow and execution graph."
    try:
        path = _workflow_path(workflow, render_node_id)
        loaders = [node for node in path if _is_turbo_loader(node)]
        if len(loaders) != 1:
            return prefix + "expected one 07 · Turbo LoRA loader on the generation model path."
        loader = loaders[0]
        if "lora" not in str(loader.get("type", "")).lower():
            return prefix + "the designated Turbo node is not a LoRA loader."
        if type(loader.get("mode")) is not int or loader["mode"] != BYPASS:
            return prefix + "07 · Turbo LoRA is not bypassed. Use Ctrl+B; filename, strength and step count do not override this guard."
        if str(loader["id"]) in prompt:
            return prefix + "07 · Turbo LoRA is bypassed in the workflow but present in the execution graph."
        if any(type(node.get("mode")) is not int or node["mode"] not in (0, BYPASS) for node in path):
            return prefix + "unknown or muted node state on the generation model path."
        expected = [str(node["id"]) for node in path
                    if node["mode"] != BYPASS and node.get("type") != "Reroute"]
        actual = _prompt_path(prompt, render_node_id)
        if actual != expected or any(
                prompt[str(node["id"])].get("class_type") != node.get("type")
                for node in path if str(node["id"]) in actual):
            return prefix + "workflow and execution model paths do not match."
    except (ValueError, TypeError, KeyError) as exc:
        return prefix + f"cannot confirm 07 · Turbo LoRA bypass ({exc})."
    return None
