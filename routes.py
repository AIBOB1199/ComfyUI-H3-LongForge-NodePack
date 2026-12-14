from aiohttp import web
import asyncio
import logging
from . import project
from .version import VERSION

_INSTALLED = False
LOG = logging.getLogger("LongForge.routes")


async def _body(request):
    value = await request.json()
    if not isinstance(value, dict):
        raise ValueError('Request body must be a JSON object')
    return value


def _boolean(body, name, default):
    value = body.get(name, default)
    if type(value) is not bool:
        raise ValueError(f'{name} must be true or false')
    return value


def register_routes(server=None):
    """Attach HTTP routes once the ComfyUI PromptServer exists."""
    global _INSTALLED
    if server is None:
        from server import PromptServer
        server = getattr(PromptServer, "instance", None)
    if server is None or getattr(server, "_longforge_routes", False):
        return bool(server) and bool(getattr(server, "_longforge_routes", False))

    @server.routes.get("/longforge_unified/project")
    async def project_status(request):
        try:
            return web.json_response(await asyncio.to_thread(project.status, request.query.get("name", "")))
        except (OSError, ValueError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @server.routes.get('/longforge_unified/run_report')
    async def run_report(request):
        from .run_report import latest
        try:
            value = await asyncio.to_thread(latest, request.query.get('name', ''))
            return web.json_response(value or {'report': None, 'text': 'No automatic-run report exists for this project yet.'})
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            return web.json_response({'error': str(exc)}, status=400)

    @server.routes.get("/longforge_unified/scene")
    async def scene_status(request):
        try:
            return web.json_response(await asyncio.to_thread(project.scene_status,
                request.query.get("name", ""),
                int(request.query.get("index", "0")),
                request.query.get("revision"),
                request.query.get("metadata_mode", "RECOVERY"),
            ))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @server.routes.get('/longforge_unified/scene_thumbnails')
    async def scene_thumbnails(request):
        try:
            return web.json_response(await asyncio.to_thread(project.scene_thumbnails,
                request.query.get('name', ''), request.query.get('revision'),
                int(request.query.get('start', '0')), int(request.query.get('limit', '24'))))
        except (project.BrokenHeadError, project.storage.DamagedTakeError, OSError):
            # A missing/damaged take is reported by project/scene status. A
            # decorative image must not produce another failed HTTP request.
            return web.json_response({'revision': request.query.get('revision'),
                                      'scenes': [], 'next': 0, 'done': True, 'unavailable': True})
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return web.json_response({'error': str(exc)}, status=400)

    @server.routes.post("/longforge_unified/adopt_rc1")
    async def adopt(request):
        try:
            body = await _body(request)
            return web.json_response(await asyncio.to_thread(project.adopt_rc1, body["name"], body.get("take")))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @server.routes.get("/longforge_unified/chains")
    async def chains(request):
        try:
            return web.json_response(await asyncio.to_thread(project.saved_chains, request.query.get("name", "")))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @server.routes.post("/longforge_unified/restore_chain")
    async def restore_chain(request):
        try:
            body = await _body(request)
            return web.json_response(await asyncio.to_thread(project.restore_chain, body["name"], body["take"],
                                                             body.get("revision")))
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @server.routes.post("/longforge_unified/gc")
    async def gc(request):
        try:
            body = await _body(request)
            confirm = body.get("confirm")
            if confirm is not None and not isinstance(confirm, str):
                raise ValueError("confirm must be a string")
            return web.json_response(await asyncio.to_thread(
                project.collect_orphans, body.get("name", ""), apply=_boolean(body, 'apply', False),
                include_chains=_boolean(body, 'include_chains', False), confirm=confirm))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @server.routes.get('/longforge_unified/source_info')
    async def source_info(request):
        from .video_source import probe
        try:
            return web.json_response(await asyncio.to_thread(probe, request.query.get('file', '')))
        except (ValueError, OSError) as exc:
            return web.json_response({'error': str(exc)}, status=400)

    @server.routes.get("/longforge_unified/version")
    async def version(_request):
        return web.json_response({"version": VERSION})

    @server.routes.post('/longforge_unified/validate_draft')
    async def validate_draft(request):
        from .prompt_writer import parse_context, review_draft
        try:
            body = await _body(request)
            # parse_context may read saved headers (draft timing): keep disk I/O
            # and the regex review off the server event loop.
            context = await asyncio.to_thread(parse_context, __import__('json').dumps(body['context']))
            return web.json_response(await asyncio.to_thread(review_draft, body['draft'], context))
        except (ValueError, KeyError, TypeError) as exc:
            return web.json_response({'error': str(exc)}, status=400)

    @server.routes.get('/longforge_unified/seams')
    async def seams(request):
        from .seam_lab import catalogue
        try:
            return web.json_response(await asyncio.to_thread(catalogue,
                request.query.get('name', ''), request.query.get('revision')))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return web.json_response({'error': str(exc)}, status=400)

    @server.routes.post('/longforge_unified/validate_film_plan')
    async def validate_film_plan(request):
        from .film_planner import parse_request, check_project, review_plan
        try:
            body = await _body(request)
            context = parse_request(body['context'])
            await asyncio.to_thread(check_project, context)
            review = await asyncio.to_thread(review_plan, body['draft'], context)
            return web.json_response(review)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return web.json_response({'error':str(exc)},status=400)

    @server.routes.post('/longforge_unified/last_frame_cut')
    async def last_frame_cut(request):
        from .frame_cut import propose, apply
        try:
            body = await _body(request)
            result = await asyncio.to_thread(apply if _boolean(body,'apply',False) else propose, body)
            return web.json_response(result)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            return web.json_response({'error':str(exc)},status=400)

    @server.routes.post('/longforge_unified/retake_undo')
    async def retake_undo(request):
        from .retake import undo
        try:
            return web.json_response(await asyncio.to_thread(undo, await _body(request)))
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            return web.json_response({'error': str(exc)}, status=400)

    @server.routes.post('/longforge_unified/export_trim')
    async def export_trim(request):
        from .export.trim import set_scene
        try:
            return web.json_response(await asyncio.to_thread(set_scene, await _body(request)))
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            return web.json_response({'error': str(exc)}, status=400)

    @server.routes.get('/longforge_unified/refmods')
    async def refmod_library(_request):
        from .refmods import catalogue
        try:
            return web.json_response(await asyncio.to_thread(catalogue))
        except (OSError, ValueError) as exc:
            return web.json_response({'error':str(exc)},status=400)

    @server.routes.post('/longforge_unified/media_labels')
    async def media_label_map(request):
        from .media_loader import media_labels
        try:
            body = await _body(request)
            labels = await asyncio.to_thread(media_labels, body.get('state', '[]'), _boolean(body, 'allow_audio', True))
            return web.json_response({'labels': labels})
        except (OSError, ValueError, TypeError, KeyError) as exc:
            return web.json_response({'error': str(exc)}, status=400)

    @server.routes.post('/longforge_unified/refmods/map')
    async def refmod_map(request):
        from .refmods import plan, mapping, group_mapping
        try:
            body = await _body(request)
            prepared = await asyncio.to_thread(plan, body.get('settings'), body.get('scene', {}),
                int(body.get('index',0)), body.get('pipeline','REF2VA'), _boolean(body, 'allow_audio', True), False,
                validate_prompt=False)
            counts = body.get('counts')
            result = {'tokens': prepared['tokens']}
            if 'native_media' in body:
                from .media_loader import marker_counts
                before = _boolean(body, 'before', False)
                markers, counts, slots = await asyncio.to_thread(marker_counts, body['native_media'],
                    int(body.get('index', 0)), body.get('pipeline', 'REF2VA'), _boolean(body, 'allow_audio', True), True,
                    before=before)
                if _boolean(body, 'inspect_references', False):
                    # A Before source can be active even when its original
                    # prompt label is hidden to avoid a saved-RefMod collision.
                    result['native_render_slots'] = dict(slots)
                if before:
                    # Follow audio can leave gaps in the prompt's original
                    # ordinals. Omit labels that Render would parse as RefMods.
                    active = {kind: sum(m.startswith('<' + label + ' ') for m in markers)
                              for kind, label in [('image', 'Picture'), ('video', 'Video'), ('audio', 'Audio')]}
                    ambiguous = {row['marker'] for row in mapping(prepared, active)}
                    markers = [marker for marker in markers if marker not in ambiguous]
                    slots = {key: marker for key, marker in slots.items() if marker not in ambiguous}
                    result['native_counts'] = counts
                result['native_markers'] = markers
                result['native_slots'] = slots
            result['mapping'] = mapping(prepared, counts)
            result['groups'] = group_mapping(prepared, counts)
            if 'timing' in body:
                from .engine import draft_timing
                timing_input = dict(body['timing'], has_audio_reference=bool(
                    any(e['kind'] == 'audio' for e in prepared['entries']) or
                    any(m.startswith('<Audio ') for m in result.get('native_markers', []))))
                if _boolean(body, 'inspect_references', False):
                    timing_input['include_window'] = True
                result['timing'] = await asyncio.to_thread(draft_timing, timing_input)
                result['timing_input'] = timing_input
            if _boolean(body, 'inspect_references', False):
                from .reference_usage import describe_usage
                result['reference_usage'] = await asyncio.to_thread(describe_usage, body, result)
            return web.json_response(result)
        except (OSError, ValueError, TypeError, KeyError, IndexError) as exc:
            return web.json_response({'error':str(exc)},status=400)

    @server.routes.post('/longforge_unified/activate_take')
    async def activate_take(request):
        try:
            body = await _body(request)
            return web.json_response(await asyncio.to_thread(project.activate_take,
                body['name'], body['revision'], int(body['scene']), body['take']))
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            return web.json_response({'error': str(exc)}, status=400)

    @server.routes.post("/longforge_unified/check_project")
    async def check_project(request):
        from . import integrity
        try:
            body = await _body(request)
            report = await asyncio.to_thread(integrity.check, body["name"], _boolean(body, "full", False))
            return web.json_response(report)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @server.routes.post("/longforge_unified/review_action")
    async def review_action(request):
        from . import integrity
        try:
            body = await _body(request)
            return web.json_response(await asyncio.to_thread(
                integrity.review_action, body["name"], body["action"], body["revision"]))
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @server.routes.post("/longforge_unified/reset_film")
    async def reset_film(request):
        try:
            body = await _body(request)
            return web.json_response(await asyncio.to_thread(project.reset_film, body["name"], reviewed=body))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @server.routes.post("/longforge_unified/delete_film")
    async def delete_film(request):
        try:
            body = await _body(request)
            return web.json_response(await asyncio.to_thread(project.delete_film, body["name"], reviewed=body))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @server.routes.post("/longforge_unified/truncate")
    async def truncate(request):
        try:
            body = await _body(request)
            return web.json_response(await asyncio.to_thread(
                project.truncate_film, body["name"], int(body.get("keep_cursor", 0)), body.get("revision")))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return web.json_response({"error": str(exc)}, status=400)

    @server.routes.get('/longforge_unified/before_scene')
    async def before_scene(request):
        from . import before
        try:
            return web.json_response(await asyncio.to_thread(before.scene_status, request.query.get('name', ''),
                int(request.query.get('index', '0')), request.query.get('revision'),
                request.query.get('metadata_mode', 'RECOVERY')))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return web.json_response({'error': str(exc)}, status=400)

    @server.routes.get('/longforge_unified/before_thumbnails')
    async def before_thumbnails(request):
        from . import before
        try:
            return web.json_response(await asyncio.to_thread(before.thumbnails, request.query.get('name', ''),
                                                             request.query.get('revision')))
        except (project.BrokenHeadError, project.storage.DamagedTakeError):
            return web.json_response({'revision': request.query.get('revision'), 'scenes': [], 'unavailable': True})
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return web.json_response({'error': str(exc)}, status=400)

    @server.routes.post('/longforge_unified/before_truncate')
    async def before_truncate(request):
        from . import before
        try:
            body = await _body(request)
            return web.json_response(await asyncio.to_thread(before.truncate, body['name'], int(body.get('keep', 0)),
                                                             body.get('revision')))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return web.json_response({'error': str(exc)}, status=400)

    @server.routes.get('/longforge_unified/before_chains')
    async def before_chains(request):
        from . import before
        try:
            value = await asyncio.to_thread(before.saved_chains, request.query.get('name', ''))
            return web.json_response(dict(value, head={'revision': (value.get('head') or {}).get('revision')}))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            return web.json_response({'error': str(exc)}, status=400)

    @server.routes.post('/longforge_unified/before_restore')
    async def before_restore(request):
        from . import before
        try:
            body = await _body(request)
            return web.json_response(await asyncio.to_thread(before.restore, body['name'], body['take'], body.get('revision')))
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            return web.json_response({'error': str(exc)}, status=400)

    server._longforge_routes = True
    _INSTALLED = True
    return True


def install():
    """Register now, and also hook PromptServer.__init__ if the instance is not ready yet."""
    try:
        from server import PromptServer
    except Exception:
        return False
    if not getattr(PromptServer, "_longforge_hooked", False):
        PromptServer._longforge_hooked = True
        original = PromptServer.__init__

        def wrapped(self, *args, **kwargs):
            original(self, *args, **kwargs)
            try:
                register_routes(self)
            except Exception as exc:
                LOG.warning("LongForge HTTP routes could not be registered after server start: %s", exc)

        PromptServer.__init__ = wrapped
    instance = getattr(PromptServer, "instance", None)
    if instance is not None:
        try:
            return register_routes(instance)
        except Exception as exc:
            LOG.warning("LongForge HTTP routes could not be registered: %s", exc)
            return False
    return False
