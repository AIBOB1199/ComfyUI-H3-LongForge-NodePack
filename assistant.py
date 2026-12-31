"""Optional vision-aware prompt drafting; no automatic film edits.

External backends are loaded only for an explicit Generate draft request.
Tokens/credentials never enter a workflow: server auth uses an environment key.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import base64
import gc
import io
import json
import os
import http.client
import ipaddress
import re
import socket
import ssl
import urllib.parse
from .prompt_writer import parse_context, build_system_prompt, build_instruction, review_draft

_LOCAL_SESSION: ContextVar[dict | None] = ContextVar('_longforge_local_llm_session', default=None)


@contextmanager
def native_model_session(clip):
    """Release only this text model after the outer request, including retries."""
    try:
        yield
    finally:
        if clip is not None:
            import inspect
            import logging
            import comfy.model_management as mm
            log = logging.getLogger('LongForge')
            patcher = getattr(clip, 'patcher', None)
            unload = getattr(mm, 'unload_model_and_clones', None)
            if patcher is None or not callable(unload):
                log.warning('Targeted assistant unload is unavailable on this ComfyUI build.')
            else:
                try:
                    params = inspect.signature(unload).parameters
                    options = {'all_devices': True} if 'all_devices' in params else {}
                    unload(patcher, **options)
                    log.info('Released the native Prompt Assistant model.')
                except Exception as exc:
                    # Keep the draft or the original sampling error available.
                    log.warning('Could not release the native Prompt Assistant model: %s', exc)


@contextmanager
def local_model_session():
    """Keep a local GGUF/Transformers model resident across validation retries, then release it."""
    session = {}
    token = _LOCAL_SESSION.set(session)
    try:
        yield session
    finally:
        _LOCAL_SESSION.reset(token)
        _close_local_session(session)


def _close_local_session(session: dict | None):
    if not session:
        return
    import comfy.model_management as mm
    model = session.pop('model', None)
    handler = session.pop('handler', None)
    kind = session.pop('kind', None)
    session.clear()
    try:
        if model is not None:
            if kind == 'GGUF' and callable(getattr(model, 'close', None)):
                model.close()
            elif callable(getattr(model, 'to', None)):
                model.to('cpu')
            del model
    finally:
        if handler and callable(getattr(handler, 'close', None)):
            handler.close()
        gc.collect()
        mm.soft_empty_cache()


def model_root():
    import folder_paths
    return Path(folder_paths.models_dir) / 'llm'

def model_choices():
    root = model_root()
    if not root.is_dir(): return ['SELECT MODEL']
    paths = {p.relative_to(root).as_posix() for p in root.rglob('*.gguf') if 'mmproj' not in p.name.lower()}
    paths.update(p.parent.relative_to(root).as_posix() or '.' for p in root.rglob('config.json'))
    return ['SELECT MODEL'] + sorted(paths)

def projection_choices():
    root = model_root()
    return ['NONE'] + (sorted(p.relative_to(root).as_posix() for p in root.rglob('*.gguf') if 'mmproj' in p.name.lower()) if root.is_dir() else [])

def local_path(name):
    root = model_root().resolve(); path = (root / str(name)).resolve()
    if not path.is_relative_to(root) or not path.exists():
        raise ValueError('Select a model under ComfyUI/models/llm')
    return path

def pil_image(tensor):
    from PIL import Image
    image = Image.fromarray((tensor.detach().cpu().float().clamp(0, 1).numpy()[..., :3] * 255).round().astype('uint8'))
    image.thumbnail((768, 768), Image.Resampling.LANCZOS)
    return image

def image_url(image):
    stream = io.BytesIO(); image.save(stream, format='JPEG', quality=88)
    return 'data:image/jpeg;base64,' + base64.b64encode(stream.getvalue()).decode('ascii')

def gather_images(context, vae=None, max_images=8, tail_frames=4):
    import torch
    from .media_loader import parse_items, resolve_media, load_picture, load_video
    allowed = set(context['available_markers']); pictures, labels = [], []
    def add(tensor, label):
        if len(pictures) < max_images:
            pictures.append(pil_image(tensor)); labels.append(label)
    count = {'picture': 0, 'video': 0}
    for item in parse_items(context.get('media_state', '[]')):
        kind = item['kind']
        if kind not in count or kind == 'video' and item.get('audio_mode') == 'audio_only': continue
        count[kind] += 1
        slot = f'{"image" if kind == "picture" else "video"}{count[kind]}'
        marker = context.get('native_slots', {}).get(slot, f'<{"Picture" if kind == "picture" else "Video"} {count[kind]}>')
        if context.get('native_slots') is not None and slot not in context['native_slots']: continue
        if slot in context.get('overridden_slots', []): continue
        if marker not in allowed: continue
        if len(pictures) >= max_images:
            break                                   # budget full: do not read or decode further files
        path = resolve_media(item['file'])
        if kind == 'picture': add(load_picture(path)[0], marker)
        else:
            video = load_video(path, item['trim']['start'], item['trim']['end'], 768)
            for index in sorted(set([0, len(video)//2, len(video)-1])): add(video[index], marker + f' frame {index}')
    for frame in context.get('frame_files', []):
        if not isinstance(frame, dict) or frame.get('marker') not in allowed: continue
        if len(pictures) >= max_images: break
        add(load_picture(resolve_media(frame['file']))[0], frame['marker'])
    if context.get('refmod_settings') and len(pictures) < max_images and context['pipeline'] == 'REF2VA':
        from .refmods import plan, mapping, Session
        prepared = plan(
            context['refmod_settings'],
            context.get('scene', {}),
            1 if context.get('direction') == 'before' else context['scene_index'] - 1,
            context['pipeline'],
            allow_audio=bool(context.get('allow_audio', True)),
            checksum=False,
            validate_prompt=False,
        )
        counts = context.get('native_counts', {})
        mapped = mapping(prepared, counts)
        # Keep the bounded decode cache across copies, while checking the image
        # budget before preparing each entry. Do not eagerly decode the bundle.
        session = Session()
        for entry, label in zip(prepared['entries'], mapped):
            if entry['kind'] == 'audio' or label['marker'] not in allowed: continue
            if len(pictures) >= max_images: break
            if vae is None: raise ValueError('Connect the H3 video VAE to inspect visual RefMods')
            items, _ = session.prepare(dict(prepared, entries=[entry]), vae)
            for item in items:
                pixels = item['data']
                indexes = [0] if entry['kind'] == 'image' else sorted({0, len(pixels)//2, len(pixels)-1})
                for index in indexes: add(pixels[index], label['marker'] + (f' frame {index}' if entry['kind']=='video' else ''))
    if tail_frames and context.get('direction') == 'before' and context.get('next_window') is not None:
        from . import before, project, storage
        from .export.media_io import _decode_video
        name = context['project']
        head = project.read_head(name)
        if (head or {}).get('revision') != context['timing_input']['head_revision']:
            raise ValueError('The saved film changed. Generate a new draft.')
        anchor = before.draft_anchor(name, head, context['scene_index'] - 1)
        if not anchor or [anchor['offset'], anchor['available']] != context['next_window']:
            raise ValueError('The next scene range changed. Generate a new draft.')
        if vae is None:
            raise ValueError('Connect the H3 video VAE to inspect the next scene opening.')
        offset = anchor['offset']
        count = min(tail_frames, max_images, anchor['available'])
        start = offset - offset % 17
        relative = offset - start
        window = storage._grid_frames(relative + count)
        ref = storage.decode_source_reference(anchor['ref'])
        latent, _, _ = storage.read_head_slices(ref, start, window)
        frames = _decode_video(vae, latent, window, context['scene_index'])
        pictures, labels = pictures[:max_images-count], labels[:max_images-count]
        for i, frame in enumerate(frames[relative:relative+count], 1):
            add(frame, f'Next scene opening {i}/{count}, chronological')
    elif tail_frames and context.get('direction') != 'before' and context.get('scene_index', 1) > 1:
        from . import project, storage
        head = project.read_head(context.get('project', ''))
        if head and head['cursor'] >= context['scene_index']-1:
            if vae is None: raise ValueError('Connect the H3 video VAE to inspect continuation frames')
            ref, _ = project.scene_take(context['project'], head, context['scene_index']-1)
            meta = storage.read_take_header(ref)
            drop = context.get('geiru_drop_frames', 0)
            available = meta['timeline']['end_frame'] - meta['timeline']['start_frame'] - drop
            if drop or (meta.get('provenance') or {}).get('continuation_cut'):
                from .export.media_io import _decode_video
                frames=_decode_video(vae,storage.read_decode_video(ref,base=True),available,context['scene_index']-1)
                padding=int(((meta.get('provenance') or {}).get('source_import') or {}).get('leading_pad_frames',0))
                visible=available-max(int(meta.get('context_frames',0)),padding-meta['timeline']['start_frame'])
                frames=frames[-min(22,max(1,visible)):]
            else:
                latent, _, _ = storage.load_latent_tail(ref, min(22, available))
                video = list(latent['samples'].unbind())[0]
                frames = vae.decode(video)
                if frames.ndim == 5: frames = frames.reshape(-1, *frames.shape[-3:])
            count = min(tail_frames, len(frames), max_images)
            indices = [len(frames)-1] if count == 1 else torch.linspace(0, len(frames)-1, count).round().long().tolist()
            # Tail frames get reserved slots even when the ordinary library fills
            # the image budget. They have context labels, never fake Picture tags.
            reserve = len(indices)
            pictures, labels = pictures[:max(0, max_images-reserve)], labels[:max(0, max_images-reserve)]
            for i, index in enumerate(indices): add(frames[index], f'Continuation tail {i+1}/{reserve}, chronological')
    return pictures, labels

def role_instructions(context):
    roles = context.get('roles') or []
    groups, lines = {}, []
    for row in roles:
        if not isinstance(row, dict) or row.get('marker') not in context['available_markers']: continue
        role = row.get('role', 'Generic')
        group = str(row.get('group', '')).strip()
        subject = ''
        if role == 'Character':
            group = group or row['marker']
            if group not in groups: groups[group] = len(groups) + 1
            subject = f' = <Subject {groups[group]}> (same character across this group)'
        lines.append(f"{row['marker']}: {role}{subject}; label: {str(row.get('label',''))[:160]}; preserve: {str(row.get('keep',''))[:1000]}; ignore/change: {str(row.get('drop',''))[:1000]}")
    return '\n'.join(lines)


# A graph selects a server configured by the operator. It never supplies the
# destination, port or HTTP path to the client, even when there is no API key.
_LLM_LOCAL = {'localhost': '127.0.0.1', '127.0.0.1': '127.0.0.1', '::1': '::1'}
_LLM_BACKENDS = {
    'OLLAMA': ('LONGFORGE_LLM_OLLAMA_URLS', ':11434', '/api/chat'),
    'SERVER': ('LONGFORGE_LLM_SERVER_URLS', ':8080/v1', '/chat/completions'),
}


class ServerReplyError(ValueError):
    """A readable reply from the model server that must reach the user unchanged."""


def endpoint(value, backend):
    """Return an operator-owned base URL and its fixed backend route."""
    if backend not in _LLM_BACKENDS:
        raise ValueError('Unknown model server backend')
    variable, suffix, route = _LLM_BACKENDS[backend]
    configured = os.environ.get(variable)
    if configured is None:
        choices = ['http://' + h + suffix for h in ('127.0.0.1', 'localhost', '[::1]')]
    else:
        choices = [v.strip().removesuffix('/') for v in configured.split(',') if v.strip()]
    requested = str(value).strip().removesuffix('/')
    base = next((v for v in choices if requested == v), None)
    if not base or base.lower() == 'off':
        raise ValueError(f'{backend} URL not allowed. Use a configured base URL or ask the ComfyUI '
                         f'operator to set {variable} and restart. No request was sent.')
    invalid = f'Invalid base URL in {variable}. Use an exact HTTP(S) base without credentials, query or fragment.'
    if not re.fullmatch(r'https?://(?:\[[0-9a-fA-F:]+\]|[A-Za-z0-9.-]+)(?::[0-9]{1,5})?(?:/[A-Za-z0-9._~-]+)*', base):
        raise ValueError(invalid)
    try:
        parsed = urllib.parse.urlsplit(base)
        port = parsed.port
    except ValueError:
        raise ValueError(invalid) from None
    host = parsed.hostname
    if not host or port == 0 or any(part in ('.', '..') for part in parsed.path.split('/')):
        raise ValueError(invalid)
    if host not in _LLM_LOCAL:
        if parsed.scheme != 'https':
            raise ValueError('Remote model servers require HTTPS. Use a trusted local tunnel for private servers.')
        if ':' not in host and ('.' not in host or any(
                not re.fullmatch(r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?', part) for part in host.split('.'))):
            raise ValueError(invalid)
    return parsed, parsed.path + route


def _model_addresses(host, port):
    # Never resolve localhost through DNS. Validate the entire answer set
    # before opening any socket, including both IP families.
    if host in _LLM_LOCAL:
        return [ipaddress.ip_address(_LLM_LOCAL[host])]
    try:
        addresses = [ipaddress.ip_address(host)]
    except ValueError:
        records = socket.getaddrinfo(host + '.', port, type=socket.SOCK_STREAM)
        addresses = list(dict.fromkeys(ipaddress.ip_address(row[4][0]) for row in records))
    for ip in addresses:
        if (not ip.is_global or ip.is_multicast or ip.is_reserved or ip.is_loopback
                or ip.is_link_local or ip.is_unspecified or ip.is_private
                or (ip.version == 6 and (ip.ipv4_mapped or ip.sixtofour or ip.teredo or ip.is_site_local
                                        or ip.scope_id is not None))):
            raise ServerReplyError('Remote model server requires public addresses only. '
                                   'Use a trusted local tunnel for private servers.')
    if not addresses:
        raise ServerReplyError('No address found for the configured model server.')
    return addresses


class _ModelConnection(http.client.HTTPConnection):
    """Direct connection. No proxy environment, redirects or second hostname lookup."""
    def __init__(self, parsed):
        self.tls = parsed.scheme == 'https'
        self.default_port = 443 if self.tls else 80
        super().__init__(parsed.hostname, parsed.port or self.default_port, timeout=30)

    def connect(self):
        ips = _model_addresses(self.host, self.port)
        for index, ip in enumerate(ips[:4]):
            sock = socket.socket(socket.AF_INET if ip.version == 4 else socket.AF_INET6, socket.SOCK_STREAM)
            try:
                sock.settimeout(self.timeout)
                sock.connect((str(ip), self.port))
            except OSError:
                sock.close()
                if index + 1 == min(len(ips), 4):
                    raise
                continue
            try:
                # SNI and certificate verification use the original approved host.
                self.sock = ssl.create_default_context().wrap_socket(sock, server_hostname=self.host) if self.tls else sock
            except Exception:
                sock.close()
                raise
            return


@contextmanager
def _model_stream(parsed, path, payload, headers, backend):
    connection = _ModelConnection(parsed)
    try:
        connection.request('POST', path, body=json.dumps(payload).encode(), headers=headers)
        with connection.getresponse() as response:
            if 300 <= response.status < 400:
                raise ServerReplyError('Model server redirects are disabled. Configure its final base URL.')
            if not 200 <= response.status < 300:
                hint = (' Check the /v1 base path.' if response.status == 404 and backend == 'SERVER' else
                        ' Check the model name with ollama list.' if response.status == 404 else
                        ' Check LONGFORGE_LLM_API_KEY and LONGFORGE_LLM_API_HOSTS.' if response.status in (401, 403) else '')
                raise ServerReplyError(f'Model server answered HTTP {response.status}.{hint}')
            yield response
    finally:
        connection.close()


def server_generate(backend, base, model, system, user, images, maximum, temperature, seed):
    from .media_loader import _check_interrupt
    parsed, path = endpoint(base, backend)
    if not str(model).strip(): raise ValueError('Enter the model name used by your server')
    headers = {'Content-Type': 'application/json'}
    sent_key = None
    if backend == 'OLLAMA':
        message = {'role': 'user', 'content': user}
        if images: message['images'] = [image_url(i).split(',', 1)[1] for i in images]
        payload = {'model': model, 'messages': [{'role': 'system', 'content': system}, message],
                   'stream': True, 'keep_alive': 0, 'options': {'num_predict': maximum, 'temperature': temperature,
                   'seed': seed, 'num_ctx': max(16384, int((len(system)+len(user))/3) + len(images)*1800 + maximum)}}
    else:
        content = [{'type': 'text', 'text': user}] + [{'type': 'image_url', 'image_url': {'url': image_url(i)}} for i in images]
        payload = {'model': model, 'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': content if images else user}],
                   'stream': True, 'max_tokens': maximum, 'temperature': temperature, 'seed': seed}
        key = os.environ.get('LONGFORGE_LLM_API_KEY')
        if key:
            allowed = {h.strip().lower() for h in os.environ.get('LONGFORGE_LLM_API_HOSTS', '').split(',')}
            if parsed.hostname in allowed:
                if any(ord(c) < 33 or ord(c) > 126 for c in key):
                    raise ValueError('LONGFORGE_LLM_API_KEY must be a single printable ASCII token.')
                headers['Authorization'] = 'Bearer ' + key
                sent_key = key
            elif parsed.hostname not in _LLM_LOCAL:
                raise ValueError('Remote server key requires an explicit host in LONGFORGE_LLM_API_HOSTS.')
    output, output_chars, stream_bytes = [], 0, 0
    try:
        with _model_stream(parsed, path, payload, headers, backend) as response:
            while True:
                raw = response.readline(1024 * 1024 + 1)
                if not raw: break
                stream_bytes += len(raw)
                if len(raw) > 1024 * 1024 or stream_bytes > 8 * 1024 * 1024:
                    raise ServerReplyError('Draft server exceeded the stream size limit')
                _check_interrupt()
                line = raw.decode('utf-8').strip()
                if backend != 'OLLAMA':
                    if not line.startswith('data:'): continue
                    line = line[5:].strip()
                    if line == '[DONE]': break
                if not line: continue
                data = json.loads(line)
                if not isinstance(data, dict):
                    raise ValueError('Expected a stream object')
                if isinstance(data, dict) and data.get('error'):
                    detail = data['error'].get('message') if isinstance(data['error'], dict) else data['error']
                    key_value = sent_key or os.environ.get('LONGFORGE_LLM_API_KEY')
                    safe = str(detail).replace(key_value, '[redacted]') if key_value else str(detail)
                    raise ServerReplyError(f'Model server rejected the draft request: {safe[:300]}')
                if backend == 'OLLAMA':
                    msg = data.get('message')
                    text = msg.get('content', '') if isinstance(msg, dict) else ''
                else:
                    choices = data.get('choices')
                    first = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
                    delta = first.get('delta')
                    text = delta.get('content', '') if isinstance(delta, dict) else ''
                if isinstance(text, str) and text:
                    output.append(text)
                    output_chars += len(text)
                if output_chars > 100000: raise ServerReplyError('Draft server exceeded the response limit')
    except (OSError, http.client.HTTPException) as exc:
        raise RuntimeError('Could not reach the configured model server. Check DNS, TLS, port and server status.') from exc
    except ServerReplyError:
        raise
    except (ValueError, TypeError, AttributeError, IndexError) as exc:
        raise RuntimeError('Model server returned an unreadable stream. Use an OpenAI-compatible '
                           '/v1/chat/completions server or OLLAMA.') from exc
    text = ''.join(output)
    # A configured model server might reflect credentials in successful content.
    # Redact after joining chunks, so split tokens cannot evade the check.
    # A separate global SERVER token may contain ordinary words in an
    # unrelated Ollama or unauthenticated local draft.
    if sent_key:
        text = text.replace(sent_key, '[redacted]')
    if not text.strip():
        raise RuntimeError('The model server returned an empty draft. Check the model name, its context size and '
                           'whether it is a chat/instruct model.')
    return text

def _dtype_argument(dtype):
    """Transformers 4.56+ renamed torch_dtype to dtype; older releases need the old name."""
    import transformers
    try:
        version = tuple(int(part) for part in transformers.__version__.split('.')[:2])
    except ValueError:
        version = (0, 0)
    return {'dtype': dtype} if version >= (4, 56) else {'torch_dtype': dtype}


def local_generate(backend, name, projection, system, user, images, maximum, temperature, seed):
    import comfy.model_management as mm
    path = local_path(name)
    session = _LOCAL_SESSION.get()
    if backend == 'GGUF':
        try:
            from llama_cpp import Llama
        except ImportError as exc:
            raise ValueError('Local GGUF requires an optional llama-cpp-python installation. You can also run the GGUF in an OpenAI-compatible server.') from exc
        n_ctx = max(16384, len(images)*1800+int((len(system)+len(user))/3)+maximum)
        key = ('GGUF', str(path), str(projection) if images else 'NONE')
        reused = session is not None and session.get('key') == key and session.get('n_ctx', 0) >= n_ctx and session.get('model') is not None
        if not reused:
            _close_local_session(session)
            mm.unload_all_models(); mm.soft_empty_cache()
        handler = session.get('handler') if reused else None
        model = session.get('model') if reused else None
        if not reused and images:
            if projection == 'NONE': raise ValueError('Vision GGUF requires its matching mmproj')
            try:
                from llama_cpp.llama_chat_format import MTMDChatHandler
            except ImportError as exc: raise ValueError('Vision GGUF needs a llama-cpp-python build with MTMDChatHandler') from exc
            handler = MTMDChatHandler(clip_model_path=str(local_path(projection)), verbose=False)
        # Resources created here belong to this call until the session takes them over.
        transferred = reused
        try:
            if model is None:
                model = Llama(model_path=str(path), n_ctx=n_ctx,
                              n_gpu_layers=-1, chat_handler=handler, verbose=False)
                if session is not None:
                    session.update(kind='GGUF', key=key, n_ctx=n_ctx, model=model, handler=handler)
                    transferred = True
            content = [{'type': 'text', 'text': user}] + [{'type': 'image_url', 'image_url': {'url': image_url(i)}} for i in images]
            stream = model.create_chat_completion(messages=[{'role': 'system', 'content': system},
                 {'role': 'user', 'content': content if images else user}], max_tokens=maximum, temperature=temperature,
                 seed=seed, stream=True)
            text = []
            for part in stream:
                mm.throw_exception_if_processing_interrupted()
                choices = part.get('choices') if isinstance(part, dict) else None
                first = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
                delta = first.get('delta')
                text.append((delta.get('content') if isinstance(delta, dict) else '') or '')
            return ''.join(text)
        finally:
            if session is None or not transferred:
                try:
                    if model is not None and callable(getattr(model, 'close', None)): model.close()
                finally:
                    if handler and callable(getattr(handler, 'close', None)): handler.close()
                    gc.collect(); mm.soft_empty_cache()
    import torch
    from transformers import AutoConfig, AutoTokenizer, AutoProcessor, AutoModelForCausalLM, StoppingCriteria, StoppingCriteriaList
    class Interrupted(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs): mm.throw_exception_if_processing_interrupted(); return False
    cuda = torch.cuda.is_available(); device = torch.device('cuda' if cuda else 'cpu')
    dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float16 if cuda else torch.float32
    key = ('TRANSFORMERS', str(path), str(device), str(dtype))
    reused = session is not None and session.get('key') == key and session.get('model') is not None
    if not reused:
        _close_local_session(session)
        mm.unload_all_models(); mm.soft_empty_cache()
    model = session.get('model') if reused else None
    try:
        config = session.get('config') if reused else AutoConfig.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
        has_vision = getattr(config, 'vision_config', None) is not None
        if images and not has_vision:
            raise ValueError('Selected Transformers model does not support Vision. Disable "Let assistant see pictures" or choose a vision-capable model.')
        if has_vision:
            from transformers import AutoModelForImageTextToText
            processor = session.get('processor') if reused else AutoProcessor.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
            if model is None:
                model = AutoModelForImageTextToText.from_pretrained(str(path), **_dtype_argument(dtype), local_files_only=True, trust_remote_code=False).to(device).eval()
                if session is not None:
                    session.update(kind='TRANSFORMERS', key=key, config=config, processor=processor, model=model)
            content = [{'type': 'image'} for _ in images] + [{'type': 'text', 'text': user}]
            messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': content}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=text, **({'images': images} if images else {}), return_tensors='pt').to(device)
            tokenizer = processor.tokenizer
        else:
            tokenizer = session.get('tokenizer') if reused else AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
            if model is None:
                model = AutoModelForCausalLM.from_pretrained(str(path), **_dtype_argument(dtype), local_files_only=True, trust_remote_code=False).to(device).eval()
                if session is not None:
                    session.update(kind='TRANSFORMERS', key=key, config=config, tokenizer=tokenizer, model=model)
            messages = [{'role': 'system', 'content': system}, {'role': 'user', 'content': user}]
            text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = tokenizer(text, return_tensors='pt').to(device)
        for k in inputs:
            if torch.is_floating_point(inputs[k]): inputs[k] = inputs[k].to(dtype)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()] if cuda else []):
            torch.manual_seed(seed)
            with torch.inference_mode():
                result = model.generate(**inputs, max_new_tokens=maximum, do_sample=True, temperature=temperature,
                                        top_p=.9, stopping_criteria=StoppingCriteriaList([Interrupted()]))
        return tokenizer.decode(result[0, inputs['input_ids'].shape[-1]:], skip_special_tokens=True)
    finally:
        if session is None:
            if model is not None: model.to('cpu'); del model
            gc.collect(); mm.soft_empty_cache()

def prepare_draft_context(raw_context, settings, vae=None):
    from .assistant_policy import selected_context, system_prompt, gather
    context = selected_context(parse_context(raw_context), settings)
    images, labels = gather(context, settings, vae, gather_images)
    context['vision_inspected'] = labels
    system = system_prompt(context['pipeline'], context, settings, build_system_prompt)
    user = build_instruction(context)
    user += '\nReference roles (prompt instructions, not feature extraction):\n' + (role_instructions(context) or 'none')
    if images:
        user = user.replace('you cannot see the image pixels', 'you can inspect only the attached labelled image pixels')
        user += '\nActual attached pictures, in order:\n' + '\n'.join(f'{i+1}: {label}' for i, label in enumerate(labels))
    user += '\nAudio is not listened to or inspected. Do not invent its contents.'
    shots = int(settings.get('shots', 0))
    context['shots'] = shots
    if shots: user += f'\nUse exactly {shots} shots, each introduced once as [Shot N]. Shot 1 has no timestamp; later shots use At MM:SS.mmm within this window.'
    if context.get('shot_briefs'): user += '\nShot briefs:\n' + str(context['shot_briefs'])[:4000]
    return context, system, user, images, labels


def generate(raw_context, settings, vae=None):
    context, system, user, images, labels = prepare_draft_context(raw_context, settings, vae)
    maximum, temperature = int(settings['max_length']), float(settings['temperature'])
    rejected = []
    with local_model_session():
        for attempt in range(2):
            seed = (context['request_id'] + attempt) & 0x7fffffff
            backend = settings['backend']
            if backend == 'NATIVE':
                draft = native_generate(settings.get('text_model'), system, user, images, maximum, temperature, seed)
            elif backend in ('OLLAMA', 'SERVER'):
                draft = server_generate(backend, settings['server_url'], settings['server_model'], system, user, images, maximum, temperature, seed)
            else:
                draft = local_generate(backend, settings['local_model'], settings.get('mmproj', 'NONE'), system, user, images, maximum, temperature, seed)
            review = review_draft(draft, context)
            if review['valid']: break
            rejected.append(review)
            user += '\nCorrect the rejected draft without changing user intent: ' + review['message'] + '\n' + draft[:20000]
    context['review'] = dict(review, attempts=attempt+1, rejected=rejected,
                             vision_inspected=labels, audio_inspected=False, backend=settings['backend'])
    return review['draft'], context

H3_ENCODER_MESSAGE = ('Prompt Assistant NATIVE: the connected text_model is the MiniMax H3 conditioning encoder. '
                      'It has no chat template and ignores the system prompt and pictures, so it cannot write a '
                      'reliable draft. Select a generation-capable model supported by ComfyUI TextGenerate (for example Gemma 4) in a separate Load CLIP (type '
                      'stable_diffusion), or use the OLLAMA / SERVER / GGUF / TRANSFORMERS backend.')


def native_text_model_problem(clip):
    """Reject text encoders that load but cannot follow an instruction prompt."""
    tokenizer = getattr(clip, 'tokenizer', None)
    kinds = {type(tokenizer).__name__, getattr(type(tokenizer), '__module__', '')}
    if 'MiniMaxH3Tokenizer' in kinds or any(str(k).endswith('text_encoders.minimax') for k in kinds):
        return H3_ENCODER_MESSAGE
    return None


def finish_native_generation():
    """Give every TextGenerate call the same runtime boundary as a Comfy node.

    Gemma allocates a fresh KV cache for each call. Dynamic-VRAM CUDA graphs
    capture that call's tensors, while Comfy normally drops them only after
    the enclosing node finishes. Draft validation can call TextGenerate twice
    inside our node, so its successful calls must finish their own runtime.
    An exception stays with Comfy's executor; a CUDA fault is never retried.
    """
    from .runtime.memory import dynamic_vram_enabled
    if not dynamic_vram_enabled():   # also safe on ComfyUI builds without comfy.memory_management
        return
    from comfy import model_prefetch, model_management
    import comfy_aimdo.model_vbar
    model_prefetch.cleanup_prefetch_queues()
    model_management.reset_cast_buffers()
    comfy_aimdo.model_vbar.vbars_reset_watermark_limits()


def native_generate(clip, system, user, images, maximum, temperature, seed):
    import inspect
    if clip is None: raise ValueError('Connect a generation-capable ComfyUI text model (for example Gemma 4) to Prompt Assistant → text_model '
                                      '(enable 16a · Assistant text model with Ctrl+B after selecting the file).')
    problem = native_text_model_problem(clip)
    if problem: raise ValueError(problem)
    from comfy_extras.nodes_textgen import TextGenerate
    parameters = inspect.signature(TextGenerate.execute).parameters
    accepts = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values())
    # mtp='auto' is ComfyUI's own default: speculative decoding only for checkpoints
    # with multi-token-prediction heads (Qwen 3.x). Other models (Gemma 4) ignore it.
    options = {k:v for k,v in dict(thinking=False, use_default_template=True, mtp='auto').items() if k in parameters or accepts}
    if 'system_prompt' in parameters or accepts: options['system_prompt'] = system
    else: user = system + '\n\nUSER TASK:\n' + user
    if images:
        if 'image' not in parameters and not accepts: raise ValueError('This ComfyUI TextGenerate cannot accept pictures; update ComfyUI or disable Vision')
        import torch
        import numpy as np
        from PIL import Image
        array = []
        for image in images:
            canvas = Image.new('RGB', (768,768), '#202020')
            canvas.paste(image, ((768-image.width)//2, (768-image.height)//2))
            array.append(torch.from_numpy(np.array(canvas, copy=True)).float()/255)
        options['image'] = torch.stack(array)
    sampling = dict(sampling_mode='on', temperature=temperature, top_k=40, top_p=.9, min_p=.02, repetition_penalty=1.08, seed=seed)
    finish_native_generation()
    output = TextGenerate.execute(clip, user, maximum, sampling, **options)
    finish_native_generation()
    return output.args[0] if hasattr(output, 'args') else output.result[0]
