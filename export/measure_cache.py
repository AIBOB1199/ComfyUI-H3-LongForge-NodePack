"""Short-lived CPU cache for repeat color/loop analysis, never the final picture."""
from collections import OrderedDict
import hashlib
import threading
import uuid
import weakref
from .. import retake, storage

_LIMIT = 96 * 1024 * 1024
_lock = threading.Lock()
_owners = weakref.WeakKeyDictionary()
_data = OrderedDict()


def key(vae, takes, befores, trim, leading, repair, color, search):
    model = getattr(vae, 'first_stage_model', None)
    patcher = getattr(vae, 'patcher', None)
    version = getattr(patcher, 'patches_uuid', None)
    # Unknown or dynamically wrapped decoders always measure again.
    if (model is None or not version or getattr(patcher, 'model', None) is not model
            or 'decode' in getattr(vae, '__dict__', {}) or getattr(model, 'training', False)):
        return None
    try:
        with _lock:
            decoder = (_owners.setdefault(vae, uuid.uuid4().hex),
                       _owners.setdefault(model, uuid.uuid4().hex),
                       str(version), str(getattr(vae, 'vae_dtype', None)), str(getattr(vae, 'device', None)))
    except TypeError:
        return None
    refs = [(ref, retake.state(ref)['revision']) for ref, _ in takes]
    signature = [decoder, refs, [ref for ref, _ in befores], trim, leading, bool(repair), color, search]
    return hashlib.sha256(storage._json(signature).encode()).digest()


def get(token):
    if token is None:
        return None
    with _lock:
        if token in _data:
            _data.move_to_end(token)
            return _data[token][1]
    return None


def put(token, values):
    if token is None:
        return
    size = sum(x.nbytes for x in values if x is not None)
    if size > _LIMIT:
        return
    with _lock:
        _data.pop(token, None)
        while _data and (len(_data) >= 4 or size + sum(row[0] for row in _data.values()) > _LIMIT):
            _data.popitem(last=False)
        _data[token] = (size, values)
