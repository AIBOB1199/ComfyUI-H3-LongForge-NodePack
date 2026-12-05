"""Read-only, sampling-thread observations; never enable an accelerator."""
import logging
import math
import re
import threading


class VedaObservation(logging.Handler):
    def __init__(self, model):
        super().__init__()
        from ..cache import veda_trace
        self.thread = threading.get_ident()
        self.result = {'detected': bool(veda_trace(model)), 'observed': None}
        self.owners = []
        # VEDA 67e4eb55 owns its per-run counters inside callback closures.
        # Its cleanup logs the summary before resetting those counters. Read
        # them at that moment; other versions still have the log-only fallback.
        registry = getattr(model, 'callbacks', {}) or {}
        for group in registry.values() if isinstance(registry, dict) else ():
            for values in group.values() if isinstance(group, dict) else ():
                for callback in values if isinstance(values, (list, tuple)) else (values,):
                    module = str(getattr(callback, '__module__', ''))
                    if not any(p.lower().startswith('veda') for p in module.replace('/', '.').split('.')):
                        continue
                    for cell in getattr(callback, '__closure__', ()) or ():
                        try:
                            owner = cell.cell_contents
                            if isinstance(getattr(getattr(owner, 'run', None), 'calls', None), dict):
                                if all(owner is not x for x in self.owners):
                                    self.owners.append(owner)
                        except (ValueError, AttributeError):
                            pass

    def emit(self, record):
        if record.thread != self.thread:
            return
        try:
            message = record.getMessage()
            if 'Veda running' in message:
                self.result['observed'] = True
                self.result['backend'] = message.splitlines()[0].split('Veda running', 1)[1].strip(' |·')[:120]
            if 'Veda did not run' in message:
                self.result['observed'] = False
            if 'Veda done' in message:
                calls = {}
                for owner in self.owners:
                    values = getattr(getattr(owner, 'run', None), 'calls', None)
                    if isinstance(values, dict):
                        for key, count in values.items():
                            if isinstance(key, str) and type(count) is int and 0 <= count < 10**12:
                                calls[key[:100]] = calls.get(key[:100], 0) + count
                if calls:
                    self.result['attention_calls'] = calls
                    self.result['sparse_observed'] = calls.get('sparse', 0) > 0
                match = re.search(r'Attention computed:\s*([\d.]+)%', message)
                if match:
                    value = float(match[1])
                    if math.isfinite(value) and 0 <= value <= 100:
                        self.result['attention_computed_percent'] = value
        except Exception:
            # Optional telemetry cannot make a successful sample fail.
            pass

    def __enter__(self):
        logging.getLogger('veda').addHandler(self)
        return self

    def __exit__(self, *exc):
        logging.getLogger('veda').removeHandler(self)
        self.owners.clear()
        self.close()

