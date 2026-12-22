import warnings

_orig_showwarning = warnings.showwarning
_seen_warnings = set()


def _dedup_showwarning(message, category, filename, lineno, file=None, line=None):
    key = (getattr(category, "__name__", str(category)), str(message))
    if key in _seen_warnings:
        return
    _seen_warnings.add(key)
    _orig_showwarning(message, category, filename, lineno, file=file, line=line)


warnings.showwarning = _dedup_showwarning