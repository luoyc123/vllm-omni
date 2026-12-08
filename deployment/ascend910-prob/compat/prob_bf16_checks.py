import contextlib
import contextvars
import os

_OVERRIDE = contextvars.ContextVar('prob_bf16_finite_bits', default=None)


def enabled():
    override = _OVERRIDE.get()
    return os.environ.get('H3_PROB_BF16_FINITE_BITS', '0') == '1' if override is None else override


@contextlib.contextmanager
def mode_override(value):
    token = _OVERRIDE.set(value)
    try:
        yield
    finally:
        _OVERRIDE.reset(token)


def finite_flag(tensor, *, raw=False):
    if not enabled():
        return None
    from bf16_finite.runtime import finite_flag as check

    return check(tensor, raw=raw)
