import contextlib
import contextvars
import os

_MODE = contextvars.ContextVar('prob_layout_io', default=None)


def enabled(name):
    override = _MODE.get()
    if override is not None:
        return name in override
    return os.environ.get('H3_PROB_' + name, '0') == '1'


@contextlib.contextmanager
def mode_override(names):
    token = _MODE.set(set(names))
    try:
        yield
    finally:
        _MODE.reset(token)


def linear_output(source, dtype):
    from bf16_io.runtime import convert

    return convert(source, dtype, enabled=enabled('LINEAR_OUTPUT_CORE'))
