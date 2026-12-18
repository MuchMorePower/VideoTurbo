"""Bind optimized forwards to one pipeline without changing Diffusers classes."""

from types import MethodType


def bind_method(module, function, enabled):
    name = function.__name__
    # Accelerate wraps forward and delegates to _old_forward during offload.
    target = (
        "_old_forward"
        if name == "forward"
        and hasattr(module, "_hf_hook")
        and hasattr(module, "_old_forward")
        else name
    )
    key = "_videoturbo_original_" + name
    if enabled:
        if key not in vars(module):
            vars(module)[key] = getattr(module, target, None)
        setattr(module, target, MethodType(function, module))
    elif key in vars(module):
        original = vars(module).pop(key)
        if original is None:
            delattr(module, target)
        else:
            setattr(module, target, original)
