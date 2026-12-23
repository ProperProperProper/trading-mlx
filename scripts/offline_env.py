"""Build a strictly offline environment for child processes."""
import os

_PROXY_KEYS = ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy")

def offline_environment(base=None):
    env = dict(os.environ if base is None else base)
    for key in _PROXY_KEYS:
        env.pop(key, None)
    env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "CARGO_NET_OFFLINE": "true"})
    return env
