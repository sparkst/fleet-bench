"""A model server on this machine that speaks the OpenAI chat shape.

The address comes only from FLEETBENCH_LOCAL_BASE_URL. Requests go to a loopback
host only, shell proxy variables are ignored and redirects are not followed.
`fleetbench serve-run` sets the variable for the command it wraps.
"""

from __future__ import annotations

import ipaddress
import os
import urllib.request
from typing import Optional
from urllib.parse import urlsplit

from .openai_compat import OpenAICompatProvider, _NoRedirect

BASE_URL_VAR = "FLEETBENCH_LOCAL_BASE_URL"


def base_url_from_env() -> str:
    """The configured base URL. Raises ValueError when unset or not loopback."""
    url = os.environ.get(BASE_URL_VAR, "")
    if not url:
        raise ValueError(f"{BASE_URL_VAR} is not set")
    parts = urlsplit(url)
    host = parts.hostname or ""
    try:
        loopback = host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = False
    # urllib percent-decodes the authority before it connects, so a "%" there (an
    # IPv6 zone id allows one) can name another host than the one checked here.
    odd = "@" in parts.netloc or "%" in parts.netloc
    if parts.scheme not in ("http", "https") or odd or not loopback:
        raise ValueError(f"{BASE_URL_VAR} must be an http(s) URL on a loopback host")
    return url


class LocalProvider(OpenAICompatProvider):
    name = "local"

    def __init__(self, *, models: Optional[list[str]] = None, rpm: float = 0.0, **kwargs):
        # No endpoint authentication; the key is a placeholder.
        super().__init__(
            base_url=base_url_from_env(), api_key="none", models=models or [], rpm=rpm, **kwargs
        )
        # An empty ProxyHandler replaces the default one that reads the shell.
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect)
