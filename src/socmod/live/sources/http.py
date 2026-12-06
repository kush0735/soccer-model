"""Small HTTP helper: browser-like headers, retries, JSON."""
from __future__ import annotations

import time

import requests

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/131.0 Safari/537.36")
HDR = {"User-Agent": UA, "Accept": "application/json, text/plain, */*"}
SESSION = requests.Session()
SESSION.headers.update(HDR)


def get(url, params=None, headers=None, tries=3, timeout=30):
    last = None
    for i in range(tries):
        try:
            r = SESSION.get(url, params=params, headers=headers, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 504):
                last = r
                time.sleep(2 * (i + 1))
                continue
            return r
        except requests.RequestException as e:  # network hiccup
            last = e
            time.sleep(2 * (i + 1))
    if isinstance(last, requests.Response):
        return last
    raise RuntimeError(f"GET {url.split('?')[0]} failed: {type(last).__name__}")   # never echo query strings (API keys)


def get_json(url, **kw):
    r = get(url, **kw)
    r.raise_for_status()
    return r.json()


def scrub(text: str) -> str:
    """Remove anything that looks like an API key from a message before it is logged or written."""
    import re
    return re.sub(r"(apiKey|api_key|key)=[^&\s]+", r"\1=***", str(text))
