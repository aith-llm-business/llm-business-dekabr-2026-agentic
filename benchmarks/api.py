"""Минимальный клиент DeepSeek. Секреты и сырой текст ошибок в журнал не попадают."""
from __future__ import annotations

import json
import http.client
import os
import ssl
from pathlib import Path
import urllib.error
import urllib.request

BASE_URL = "https://api.deepseek.com"


class ApiError(Exception):
    def __init__(self, status, payload=None):
        super().__init__(f"API HTTP {status}" if status else "Network/response error")
        self.status = status
        self.payload = payload if isinstance(payload, dict) else {}


def verified_tls_context():
    """Python.org на macOS может не иметь CA bundle; используем системный, сохраняя проверку TLS."""
    paths = ssl.get_default_verify_paths()
    if (paths.cafile is None and paths.capath is None and
            not os.environ.get("SSL_CERT_FILE") and not os.environ.get("SSL_CERT_DIR") and
            Path("/etc/ssl/cert.pem").is_file()):
        return ssl.create_default_context(cafile="/etc/ssl/cert.pem")
    return ssl.create_default_context()


class Client:
    def __init__(self, key, timeout=90):
        self.key = key
        self.timeout = timeout
        self.tls_context = verified_tls_context()

    def request(self, path, body=None):
        data = json.dumps(body, ensure_ascii=False).encode() if body is not None else None
        req = urllib.request.Request(BASE_URL + path, data=data, headers={
            "Authorization": "Bearer " + self.key, "Content-Type": "application/json",
        })
        try:
            with urllib.request.urlopen(req, timeout=self.timeout, context=self.tls_context) as response:
                payload = json.load(response)
        except urllib.error.HTTPError as error:
            try:
                payload = json.loads(error.read())
            except (ValueError, OSError):
                payload = {}
            raise ApiError(error.code, payload) from None
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, http.client.HTTPException):
            raise ApiError(None) from None
        if not isinstance(payload, dict):
            raise ApiError(None)
        if payload.get("error"):
            code = payload["error"].get("code") if isinstance(payload["error"], dict) else None
            raise ApiError(code if isinstance(code, int) else 502, payload)
        return payload

    def chat(self, body):
        return self.request("/chat/completions", body)
