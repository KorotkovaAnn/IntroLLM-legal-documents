"""HTTP-клиенты для локального OpenAI-совместимого сервера."""
import os
from urllib.parse import urlsplit
from urllib.request import proxy_bypass

import httpx
from dotenv import dotenv_values
from langchain_openai import ChatOpenAI

from . import ROOT


def local_server(url):
    # httpx инициализирует все системные прокси ещё до сопоставления NO_PROXY.
    # Для уже исключённого из проксирования loopback не нужны модули для SOCKS.
    host = urlsplit(url).hostname
    return host in {"127.0.0.1", "::1", "localhost"} and proxy_bypass(host)


def client_options(url):
    if local_server(url):
        return {"transport": httpx.HTTPTransport()}
    return {}


def model_clients(url):
    if not local_server(url):
        return {}
    return {"http_client": httpx.Client(transport=httpx.HTTPTransport()),
            "http_async_client": httpx.AsyncClient(transport=httpx.AsyncHTTPTransport())}


def get_model(*, temperature=0.0) -> ChatOpenAI:
    settings = {**dotenv_values(ROOT / ".env"), **os.environ}
    required = ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")
    missing = [key for key in required if not (settings.get(key) or "").strip()]
    if missing:
        raise ValueError("Заполните в .env: " + ", ".join(missing))
    return ChatOpenAI(base_url=settings["LLM_BASE_URL"], api_key=settings["LLM_API_KEY"],
                      model=settings["LLM_MODEL"], temperature=temperature, timeout=300, max_retries=0,
                      **model_clients(settings["LLM_BASE_URL"]))
