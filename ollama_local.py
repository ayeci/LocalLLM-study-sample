"""Local-only HTTP clients shared by the Ollama examples."""
from contextlib import contextmanager

OLLAMA_HOST = "http://127.0.0.1:11434"
CONNECT_TIMEOUT = 5
READ_TIMEOUT = 300


def _remove_authorization(request):
    # The SDK can load OLLAMA_API_KEY even when an explicit host is set.
    request.headers.pop("authorization", None)


def new_local_client():
    from ollama import Client

    return Client(
        host=OLLAMA_HOST,
        trust_env=False,
        follow_redirects=False,
        timeout=READ_TIMEOUT,
        event_hooks={"request": [_remove_authorization]},
    )


@contextmanager
def generate_response(payload, *, stream=False):
    from requests import HTTPError, Session

    with Session() as session:
        session.trust_env = False
        with session.post(
            f"{OLLAMA_HOST}/api/generate",
            json=payload,
            stream=stream,
            allow_redirects=False,
            timeout=(CONNECT_TIMEOUT, READ_TIMEOUT),
        ) as response:
            response.raise_for_status()
            if 300 <= response.status_code < 400:
                raise HTTPError("Ollama returned an unexpected redirect.", response=response)
            yield response
