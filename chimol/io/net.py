"""Fetching bytes from a URL, on whichever host is running.

``fetch 1crn`` is one command, and it must stay one command. What differs
between a desktop and a page is not what fetching *means* but what performs it:
a desktop opens a socket, and a browser tab has none -- Pyodide's ``urllib``
raises rather than connecting, so the shared command failed in the page with a
message about sockets that says nothing about PDB entries.

So the transport is the seam, the way buttons and keys are:
:func:`download` is one function with two implementations, and the command layer
above it does not branch.

What a page can and cannot reach
--------------------------------
A page reads a URL through the browser, so the **server** decides. RCSB serves
``Access-Control-Allow-Origin: *`` and can be read; a mirror that does not send
that header cannot be, and the browser tells the page only that the request
failed. That is why :func:`download` names the URL in its error: it is the only
information the caller can be given.
"""
from __future__ import annotations

__all__ = ["IN_BROWSER", "download"]


def _in_browser() -> bool:
    """Whether this interpreter is Pyodide inside a page."""
    try:
        import pyodide  # noqa: F401,PLC0415
    except ImportError:
        return False
    return True


#: Resolved once. The answer cannot change within a process.
IN_BROWSER = _in_browser()

#: How often a transfer that breaks off half-way is asked for.
ATTEMPTS = 3


def download(url: str, timeout: float = 60.0) -> bytes:
    """Return the bytes at *url*.

    Parameters
    ----------
    url : str
        An ``http`` or ``https`` URL.
    timeout : float
        Seconds to wait, on hosts that can be told to wait. A browser's
        ``XMLHttpRequest`` in synchronous mode takes no timeout, so the value is
        ignored there rather than pretended about.

    Returns
    -------
    bytes

    Raises
    ------
    OSError
        Naming the URL. Every caller reports this to a user who typed an
        accession, and "could not reach <url>" is the most that can honestly be
        said in a page.

    Notes
    -----
    Synchronous, deliberately, on both hosts. The engine is synchronous by
    construction -- the browser's one asynchronous step, resolving the GPU
    device, happens in the loader before any engine code runs -- and making a
    command a coroutine would make every caller of it one too.
    """
    if IN_BROWSER:
        return _download_in_page(url)

    import http.client
    import urllib.request

    from ..commands.builtin.loader import _tls_context

    # A transfer that breaks off half-way (a 22 MB map) is asked for again; an address that does
    # not answer, or answers with an error, is not.
    for attempt in range(1, ATTEMPTS + 1):
        with urllib.request.urlopen(
            url, timeout=timeout, context=_tls_context()
        ) as response:
            try:
                return response.read()
            except (http.client.IncompleteRead, ConnectionError, TimeoutError):
                if attempt == ATTEMPTS:
                    raise
    raise OSError(f"could not read {url}")  # ATTEMPTS is 0: nothing was asked for


def _download_in_page(url: str) -> bytes:
    """A synchronous, **binary-safe** read of *url* from inside a page.

    ``pyodide.http.open_url`` is text: it decodes the body as UTF-8, and a
    gzipped EMDB map or a binary CIF read through it arrives as replacement
    characters -- ``fetch EMD-3061`` "succeeded" and then the MRC header read
    as garbage dimensions. A synchronous ``XMLHttpRequest`` cannot ask for an
    ``arraybuffer`` on the main thread, but it *can* be told the body is
    ``x-user-defined`` text, which maps every byte to one code unit
    (``0x00-0x7F`` to itself, ``0x80-0xFF`` to ``U+F780-U+F7FF``); masking
    the code units back to bytes recovers the payload exactly.

    Parameters
    ----------
    url : str

    Returns
    -------
    bytes

    Raises
    ------
    OSError
        Naming the URL, on any failure -- a page is told nothing more.
    """
    try:
        import numpy as np
        from js import XMLHttpRequest  # type: ignore[import-not-found]

        request = XMLHttpRequest.new()
        request.open("GET", url, False)
        request.overrideMimeType("text/plain; charset=x-user-defined")
        request.send(None)
        status = int(request.status)
        if status not in (0, 200):
            raise OSError(f"HTTP {status}")
        text = str(request.responseText)
    except OSError as exc:
        raise OSError(f"could not fetch {url}: {exc}") from None
    except Exception as exc:  # noqa: BLE001 - a page gets no detail
        raise OSError(f"could not fetch {url}: {exc}") from None
    # One code unit per byte; the mask strips the private-use offset.
    units = np.frombuffer(text.encode("utf-16-le"), dtype="<u2")
    return (units & 0xFF).astype(np.uint8).tobytes()
