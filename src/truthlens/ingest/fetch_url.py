"""Fetch one video from a public web link into a temporary file.

A public server that opens links on request can be turned against its own network, so:
http and https only, on their usual ports; every address the name resolves to must be
public; the connection goes to the address that was checked; each redirect is checked
again; size and time are capped; and the content must look like a video.
"""

from __future__ import annotations

import contextlib
import http.client
import ipaddress
import socket
import ssl
import threading
from pathlib import Path
from urllib.parse import quote, urljoin, urlsplit

from truthlens.errors import PayloadTooLarge, UploadRejected
from truthlens.ingest.validator import has_video_magic

PORTS = {"http": 80, "https": 443}
# IPv6 ranges that can smuggle a private IPv4 address inside a "global" one.
_TUNNELS = [ipaddress.ip_network(n) for n in ("64:ff9b::/96", "2002::/16", "2001::/32")]
_UNREACHABLE = "The link could not be downloaded."


def is_public(ip: str) -> bool:
    addr = ipaddress.ip_address(ip.split("%")[0])
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped:
            addr = addr.ipv4_mapped
        elif any(addr in net for net in _TUNNELS):
            return False
    return addr.is_global and not addr.is_multicast


def _target(url: str) -> tuple[str, str, int, str, str]:
    """(scheme, host, port, checked address, path), or refuse."""
    try:
        parts = urlsplit(url.strip())
        port = parts.port
    except ValueError as exc:
        raise UploadRejected("That is not a valid link.") from exc
    host = parts.hostname
    if parts.scheme not in PORTS or not host or parts.username or parts.password:
        raise UploadRejected("Use a public http or https link to a video file.")
    port = port or PORTS[parts.scheme]
    if port != PORTS[parts.scheme]:
        raise UploadRejected("Only public links on the usual web ports are allowed.")
    try:
        found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError) as exc:
        raise UploadRejected(_UNREACHABLE) from exc
    addresses = [str(f[4][0]) for f in found]
    if not addresses or not all(is_public(a) for a in addresses):
        raise UploadRejected("Only public web addresses are allowed.")
    path = quote(parts.path or "/", safe="/%:@!$&'()*+,;=-._~")
    if parts.query:
        path += "?" + quote(parts.query, safe="/%:@!$&'()*+,;=?-._~")
    return parts.scheme, host, port, addresses[0], path


def _connect(
    scheme: str, host: str, port: int, address: str, timeout: float
) -> http.client.HTTPConnection:
    """Connect to the checked address, so a second DNS answer cannot redirect us."""
    sock = socket.create_connection((address, port), timeout=timeout)
    if scheme == "https":
        sock = ssl.create_default_context().wrap_socket(sock, server_hostname=host)
    conn = http.client.HTTPConnection(host, port, timeout=timeout)
    conn.sock = sock
    return conn


def _shutdown(sock: socket.socket) -> None:
    with contextlib.suppress(OSError):  # already closed
        sock.shutdown(socket.SHUT_RDWR)


def fetch(
    url: str, dest: Path, max_bytes: int, timeout: float = 10.0, total: float = 300.0
) -> None:
    """Write the video at `url` to `dest`. Raises UploadRejected or PayloadTooLarge."""
    for _ in range(4):  # the link and up to three redirects
        scheme, host, port, address, path = _target(url)
        try:
            conn = _connect(scheme, host, port, address, timeout)
        except OSError as exc:
            raise UploadRejected(_UNREACHABLE) from exc
        watchdog = threading.Timer(total, _shutdown, [conn.sock])
        watchdog.start()
        try:
            conn.request(
                "GET", path, headers={"User-Agent": "TruthLens", "Accept": "video/*"}
            )
            res = conn.getresponse()
            if res.status in (301, 302, 303, 307, 308):
                url = urljoin(url, res.getheader("Location", ""))
                continue
            if res.status != 200:
                raise UploadRejected(_UNREACHABLE)
            _save(res, dest, max_bytes)
            return
        except (OSError, http.client.HTTPException) as exc:
            raise UploadRejected(_UNREACHABLE) from exc
        finally:
            watchdog.cancel()
            conn.close()
    raise UploadRejected("The link redirects too many times.")


def _save(res: http.client.HTTPResponse, dest: Path, max_bytes: int) -> None:
    head = res.read(16)
    if not has_video_magic(head):
        raise UploadRejected(
            "That link is not a video file. Link to the .mp4, .mov or .webm itself, "
            "not to a web page."
        )
    size = 0
    with dest.open("wb") as out:
        chunk = head
        while chunk:
            size += len(chunk)
            if size > max_bytes:
                raise PayloadTooLarge("The video is larger than the allowed size.")
            out.write(chunk)
            chunk = res.read(64 * 1024)
    if res.length:  # the server announced more than it sent
        raise UploadRejected(_UNREACHABLE)
