"""Outbound policy for the fixed Host and tool worker roles."""

import ipaddress
import re
import socket
import sys
from urllib.parse import urlsplit

from rag.harness.settings import SandboxSettings


def endpoint(value: str, *, http: bool) -> tuple[str, int]:
    if not value or any(c.isspace() or c in "\\?#@" for c in value):
        raise ValueError("服务地址不允许凭据、空白、查询参数或片段")
    parsed = urlsplit(value if http else "//" + value)
    host = parsed.hostname
    if http and parsed.scheme not in {"http", "https"}:
        raise ValueError("只允许 HTTP(S) 地址")
    if not host or not http and (parsed.path or parsed.port is None):
        raise ValueError("需要合法的 host:port")
    if ":" in host:
        host = str(ipaddress.IPv6Address(host))
    elif not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9.-]*", host):
        raise ValueError("非法主机名")
    port = (
        parsed.port
        if parsed.port is not None
        else (443 if parsed.scheme == "https" else 80)
    )
    if not port or parsed.netloc.endswith(":"):
        raise ValueError("非法端口")
    return host, port


def authorize(
    policy: SandboxSettings, value: str, *, http: bool = True
) -> tuple[str, int]:
    target = endpoint(value, http=http)
    allowed = policy.allowed_endpoints
    if allowed is not None and target not in {endpoint(a, http=False) for a in allowed}:
        raise PermissionError("目标不在 Harness.sandbox.allowed_endpoints 中")
    return target


def restrict_worker(targets: set[tuple[str, int]]) -> None:
    """Install only in a disposable interpreter. Native SDKs are gated before construction."""
    addresses = set()
    for host, port in targets:
        for *_, address in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM):
            addresses.add(address[:2])

    def check(event, args):
        if event in {"socket.connect", "socket.sendto"}:
            address = args[-1]
            if not isinstance(address, tuple) or address[:2] not in addresses:
                raise PermissionError("沙箱禁止访问此网络目标")
        elif event == "socket.getaddrinfo":
            host, port = args[:2]
            if isinstance(host, bytes):
                host = host.decode("ascii")
            if (host, port) not in targets | addresses:
                raise PermissionError("沙箱禁止解析此网络目标")
        elif event in {
            "socket.bind",
            "subprocess.Popen",
            "os.system",
            "os.exec",
            "os.fork",
        }:
            raise PermissionError("沙箱禁止监听或创建新进程")

    sys.addaudithook(check)
