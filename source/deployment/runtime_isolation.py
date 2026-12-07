"""Fail-closed, stdlib-only effective server isolation checks (Linux/POSIX)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import ipaddress
import os
from pathlib import Path
import re
import socket
from typing import Mapping, Sequence

SAFETY_CVARS = ("sv_lan", "tv_enable", "sv_cheats", "sv_password")


@dataclass(frozen=True, order=True)
class Listener:
    protocol: str
    address: str
    port: int
    remote_address: str = "0.0.0.0"
    remote_port: int = 0


@dataclass(frozen=True)
class SafetyProof:
    verified: bool = False
    cvars: tuple[tuple[str, str], ...] = ()
    listeners: tuple[Listener, ...] = ()
    errors: tuple[str, ...] = ()

    def portable(self) -> dict:
        return asdict(self)  # Password is already reduced to configured/not configured.


def process_group_members(group: int) -> tuple[int, ...]:
    """Include grandchildren even after the vendor wrapper exits; ignore zombies."""
    found = []
    for path in Path("/proc").iterdir():
        if not path.name.isdecimal():
            continue
        try:
            fields = (path / "stat").read_text(encoding="utf-8", errors="replace").rsplit(")", 1)[1].split()
            if int(fields[2]) == group and fields[0] != "Z":
                found.append(int(path.name))
        except (FileNotFoundError, ProcessLookupError):
            continue
    return tuple(sorted(found))


def _endpoint(value: str, ipv6: bool) -> tuple[str, int]:
    address, port = value.split(":")
    raw = bytes.fromhex(address)
    # /proc stores each 32-bit word in native byte order.
    raw = b"".join(raw[i:i + 4][::-1] for i in range(0, len(raw), 4))
    return socket.inet_ntop(socket.AF_INET6 if ipv6 else socket.AF_INET, raw), int(port, 16)


def owned_listeners(group: int) -> tuple[Listener, ...]:
    """All owned UDP sockets and listening TCP sockets, including IPv6.

    Permission failures propagate: inability to inspect is not an empty inventory.
    Per-process network tables work in both the host and a private namespace.
    """
    result = set()
    for pid in process_group_members(group):
        root = Path(f"/proc/{pid}")
        try:
            inodes = set()
            for fd in (root / "fd").iterdir():
                try:
                    target = os.readlink(fd)
                    if target.startswith("socket:["):
                        inodes.add(target[8:-1])
                except FileNotFoundError:
                    continue
            for protocol in ("udp", "udp6", "tcp", "tcp6"):
                for line in (root / "net" / protocol).read_text(encoding="utf-8", errors="replace").splitlines()[1:]:
                    fields = line.split()
                    if fields[9] not in inodes or (protocol.startswith("tcp") and fields[3] != "0A"):
                        continue
                    local, port = _endpoint(fields[1], protocol.endswith("6"))
                    remote, remote_port = _endpoint(fields[2], protocol.endswith("6"))
                    result.add(Listener(protocol, local, port, remote, remote_port))
        except (FileNotFoundError, ProcessLookupError):
            continue
    return tuple(sorted(result))


def safety_query(token: str) -> tuple[str, ...]:
    if not re.fullmatch(r"[a-z0-9_]+", token):
        raise ValueError("unsafe safety-query token")
    return (f"echo TG_SAFETY_BEGIN_{token}", *SAFETY_CVARS, f"echo TG_SAFETY_END_{token}")


def parse_safety_reply(text: str, token: str) -> dict[str, str] | None:
    """Only a complete fresh framed reply counts; PTY command echo never counts."""
    match = re.search(rf"^TG_SAFETY_BEGIN_{re.escape(token)}\s*$\n(.*?)^TG_SAFETY_END_{re.escape(token)}\s*$",
                      text.replace("\r", ""), re.MULTILINE | re.DOTALL)
    if not match:
        return None
    values = {}
    for name in SAFETY_CVARS:
        replies = re.findall(rf'^\s*"{name}"\s*=\s*"([^"\n]*)"', match.group(1), re.MULTILINE)
        if len(replies) == 1:
            values[name] = replies[0]
    return values


def safety_corrections(password: str) -> tuple[str, ...]:
    if not re.fullmatch(r"[a-zA-Z0-9_]{12,80}", password):
        raise ValueError("unsafe or insufficient temporary password")
    return ("sv_lan 1", "tv_enable 0", "sv_cheats 0", f"sv_password {password}")


def verify_isolation(values: Mapping[str, str], listeners: Sequence[Listener], *,
                     port: int, password: str, command: Sequence[str], expected_cheats: str = "0",
                     private_namespace: bool = False) -> SafetyProof:
    errors = []
    for name, expected in (("sv_lan", "1"), ("tv_enable", "0"), ("sv_cheats", expected_cheats)):
        if values.get(name) != expected:
            errors.append(f"effective {name} must be {expected}")
    if not password or values.get("sv_password") != password:
        errors.append("effective temporary password not verified")
    for flag in ("-insecure", "-nomaster"):
        if flag not in command:
            errors.append(f"required {flag} missing")
    if not any(item.protocol == "udp" and item.address == "127.0.0.1" and item.port == port for item in listeners):
        errors.append("owned loopback UDP game listener not verified")
    for item in listeners:
        # Even a wildcard UDP socket is rejected, not excused as a Steam socket.
        if not ipaddress.ip_address(item.address).is_loopback and not (
            private_namespace and item.address in {"0.0.0.0", "::"}
        ):
            errors.append(f"unexpected non-loopback listener: {item.protocol}/{item.address}/{item.port}")
    cvars = tuple((name, ("configured" if values.get(name) == password and password else "not verified")
                   if name == "sv_password" else values.get(name, "not observed")) for name in SAFETY_CVARS)
    return SafetyProof(not errors, cvars, tuple(listeners), tuple(errors))
