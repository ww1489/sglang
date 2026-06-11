"""Network helpers for AFD distributed communication."""

import logging
import os
import socket
import time
from contextlib import contextmanager

import psutil

logger = logging.getLogger(__name__)

_AFD_SET_NCCL_SOCKET_IFNAME = "SGLANG_AFD_SET_NCCL_SOCKET_IFNAME"
_AFD_SET_NCCL_IB_DISABLE = "SGLANG_AFD_SET_NCCL_IB_DISABLE"
_AFD_USER_NCCL_P2P_DISABLE = "SGLANG_AFD_USER_NCCL_P2P_DISABLE"
_AFD_USER_NCCL_SHM_DISABLE = "SGLANG_AFD_USER_NCCL_SHM_DISABLE"


@contextmanager
def afd_debug_timer(phase: str, *, logger: logging.Logger = logger, **fields):
    start = time.perf_counter()
    try:
        yield
    finally:
        if logger.isEnabledFor(logging.DEBUG):
            elapsed_ms = (time.perf_counter() - start) * 1000
            details = " ".join(f"{key}={value}" for key, value in fields.items())
            suffix = f" {details}" if details else ""
            logger.debug(
                "[AFD-TIMER] %s finished in %.2f ms%s", phase, elapsed_ms, suffix
            )


@contextmanager
def afd_p2p_nccl_context(num_channels: str, *, enable_local_ipc: bool = False):
    """Apply vLLM-style scoped NCCL settings for AFD P2P communicators."""
    num_channels = str(num_channels)
    env_vars = [
        "NCCL_MAX_NCHANNELS",
        "NCCL_MIN_NCHANNELS",
        "NCCL_BUFFSIZE",
        "NCCL_PROTO",
        "NCCL_ALGO",
        "NCCL_P2P_DISABLE",
        "NCCL_SHM_DISABLE",
    ]
    original_values = {var: os.environ.get(var) for var in env_vars}
    logger.debug("AFD P2P NCCL context original values: %s", original_values)

    try:
        os.environ["NCCL_MAX_NCHANNELS"] = num_channels
        os.environ["NCCL_MIN_NCHANNELS"] = num_channels
        if enable_local_ipc:
            os.environ.pop("NCCL_P2P_DISABLE", None)
            os.environ.pop("NCCL_SHM_DISABLE", None)
        else:
            os.environ["NCCL_P2P_DISABLE"] = "1"
            os.environ["NCCL_SHM_DISABLE"] = "1"
        yield
    finally:
        for var, value in original_values.items():
            if value is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = value


def _get_local_ip_for_remote(remote_host: str) -> str | None:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect((remote_host, 1))
            return sock.getsockname()[0]
    except OSError as err:
        logger.warning(
            "Failed to resolve local IP for AFD host %s: %s", remote_host, err
        )
        return None


def _find_ifname_for_ip(local_ip: str) -> str | None:
    for ifname, addrs in psutil.net_if_addrs().items():
        for addr in addrs:
            if addr.family == socket.AF_INET and addr.address == local_ip:
                return ifname
    return None


def is_host_local(host: str) -> bool:
    return any(
        _find_ifname_for_ip(host_ip) is not None
        for host_ip in _resolve_ipv4_addresses(host)
    )


def _resolve_ipv4_addresses(host: str) -> list[str]:
    try:
        return [
            sockaddr[0]
            for family, _, _, _, sockaddr in socket.getaddrinfo(
                host, None, family=socket.AF_INET
            )
            if family == socket.AF_INET
        ]
    except OSError as err:
        logger.warning("Failed to resolve AFD host %s: %s", host, err)
        return []


def maybe_set_nccl_socket_ifname(afd_host: str) -> None:
    """Pin NCCL bootstrap to the interface that routes to afd_host.

    Without this, NCCL may publish a docker/bridge address in its unique id,
    which is unreachable from the peer node and causes ncclCommInitRank to hang.
    """
    if os.environ.get("NCCL_SOCKET_IFNAME"):
        return

    for host_ip in _resolve_ipv4_addresses(afd_host):
        ifname = _find_ifname_for_ip(host_ip)
        if ifname is not None:
            os.environ["NCCL_SOCKET_IFNAME"] = ifname
            os.environ[_AFD_SET_NCCL_SOCKET_IFNAME] = "1"
            logger.info(
                "Set NCCL_SOCKET_IFNAME=%s for local AFD host IP %s",
                ifname,
                host_ip,
            )
            return

    local_ip = _get_local_ip_for_remote(afd_host)
    if local_ip is None:
        return

    ifname = _find_ifname_for_ip(local_ip)
    if ifname is None:
        logger.warning(
            "Could not find network interface for local IP %s; "
            "NCCL_SOCKET_IFNAME remains unset",
            local_ip,
        )
        return

    os.environ["NCCL_SOCKET_IFNAME"] = ifname
    os.environ[_AFD_SET_NCCL_SOCKET_IFNAME] = "1"
    logger.info(
        "Set NCCL_SOCKET_IFNAME=%s for AFD P2P bootstrap via local IP %s",
        ifname,
        local_ip,
    )


def maybe_disable_nccl_ib_for_afd(disable_ib: bool) -> None:
    """Prefer socket transport for AFD P2P unless the user configured IB."""
    if os.environ.get("NCCL_IB_DISABLE") is not None:
        return

    if not disable_ib:
        logger.info("Keep NCCL_IB_DISABLE unset for local AFD P2P transport")
        return

    os.environ["NCCL_IB_DISABLE"] = "1"
    os.environ[_AFD_SET_NCCL_IB_DISABLE] = "1"
    logger.info("Set NCCL_IB_DISABLE=1 for AFD P2P socket transport")


def _clear_afd_bootstrap_nccl_overrides_for_local_transport() -> None:
    env_pairs = (
        ("NCCL_SOCKET_IFNAME", _AFD_SET_NCCL_SOCKET_IFNAME),
        ("NCCL_IB_DISABLE", _AFD_SET_NCCL_IB_DISABLE),
    )
    for env_name, marker_name in env_pairs:
        if os.environ.pop(marker_name, None) is None:
            continue
        if os.environ.pop(env_name, None) is not None:
            logger.info(
                "Cleared AFD bootstrap %s before local AFD P2P NCCL init",
                env_name,
            )


def _remote_socket_transport_requested() -> bool:
    return (
        os.environ.get("NCCL_P2P_DISABLE") == "1"
        or os.environ.get("NCCL_SHM_DISABLE") == "1"
        or user_requested_afd_socket_transport()
    )


def user_requested_afd_socket_transport() -> bool:
    return (
        os.environ.get(_AFD_USER_NCCL_P2P_DISABLE) == "1"
        or os.environ.get(_AFD_USER_NCCL_SHM_DISABLE) == "1"
    )


def _remember_global_p2p_transport_overrides() -> None:
    env_pairs = (
        ("NCCL_P2P_DISABLE", _AFD_USER_NCCL_P2P_DISABLE),
        ("NCCL_SHM_DISABLE", _AFD_USER_NCCL_SHM_DISABLE),
    )
    for env_name, marker_name in env_pairs:
        if os.environ.get(env_name) == "1":
            os.environ[marker_name] = "1"


def _configure_default_nccl_cumem() -> None:
    os.environ.setdefault("NCCL_CUMEM_ENABLE", "0")


def _clear_global_p2p_transport_overrides() -> None:
    """Keep remote AFD transport flags scoped to AFD P2P communicators.

    Launch scripts may set these globally to force cross-node socket transport.
    If they remain set, the earlier local TP process group also loses P2P/SHM
    transports and can hang during startup. The AFD P2P context sets them again
    only while creating the remote connector communicators.
    """
    for name in ("NCCL_P2P_DISABLE", "NCCL_SHM_DISABLE"):
        if os.environ.pop(name, None) is not None:
            logger.info("Cleared global %s before local NCCL bootstrap", name)


def configure_afd_nccl_bootstrap_env(afd_config) -> None:
    """Set local NCCL bootstrap env before the first NCCL communicator.

    This avoids a second early TCP rendezvous: each side can infer the local
    interface from afd_host, and remote socket transport can be requested by
    the existing NCCL_P2P_DISABLE/NCCL_SHM_DISABLE launch environment.
    """
    if afd_config is None or afd_config.afd_connector != "p2pconnector":
        return

    afd_host = afd_config.afd_host
    _configure_default_nccl_cumem()
    _remember_global_p2p_transport_overrides()
    use_socket_transport = _remote_socket_transport_requested() or not is_host_local(
        afd_host
    )
    _clear_global_p2p_transport_overrides()
    if not use_socket_transport:
        logger.info("Keep AFD NCCL bootstrap env unset for local transport")
        return

    maybe_set_nccl_socket_ifname(afd_host)
    maybe_disable_nccl_ib_for_afd(True)


def configure_afd_nccl_env(afd_host: str, *, disable_ib: bool) -> None:
    if disable_ib:
        maybe_set_nccl_socket_ifname(afd_host)
    else:
        _clear_afd_bootstrap_nccl_overrides_for_local_transport()
        logger.info("Keep NCCL_SOCKET_IFNAME unset for local AFD P2P transport")
    maybe_disable_nccl_ib_for_afd(disable_ib)
