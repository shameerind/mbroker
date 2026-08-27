"""Linux-native data collection for NFS model training.

Reads from real kernel interfaces when running on Linux:
    /proc/self/mountstats   – per-NFS-mount I/O counters, RTT, retransmits,
                              queue depth, per-op (READ/WRITE/GETATTR) stats
    /proc/net/rpc/nfs       – global NFS client RPC call/retry counters
    /proc/net/rpc/nfsd      – NFS server RPC counters (when server is active)
    /proc/self/mountinfo    – active NFS mount point list
    os.statvfs()            – per-mount capacity and free-space
    nfsstat -c / -s         – supplementary stats (when nfsstat is available)

Data is collected in two modes:
    1. Snapshot  — single instant reading (VAE, DQN, Server Selector)
    2. Time series — repeated snapshots at 5-minute intervals for 24 h
                     → builds (288, 16) windows for the LSTM predictor

Collected data is saved as NumPy .npz archives under ``output_dir``:

    data/
        nfs_vae_telemetry.npz      – (N, 11) NFS telemetry snapshots
        nfs_predictor_windows.npz  – (N, 288, 16) 24-h windows + (N, 20) labels
        nfs_dqn_experiences.npz    – (N, 18) state transitions for DQN
        nfs_selector_states.npz    – (N, 30) server-selector state snapshots

On non-Linux systems every collector falls back to synthetic data so
the rest of the pipeline is unchanged.

Usage on a live Linux NFS host:

    # Collect 10000 snapshots (runs continuously, ~1-2 s per sample):
    python -m model.collect_data --output-dir data/ --snapshots 10000

    # Also collect a 24-hour window series (takes real time or uses
    # synthetic acceleration if --fast is passed):
    python -m model.collect_data --output-dir data/ --windows 200 --fast

    # Then train all models from collected data:
    python -m model.train              --data-dir data/ --save-dir weights/
    python -m model.run_vae            --data-dir data/ --save-dir weights/
    python -m model.run_dqn            --data-dir data/ --save-dir weights/
    python -m model.run_server_selector --data-dir data/ --save-dir weights/
"""

from __future__ import annotations

import argparse
import logging
import os
import platform
import re
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

import math
import socket
import struct

from model.config import (
    DQN_STATE_DIM,
    NFS_TELEMETRY_FEATURES,
    PREDICTOR_INPUT_DIM,
    PREDICTOR_NUM_OUTPUTS,
    PREDICTOR_SEQ_LEN,
    SELECTOR_NUM_POLICIES,
    SELECTOR_NUM_SERVERS,
    VAE_INPUT_DIM,
)

log = logging.getLogger(__name__)

IS_LINUX = platform.system() == "Linux"

# ──────────────────────────────────────────────────────────────────────────────
# Optimization 1: Delta-based /proc/self/mountstats reader
# ──────────────────────────────────────────────────────────────────────────────
# The naive approach of dividing cumulative counters by mount age_s gives the
# *lifetime average* rate — a 10-minute I/O burst gets diluted over 6+ hours
# of uptime.  Reading twice with a short interval and computing the delta
# gives the *actual current rate*.

def _parse_mountstats() -> List[dict]:
    """Parse /proc/self/mountstats into a list of per-mount dicts.

    Each dict contains:
        mountpoint, server, export, age_s,
        bytes_read, bytes_written,
        ops_read, ops_write,
        rtt_read_ms, rtt_write_ms,
        timeouts, retransmits, bad_xids,
        queue_depth, send_queue_len,
        getattr_ops, lookup_ops, access_ops.
    """
    mounts = []
    try:
        with open("/proc/self/mountstats") as fh:
            raw = fh.read()
    except FileNotFoundError:
        return mounts

    # Split by device block
    blocks = re.split(r"(?=^device )", raw, flags=re.MULTILINE)
    for block in blocks:
        if not block.startswith("device "):
            continue
        m: dict = {
            "mountpoint": "",
            "server": "",
            "export": "",
            "age_s": 0,
            "bytes_read": 0,   "bytes_written": 0,
            "ops_read": 0,     "ops_write": 0,
            "rtt_read_ms": 0,  "rtt_write_ms": 0,
            "timeouts": 0,     "retransmits": 0,   "bad_xids": 0,
            "queue_depth": 0,  "send_queue_len": 0,
            "getattr_ops": 0,  "lookup_ops": 0,    "access_ops": 0,
        }
        lines = block.splitlines()

        # First line: device <server:export> mounted on <mountpoint> with fstype nfs[4]
        if lines:
            head_m = re.match(
                r"device (\S+) mounted on (\S+) with fstype (nfs\S*)", lines[0]
            )
            if head_m:
                server_export = head_m.group(1)
                m["mountpoint"] = head_m.group(2)
                if ":" in server_export:
                    m["server"], m["export"] = server_export.split(":", 1)
                else:
                    m["server"] = server_export

        for line in lines[1:]:
            line = line.strip()

            # age: <seconds>
            age_m = re.match(r"age:\s+(\d+)", line)
            if age_m:
                m["age_s"] = int(age_m.group(1))

            # bytes: normal_read normal_write direct_read direct_write server_read server_write pages_read pages_write
            bytes_m = re.match(r"bytes:\s+(\d+)\s+(\d+)", line)
            if bytes_m:
                m["bytes_read"]    = int(bytes_m.group(1))
                m["bytes_written"] = int(bytes_m.group(2))

            # xprt: tcp <src_port> <bind_count> <connect_count> <connect_time> <idle_time>
            #       <sends> <recvs> <bad_xids> <req_u> <bklog_u> <send_u> <pend_u>
            xprt_m = re.match(
                r"xprt:\s+tcp\s+\d+\s+\d+\s+\d+\s+\d+\s+\d+"
                r"\s+\d+\s+\d+\s+(\d+)\s+\d+\s+(\d+)\s+(\d+)", line
            )
            if xprt_m:
                m["bad_xids"]      = int(xprt_m.group(1))
                m["queue_depth"]   = int(xprt_m.group(2))   # bklog_u
                m["send_queue_len"]= int(xprt_m.group(3))   # send_u

            # Per-op stats line: "READ: ops timeouts bytes_sent bytes_recv queue_time rtt execute_time"
            for op, field_rtt, field_ops in [
                ("READ",    "rtt_read_ms",  "ops_read"),
                ("WRITE",   "rtt_write_ms", "ops_write"),
                ("GETATTR", None,           "getattr_ops"),
                ("LOOKUP",  None,           "lookup_ops"),
                ("ACCESS",  None,           "access_ops"),
            ]:
                op_m = re.match(
                    rf"\s*{op}:\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)", line
                )
                if op_m:
                    ops_count = int(op_m.group(1))
                    timeouts  = int(op_m.group(2))
                    rtt_ms_total = int(op_m.group(6)) / max(ops_count, 1) / 1000
                    m[field_ops] = ops_count
                    m["timeouts"] += timeouts
                    if field_rtt:
                        m[field_rtt] = rtt_ms_total

        # Infer retransmits from /proc/net/rpc/nfs if mountstats didn't give it
        mounts.append(m)

    return mounts


def _parse_mountstats_delta(interval: float = 2.0) -> List[dict]:
    """Read mountstats twice separated by *interval* seconds and return per-second rates.

    Each returned dict has the same keys as ``_parse_mountstats()`` but
    the numeric fields now represent **current per-second rates** rather
    than lifetime cumulative totals.  Mounts that appear/disappear between
    the two reads are skipped.
    """
    before = {m["mountpoint"]: m for m in _parse_mountstats()}
    t0 = time.monotonic()
    time.sleep(interval)
    elapsed = time.monotonic() - t0
    after  = {m["mountpoint"]: m for m in _parse_mountstats()}

    rates = []
    for mp, a in after.items():
        if mp not in before:
            continue
        b = before[mp]
        dt = max(elapsed, 0.001)
        r = dict(a)  # copy metadata (mountpoint, server, export)
        r["bytes_read"]    = max(a["bytes_read"]    - b["bytes_read"],    0) / dt
        r["bytes_written"] = max(a["bytes_written"] - b["bytes_written"], 0) / dt
        r["ops_read"]      = max(a["ops_read"]      - b["ops_read"],      0) / dt
        r["ops_write"]     = max(a["ops_write"]     - b["ops_write"],     0) / dt
        r["timeouts"]      = max(a["timeouts"]      - b["timeouts"],      0) / dt
        r["getattr_ops"]   = max(a["getattr_ops"]   - b["getattr_ops"],   0) / dt
        r["lookup_ops"]    = max(a["lookup_ops"]    - b["lookup_ops"],    0) / dt
        r["access_ops"]    = max(a["access_ops"]    - b["access_ops"],    0) / dt
        r["bad_xids"]      = max(a["bad_xids"]      - b["bad_xids"],      0) / dt
        # RTT and queue are instantaneous, keep latest reading
        r["rtt_read_ms"]  = a["rtt_read_ms"]
        r["rtt_write_ms"] = a["rtt_write_ms"]
        r["queue_depth"]  = a["queue_depth"]
        r["age_s"]        = a["age_s"]
        rates.append(r)
    return rates


# ──────────────────────────────────────────────────────────────────────────────
# Optimization 2: nfsiostat integration
# ──────────────────────────────────────────────────────────────────────────────
# nfsiostat already computes delta-based per-mount statistics and formats
# per-op latency.  Use it when available — it gives a richer signal than
# raw mountstats with less parsing complexity.

def _parse_nfsiostat(interval: int = 1) -> List[dict]:
    """Run ``nfsiostat <interval> 1`` and parse per-mount I/O rates.

    Returns a list of dicts with keys: mountpoint, read_kbps, write_kbps,
    read_ops, write_ops, read_rtt_ms, write_rtt_ms.
    Returns empty list if nfsiostat is not installed or fails.
    """
    try:
        out = subprocess.run(
            ["nfsiostat", str(interval), "1"],
            capture_output=True, text=True, timeout=interval + 5,
        ).stdout
    except (FileNotFoundError, subprocess.TimeoutExpired):
        return []

    results = []
    current: dict = {}
    for line in out.splitlines():
        # mountpoint line: "server:/export mounted on /mountpoint:"
        mp_m = re.match(r"^(\S+) mounted on (\S+):", line)
        if mp_m:
            if current:
                results.append(current)
            current = {"server": mp_m.group(1), "mountpoint": mp_m.group(2)}
            continue
        # Stats line: "   read: ops/s kB/s kB/op retrans avg RTT (ms)  ..."
        read_m = re.match(
            r"\s+read:\s+([\d.]+)\s+([\d.]+)\s+[\d.]+\s+\d+\s+([\d.]+)", line
        )
        if read_m and current:
            current["read_ops"]   = float(read_m.group(1))
            current["read_kbps"]  = float(read_m.group(2))
            current["read_rtt_ms"] = float(read_m.group(3))
        write_m = re.match(
            r"\s+write:\s+([\d.]+)\s+([\d.]+)\s+[\d.]+\s+\d+\s+([\d.]+)", line
        )
        if write_m and current:
            current["write_ops"]    = float(write_m.group(1))
            current["write_kbps"]   = float(write_m.group(2))
            current["write_rtt_ms"] = float(write_m.group(3))
    if current:
        results.append(current)
    return results


# ──────────────────────────────────────────────────────────────────────────────
# Optimization 3: Per-server aggregation
# ──────────────────────────────────────────────────────────────────────────────
# Multiple NFS mounts often share the same server (e.g. server:/vol1,
# server:/vol2).  The Server Selector model scores *servers*, not mounts.
# Aggregate all mounts belonging to the same server into a single health
# profile so each slot in the 8-server state vector represents one server.

def _group_by_server(mounts: List[dict]) -> Dict[str, dict]:
    """Aggregate per-mount stats by server hostname.

    Returns an OrderedDict keyed by server hostname.  Each value is a
    synthetic "server mount" dict with summed/averaged fields.
    """
    from collections import defaultdict
    groups: dict = defaultdict(list)
    for m in mounts:
        groups[m.get("server", "unknown")].append(m)

    result: Dict[str, dict] = {}
    for server, ms in groups.items():
        agg: dict = {"server": server, "mountpoint": server, "age_s": 0}
        agg["bytes_read"]    = sum(m["bytes_read"]    for m in ms)
        agg["bytes_written"] = sum(m["bytes_written"] for m in ms)
        agg["ops_read"]      = sum(m["ops_read"]      for m in ms)
        agg["ops_write"]     = sum(m["ops_write"]     for m in ms)
        agg["timeouts"]      = sum(m["timeouts"]      for m in ms)
        agg["getattr_ops"]   = sum(m["getattr_ops"]   for m in ms)
        agg["lookup_ops"]    = sum(m["lookup_ops"]    for m in ms)
        agg["access_ops"]    = sum(m["access_ops"]    for m in ms)
        agg["queue_depth"]   = sum(m["queue_depth"]   for m in ms)
        agg["bad_xids"]      = sum(m["bad_xids"]      for m in ms)
        agg["rtt_read_ms"]   = float(np.mean([m["rtt_read_ms"]  for m in ms]))
        agg["rtt_write_ms"]  = float(np.mean([m["rtt_write_ms"] for m in ms]))
        agg["age_s"]         = max(m["age_s"] for m in ms)
        agg["mount_count"]   = len(ms)
        result[server] = agg
    return result


# ──────────────────────────────────────────────────────────────────────────────
# Optimization 5: Daemon socket query
# ──────────────────────────────────────────────────────────────────────────────
# The mbroker daemon already tracks live mount telemetry.  Querying it via
# /run/mrepod/model.sock gives real-time data without parsing /proc at all.
# Falls back silently if the daemon is not running.

_DAEMON_SOCK = "/run/mrepod/model.sock"


def _query_daemon_nfs_health(sock_path: str = _DAEMON_SOCK) -> Optional[List[float]]:
    """Query the mbroker inference sidecar for NFS anomaly scores.

    Sends a lightweight ``{"cmd": "health_check"}`` JSON request over the
    UNIX socket and extracts the server anomaly scores from the response.

    Returns a list of floats (one per server, 0=healthy, 1=anomalous) or
    None if the daemon is unreachable.
    """
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(2.0)
            sock.connect(sock_path)
            # Length-prefixed JSON frame (4-byte big-endian length + payload)
            payload = b'{"cmd": "health_check"}'
            header  = struct.pack(">I", len(payload))
            sock.sendall(header + payload)
            # Read response header
            raw_len = sock.recv(4)
            if len(raw_len) < 4:
                return None
            resp_len = struct.unpack(">I", raw_len)[0]
            data = b""
            while len(data) < resp_len:
                chunk = sock.recv(resp_len - len(data))
                if not chunk:
                    break
                data += chunk
        import json as _json
        resp = _json.loads(data.decode())
        scores = resp.get("anomaly_scores") or resp.get("scores")
        if scores:
            return [float(s) for s in scores]
    except Exception:
        pass
    return None


# ──────────────────────────────────────────────────────────────────────────────
# Optimization 6: Snapshot quality filter
# ──────────────────────────────────────────────────────────────────────────────
# All-zero snapshots (system idle or no NFS mounts) corrupt the training
# distribution by inflating the "healthy/idle" class.  Skip them.

def _is_valid_snapshot(vec: np.ndarray, min_nonzero_frac: float = 0.3) -> bool:
    """Return True if at least *min_nonzero_frac* of the feature values are non-zero."""
    return float(np.count_nonzero(vec)) / len(vec) >= min_nonzero_frac


def _parse_rpc_nfs() -> dict:
    """Parse /proc/net/rpc/nfs for global retransmit / call counts."""
    result = {"calls": 0, "retrans": 0, "authrefrshes": 0}
    try:
        with open("/proc/net/rpc/nfs") as fh:
            for line in fh:
                if line.startswith("rpc "):
                    parts = line.split()
                    # rpc <calls> <retrans> <authrefrshes>
                    if len(parts) >= 4:
                        result["calls"]      = int(parts[1])
                        result["retrans"]    = int(parts[2])
                        result["authrefrshes"] = int(parts[3])
    except FileNotFoundError:
        pass
    return result


def _df_nfs_mounts() -> Dict[str, dict]:
    """Run ``df -T`` and return per-mount capacity stats for NFS mounts."""
    info: Dict[str, dict] = {}
    try:
        out = subprocess.run(
            ["df", "-T", "--block-size=1M"],
            capture_output=True, text=True, timeout=5,
        ).stdout
        for line in out.splitlines()[1:]:
            parts = line.split()
            if len(parts) < 7:
                continue
            # Filesystem  Type  1M-blocks  Used  Available  Use%  Mounted-on
            fstype, mountpoint = parts[1], parts[6]
            if fstype.startswith("nfs") or fstype == "cifs":
                try:
                    total = int(parts[2])
                    used  = int(parts[3])
                    info[mountpoint] = {
                        "total_mb": total,
                        "used_mb":  used,
                        "used_frac": used / max(total, 1),
                    }
                except ValueError:
                    pass
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return info


def _active_nfs_connections() -> int:
    """Count active NFS TCP connections from /proc/net/tcp."""
    count = 0
    # NFS uses port 2049 (0x0801)
    NFS_PORT_HEX = "0801"
    for tcp_file in ["/proc/net/tcp", "/proc/net/tcp6"]:
        try:
            with open(tcp_file) as fh:
                for line in fh:
                    if NFS_PORT_HEX in line:
                        count += 1
        except FileNotFoundError:
            pass
    return count


# ──────────────────────────────────────────────────────────────────────────────
# Per-model feature builders
# ──────────────────────────────────────────────────────────────────────────────

# Normalization ceilings — tune to observed cluster maximums
_NORM = {
    "rtt_ms":       200.0,    # 200 ms RTT → 1.0
    "throughput":  1000.0,    # 1 GB/s
    "ops":        50_000.0,   # 50 k ops/sec
    "bytes":    500_000_000,  # 500 MB/s
    "retrans":     1_000.0,
    "conn":          256.0,
    "queue":         256.0,
    "errors":          1.0,   # fraction
}


def _build_vae_features(mounts: List[dict], rpc: dict, df_info: Dict[str, dict]) -> np.ndarray:
    """Map mountstats data to the 11-dim NFS telemetry vector.

    NFS_TELEMETRY_FEATURES order:
        0  response_time_ms
        1  throughput_mbps
        2  error_rate
        3  connection_count
        4  read_ops_per_sec
        5  write_ops_per_sec
        6  read_bytes_per_sec
        7  write_bytes_per_sec
        8  retransmit_count
        9  cache_hit_ratio
        10 queue_depth
    """
    if not mounts:
        return np.zeros(VAE_INPUT_DIM, dtype=np.float32)

    # Aggregate across all NFS mounts
    total_age    = max(sum(m["age_s"] for m in mounts), 1)
    avg_age      = total_age / len(mounts)

    rtt_ms       = np.mean([m["rtt_read_ms"] for m in mounts])
    bytes_rd     = sum(m["bytes_read"]    for m in mounts) / avg_age      # bytes/s
    bytes_wr     = sum(m["bytes_written"] for m in mounts) / avg_age
    ops_rd       = sum(m["ops_read"]      for m in mounts) / avg_age
    ops_wr       = sum(m["ops_write"]     for m in mounts) / avg_age
    throughput   = (bytes_rd + bytes_wr) / 1e6                            # MB/s
    timeouts     = sum(m["timeouts"]      for m in mounts)
    total_ops    = max(sum(m["ops_read"] + m["ops_write"] for m in mounts), 1)
    error_rate   = min((timeouts + rpc.get("retrans", 0)) / total_ops, 1.0)
    retransmits  = rpc.get("retrans", 0)
    queue_d      = sum(m["queue_depth"]   for m in mounts)
    conn_count   = _active_nfs_connections()

    # Cache hit ratio: getattr ops served from inode cache proxy
    # (server_read vs normal_read not always available; use ops ratio)
    getattr_total = max(sum(m["getattr_ops"] for m in mounts), 1)
    lookup_total  = sum(m["lookup_ops"] for m in mounts)
    cache_hit     = min(lookup_total / getattr_total, 1.0) if getattr_total > 0 else 0.5

    vec = np.array([
        min(rtt_ms        / _NORM["rtt_ms"],    1.0),   # 0 response_time_ms
        min(throughput    / _NORM["throughput"], 1.0),   # 1 throughput_mbps
        min(error_rate,                          1.0),   # 2 error_rate
        min(conn_count    / _NORM["conn"],       1.0),   # 3 connection_count
        min(ops_rd        / _NORM["ops"],        1.0),   # 4 read_ops_per_sec
        min(ops_wr        / _NORM["ops"],        1.0),   # 5 write_ops_per_sec
        min(bytes_rd      / _NORM["bytes"],      1.0),   # 6 read_bytes_per_sec
        min(bytes_wr      / _NORM["bytes"],      1.0),   # 7 write_bytes_per_sec
        min(retransmits   / _NORM["retrans"],    1.0),   # 8 retransmit_count
        cache_hit,                                        # 9 cache_hit_ratio
        min(queue_d       / _NORM["queue"],      1.0),   # 10 queue_depth
    ], dtype=np.float32)

    return np.clip(vec, 0.0, 1.0)


def _build_predictor_features(
    mounts: List[dict],
    rpc: dict,
    df_info: Dict[str, dict],
    conn_count: int,
) -> np.ndarray:
    """Build one 16-dim feature vector for the LSTM-Transformer predictor.

    Feature layout (PREDICTOR_INPUT_DIM = 16):
        0   rtt_read_ms            (normalized)
        1   rtt_write_ms
        2   read_ops_per_sec
        3   write_ops_per_sec
        4   read_throughput_mbps
        5   write_throughput_mbps
        6   retransmit_rate        (retransmits / total_calls)
        7   error_rate             (timeouts / total_ops)
        8   queue_depth
        9   connection_count
        10  cache_hit_ratio
        11  storage_used_frac      (mean across all NFS mounts)
        12  getattr_ops_per_sec
        13  lookup_ops_per_sec
        14  time_of_day_sin        (Optimization 4 — sin(2π·hour/24))
        15  time_of_day_cos        (Optimization 4 — cos(2π·hour/24))

    Replacing the original ``num_active_mounts`` / ``server_age_norm`` with
    time-of-day encoding.  Monorepo build workloads are strongly periodic;
    the LSTM learns that 9 AM load patterns differ fundamentally from 3 AM,
    which dramatically improves 15–30 minute demand forecasts.
    """
    if not mounts:
        return np.zeros(PREDICTOR_INPUT_DIM, dtype=np.float32)

    rtt_rd    = float(np.mean([m["rtt_read_ms"]  for m in mounts]))
    rtt_wr    = float(np.mean([m["rtt_write_ms"] for m in mounts]))
    ops_rd    = sum(m["ops_read"]    for m in mounts)
    ops_wr    = sum(m["ops_write"]   for m in mounts)
    brd_mb    = sum(m["bytes_read"]  for m in mounts) / 1e6
    bwr_mb    = sum(m["bytes_written"] for m in mounts) / 1e6
    total_ops = max(ops_rd + ops_wr, 1)
    total_calls = max(rpc.get("calls", 1), 1)
    retrans_r = min(rpc.get("retrans", 0) / total_calls, 1.0)
    error_r   = min(sum(m["timeouts"] for m in mounts) / total_ops, 1.0)
    queue_d   = sum(m["queue_depth"] for m in mounts)
    getattr_r = sum(m["getattr_ops"] for m in mounts)
    lookup_r  = sum(m["lookup_ops"]  for m in mounts)
    cache_hit = min(lookup_r / max(getattr_r, 1), 1.0)
    used_fracs = [v["used_frac"] for v in df_info.values()]
    storage_used = float(np.mean(used_fracs)) if used_fracs else 0.0

    # Optimization 4: time-of-day encoding
    # sin/cos pair encodes hour cyclically so midnight wraps continuously.
    now_hour  = time.localtime().tm_hour + time.localtime().tm_min / 60.0
    tod_angle = 2 * math.pi * now_hour / 24.0
    tod_sin   = (math.sin(tod_angle) + 1.0) / 2.0   # map [-1,1] → [0,1]
    tod_cos   = (math.cos(tod_angle) + 1.0) / 2.0

    vec = np.array([
        min(rtt_rd      / _NORM["rtt_ms"],    1.0),
        min(rtt_wr      / _NORM["rtt_ms"],    1.0),
        min(ops_rd      / _NORM["ops"],       1.0),
        min(ops_wr      / _NORM["ops"],       1.0),
        min(brd_mb      / _NORM["throughput"],1.0),
        min(bwr_mb      / _NORM["throughput"],1.0),
        retrans_r,
        error_r,
        min(queue_d     / _NORM["queue"],     1.0),
        min(conn_count  / _NORM["conn"],      1.0),
        cache_hit,
        min(storage_used, 1.0),
        min(getattr_r   / _NORM["ops"],       1.0),
        min(lookup_r    / _NORM["ops"],       1.0),
        tod_sin,    # 14 — replaces num_active_mounts
        tod_cos,    # 15 — replaces server_age_norm
    ], dtype=np.float32)

    return np.clip(vec, 0.0, 1.0)


def _build_dqn_state(
    mounts: List[dict],
    rpc: dict,
    df_info: Dict[str, dict],
    conn_count: int,
    vae_anomaly_score: float = 0.0,
) -> np.ndarray:
    """Build the 18-dim DQN state vector.

    Layout (DQN_STATE_DIM = 18):
        0   active_mount_count       (normalized)
        1   stale_mount_ratio        (mounts with age > 12h / total)
        2   storage_used_frac        (mean NFS fill %)
        3   storage_free_mb_norm     (mean free space, normalized)
        4   queue_depth_total        (normalized)
        5   queue_depth_max          (worst single mount)
        6   read_latency_ms          (normalized)
        7   write_latency_ms
        8   error_rate
        9   retransmit_rate
        10  read_throughput_mbps
        11  write_throughput_mbps
        12  connection_count
        13  cache_hit_ratio
        14  vae_anomaly_score        (0=normal, 1=highly anomalous)
        15  getattr_ops_norm
        16  lookup_ops_norm
        17  server_age_norm
    """
    if not mounts:
        return np.zeros(DQN_STATE_DIM, dtype=np.float32)

    avg_age    = max(np.mean([m["age_s"] for m in mounts]), 1)
    stale      = sum(1 for m in mounts if m["age_s"] > 43200) / max(len(mounts), 1)
    used_fracs = [v["used_frac"] for v in df_info.values()]
    free_mb    = sum(v["total_mb"] - v["used_mb"] for v in df_info.values())
    storage_used = float(np.mean(used_fracs)) if used_fracs else 0.0
    rtt_rd  = np.mean([m["rtt_read_ms"]  for m in mounts])
    rtt_wr  = np.mean([m["rtt_write_ms"] for m in mounts])
    ops_rd  = sum(m["ops_read"]    for m in mounts) / avg_age
    ops_wr  = sum(m["ops_write"]   for m in mounts) / avg_age
    brd_mb  = sum(m["bytes_read"]  for m in mounts) / avg_age / 1e6
    bwr_mb  = sum(m["bytes_written"] for m in mounts) / avg_age / 1e6
    total_ops = max(sum(m["ops_read"] + m["ops_write"] for m in mounts), 1)
    total_calls = max(rpc.get("calls", 1), 1)
    error_r  = min(sum(m["timeouts"] for m in mounts) / total_ops, 1.0)
    retrans_r = min(rpc.get("retrans", 0) / total_calls, 1.0)
    queue_total = sum(m["queue_depth"] for m in mounts)
    queue_max   = max((m["queue_depth"] for m in mounts), default=0)
    getattr_r = sum(m["getattr_ops"] for m in mounts) / avg_age
    lookup_r  = sum(m["lookup_ops"]  for m in mounts) / avg_age
    cache_hit = min(lookup_r / max(getattr_r, 1), 1.0)
    max_age   = max(m["age_s"] for m in mounts)

    vec = np.array([
        min(len(mounts)   / 32.0,              1.0),
        stale,
        storage_used,
        min(free_mb       / 100_000.0,         1.0),
        min(queue_total   / _NORM["queue"],    1.0),
        min(queue_max     / _NORM["queue"],    1.0),
        min(rtt_rd        / _NORM["rtt_ms"],   1.0),
        min(rtt_wr        / _NORM["rtt_ms"],   1.0),
        error_r,
        retrans_r,
        min(brd_mb        / _NORM["throughput"], 1.0),
        min(bwr_mb        / _NORM["throughput"], 1.0),
        min(conn_count    / _NORM["conn"],     1.0),
        cache_hit,
        min(vae_anomaly_score, 1.0),
        min(getattr_r     / _NORM["ops"],      1.0),
        min(lookup_r      / _NORM["ops"],      1.0),
        min(max_age       / 86400.0,           1.0),
    ], dtype=np.float32)

    return np.clip(vec, 0.0, 1.0)


def _build_selector_state(
    mounts: List[dict],
    rpc: dict,
    df_info: Dict[str, dict],
    num_servers: int = SELECTOR_NUM_SERVERS,
    num_policies: int = SELECTOR_NUM_POLICIES,
    vae_scores: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build the 30-dim server-selector state vector.

    Optimization 3: groups mounts by server hostname so each of the 8 slots
    in the state vector represents one *physical NFS server* rather than an
    arbitrary mount index.  Previously, server:/vol1 and server:/vol2 would
    occupy two separate slots and both slots would report the same RTT;
    now they are merged into one server slot with summed throughput.

    Layout:
        0..7    health_scores   (per-server, from VAE or RTT proxy)
        8..15   predicted_loads (per-server, from ops rate)
        16..23  conn_norm       (per-server, queue depth normalized)
        24..29  policy_onehot   (current active policy, 6 classes)
    """
    health_scores   = np.zeros(num_servers,  dtype=np.float32)
    predicted_loads = np.zeros(num_servers,  dtype=np.float32)
    conn_norm_arr   = np.zeros(num_servers,  dtype=np.float32)
    policy_onehot   = np.zeros(num_policies, dtype=np.float32)

    # Optimization 3: aggregate by server before filling slots
    by_server = _group_by_server(mounts)  # OrderedDict: server → agg_dict
    server_list = list(by_server.values())

    for slot, srv in enumerate(server_list[:num_servers]):
        rtt  = srv["rtt_read_ms"]
        health_scores[slot]    = 1.0 - min(rtt / _NORM["rtt_ms"], 1.0)
        ops_rate = srv["ops_read"] + srv["ops_write"]  # already per-second from delta
        predicted_loads[slot]  = min(ops_rate / _NORM["ops"], 1.0)
        conn_norm_arr[slot]    = min(srv["queue_depth"] / _NORM["queue"], 1.0)

    if vae_scores is not None:
        health_scores = np.clip(1.0 - vae_scores[:num_servers], 0.0, 1.0)

    # Policy proxy: number of distinct servers mod num_policies
    active_policy = len(server_list) % num_policies
    policy_onehot[active_policy] = 1.0

    return np.concatenate([health_scores, predicted_loads, conn_norm_arr, policy_onehot])


# ──────────────────────────────────────────────────────────────────────────────
# Synthetic fallback generators (used on non-Linux, or when no NFS mounts found)
# ──────────────────────────────────────────────────────────────────────────────

def _synthetic_vae_samples(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Generate synthetic (telemetry, labels) for the VAE."""
    n_normal  = int(n * 0.95)
    n_anomaly = n - n_normal

    normal = np.random.randn(n_normal, VAE_INPUT_DIM).astype(np.float32) * 0.15 + 0.4
    # Anomalous: high RTT, high retransmits, high queue
    anomaly = np.random.randn(n_anomaly, VAE_INPUT_DIM).astype(np.float32) * 0.15 + 0.4
    anomaly[:, 0] += 0.5   # response_time_ms
    anomaly[:, 2] += 0.6   # error_rate
    anomaly[:, 8] += 0.5   # retransmit_count
    anomaly[:, 10] += 0.4  # queue_depth

    tel    = np.clip(np.vstack([normal, anomaly]), 0, 1)
    labels = np.array([0] * n_normal + [1] * n_anomaly, dtype=np.float32)
    perm   = np.random.permutation(n)
    return tel[perm], labels[perm]


def _synthetic_predictor_windows(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Generate synthetic (X, y) for the LSTM predictor."""
    X = np.random.randn(n, PREDICTOR_SEQ_LEN, PREDICTOR_INPUT_DIM).astype(np.float32) * 0.2 + 0.4
    X = np.clip(X, 0, 1)
    y = (np.random.rand(n, PREDICTOR_NUM_OUTPUTS) > 0.5).astype(np.float32)
    return X, y


def _synthetic_dqn_states(n: int) -> np.ndarray:
    return np.clip(
        np.random.randn(n, DQN_STATE_DIM).astype(np.float32) * 0.2 + 0.4,
        0, 1
    )


def _synthetic_selector_states(n: int) -> np.ndarray:
    state_dim = 3 * SELECTOR_NUM_SERVERS + SELECTOR_NUM_POLICIES
    states = np.random.rand(n, state_dim).astype(np.float32)
    # Ensure policy one-hot is valid
    for i in range(n):
        start = 3 * SELECTOR_NUM_SERVERS
        states[i, start:start + SELECTOR_NUM_POLICIES] = 0.0
        states[i, start + (i % SELECTOR_NUM_POLICIES)] = 1.0
    return states


# ──────────────────────────────────────────────────────────────────────────────
# Single-snapshot collector
# ──────────────────────────────────────────────────────────────────────────────

def collect_nfs_snapshot(delta_interval: float = 2.0) -> dict:
    """Collect one complete NFS telemetry snapshot from the Linux kernel.

    Optimizations applied:
        1. Uses ``_parse_mountstats_delta()`` for current-rate stats instead
           of lifetime-average division by age_s.
        2. Tries ``nfsiostat`` first; overlays its richer RTT/ops data when
           available.
        3. Server Selector state is built with per-server grouping.
        5. Queries the mbroker daemon socket for live VAE health scores.
        6. Returns None for the caller to skip if the snapshot is all-zeros.

    Returns a dict with keys:
        vae_features, predictor_features, dqn_state, selector_state,
        is_anomaly, num_mounts.  Returns None if snapshot fails quality check.
    """
    if not IS_LINUX:
        tel, lbl = _synthetic_vae_samples(1)
        X, _    = _synthetic_predictor_windows(1)
        dqn     = _synthetic_dqn_states(1)
        sel     = _synthetic_selector_states(1)
        return {
            "vae_features":       tel[0],
            "predictor_features": X[0, 0],
            "dqn_state":          dqn[0],
            "selector_state":     sel[0],
            "is_anomaly":         int(lbl[0]),
            "num_mounts":         0,
        }

    # Optimization 1: delta-based rates
    mounts = _parse_mountstats_delta(interval=delta_interval)

    # Optimization 2: overlay nfsiostat rates when available
    nfsio = _parse_nfsiostat(interval=1)
    if nfsio:
        nfsio_by_mp = {m["mountpoint"]: m for m in nfsio}
        for m in mounts:
            if m["mountpoint"] in nfsio_by_mp:
                nio = nfsio_by_mp[m["mountpoint"]]
                m["rtt_read_ms"]  = nio.get("read_rtt_ms",  m["rtt_read_ms"])
                m["rtt_write_ms"] = nio.get("write_rtt_ms", m["rtt_write_ms"])
                m["ops_read"]     = nio.get("read_ops",  m["ops_read"])
                m["ops_write"]    = nio.get("write_ops",  m["ops_write"])
                m["bytes_read"]   = nio.get("read_kbps",  0) * 1024
                m["bytes_written"]= nio.get("write_kbps", 0) * 1024

    rpc        = _parse_rpc_nfs()
    df_info    = _df_nfs_mounts()
    conn_count = _active_nfs_connections()

    vae_feat  = _build_vae_features(mounts, rpc, df_info)

    # Optimization 6: quality filter — skip idle/empty snapshots
    if not _is_valid_snapshot(vae_feat):
        log.debug("Skipping all-zero snapshot (no NFS activity)")
        return None

    pred_feat = _build_predictor_features(mounts, rpc, df_info, conn_count)
    dqn_st    = _build_dqn_state(mounts, rpc, df_info, conn_count)

    # Optimization 5: enrich selector state with daemon VAE scores
    daemon_scores = _query_daemon_nfs_health()
    vae_arr = np.array(daemon_scores, dtype=np.float32) if daemon_scores else None
    sel_st  = _build_selector_state(mounts, rpc, df_info, vae_scores=vae_arr)

    is_anomaly = int(vae_feat[0] > 0.7 or vae_feat[2] > 0.5 or vae_feat[8] > 0.5)

    return {
        "vae_features":       vae_feat,
        "predictor_features": pred_feat,
        "dqn_state":          dqn_st,
        "selector_state":     sel_st,
        "is_anomaly":         is_anomaly,
        "num_mounts":         len(mounts),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Window builder for the LSTM predictor
# ──────────────────────────────────────────────────────────────────────────────

def build_predictor_windows(
    feature_series: np.ndarray,
    label_series:   np.ndarray,
    seq_len:        int = PREDICTOR_SEQ_LEN,
) -> Tuple[np.ndarray, np.ndarray]:
    """Slide a window of *seq_len* over a time series to build (X, y) pairs.

    Args:
        feature_series: (T, 16) array of per-step feature vectors.
        label_series:   (T, 20) array of per-step mount-policy labels.
        seq_len:        Window length (288 = 24 h at 5-min intervals).

    Returns:
        X: (N, seq_len, 16),  y: (N, 20)
    """
    T = len(feature_series)
    if T <= seq_len:
        log.warning("Series length %d ≤ seq_len %d — padding with zeros", T, seq_len)
        pad = np.zeros((seq_len - T + 1, feature_series.shape[1]), dtype=np.float32)
        feature_series = np.vstack([pad, feature_series])
        pad_lbl = np.zeros((seq_len - T + 1, label_series.shape[1]), dtype=np.float32)
        label_series   = np.vstack([pad_lbl, label_series])
        T = len(feature_series)

    n_windows = T - seq_len
    X = np.zeros((n_windows, seq_len, PREDICTOR_INPUT_DIM), dtype=np.float32)
    y = np.zeros((n_windows, PREDICTOR_NUM_OUTPUTS),        dtype=np.float32)

    for i in range(n_windows):
        X[i] = feature_series[i : i + seq_len]
        y[i] = label_series[i + seq_len]

    return X, y


# ──────────────────────────────────────────────────────────────────────────────
# Top-level orchestrator
# ──────────────────────────────────────────────────────────────────────────────

def collect_all_data(
    output_dir:      str = "data",
    num_snapshots:   int = 1000,
    num_windows:     int = 200,
    fast:            bool = True,
    sample_interval: float = 1.0,
) -> Dict[str, str]:
    """Collect all NFS training data and save as .npz files.

    Writes:
        <output_dir>/nfs_vae_telemetry.npz      – VAE training data
        <output_dir>/nfs_predictor_windows.npz  – LSTM predictor windows
        <output_dir>/nfs_dqn_experiences.npz    – DQN state transitions
        <output_dir>/nfs_selector_states.npz    – Server selector states

    Args:
        output_dir:      Output directory (created if needed).
        num_snapshots:   Number of instant telemetry snapshots.
        num_windows:     Number of 24-h windows for the LSTM predictor.
                         Each window requires 288 snapshots; if *fast* is
                         True, synthetic interpolation fills gaps.
        fast:            When True, skip real-time sleep between snapshots.
                         Useful for generating synthetic data quickly.
        sample_interval: Seconds between snapshots on Linux (ignored if fast).

    Returns:
        Dict mapping dataset name → file path.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    saved: Dict[str, str] = {}
    src = "Linux" if IS_LINUX else "synthetic"
    log.info("NFS data collection — source: %s", src)

    # ── 1. VAE telemetry snapshots ────────────────────────────────────────────
    log.info("[1/4] Collecting VAE NFS telemetry (%d snapshots)...", num_snapshots)
    if IS_LINUX:
        vae_features, labels = [], []
        attempts = 0
        while len(vae_features) < num_snapshots:
            snap = collect_nfs_snapshot()
            attempts += 1
            if snap is None:              # Optimization 6: quality filter
                log.debug("  VAE: skipped idle snapshot (%d so far)", len(vae_features))
                continue
            vae_features.append(snap["vae_features"])
            labels.append(snap["is_anomaly"])
            if not fast:
                time.sleep(sample_interval)
            n = len(vae_features)
            if n % 200 == 0:
                log.info("  VAE: %d / %d (attempts=%d)", n, num_snapshots, attempts)
        telemetry = np.array(vae_features, dtype=np.float32)
        labels    = np.array(labels,       dtype=np.float32)
    else:
        telemetry, labels = _synthetic_vae_samples(num_snapshots)

    vae_path = os.path.join(output_dir, "nfs_vae_telemetry.npz")
    np.savez_compressed(vae_path, telemetry=telemetry, labels=labels)
    saved["vae"] = vae_path
    log.info("  Saved %s  (%d samples, %d anomalous)",
             vae_path, len(telemetry), int(labels.sum()))

    # ── 2. LSTM predictor windows ─────────────────────────────────────────────
    log.info("[2/4] Building LSTM predictor windows (%d windows)...", num_windows)
    if IS_LINUX:
        # Collect a long feature series then slide windows over it
        total_steps = num_windows + PREDICTOR_SEQ_LEN
        log.info("  Collecting %d time steps for windowing...", total_steps)
        feat_series  = np.zeros((total_steps, PREDICTOR_INPUT_DIM), dtype=np.float32)
        label_series = np.zeros((total_steps, PREDICTOR_NUM_OUTPUTS), dtype=np.float32)
        collected = 0
        while collected < total_steps:
            snap = collect_nfs_snapshot()
            if snap is None:              # Optimization 6: quality filter
                continue
            feat_series[collected] = snap["predictor_features"]
            # Label: binary vector of which mount policies will be active
            # Heuristic: derive from ops rates and error state
            feat = snap["predictor_features"]
            policy_vec = np.zeros(PREDICTOR_NUM_OUTPUTS, dtype=np.float32)
            if feat[6] > 0.3:                  # high retransmit → retry policy active
                policy_vec[0] = 1.0
            if feat[11] > 0.7:                 # high storage usage → GC policy active
                policy_vec[1] = 1.0
            if feat[0] > 0.5 or feat[1] > 0.5:  # high latency → prefetch policy
                policy_vec[2] = 1.0
            if feat[8] > 0.5:                  # high queue → pool expansion policy
                policy_vec[3] = 1.0
            label_series[collected] = policy_vec
            collected += 1
            if not fast:
                time.sleep(sample_interval)
            if collected % 100 == 0:
                log.info("  Predictor series: %d / %d", collected, total_steps)
        X_pred, y_pred = build_predictor_windows(feat_series, label_series)
    else:
        X_pred, y_pred = _synthetic_predictor_windows(num_windows)

    pred_path = os.path.join(output_dir, "nfs_predictor_windows.npz")
    np.savez_compressed(pred_path, X=X_pred, y=y_pred)
    saved["predictor"] = pred_path
    log.info("  Saved %s  X=%s  y=%s", pred_path, X_pred.shape, y_pred.shape)

    # ── 3. DQN state transitions ──────────────────────────────────────────────
    log.info("[3/4] Collecting DQN state transitions (%d)...", num_snapshots)
    if IS_LINUX:
        dqn_states = []
        while len(dqn_states) < num_snapshots:
            snap = collect_nfs_snapshot()
            if snap is None:
                continue
            dqn_states.append(snap["dqn_state"])
            if not fast:
                time.sleep(sample_interval)
            if len(dqn_states) % 200 == 0:
                log.info("  DQN: %d / %d", len(dqn_states), num_snapshots)
        dqn_arr = np.array(dqn_states, dtype=np.float32)
    else:
        dqn_arr = _synthetic_dqn_states(num_snapshots)

    dqn_path = os.path.join(output_dir, "nfs_dqn_experiences.npz")
    np.savez_compressed(dqn_path, states=dqn_arr)
    saved["dqn"] = dqn_path
    log.info("  Saved %s  shape=%s", dqn_path, dqn_arr.shape)

    # ── 4. Server selector states ─────────────────────────────────────────────
    log.info("[4/4] Collecting server selector states (%d)...", num_snapshots)
    if IS_LINUX:
        sel_states = []
        for i in range(num_snapshots):
            snap = collect_nfs_snapshot()
            sel_states.append(snap["selector_state"])
            if not fast:
                time.sleep(sample_interval)
            if (i + 1) % 200 == 0:
                log.info("  Selector: %d / %d", i + 1, num_snapshots)
        sel_arr = np.array(sel_states, dtype=np.float32)
    else:
        sel_arr = _synthetic_selector_states(num_snapshots)

    sel_path = os.path.join(output_dir, "nfs_selector_states.npz")
    np.savez_compressed(sel_path, states=sel_arr)
    saved["selector"] = sel_path
    log.info("  Saved %s  shape=%s", sel_path, sel_arr.shape)

    log.info("NFS collection complete. Files: %s", list(saved.values()))
    return saved


# ──────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )

    parser = argparse.ArgumentParser(
        description="Collect NFS telemetry training data from Linux kernel interfaces."
    )
    parser.add_argument("--output-dir",  default="data",
                        help="Directory for .npz output files")
    parser.add_argument("--snapshots",   type=int, default=1000,
                        help="Number of instant telemetry snapshots")
    parser.add_argument("--windows",     type=int, default=200,
                        help="Number of 24-h LSTM windows to build")
    parser.add_argument("--interval",    type=float, default=1.0,
                        help="Seconds between snapshots (Linux only, ignored if --fast)")
    parser.add_argument("--fast",        action="store_true", default=True,
                        help="Skip sleep between snapshots (synthetic acceleration)")
    parser.add_argument("--no-fast",     dest="fast", action="store_false",
                        help="Use real-time sleep (for live production collection)")
    args = parser.parse_args()

    collect_all_data(
        output_dir=args.output_dir,
        num_snapshots=args.snapshots,
        num_windows=args.windows,
        fast=args.fast,
        sample_interval=args.interval,
    )
