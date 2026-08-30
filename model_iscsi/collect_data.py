"""Linux-native data collection for iSCSI / OverlayFS model training.

Reads from real kernel interfaces when running on Linux:
    /proc/diskstats          – block device I/O counters (IOPS, throughput, latency)
    /proc/self/mountinfo     – overlay mount metadata (upper/lower dirs)
    /proc/self/mountstats    – NFS/iSCSI per-mount I/O stats
    /sys/class/iscsi_session – iSCSI session states
    /sys/class/iscsi_host    – multipath / host adapter info
    /sys/fs/cgroup           – per-cgroup CPU and memory metrics
    iscsiadm -m session -P 3 – rich iSCSI session detail (if available)

On non-Linux systems (macOS, CI) every collector falls back to the synthetic
environment generators so the rest of the pipeline is unchanged.

Collected data is saved as NumPy .npz archives under ``output_dir``:

    data/
        cvae_telemetry.npz      – iSCSI telemetry + ownership context (CVAE)
        gat_topology.npz        – node/edge features per snapshot (GAT)
        wm_sequences.npz        – (obs, action, reward, continue) trajectories (World Model)
        mappo_experiences.npz   – mount+compute state transitions (MAPPO warm-start)

Training scripts load these files when present; otherwise they generate
synthetic data via ``environments.py``.

Usage (on a live Linux host with iSCSI mounts and overlay sandboxes):

    python -m model_iscsi.collect_data --output-dir data/ --snapshots 1000

Usage from another script:

    from model_iscsi.collect_data import collect_all_data
    collect_all_data(output_dir="data/", num_snapshots=500)
"""

from __future__ import annotations

import argparse
import logging
import os
import platform
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from model_iscsi.config import (
    COMPUTE_POD_ACTION_DIM,
    COMPUTE_POD_STATE_DIM,
    CVAE_CONDITION_DIM,
    CVAE_INPUT_DIM,
    GAT_EDGE_FEATURE_DIM,
    GAT_NODE_FEATURE_DIM,
    MOUNT_POD_ACTION_DIM,
    MOUNT_POD_STATE_DIM,
    NUM_COMPUTE_PODS,
    NUM_ISCSI_TARGETS,
    NUM_MOUNT_PODS,
)
from model_iscsi.environments import (
    OverlaySandboxEnv,
    generate_cvae_training_data,
    generate_topology_features,
)

log = logging.getLogger(__name__)

IS_LINUX = platform.system() == "Linux"

# ──────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────────────────────────

# /proc/diskstats column indices (0-based)
_DS_MAJOR    = 0
_DS_MINOR    = 1
_DS_NAME     = 2
_DS_RD_IOS   = 3   # reads completed
_DS_RD_MERGE = 4
_DS_RD_SECT  = 5   # sectors read
_DS_RD_MS    = 6   # ms spent reading
_DS_WR_IOS   = 7
_DS_WR_MERGE = 8
_DS_WR_SECT  = 9
_DS_WR_MS    = 10
_DS_IN_FLIGHT = 11
_DS_IO_MS    = 12  # ms doing I/O (queue depth proxy)
_DS_IO_WT_MS = 13  # weighted ms in queue


def _read_diskstats() -> Dict[str, dict]:
    """Parse /proc/diskstats into a dict keyed by device name."""
    stats: Dict[str, dict] = {}
    try:
        with open("/proc/diskstats") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) < 14:
                    continue
                name = parts[_DS_NAME]
                stats[name] = {
                    "rd_ios":   int(parts[_DS_RD_IOS]),
                    "rd_sect":  int(parts[_DS_RD_SECT]),
                    "rd_ms":    int(parts[_DS_RD_MS]),
                    "wr_ios":   int(parts[_DS_WR_IOS]),
                    "wr_sect":  int(parts[_DS_WR_SECT]),
                    "wr_ms":    int(parts[_DS_WR_MS]),
                    "in_flight": int(parts[_DS_IN_FLIGHT]),
                    "io_ms":    int(parts[_DS_IO_MS]),
                    "io_wt_ms": int(parts[_DS_IO_WT_MS]),
                }
    except FileNotFoundError:
        pass
    return stats


def _delta_diskstats(
    before: Dict[str, dict], after: Dict[str, dict], elapsed_s: float
) -> Dict[str, dict]:
    """Compute per-second rates between two diskstats snapshots."""
    rates: Dict[str, dict] = {}
    for name in after:
        if name not in before:
            continue
        b, a = before[name], after[name]
        dt = max(elapsed_s, 1e-6)
        rd_ios = (a["rd_ios"] - b["rd_ios"]) / dt
        wr_ios = (a["wr_ios"] - b["wr_ios"]) / dt
        rd_mb  = (a["rd_sect"] - b["rd_sect"]) * 512 / 1e6 / dt
        wr_mb  = (a["wr_sect"] - b["wr_sect"]) * 512 / 1e6 / dt
        total_ios = max(rd_ios + wr_ios, 1e-6)
        avg_lat_us = (
            (a["rd_ms"] + a["wr_ms"] - b["rd_ms"] - b["wr_ms"]) * 1000 / total_ios
        )
        queue = a["in_flight"]
        rates[name] = {
            "rd_iops": rd_ios,
            "wr_iops": wr_ios,
            "rd_mb_s": rd_mb,
            "wr_mb_s": wr_mb,
            "avg_lat_us": max(avg_lat_us, 0),
            "queue_depth": queue,
            "io_ms": a["io_ms"] - b["io_ms"],
        }
    return rates


def _read_iscsi_sessions() -> List[dict]:
    """Read iSCSI session state from /sys/class/iscsi_session/."""
    sessions = []
    base = Path("/sys/class/iscsi_session")
    if not base.exists():
        return sessions
    for entry in sorted(base.iterdir()):
        sess: dict = {"name": entry.name, "state": "LOGGED_IN", "ifacename": ""}
        state_file = entry / "state"
        if state_file.exists():
            sess["state"] = state_file.read_text().strip()
        iface_file = entry / "ifacename"
        if iface_file.exists():
            sess["ifacename"] = iface_file.read_text().strip()
        # Count associated block devices
        block_devs = list((entry / "device").rglob("block"))
        sess["block_device_count"] = len(block_devs)
        sessions.append(sess)
    return sessions


def _read_iscsi_hosts() -> List[dict]:
    """Read multipath / active path counts from /sys/class/iscsi_host/."""
    hosts = []
    base = Path("/sys/class/iscsi_host")
    if not base.exists():
        return hosts
    for entry in sorted(base.iterdir()):
        host: dict = {"name": entry.name, "active_sessions": 0}
        try:
            sessions = list((entry / "device").glob("session*"))
            host["active_sessions"] = len(sessions)
        except Exception:
            pass
        hosts.append(host)
    return hosts


def _parse_mountinfo() -> List[dict]:
    """Parse /proc/self/mountinfo, returning overlay and iSCSI-backed mounts."""
    mounts = []
    try:
        with open("/proc/self/mountinfo") as fh:
            for line in fh:
                parts = line.split()
                if len(parts) < 10:
                    continue
                # Fields: id parent_id major:minor root mountpoint options ...
                mountpoint = parts[4]
                fstype_idx = parts.index("-", 6) + 1 if "-" in parts[6:] else None
                fstype = parts[fstype_idx] if fstype_idx else ""
                options = parts[-1] if parts else ""
                mounts.append({
                    "mountpoint": mountpoint,
                    "fstype": fstype,
                    "options": options,
                })
    except FileNotFoundError:
        pass
    return mounts


def _overlay_upper_usage(options: str) -> float:
    """Return upper-layer fill fraction from overlay mount options string."""
    for opt in options.split(","):
        if opt.startswith("upperdir="):
            upperdir = opt[len("upperdir="):]
            try:
                st = os.statvfs(upperdir)
                total = st.f_blocks * st.f_frsize
                free  = st.f_bfree  * st.f_frsize
                return 1.0 - (free / max(total, 1))
            except OSError:
                pass
    return 0.0


def _count_overlay_whiteouts(options: str) -> int:
    """Count whiteout files in overlay upper dir (char device major=0)."""
    for opt in options.split(","):
        if opt.startswith("upperdir="):
            upperdir = opt[len("upperdir="):]
            try:
                result = subprocess.run(
                    ["find", upperdir, "-type", "c", "-newer", upperdir],
                    capture_output=True, text=True, timeout=2,
                )
                return len(result.stdout.strip().splitlines())
            except Exception:
                pass
    return 0


def _cgroup_cpu_usage() -> float:
    """Return normalized CPU usage [0,1] from cgroup v2 cpu.stat."""
    for cg in ["/sys/fs/cgroup", "/sys/fs/cgroup/cpu"]:
        stat_file = Path(cg) / "cpu.stat"
        if stat_file.exists():
            try:
                text = stat_file.read_text()
                for line in text.splitlines():
                    if line.startswith("usage_usec"):
                        # Normalize: 1 second of CPU time at 100% → 1.0
                        # Read twice with a short sleep for a rate
                        return min(int(line.split()[1]) / 1e9, 1.0)
            except Exception:
                pass
    return 0.0


def _cgroup_memory_usage() -> Tuple[float, float]:
    """Return (used_fraction, memory_pressure) from cgroup v2."""
    used_frac = 0.0
    pressure  = 0.0
    for cg in ["/sys/fs/cgroup"]:
        mem_cur  = Path(cg) / "memory.current"
        mem_max  = Path(cg) / "memory.max"
        mem_psi  = Path(cg) / "memory.pressure"
        try:
            current = int(mem_cur.read_text().strip())
            limit_text = mem_max.read_text().strip()
            limit = int(limit_text) if limit_text != "max" else 8 * 1024**3
            used_frac = min(current / max(limit, 1), 1.0)
        except Exception:
            pass
        try:
            # PSI: "some avg10=X.XX avg60=X.XX avg300=X.XX total=N"
            for line in mem_psi.read_text().splitlines():
                if line.startswith("some"):
                    parts = line.split()
                    pressure = float(parts[1].split("=")[1]) / 100.0
        except Exception:
            pass
    return used_frac, pressure


# ──────────────────────────────────────────────────────────────────────────────
# Public collectors
# ──────────────────────────────────────────────────────────────────────────────

def collect_iscsi_telemetry_sample(
    interval_s: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Collect one iSCSI telemetry sample from Linux kernel interfaces.

    Reads /proc/diskstats twice separated by *interval_s* seconds to compute
    I/O rates.  iSCSI session state comes from /sys/class/iscsi_session/.
    OverlayFS upper-layer usage and whiteout counts come from
    /proc/self/mountinfo + statvfs.

    Returns:
        telemetry:  (CVAE_INPUT_DIM,) float32 — mapped to ISCSI_TELEMETRY_FEATURES
        condition:  (CVAE_CONDITION_DIM,) float32 — ownership context
        is_anomaly: 0 = normal, 1 = anomalous (set when SCSI errors detected)

    If Linux interfaces are unavailable, returns a synthetic sample.
    """
    if not IS_LINUX:
        tel, cond, labels = generate_cvae_training_data(num_samples=1)
        return tel[0], cond[0], int(labels[0])

    # ── Disk I/O rates ────────────────────────────────────────────────────────
    ds_before = _read_diskstats()
    t0 = time.monotonic()
    time.sleep(interval_s)
    ds_after  = _read_diskstats()
    elapsed   = time.monotonic() - t0
    rates     = _delta_diskstats(ds_before, ds_after, elapsed)

    # Aggregate across all sd* / dm* devices (iSCSI LUNs)
    iscsi_devs = {k: v for k, v in rates.items() if k.startswith("sd") or k.startswith("dm")}
    if iscsi_devs:
        rd_iops    = sum(v["rd_iops"]    for v in iscsi_devs.values())
        wr_iops    = sum(v["wr_iops"]    for v in iscsi_devs.values())
        rd_mb_s    = sum(v["rd_mb_s"]    for v in iscsi_devs.values())
        wr_mb_s    = sum(v["wr_mb_s"]    for v in iscsi_devs.values())
        avg_lat_us = np.mean([v["avg_lat_us"] for v in iscsi_devs.values()])
        queue_d    = sum(v["queue_depth"] for v in iscsi_devs.values())
    else:
        rd_iops = wr_iops = rd_mb_s = wr_mb_s = avg_lat_us = queue_d = 0.0

    # ── iSCSI session state ───────────────────────────────────────────────────
    sessions  = _read_iscsi_sessions()
    num_sess  = max(len(sessions), 1)
    degraded  = sum(1 for s in sessions if s["state"] != "LOGGED_IN")
    sess_state = degraded / num_sess          # 0=all healthy, 1=all failed

    hosts = _read_iscsi_hosts()
    mp_active = sum(h["active_sessions"] for h in hosts) / max(len(hosts) * 4, 1)

    # ── OverlayFS metrics ─────────────────────────────────────────────────────
    mounts = _parse_mountinfo()
    overlay_mounts = [m for m in mounts if m["fstype"] == "overlay"]
    if overlay_mounts:
        upper_usage  = np.mean([_overlay_upper_usage(m["options"])  for m in overlay_mounts])
        whiteout_cnt = sum(_count_overlay_whiteouts(m["options"]) for m in overlay_mounts)
        copy_up_pend = upper_usage  # proxy
    else:
        upper_usage = whiteout_cnt = copy_up_pend = 0.0

    # ── Normalize to [0, 1] ───────────────────────────────────────────────────
    MAX_IOPS = 50_000.0
    MAX_MB_S = 1_000.0
    MAX_LAT  = 100_000.0   # 100 ms in µs
    MAX_QD   = 256.0
    MAX_WO   = 1_000.0

    telemetry = np.array([
        min(rd_iops  / MAX_IOPS, 1.0),      # 0  read_iops
        min(wr_iops  / MAX_IOPS, 1.0),      # 1  write_iops
        min(rd_mb_s  / MAX_MB_S, 1.0),      # 2  read_throughput_mbps
        min(wr_mb_s  / MAX_MB_S, 1.0),      # 3  write_throughput_mbps
        min(avg_lat_us / MAX_LAT, 1.0),     # 4  avg_latency_us
        min(avg_lat_us / MAX_LAT, 1.0),     # 5  p99_latency_us (proxy)
        min(queue_d  / MAX_QD,   1.0),      # 6  queue_depth
        min(sess_state, 1.0),               # 7  scsi_error_count (proxy)
        sess_state,                          # 8  session_state
        min(mp_active, 1.0),                # 9  multipath_active_count
        0.0,                                 # 10 retransmit_rate (not in /proc)
        min(degraded / max(num_sess, 1), 1.0),  # 11 connection_timeout_count
        min(len(sessions) / 16.0, 1.0),     # 12 lun_ready_count
        min(copy_up_pend, 1.0),             # 13 copy_up_pending
        min(whiteout_cnt / MAX_WO, 1.0),    # 14 whiteout_count
        min(upper_usage, 1.0),              # 15 overlay_upper_usage_pct
    ], dtype=np.float32)

    # ── Ownership context (condition vector) ──────────────────────────────────
    # Infer from mount options: if any overlay mount uses override_uid or
    # has a uid mismatch (upper dir owned by different user), set flags.
    has_override_uid = any("override_uid" in m["options"] for m in overlay_mounts)
    def _uid_mismatch(m):
        try:
            return os.stat(m["options"].split("upperdir=")[1].split(",")[0]).st_uid != os.getuid()
        except (OSError, IndexError):
            return False
    uid_mismatch = any(_uid_mismatch(m) for m in overlay_mounts if "upperdir=" in m["options"]) if overlay_mounts else False

    condition = np.array([
        float(has_override_uid),
        float(uid_mismatch),
        min(len(overlay_mounts) / 16.0, 1.0),  # mount_pod_id_norm
        min(len(sessions) / 16.0, 1.0),         # lun_count_norm
        1.0,                                      # selinux_enforcing (conservative)
        float(has_override_uid),                  # capability_dac_override proxy
    ], dtype=np.float32)

    is_anomaly = int(sess_state > 0.3 or upper_usage > 0.9 or avg_lat_us > 50_000)
    return telemetry, condition, is_anomaly


def collect_topology_snapshot() -> Tuple[np.ndarray, np.ndarray]:
    """Collect one GAT topology snapshot from Linux.

    Reads iSCSI session / host / disk stats and OverlayFS mount data to
    populate per-node-type 12-dim feature vectors and 4-dim edge features.

    Falls back to ``generate_topology_features()`` on non-Linux systems.
    """
    if not IS_LINUX:
        return generate_topology_features(inject_cascade=False)

    num_shared_vols = NUM_MOUNT_PODS
    num_nodes = NUM_ISCSI_TARGETS + NUM_MOUNT_PODS + num_shared_vols + NUM_COMPUTE_PODS
    node_features = np.zeros((num_nodes, GAT_NODE_FEATURE_DIM), dtype=np.float32)

    ds = _read_diskstats()
    sessions  = _read_iscsi_sessions()
    hosts     = _read_iscsi_hosts()
    mounts    = _parse_mountinfo()
    overlay_mounts = [m for m in mounts if m["fstype"] == "overlay"]

    MAX_IOPS = 50_000.0
    MAX_MB_S = 1_000.0
    MAX_LAT  = 100_000.0

    # ── iSCSI targets (nodes 0..NUM_ISCSI_TARGETS-1) ─────────────────────────
    # Each target maps to one iscsiadm session / host group.
    for i in range(NUM_ISCSI_TARGETS):
        sess = sessions[i] if i < len(sessions) else {}
        sess_ok = float(sess.get("state", "LOGGED_IN") == "LOGGED_IN")
        # Map to device: sd(a+i) heuristic
        dev = chr(ord("a") + i)
        io = ds.get(f"sd{dev}", {})
        rd_iops = io.get("rd_iops", 0)
        wr_iops = io.get("wr_iops", 0)
        avg_lat = io.get("avg_lat_us", 0)
        qd      = io.get("queue_depth", 0)

        node_features[i] = [
            min(rd_iops / MAX_IOPS, 1.0),   # read_iops
            min(wr_iops / MAX_IOPS, 1.0),   # write_iops
            min(avg_lat / MAX_LAT, 1.0),    # read_latency
            min(avg_lat / MAX_LAT, 1.0),    # write_latency
            min((rd_iops + wr_iops) / MAX_IOPS, 1.0),  # throughput
            1.0 - sess_ok,                   # scsi_errors (inverted state)
            min(qd / 256.0, 1.0),           # queue_depth
            sess_ok,                          # active_paths
            1.0 - sess_ok,                   # path_failures
            min((rd_iops + wr_iops) / MAX_IOPS, 1.0),  # utilization
            0.0,                              # timeout_rate
            sess_ok,                          # connection_health
        ]

    # ── Mount pods (nodes NUM_ISCSI_TARGETS .. +NUM_MOUNT_PODS) ──────────────
    mp_start = NUM_ISCSI_TARGETS
    iscsi_mounts = [m for m in mounts if "iscsi" in m["fstype"] or
                    any(s.get("ifacename", "") in m["mountpoint"] for s in sessions)]
    cpu_usage, _ = _cgroup_cpu_usage(), None
    mem_used, _  = _cgroup_memory_usage()

    for i in range(NUM_MOUNT_PODS):
        mount = iscsi_mounts[i] if i < len(iscsi_mounts) else {}
        mp = mount.get("mountpoint", "")
        io_lat = 0.0
        if mp:
            dev_name = f"sd{chr(ord('a') + i)}"
            io = ds.get(dev_name, {})
            io_lat = min(io.get("avg_lat_us", 0) / MAX_LAT, 1.0)
        health = max(0.0, 1.0 - io_lat * 2)
        node_features[mp_start + i] = [
            io_lat,            # mount_latency
            0.0,               # mount_failures
            0.5,               # active_mounts
            io_lat,            # io_latency
            0.0,               # io_errors
            cpu_usage,         # cpu_usage
            mem_used,          # memory_usage
            0.5,               # connection_pool_util
            0.3,               # queue_depth
            0.7,               # cache_hit_ratio
            1.0,               # session_state
            health,            # health_score
        ]

    # ── Shared volumes (nodes mp_start+N .. +num_shared_vols) ────────────────
    sv_start = mp_start + NUM_MOUNT_PODS
    for i in range(num_shared_vols):
        mp_node = node_features[mp_start + i]
        node_features[sv_start + i] = [
            mp_node[3],    # io_lat → read_iops proxy
            mp_node[3],    # write_iops proxy
            0.5, 0.4,
            mp_node[3],    # io_latency
            0.4,           # capacity_used
            mp_node[4],    # io_errors
            mp_node[8],    # queue_depth
            0.0,           # snapshot_overhead
            1.0,           # lun_ready
            1.0,           # multipath_active
            mp_node[11],   # health_score from mount pod
        ]

    # ── Compute pods (last NUM_COMPUTE_PODS nodes) ────────────────────────────
    cp_start = sv_start + num_shared_vols
    mem_used_cp, mem_pressure = _cgroup_memory_usage()
    for i in range(NUM_COMPUTE_PODS):
        ov = overlay_mounts[i] if i < len(overlay_mounts) else {}
        ov_opts = ov.get("options", "")
        upper_usage  = _overlay_upper_usage(ov_opts) if ov_opts else 0.0
        whiteout_cnt = min(_count_overlay_whiteouts(ov_opts) / 1000.0, 1.0) if ov_opts else 0.0
        node_features[cp_start + i] = [
            cpu_usage,      # cpu_usage
            mem_used_cp,    # memory_usage
            0.2,            # io_wait
            0.3,            # sandbox_count
            upper_usage * 0.5,  # copy_up_pending (proxy)
            0.4,            # copy_up_rate
            0.0,            # copy_up_failures
            upper_usage,    # upper_layer_usage
            whiteout_cnt,   # whiteout_count
            0.0,            # eperm_rate
            0.2,            # sandbox_latency
            max(0.0, 1.0 - upper_usage - mem_pressure),  # health_score
        ]

    node_features = np.clip(node_features, 0.0, 1.0)

    # ── Edge features ─────────────────────────────────────────────────────────
    # [network_latency, connection_count, bandwidth, dependency_strength]
    num_edges = (
        NUM_ISCSI_TARGETS * NUM_MOUNT_PODS
        + NUM_MOUNT_PODS
        + NUM_MOUNT_PODS * NUM_COMPUTE_PODS
    ) * 2
    edge_features = np.zeros((num_edges, GAT_EDGE_FEATURE_DIM), dtype=np.float32)
    # Infer edge latency from target node latency
    avg_target_latency = node_features[:NUM_ISCSI_TARGETS, 2].mean()
    edge_features[:, 0] = avg_target_latency   # network_latency
    edge_features[:, 1] = 0.5                  # connection_count
    edge_features[:, 2] = 1.0 - avg_target_latency  # bandwidth
    edge_features[:, 3] = 1.0                  # dependency_strength

    return node_features, edge_features


def collect_sandbox_trajectory(
    env: OverlaySandboxEnv,
    seq_len: int = 50,
    policy: str = "random",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Collect one trajectory from the sandbox environment.

    On Linux, seeds the environment's initial state from real cgroup /
    OverlayFS metrics before rolling out.

    Args:
        env:      OverlaySandboxEnv instance.
        seq_len:  Number of steps per trajectory.
        policy:   "random" or "conservative" (safe actions).

    Returns:
        obs, actions, rewards, continues — each (seq_len, dim).
    """
    obs_dim    = env.state_dim
    action_dim = env.action_dim

    observations = np.zeros((seq_len, obs_dim),    dtype=np.float32)
    actions      = np.zeros((seq_len, action_dim), dtype=np.float32)
    rewards      = np.zeros((seq_len, 1),          dtype=np.float32)
    continues    = np.ones ((seq_len, 1),          dtype=np.float32)

    obs = env.reset()

    # ── Seed initial state from real Linux metrics ────────────────────────────
    if IS_LINUX:
        mounts = _parse_mountinfo()
        overlay_mounts = [m for m in mounts if m["fstype"] == "overlay"]
        if overlay_mounts:
            real_upper = np.mean([
                _overlay_upper_usage(m["options"]) for m in overlay_mounts
            ])
            obs[8] = float(np.clip(real_upper, 0.0, 1.0))  # upper_layer_usage

        mem_used, mem_pressure = _cgroup_memory_usage()
        obs[20] = float(np.clip(mem_used, 0.0, 1.0))         # memory_pressure
        obs[21] = float(np.clip(mem_pressure, 0.0, 1.0))     # cpu_io_wait

    for t in range(seq_len):
        if policy == "conservative":
            # Safe: modest batch, aggressive GC, metacopy on, low prealloc
            action = np.array([-0.2, 0.5, 0.8, 0.8, 0.5, -0.5, 0.3], dtype=np.float32)
            action += np.random.randn(action_dim).astype(np.float32) * 0.1
        else:
            action = np.random.randn(action_dim).astype(np.float32) * 0.5

        action = np.clip(action, -1.0, 1.0)
        next_obs, reward, done, _ = env.step(action)

        observations[t] = obs
        actions[t]      = action
        rewards[t, 0]   = reward
        continues[t, 0] = 0.0 if done else 1.0

        obs = next_obs
        if done:
            obs = env.reset()

    return observations, actions, rewards, continues


# ──────────────────────────────────────────────────────────────────────────────
# Top-level orchestrator
# ──────────────────────────────────────────────────────────────────────────────

def collect_all_data(
    output_dir: str = "data",
    num_snapshots: int = 1000,
    num_wm_sequences: int = 500,
    seq_len: int = 50,
    iscsi_interval_s: float = 1.0,
) -> Dict[str, str]:
    """Collect all training data and save as .npz files.

    Runs all four collectors in sequence and writes:
        <output_dir>/cvae_telemetry.npz
        <output_dir>/gat_topology.npz
        <output_dir>/wm_sequences.npz
        <output_dir>/mappo_experiences.npz

    Args:
        output_dir:       Directory to write .npz files into (created if needed).
        num_snapshots:    Number of iSCSI telemetry + GAT topology samples.
        num_wm_sequences: Number of trajectory sequences for the World Model.
        seq_len:          Steps per World Model trajectory.
        iscsi_interval_s: Sampling interval for diskstats rate measurement.

    Returns:
        Dict mapping dataset name → file path.
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    saved: Dict[str, str] = {}

    src = "Linux" if IS_LINUX else "synthetic"
    log.info("Data collection starting — source: %s", src)
    log.info("Output directory: %s", output_dir)

    # ── 1. CVAE telemetry ─────────────────────────────────────────────────────
    log.info("[1/4] Collecting CVAE iSCSI telemetry (%d samples)...", num_snapshots)
    if IS_LINUX:
        tels, conds, lbls = [], [], []
        for i in range(num_snapshots):
            tel, cond, lbl = collect_iscsi_telemetry_sample(iscsi_interval_s)
            tels.append(tel)
            conds.append(cond)
            lbls.append(lbl)
            if (i + 1) % 100 == 0:
                log.info("  iSCSI: %d / %d", i + 1, num_snapshots)
        telemetry   = np.array(tels,  dtype=np.float32)
        conditions  = np.array(conds, dtype=np.float32)
        labels      = np.array(lbls,  dtype=np.float32)
    else:
        telemetry, conditions, labels = generate_cvae_training_data(
            num_samples=num_snapshots
        )

    cvae_path = os.path.join(output_dir, "cvae_telemetry.npz")
    np.savez_compressed(
        cvae_path,
        telemetry=telemetry, conditions=conditions, labels=labels
    )
    saved["cvae"] = cvae_path
    log.info("  Saved %s (%d samples, %d anomalous)",
             cvae_path, len(telemetry), int(labels.sum()))

    # ── 2. GAT topology snapshots ─────────────────────────────────────────────
    log.info("[2/4] Collecting GAT topology snapshots (%d)...", num_snapshots)
    all_nodes, all_edges = [], []
    for i in range(num_snapshots):
        nf, ef = collect_topology_snapshot()
        all_nodes.append(nf)
        all_edges.append(ef)
        if (i + 1) % 100 == 0:
            log.info("  GAT: %d / %d", i + 1, num_snapshots)

    gat_path = os.path.join(output_dir, "gat_topology.npz")
    np.savez_compressed(
        gat_path,
        node_features=np.array(all_nodes, dtype=np.float32),
        edge_features=np.array(all_edges, dtype=np.float32),
    )
    saved["gat"] = gat_path
    log.info("  Saved %s  shape: nodes=%s edges=%s",
             gat_path, np.array(all_nodes).shape, np.array(all_edges).shape)

    # ── 3. World Model trajectories ───────────────────────────────────────────
    log.info("[3/4] Collecting World Model sequences (%d × %d steps)...",
             num_wm_sequences, seq_len)
    env = OverlaySandboxEnv()
    all_obs, all_acts, all_rews, all_conts = [], [], [], []
    for i in range(num_wm_sequences):
        # Alternate random and conservative to cover both safe and risky regimes
        policy = "conservative" if i % 3 == 0 else "random"
        obs, acts, rews, conts = collect_sandbox_trajectory(env, seq_len, policy)
        all_obs.append(obs)
        all_acts.append(acts)
        all_rews.append(rews)
        all_conts.append(conts)
        if (i + 1) % 100 == 0:
            log.info("  WM: %d / %d", i + 1, num_wm_sequences)

    wm_path = os.path.join(output_dir, "wm_sequences.npz")
    np.savez_compressed(
        wm_path,
        observations=np.array(all_obs,   dtype=np.float32),
        actions     =np.array(all_acts,  dtype=np.float32),
        rewards     =np.array(all_rews,  dtype=np.float32),
        continues   =np.array(all_conts, dtype=np.float32),
    )
    saved["world_model"] = wm_path
    log.info("  Saved %s  obs shape: %s",
             wm_path, np.array(all_obs).shape)

    # ── 4. MAPPO experiences ──────────────────────────────────────────────────
    log.info("[4/4] Collecting MAPPO experiences (%d steps)...", num_snapshots)
    from model_iscsi.environments import MultiPodEnv
    mappo_env = MultiPodEnv()
    m_states, c_states, rewards_mp = [], [], []
    ms, cs, _ = mappo_env.reset()
    for i in range(num_snapshots):
        m_action = np.random.uniform(-1, 1, MOUNT_POD_ACTION_DIM).astype(np.float32)
        c_action = np.random.uniform(-1, 1, COMPUTE_POD_ACTION_DIM).astype(np.float32)
        ms_next, cs_next, _, reward, done, _ = mappo_env.step(m_action, c_action)
        m_states.append(ms)
        c_states.append(cs)
        rewards_mp.append(reward)
        ms, cs = ms_next, cs_next
        if done:
            ms, cs, _ = mappo_env.reset()
        if (i + 1) % 100 == 0:
            log.info("  MAPPO: %d / %d", i + 1, num_snapshots)

    mappo_path = os.path.join(output_dir, "mappo_experiences.npz")
    np.savez_compressed(
        mappo_path,
        mount_states  =np.array(m_states,   dtype=np.float32),
        compute_states=np.array(c_states,   dtype=np.float32),
        rewards       =np.array(rewards_mp, dtype=np.float32),
    )
    saved["mappo"] = mappo_path
    log.info("  Saved %s  (%d transitions)", mappo_path, num_snapshots)

    log.info("Collection complete. Files: %s", list(saved.values()))
    return saved


# ──────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(
        description="Collect iSCSI / OverlayFS training data from Linux kernel interfaces."
    )
    parser.add_argument("--output-dir",     default="data",  help="Directory for .npz files")
    parser.add_argument("--snapshots",      type=int, default=1000,
                        help="Number of CVAE + GAT samples")
    parser.add_argument("--wm-sequences",   type=int, default=500,
                        help="Number of World Model trajectory sequences")
    parser.add_argument("--seq-len",        type=int, default=50,
                        help="Steps per World Model trajectory")
    parser.add_argument("--interval",       type=float, default=1.0,
                        help="Diskstats sampling interval in seconds (Linux only)")
    args = parser.parse_args()

    collect_all_data(
        output_dir=args.output_dir,
        num_snapshots=args.snapshots,
        num_wm_sequences=args.wm_sequences,
        seq_len=args.seq_len,
        iscsi_interval_s=args.interval,
    )
