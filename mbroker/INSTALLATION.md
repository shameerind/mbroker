# mrepo / mrepod Installation Guide

This document explains how to build, package, install, and start **mrepod** (daemon) and **mrepo** (client).

## 1) Components

- `mrepod`: daemon that receives mount requests over a Unix domain socket.
- `mrepo`: CLI client used by users/scripts.
- Config file: `/etc/mrepod/mrepod.conf` (simple key=value format).

## 2) Prerequisites

Install required packages (example for Debian/Ubuntu):

```bash
sudo apt-get update
sudo apt-get install -y build-essential libjansson4 libjansson-dev uuid-runtime nfs-kernel-server
```

### Required runtime permissions

`mrepod` performs privileged operations:
- mount/destroy overlay and NFS
- writes `/etc/exports`
- runs `exportfs -ra`

So daemon must run as root (systemd/init scripts already configure this).

## 3) Build from source

From project root:

```bash
cd /b/workspace/overlay/mrepo
make
```

Build output:
- `./mrepod`
- `./mrepo`

Clean build artifacts:

```bash
make clean
```

## 4) Build Debian package

```bash
cd /b/workspace/overlay/mrepo
make install
```

This creates a package like:

- `mrepod_1.0.<YYYYMMDD>_amd64.deb`

## 5) Install package

```bash
cd /b/workspace/overlay/mrepo
sudo dpkg -i mrepod_*.deb
sudo apt-get -f install -y
```

Installed paths:
- Daemon binary: `/usr/sbin/mrepod`
- Client binary: `/usr/bin/mrepo`
- Config file: `/etc/mrepod/mrepod.conf`
- systemd unit: `/etc/systemd/system/mrepod.service`
- init script: `/etc/init.d/mrepod`

## 6) Configure daemon

Edit:

```bash
sudo vi /etc/mrepod/mrepod.conf
```

Config format (key = value, one per line):

```ini
# mrepod daemon configuration
#
# Default overlayroot directory. Upper and work directories for each
# sandbox are created under this path.
overlayroot = /ecloud-tmp/cache
```

Notes:
- Lines starting with `#` are comments.
- The `overlayroot` setting defines where upper/work dirs are stored.
- Clients can override this per-sandbox with `--overlayroot`.

## 7) Start daemon (systemd)

```bash
sudo systemctl daemon-reload
sudo systemctl enable mrepod
sudo systemctl start mrepod
sudo systemctl status mrepod
```

## 8) Start daemon (init.d fallback)

```bash
sudo service mrepod start
sudo service mrepod status
```

## 9) Verify installation

```bash
mrepo version
mrepo help
mrepo list
```

Expected:
- Client connects to daemon socket and returns sandbox list.

## 10) Post-install behavior to know

When mounting a sandbox, daemon also:
1. ensures an `/etc/exports` entry exists for mount path
2. adds line in format:
   `<mountpath> *(rw,sync,no_subtree_check,fsid=<uuid>,crossmnt)`
3. runs `exportfs -ra`

When unmounting a sandbox, daemon:
1. removes corresponding mount-path line from `/etc/exports`
2. runs `exportfs -ra`

When client uses `--chown-owner` with `mrepo create`, daemon:
1. starts a detached one-shot ownership-fix task
2. scopes processing to only the requested sandbox mountpoint
3. does not enable any global ownership monitor loop

## 11) Troubleshooting

### A) Client cannot connect

Error like: `Failed to connect to daemon`

Check:

```bash
sudo systemctl status mrepod
ls -l /run/mrepod/socket
```

### B) Mount fails

Check daemon logs:

```bash
sudo journalctl -u mrepod -n 200 --no-pager
```

Also verify:
- overlayfs support: `cat /proc/filesystems | grep overlay`
- NFS server/path accessibility (if using `host:/path`)

### C) Export refresh fails

Validate command manually:

```bash
sudo /sbin/exportfs -ra
```

Ensure `nfs-kernel-server` tools are installed.

### D) UUID command unavailable

Daemon checks `/bin/uuidgen`.
If not present, it auto-generates a random fsid-like string.

---

For usage and day-to-day operations, see `USER_MANUAL.md`.

---

## 8) ML Data Collection — Linux System Requirements

The `model/collect_data.py` (NFS) and `model_iscsi/collect_data.py` (iSCSI/OverlayFS)
collectors read directly from Linux kernel interfaces.  Install the required
system packages and verify each interface before running training data collection.

### 8.1 NFS model (`model/`)

```bash
# System packages
sudo apt-get install -y \
    nfs-common \
    nfs-kernel-server \
    nfswatch \
    iproute2 \
    procps \
    coreutils

# nfsiostat (part of nfs-utils on some distros)
sudo apt-get install -y nfs-utils 2>/dev/null || \
    sudo apt-get install -y linux-tools-common linux-tools-$(uname -r)

# Verify kernel interfaces
cat /proc/self/mountstats | grep -A5 "^device" | head -20
cat /proc/net/rpc/nfs
grep -c 0801 /proc/net/tcp && echo "NFS TCP connections found"
nfsiostat 1 1 || echo "nfsiostat not installed"
ls -la /run/mrepod/model.sock 2>/dev/null || echo "mbroker daemon not running"
```

### 8.2 iSCSI / OverlayFS model (`model_iscsi/`)

```bash
# System packages
sudo apt-get install -y \
    open-iscsi \
    multipath-tools \
    cgroup-tools \
    libcgroup-dev \
    iproute2 \
    procps \
    util-linux \
    coreutils \
    findutils

# Start iSCSI initiator
sudo systemctl enable --now iscsid
sudo systemctl enable --now multipathd

# Verify iSCSI kernel interfaces
iscsiadm -m session 2>/dev/null || echo "no iSCSI sessions active"
ls /sys/class/iscsi_session/ 2>/dev/null || echo "open-iscsi module not loaded"
cat /proc/diskstats | grep "^[[:space:]]*8 " | head -5      # SCSI block devices (major=8)
grep "^overlay\|overlay " /proc/self/mountinfo | head -5     # overlay mounts

# Verify cgroup v2 (required for CPU/memory metrics)
grep cgroup2 /proc/mounts || echo "cgroup v2 not mounted — see note below"
cat /sys/fs/cgroup/memory.current 2>/dev/null || echo "cgroup v2 unavailable"

# Enable cgroup v2 (requires reboot)
# Add systemd.unified_cgroup_hierarchy=1 to GRUB_CMDLINE_LINUX in /etc/default/grub, then:
#   sudo update-grub && sudo reboot

# Enable PSI (Pressure Stall Information) for memory pressure metric
cat /proc/sys/kernel/sched_psi_enabled 2>/dev/null || echo "PSI not available on this kernel"
echo 1 | sudo tee /proc/sys/kernel/sched_psi_enabled 2>/dev/null

# Verify mbroker iSCSI sidecar socket
ls -la /run/mrepod/iscsi-model.sock 2>/dev/null || echo "iSCSI inference sidecar not running"
```

### 8.3 Collect training data

```bash
# NFS — collect and train
PYTHONPATH=/path/to/mbroker python3 -m model.collect_data \
    --output-dir data/ --snapshots 10000 --windows 500 --no-fast

PYTHONPATH=/path/to/mbroker python3 -m model.train               --data-dir data/
PYTHONPATH=/path/to/mbroker python3 -m model.run_vae             --data-dir data/
PYTHONPATH=/path/to/mbroker python3 -m model.run_dqn             --data-dir data/
PYTHONPATH=/path/to/mbroker python3 -m model.run_server_selector --data-dir data/

# iSCSI/OverlayFS — collect and train
PYTHONPATH=/path/to/mbroker python3 -m model_iscsi.collect_data \
    --output-dir data/ --snapshots 10000 --wm-sequences 2000 --interval 1.0

PYTHONPATH=/path/to/mbroker python3 -m model_iscsi.train_cvae        --data-dir data/
PYTHONPATH=/path/to/mbroker python3 -m model_iscsi.train_gat         --data-dir data/
PYTHONPATH=/path/to/mbroker python3 -m model_iscsi.train_world_model --data-dir data/
PYTHONPATH=/path/to/mbroker python3 -m model_iscsi.train_mappo
```

### 8.4 Kernel interface reference

| Interface | Model(s) | Package / module |
|---|---|---|
| `/proc/self/mountstats` | NFS VAE, Predictor, DQN, Selector | Built-in (`nfs` client) |
| `/proc/net/rpc/nfs` | NFS VAE, Predictor | `nfs` kernel module |
| `/proc/net/tcp` | NFS Selector | Built-in |
| `/proc/diskstats` | iSCSI CVAE, GAT | Built-in |
| `/proc/self/mountinfo` | iSCSI GAT, World Model | Built-in |
| `/sys/class/iscsi_session/` | iSCSI CVAE, GAT | `open-iscsi` (`libiscsi`) |
| `/sys/class/iscsi_host/` | iSCSI GAT | `open-iscsi` |
| `/sys/fs/cgroup/cpu.stat` | iSCSI GAT, World Model | cgroup v2 |
| `/sys/fs/cgroup/memory.{current,max,pressure}` | iSCSI World Model | cgroup v2 + PSI |
| `nfsiostat <N> 1` | NFS (delta RTT/ops) | `nfs-utils` |
| `iscsiadm -m session -P 3` | iSCSI CVAE | `open-iscsi` |
| `find <upperdir> -type c` | iSCSI World Model (whiteouts) | `findutils` |
| `df -T --block-size=1M` | NFS + iSCSI capacity | `coreutils` |
| `/run/mrepod/model.sock` | NFS Selector (live VAE scores) | `mrepod` daemon |
| `/run/mrepod/iscsi-model.sock` | iSCSI CVAE (live scores) | `mrepod` daemon |

