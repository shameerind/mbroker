# OverlayFS `override_creds` Patch

## Overview

This directory contains a modified Linux OverlayFS kernel module with the
`override_creds=uid:gid` mount option. This patch allows overlay mounts to
perform all upper-layer filesystem operations (copy-up, setattr, create,
unlink, etc.) under a specified UID/GID identity rather than the mounter's
credentials.

This solves a critical problem in NFS-backed overlay mounts where the
mounting process (root/daemon) and the accessing user have different
identities, causing `EPERM` failures on copy-up and metadata operations.

## Mount Option

```
mount -t overlay overlay \
  -o lowerdir=<lower>,upperdir=<upper>,workdir=<work>,override_creds=<uid>:<gid> \
  <mountpoint>
```

**Example:**
```bash
mount -t overlay overlay \
  -o lowerdir=ot/lower,upperdir=ot/upper,workdir=ot/work,nfs_export=on,index=on,override_creds=18201:950 \
  /mnt/workspace
```

## How It Works

### 1. Mount Option Parsing (`super.c`)

The `override_creds=uid:gid` option is parsed during mount and stored in
the `ovl_config` structure:

```c
struct ovl_config {
    ...
    bool   has_override_creds;
    kuid_t override_uid;
    kgid_t override_gid;
};
```

The parsed UID/GID are validated via `make_kuid()`/`make_kgid()` against
the current user namespace.

### 2. Credential Override (`super.c`, `util.c`)

During `fill_super()`, when `has_override_creds` is set, the `creator_cred`
(used by `ovl_override_creds()`) is modified:

```c
if (ofs->config.has_override_creds) {
    cred->fsuid = ofs->config.override_uid;
    cred->fsgid = ofs->config.override_gid;
}
```

All internal overlayfs operations wrapped in `ovl_override_creds()` then
execute with these credentials instead of the mounter's identity.

### 3. Permission Bypass (`inode.c`)

With `override_creds` enabled:

- **`setattr_prepare()` pre-check is skipped** — avoids `EPERM` when a
  non-owner caller invokes metadata-preserving operations (e.g., `cp -p`,
  `chmod`, `chown`, timestamp preservation).

- **`EPERM` from `notify_change()` is suppressed** for mode/uid/gid/time
  attribute changes, since the override identity may not match VFS ownership
  expectations.

- **ACL inode-owner checks are bypassed** — `inode_owner_or_capable()` is
  skipped when override is active.

### 4. Copy-Up Identity (`copy_up.c`)

During copy-up, `ovl_override_creds()` is called before issuing
`notify_change()` for mode and uid/gid preservation on the upper dentry.
This ensures the copied-up file retains the original ownership regardless
of who triggered the copy-up.

### 5. Create Guard (`dir.c`)

`ovl_check_override_create_identity()` restricts file/directory creation to
the override UID only:

```c
static int ovl_check_override_create_identity(struct dentry *dentry)
{
    if (!ofs->config.has_override_creds)
        return 0;
    if (uid_eq(current_fsuid(), ofs->config.override_uid))
        return 0;
    return -EPERM;
}
```

This prevents arbitrary users from creating files while still allowing the
designated override identity full access.

## Files Modified

| File | Change |
|------|--------|
| `ovl_entry.h` | Added `has_override_creds`, `override_uid`, `override_gid` to `ovl_config` |
| `super.c` | Option parsing (`OPT_OVERRIDE_CREDS`), credential setup, `show_options()` |
| `util.c` | `ovl_override_creds()` — applies stored creds via `override_creds()` |
| `inode.c` | Skip `setattr_prepare()`, suppress `EPERM` on metadata ops, bypass ACL checks |
| `copy_up.c` | Apply override creds during ownership/mode preservation |
| `dir.c` | `ovl_check_override_create_identity()` — restrict creates to override UID |
| `file.c` | Override creds for file read/write operations on upper layer |
| `namei.c` | Override creds during name lookup in upper layer |
| `readdir.c` | Override creds during directory reads |

## Use Case

In the mbroker daemon (`mrepod`), NFS-backed overlay mounts are created by
root but accessed by build-system UIDs. Without `override_creds`, operations
like `cp -p`, metadata writes, and whiteout creation fail with `EPERM`
because the NFS server enforces ownership checks against the calling
identity.

With `override_creds=<build_uid>:<build_gid>`, all upper-layer VFS
operations appear to come from the build user, satisfying NFS server-side
permission checks while still allowing the daemon to manage mount lifecycle
as root.

## Building

This module is built out-of-tree against the running kernel headers:

```bash
make -C /lib/modules/$(uname -r)/build M=$(pwd) modules
```

## Kernel Compatibility

Based on Linux 5.x overlayfs with `init_user_ns` (pre-idmapped mounts API).
Requires adaptation for kernels ≥ 5.12 that use `struct mnt_idmap *`.
