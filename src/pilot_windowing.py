"""
Label-independent connection windowing for NF-BoT-IoT.

Flows are grouped by an observable connection key (source address, destination
address and transport protocol), kept in file order within each group and cut
into non-overlapping windows. The connection key is never a model feature; it
only decides which flows share a window. Train/test partitioning is done over
groups, so no group straddles the boundary.

Also provides the stratified, group-disjoint fold construction and the fixed
held-out group sets shared by every window length.
"""
import numpy as np, pandas as pd

# candidate connection keys, coarse -> fine
KEY_SETS = {
    "src_dst":        ["IPV4_SRC_ADDR", "IPV4_DST_ADDR"],
    "src_dst_proto":  ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "PROTOCOL"],
    "5tuple":         ["IPV4_SRC_ADDR", "L4_SRC_PORT", "IPV4_DST_ADDR",
                       "L4_DST_PORT", "PROTOCOL"],
}


def group_key(df, keys):
    """Stable integer group id from the observable connection fields."""
    present = [k for k in keys if k in df.columns]
    if not present:
        raise KeyError(f"none of {keys} present; columns are {list(df.columns)[:20]}")
    s = df[present[0]].astype(str)
    for k in present[1:]:
        s = s + "|" + df[k].astype(str)
    return s.astype("category").cat.codes.to_numpy(), present


def windows_by_group(gid, y, window, min_flows=None):
    """Non-overlapping windows inside each group, in file order.

    Returns the row indices of each window and the majority label, plus the
    purity of every window (fraction of its flows carrying the winning label).
    No label information is used to decide which rows share a window.
    """
    min_flows = min_flows or window
    idx_out, lab_out, pur_out, grp_out = [], [], [], []
    order = np.argsort(gid, kind="stable")          # keep file order inside a group
    gsorted = gid[order]
    bounds = np.flatnonzero(np.diff(gsorted)) + 1
    for block in np.split(order, bounds):
        if len(block) < min_flows:
            continue
        n = (len(block) // window) * window
        for s in range(0, n, window):
            sel = block[s:s + window]
            lab, cnt = np.unique(y[sel], return_counts=True)
            j = int(np.argmax(cnt))
            idx_out.append(sel)
            lab_out.append(int(lab[j]))
            pur_out.append(cnt[j] / window)
            grp_out.append(int(gid[sel[0]]))
    if not idx_out:
        return (np.empty((0, window), int), np.empty(0, int),
                np.empty(0), np.empty(0, int))
    return (np.stack(idx_out), np.asarray(lab_out),
            np.asarray(pur_out), np.asarray(grp_out))


def diagnose(df, y, class_names, window=32, keys_to_try=None):
    """Stage A. Does connection-grouping yield usable windows at all?"""
    keys_to_try = keys_to_try or list(KEY_SETS)
    rows = []
    for name in keys_to_try:
        try:
            gid, used = group_key(df, KEY_SETS[name])
        except KeyError as e:
            print(f"  {name}: skipped ({e})")
            continue
        sizes = np.bincount(gid)
        widx, wlab, wpur, _ = windows_by_group(gid, y, window)
        covered = widx.size
        rec = {
            "Key": name,
            "Fields": "+".join(f.replace("IPV4_", "").replace("_ADDR", "")
                               .replace("L4_", "") for f in used),
            "Groups": len(sizes),
            "Median group": int(np.median(sizes)),
            "Groups >= W": int((sizes >= window).sum()),
            "Windows": len(wlab),
            "Flows kept": f"{covered/len(y)*100:.1f}%",
            "Pure windows": f"{(wpur == 1.0).mean()*100:.1f}%" if len(wpur) else "-",
            "Mean purity": f"{wpur.mean():.3f}" if len(wpur) else "-",
            "Classes kept": len(np.unique(wlab)),
        }
        rows.append(rec)
        if len(wlab):
            dist = pd.Series(wlab).value_counts().sort_index()
            lab = ", ".join(f"{class_names[i]}:{v}" for i, v in dist.items())
            print(f"  {name:14s} windows per class -> {lab}")
    return pd.DataFrame(rows)


def class_group_coverage(wlab, wgrp, class_names):
    """How many distinct groups carry each class?

    A class present in only one group cannot be placed on both sides of a
    group-wise split by any method. This is the feasibility check: if it
    fails for a class, connection-grouped windowing cannot support that
    class and the study must fall back to per-flow classification.
    """
    rows = []
    for c in np.unique(wlab):
        g = np.unique(wgrp[wlab == c])
        rows.append({"Class": class_names[c], "Windows": int((wlab == c).sum()),
                     "Distinct groups": len(g),
                     "Splittable": "yes" if len(g) >= 2 else "NO"})
    return pd.DataFrame(rows)


def group_split(wlab, wgrp, test_size=0.2, seed=42, n_splits=5):
    """Hold out whole groups while keeping every class on both sides.

    Groups never straddle the boundary, so dependent windows cannot leak
    across folds, and stratification keeps rare classes present in the held-out
    set, which plain group splitting does not guarantee on a testbed corpus
    with few distinct hosts.
    """
    from sklearn.model_selection import StratifiedGroupKFold
    n_splits = max(2, int(round(1.0 / test_size)))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    tr_i, te_i = next(iter(sgkf.split(np.zeros(len(wlab)), wlab, groups=wgrp)))
    tr = np.zeros(len(wlab), bool); tr[tr_i] = True
    te = np.zeros(len(wlab), bool); te[te_i] = True
    return tr, te


def group_folds(wlab, wgrp, n_splits=5, seed=42):
    """Stratified, group-disjoint folds over connection groups."""
    from sklearn.model_selection import StratifiedGroupKFold
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(sgkf.split(np.zeros(len(wlab)), wlab, groups=wgrp))


def fixed_test_groups(gid, y, n_splits=3, seed=42, fold=0):
    """Partition CONNECTION GROUPS once, independently of window length.

    Splitting windows (group_folds) gives a different partition for every W,
    because the window population changes with W. Comparing window lengths
    then confounds context against test-set composition. This splits at flow
    level -- stratified by class, grouped by connection -- and returns the
    held-out group ids, so every W is evaluated on the same connections.
    """
    from sklearn.model_selection import StratifiedGroupKFold
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    _, te_rows = list(sgkf.split(np.zeros(len(y)), y, groups=gid))[fold]
    return set(np.unique(gid[te_rows]).tolist())


def masks_from_groups(wgrp, test_groups):
    """Train/test masks over windows, from a fixed held-out group set."""
    te = np.fromiter((int(g) in test_groups for g in wgrp), bool, len(wgrp))
    return np.flatnonzero(~te), np.flatnonzero(te)
