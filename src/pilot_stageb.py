"""
Leakage-safe fold preparation and model definitions.

Builds training and test tensors for one group-disjoint fold. Every fitted
transform (scaling, class weights, resampling) is fitted on the training rows
of the fold alone. Sequence models emit one prediction per flow, and scores are
computed on individual flows.
"""
import numpy as np, pandas as pd

DROP_ALWAYS = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "Label", "Attack"]


def feature_columns(df):
    return [c for c in df.columns if c not in DROP_ALWAYS]


def prepare_fold(df, y, widx, wlab, wgrp, tr_i, te_i, seed=42, balancing="smote"):
    """Build leakage-safe tensors for one group-disjoint fold.

    The scaler sees only rows that appear in TRAINING windows. Rows that fall
    in held-out windows, and rows covered by no window at all, are excluded
    from fitting entirely.
    """
    from sklearn.preprocessing import StandardScaler

    feats = feature_columns(df)
    Xflat = df[feats].to_numpy(np.float64)
    Xflat = np.nan_to_num(Xflat, nan=0.0, posinf=0.0, neginf=0.0)

    rows_tr = np.unique(widx[tr_i].ravel())
    sc = StandardScaler().fit(Xflat[rows_tr])          # train rows only
    Xs = sc.transform(Xflat).astype(np.float32)

    Xtr = Xs[widx[tr_i]]                                # (n_tr, W, F)
    Xte = Xs[widx[te_i]]
    ytr, yte = wlab[tr_i], wlab[te_i]

    n_tr, W, F = Xtr.shape
    cw = None
    if balancing == "smote":
        from imblearn.over_sampling import SMOTE
        counts = np.bincount(ytr)
        k = max(1, min(5, int(counts[counts > 0].min()) - 1))
        try:
            Xr, ytr = SMOTE(random_state=seed, k_neighbors=k).fit_resample(
                Xtr.reshape(n_tr, W * F), ytr)
            Xtr = Xr.reshape(-1, W, F).astype(np.float32)
        except ValueError as e:
            print(f"  [warn] SMOTE skipped: {e}")
    elif balancing == "class_weight":
        counts = np.bincount(ytr, minlength=int(wlab.max()) + 1).astype(float)
        counts[counts == 0] = np.nan
        w = np.nanmean(counts) / counts
        cw = {i: (1.0 if np.isnan(v) else float(v)) for i, v in enumerate(w)}

    return dict(Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte, class_weight=cw,
                n_features=F, window=W, feats=feats,
                rows_te=widx[te_i], groups_te=wgrp[te_i])


def build_cnn_bilstm(window, n_features, n_classes, seed=42):
    """The architecture described in the manuscript, unchanged."""
    import tensorflow as tf
    from tensorflow.keras import layers, models
    tf.keras.utils.set_random_seed(seed)
    m = models.Sequential([
        layers.Input(shape=(window, n_features)),
        layers.Conv1D(64, 5, padding="same"), layers.BatchNormalization(),
        layers.Activation("relu"), layers.MaxPooling1D(2),
        layers.Conv1D(128, 5, padding="same"), layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Bidirectional(layers.LSTM(128, return_sequences=True)),
        layers.LayerNormalization(),
        layers.Bidirectional(layers.LSTM(64)),
        layers.Dropout(0.2), layers.Dense(64, activation="relu"),
        layers.Dense(n_classes, activation="softmax"),
    ])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


def window_metrics(yte, yp, class_names):
    from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef,
                                 classification_report)
    return dict(level="window", n=len(yte),
                accuracy=accuracy_score(yte, yp),
                macro_f1=f1_score(yte, yp, average="macro", zero_division=0),
                mcc=matthews_corrcoef(yte, yp),
                report=classification_report(yte, yp, labels=range(len(class_names)),
                                             target_names=class_names,
                                             zero_division=0, digits=4))


def flow_metrics(y_true_all, rows_te, yp_window, class_names):
    """Propagate each window's prediction to the flows it contains.

    Windows are non-overlapping, so every covered flow receives exactly one
    prediction. Flows covered by no window are excluded and counted.
    """
    from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef,
                                 classification_report)
    rows = rows_te.ravel()
    preds = np.repeat(yp_window, rows_te.shape[1])
    truth = y_true_all[rows]
    return dict(level="flow", n=len(rows),
                accuracy=accuracy_score(truth, preds),
                macro_f1=f1_score(truth, preds, average="macro", zero_division=0),
                mcc=matthews_corrcoef(truth, preds),
                report=classification_report(truth, preds,
                                             labels=range(len(class_names)),
                                             target_names=class_names,
                                             zero_division=0, digits=4))


# --------------------------------------------------------------------------
# Per-flow sequence labelling
# --------------------------------------------------------------------------
# Every flow in a window carries its own target, so the majority-vote label
# disappears entirely and with it the ~25% label noise it introduced. W = 1
# reproduces per-flow scoring and serves as the control: only the amount of
# neighbourhood context varies across runs.
#
# Window-level resampling (SMOTE) has no meaning here, because synthesising a
# window would require synthesising its whole label sequence. Balancing is
# therefore applied in the loss, per time step, which is the family that
# transfers to this target.

def prepare_fold_seq(df, y, widx, wgrp, tr_i, te_i, seed=42, balancing="class_weight"):
    """Leakage-safe tensors whose targets are per-flow, shape (n_windows, W)."""
    from sklearn.preprocessing import StandardScaler

    feats = feature_columns(df)
    Xflat = np.nan_to_num(df[feats].to_numpy(np.float64),
                          nan=0.0, posinf=0.0, neginf=0.0)
    rows_tr = np.unique(widx[tr_i].ravel())
    sc = StandardScaler().fit(Xflat[rows_tr])
    Xs = sc.transform(Xflat).astype(np.float32)

    Xtr, Xte = Xs[widx[tr_i]], Xs[widx[te_i]]
    Ytr, Yte = y[widx[tr_i]], y[widx[te_i]]          # (n, W) per-flow targets

    sw = None
    if balancing == "class_weight":
        n_cls = int(y.max()) + 1
        cnt = np.bincount(Ytr.ravel(), minlength=n_cls).astype(float)
        cnt[cnt == 0] = np.nan
        w = np.nanmean(cnt) / cnt
        w = np.nan_to_num(w, nan=1.0)
        sw = w[Ytr].astype(np.float32)               # (n, W) per-time-step weight

    return dict(Xtr=Xtr, Ytr=Ytr, Xte=Xte, Yte=Yte, sample_weight=sw,
                n_features=Xtr.shape[2], window=Xtr.shape[1],
                rows_te=widx[te_i], groups_te=wgrp[te_i], feats=feats)


def build_cnn_bilstm_seq(window, n_features, n_classes, seed=42):
    """The manuscript architecture, emitting one prediction per flow.

    Pooling is removed so the sequence length is preserved, both recurrent
    layers return sequences, and the head is time-distributed. At W = 1 the
    recurrent terms contribute nothing, exactly as in the per-flow prior work,
    which is what makes it a valid control.
    """
    import tensorflow as tf
    from tensorflow.keras import layers, models
    tf.keras.utils.set_random_seed(seed)
    m = models.Sequential([
        layers.Input(shape=(window, n_features)),
        layers.Conv1D(64, 5, padding="same"), layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Conv1D(128, 5, padding="same"), layers.BatchNormalization(),
        layers.Activation("relu"),
        layers.Bidirectional(layers.LSTM(128, return_sequences=True)),
        layers.LayerNormalization(),
        layers.Bidirectional(layers.LSTM(64, return_sequences=True)),
        layers.Dropout(0.2),
        layers.TimeDistributed(layers.Dense(64, activation="relu")),
        layers.TimeDistributed(layers.Dense(n_classes, activation="softmax")),
    ])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return m


def seq_flow_metrics(Yte, Yp, class_names):
    """Flow-level scores over every predicted flow; no label propagation."""
    from sklearn.metrics import (accuracy_score, f1_score, matthews_corrcoef,
                                 classification_report)
    t, p = np.asarray(Yte).ravel(), np.asarray(Yp).ravel()
    present = np.unique(t)
    absent = [class_names[i] for i in range(len(class_names)) if i not in present]
    # macro-F1 over ALL labels averages a mandatory 0.0 for any class with no
    # support, which silently penalises a fold by 1/n_classes. Both are
    # reported: the restricted figure is the comparable one, the full figure
    # is kept so the two are never confused.
    return dict(level="flow", n=len(t),
                accuracy=accuracy_score(t, p),
                macro_f1=f1_score(t, p, average="macro", zero_division=0),
                macro_f1_present=f1_score(t, p, labels=present,
                                          average="macro", zero_division=0),
                n_present=int(len(present)), absent=absent,
                mcc=matthews_corrcoef(t, p),
                report=classification_report(t, p, labels=range(len(class_names)),
                                             target_names=class_names,
                                             zero_division=0, digits=4))
