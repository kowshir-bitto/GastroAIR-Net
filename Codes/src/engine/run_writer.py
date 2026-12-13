"""
Stage S3 - the run-artifact writer and the run registry.

Every table and figure in the paper is regenerated from what this module
persists, and a run that is lost costs days of GPU time to recreate, so the
write path is deliberately defensive:

  * the run directory is claimed with one atomic mkdir and never re-entered, so
    two processes cannot interleave into a single run and a finished run cannot
    be silently rewritten (PLAN.md 2);
  * arrays land via a temp file plus os.replace, so a kill -9 leaves either the
    old file or the new one, never half of probs.npy;
  * metrics come from analysis.metrics.compute_all and nowhere else, computed
    from the exact float32 array that is written to probs.npy, so recomputing
    from disk later reproduces the run's numbers instead of merely resembling
    them;
  * the registry append holds an exclusive flock, so five folds finishing in the
    same second still produce five intact rows;
  * if metric computation fails, the arrays and the checkpoint are already on
    disk and the registry row is recorded with status="metrics_failed" - a bug
    in a summary statistic never destroys a run.

Read side: read_registry() and load_run() are the supported way for the figure,
table and Excel modules to get at run data, so no other module needs to know
the file layout.

    python Codes/src/engine/run_writer.py --list
    python Codes/src/engine/run_writer.py --show gastroair__dap_air__gastropath__f0__s42
"""
from __future__ import annotations

import dataclasses
import fcntl
import hashlib
import json
import math
import os
import platform
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

# Importable both as a package module and as a script run from the project root.
_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from contracts import (COST_MATRIX, NUM_CLASSES, PROJECT_ROOT,  # noqa: E402
                       REGISTRY_COLUMNS, REGISTRY_CSV, RUN_FILES, RUNS_DIR,
                       RunConfig)

SRC_DIR = PROJECT_ROOT / "Codes" / "src"

STATUS_OK = "ok"
STATUS_METRICS_FAILED = "metrics_failed"

# Registry columns that must come from compute_all, never from a caller.
REGISTRY_METRIC_COLUMNS = (
    "accuracy", "balanced_accuracy", "macro_precision", "macro_recall",
    "macro_f1", "weighted_f1", "auc_macro_ovr", "auc_weighted_ovr",
    "ece", "brier", "mean_uncertainty", "expected_cost",
)

# Registry cells the caller supplies through extra_metrics rather than through
# a measured array.  Kept out of the metric namespace so they cannot be
# mistaken for something compute_all produced.
BOOKKEEPING_KEYS = ("n_train", "n_val", "epochs_run", "best_epoch",
                    "train_minutes")

# efficiency.json is written by another module; accept the plausible spellings
# for the four registry cells rather than silently reporting a blank.
# (value, multiplier) - the first key present wins.
EFFICIENCY_ALIASES = {
    "params_m": (("params_m", 1.0), ("params_millions", 1.0),
                 ("params", 1e-6), ("n_params", 1e-6)),
    "gflops": (("gflops", 1.0), ("flops_g", 1.0), ("flops", 1e-9),
               ("macs", 1e-9)),
    "latency_ms": (("latency_ms", 1.0), ("latency_ms_mean", 1.0),
                   ("latency_ms_median", 1.0), ("latency_s", 1e3)),
    "peak_vram_mb": (("peak_vram_mb", 1.0), ("peak_vram_gb", 1024.0),
                     ("peak_vram_bytes", 1.0 / (1024.0 * 1024.0))),
}


# --------------------------------------------------------------------------
# small conversions
# --------------------------------------------------------------------------

def _to_numpy(value):
    """Accept lists, numpy arrays and torch tensors (including CUDA ones)."""
    if value is None:
        return None
    if hasattr(value, "detach"):          # torch tensor
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def _py_scalar(value):
    """numpy/torch 0-d scalars to plain Python, so csv and json stay clean."""
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "item") and getattr(value, "ndim", None) == 0:
        return value.item()
    return value


def _json_safe(obj):
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _json_safe(obj.tolist())
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    return str(obj)


def _yaml_safe(obj):
    """
    ModelConfig.extra is a free-form dict, so the config snapshot has to
    survive anything a caller puts in it.  Unrepresentable values become their
    repr: a slightly lossy record beats a run that cannot write its config.
    """
    if isinstance(obj, dict):
        return {str(k): _yaml_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_yaml_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    return str(obj)


def _csv_row(cells) -> str:
    """
    One properly quoted multi-column CSV line, terminated with \\n.

    csv.writer is used rather than ",".join so that a value containing a comma,
    a quote or a stray newline is escaped instead of shifting every later column
    by one. The registry is append-only and read by pandas; a single unquoted
    comma in a free-text field such as `notes` makes every row after it
    unparseable.

    Distinct from _csv_line below, which quotes ONE value. Keeping the names
    apart matters: an earlier version of this file defined both as _csv_line and
    the later definition silently won, so the whole column tuple was written as a
    single quoted field.
    """
    import csv
    import io
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerow(list(cells))
    return buf.getvalue()


def _cell(value):
    """One registry cell: blank for missing, 6 dp for floats, no newlines."""
    value = _py_scalar(value)
    if value is None:
        return ""
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return str(round(value, 6))
    if isinstance(value, str):
        return " ".join(value.split())
    return str(value)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _relative_to_root(path) -> str:
    """Store paths relative to PROJECT_ROOT so the tree stays movable."""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


# --------------------------------------------------------------------------
# environment capture
# --------------------------------------------------------------------------

def source_hashes(src_dir=None):
    """
    sha256 per .py file under Codes/src plus one combined digest.

    There is no git here, so this is the only record of which source state
    produced a run.  The combined digest is over "relpath:sha256" lines in
    sorted order, hence stable across filesystems.
    """
    src_dir = Path(src_dir or SRC_DIR)
    per_file = {}
    for path in sorted(src_dir.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        per_file[str(path.relative_to(src_dir))] = hashlib.sha256(
            path.read_bytes()).hexdigest()
    blob = "".join(f"{k}:{v}\n" for k, v in sorted(per_file.items()))
    return hashlib.sha256(blob.encode()).hexdigest(), per_file


def _pkg_version(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:                                              # noqa: BLE001
        return None


def env_info(run_id=None) -> dict:
    """Versions, GPU identity and source hash - the reproducibility record."""
    combined, per_file = source_hashes()
    info = {
        "run_id": run_id,
        "timestamp": _now_iso(),
        "hostname": socket.gethostname(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyyaml": yaml.__version__,
            "scikit-learn": _pkg_version("scikit-learn"),
            "timm": _pkg_version("timm"),
            "albumentations": _pkg_version("albumentations"),
            "openpyxl": _pkg_version("openpyxl"),
        },
        "source_sha256": combined,
        "source_n_files": len(per_file),
        "source_files": per_file,
    }

    # torch is imported lazily: the figure and Excel modules use this file's
    # read side and must not need a CUDA build to do it.
    try:
        import torch
    except Exception as exc:                                       # noqa: BLE001
        info["torch"] = {"available": False, "import_error": str(exc)}
        info["gpu"] = None
        return info

    info["packages"]["torch"] = torch.__version__
    cuda_ok = bool(torch.cuda.is_available())
    info["torch"] = {
        "available": True,
        "version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn": getattr(torch.backends.cudnn, "version", lambda: None)(),
        "cuda_available": cuda_ok,
        "device_count": int(torch.cuda.device_count()) if cuda_ok else 0,
    }
    if cuda_ok:
        cap = torch.cuda.get_device_capability(0)
        props = torch.cuda.get_device_properties(0)
        info["gpu"] = {
            "name": torch.cuda.get_device_name(0),
            "capability": f"{cap[0]}.{cap[1]}",
            "capability_tuple": [int(cap[0]), int(cap[1])],
            "total_memory_mb": round(props.total_memory / (1024.0 * 1024.0), 1),
            "multi_processor_count": int(props.multi_processor_count),
        }
    else:
        info["gpu"] = None
    return info


# --------------------------------------------------------------------------
# the writer
# --------------------------------------------------------------------------

class RunWriter:
    """
    Owner of one Outputs/runs/<run_id>/ directory.

        writer = RunWriter(cfg)
        for epoch in ...:
            writer.log_epoch(epoch, lr=..., train_loss=..., val_macro_f1=...)
        metrics = writer.finish(probs, labels, relpaths, features=...)

    Constructing the writer claims the directory, so the refusal to overwrite a
    finished run happens before training starts rather than after it.
    """

    def __init__(self, cfg: RunConfig, *, allow_resume: bool = False,
                 runs_dir=RUNS_DIR, registry_csv=REGISTRY_CSV):
        if not isinstance(cfg, RunConfig):
            raise TypeError(f"cfg must be a contracts.RunConfig, got {type(cfg)!r}")
        self.cfg = cfg
        self.run_id = cfg.run_id
        self.run_dir = Path(runs_dir) / self.run_id
        self.registry_csv = Path(registry_csv)
        self.allow_resume = bool(allow_resume)

        # mkdir(exist_ok=False) is the claim: it is atomic, so two processes
        # racing on the same run_id cannot both believe they own the directory.
        try:
            self.run_dir.mkdir(parents=True, exist_ok=self.allow_resume)
        except FileExistsError:
            raise FileExistsError(self._exists_message()) from None

        self._t0 = time.time()
        self._history_rows = []
        self._history_cols = ["epoch"]
        self._written = set()
        self._warnings = []
        self._finished = False

        # Written now as well as in finish() so a crashed run still says what
        # it was attempting; cfg is frozen, so the two writes are identical.
        self._write_config()

    # -- refusal ----------------------------------------------------------

    def _exists_message(self) -> str:
        done = (self.run_dir / "metrics.json").exists()
        state = ("it contains metrics.json, so that run FINISHED - its results "
                 "are in the registry already"
                 if done else
                 "it has no metrics.json, so it is probably a crashed or "
                 "interrupted attempt")
        return (
            f"run directory already exists and runs are immutable:\n"
            f"  {self.run_dir}\n"
            f"  ({state})\n"
            f"A run is never re-entered (PLAN.md section 2): every table and "
            f"figure is regenerated from these files, so overwriting one "
            f"silently invalidates results that are already published.\n"
            f"Choose one:\n"
            f"  * change run_id by using a new seed or a new model/variant "
            f"name (run_id = {{model}}__{{dataset}}__f{{fold}}__s{{seed}});\n"
            f"  * delete the leftover directory yourself if it is a failed "
            f"attempt:  rm -rf '{self.run_dir}'\n"
            f"  * pass RunWriter(cfg, allow_resume=True) only if you really "
            f"intend to write into it.")

    # -- paths ------------------------------------------------------------

    def _path(self, name: str) -> Path:
        """Only names in contracts.RUN_FILES may be written into a run dir."""
        if name not in RUN_FILES:
            raise KeyError(f"{name!r} is not a contracts.RUN_FILES entry "
                           f"(allowed: {sorted(RUN_FILES)})")
        return self.run_dir / name

    def _atomic(self, name: str, write_fn) -> Path:
        """write_fn(tmp_path) creates the file; it then replaces the target."""
        final = self._path(name)
        tmp = final.with_name(final.name + ".tmp")
        try:
            write_fn(tmp)
            os.replace(tmp, final)
        finally:
            if tmp.exists():
                tmp.unlink()
        self._written.add(name)
        return final

    def _save_array(self, name: str, arr) -> Path:
        return self._atomic(name, lambda p: _np_save(p, arr))

    def _write_json(self, name: str, payload: dict) -> Path:
        return self._atomic(name, lambda p: p.write_text(
            json.dumps(_json_safe(payload), indent=2) + "\n"))

    def _write_config(self) -> Path:
        # Exactly dataclasses.asdict(cfg) at the top level, nothing added, so
        # the file can be fed back into RunConfig by a reader that rebuilds the
        # nested dataclasses.  run_id is recoverable from the directory name.
        payload = _yaml_safe(dataclasses.asdict(self.cfg))
        return self._atomic("config.yaml", lambda p: p.write_text(
            yaml.safe_dump(payload, sort_keys=False, default_flow_style=False)))

    # -- history ----------------------------------------------------------

    def log_epoch(self, epoch: int, **scalars) -> None:
        """
        Append one row to history.csv.

        The header is fixed by the first call.  A later call that introduces a
        new key - a loss component that only exists once KL annealing starts,
        say - extends the header, which means the file is rewritten because a
        CSV cannot gain a column in place.  Earlier rows are left blank for the
        new key rather than zero: absent and zero are different facts.

        The file is rewritten after every epoch (atomically, and it is tiny) so
        an interrupted run still leaves a usable training curve.
        """
        if self._finished:
            raise RuntimeError(
                f"log_epoch() after finish() for {self.run_id}: the run is "
                "sealed. Start a new run instead of extending this one.")

        row = {"epoch": int(epoch)}
        for key, value in scalars.items():
            row[str(key)] = _py_scalar(value)
        for key in row:
            if key not in self._history_cols:
                self._history_cols.append(key)
        self._history_rows.append(row)
        self._flush_history()

    def _flush_history(self) -> None:
        import csv

        def write(tmp):
            with open(tmp, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=self._history_cols,
                                   restval="", extrasaction="raise")
                w.writeheader()
                w.writerows(self._history_rows)

        self._atomic("history.csv", write)

    @property
    def history(self) -> pd.DataFrame:
        """Epochs logged so far, for a trainer that wants to pick a best row."""
        return pd.DataFrame(self._history_rows, columns=self._history_cols)

    # -- validation -------------------------------------------------------

    def _validate(self, probs, labels, relpaths, features, evidence,
                  uncertainty):
        """
        Everything that must be true before a single byte is written.

        A shape bug caught here costs one traceback; the same bug written to
        disk corrupts every comparison table in the paper and is invisible,
        because a (N,5) array of the wrong thing looks exactly like the right
        thing.  Hence the messages name the offending shape and the likely
        cause rather than just asserting.
        """
        probs = _to_numpy(probs)
        labels = _to_numpy(labels)

        if probs.ndim != 2 or probs.shape[1] != NUM_CLASSES:
            hint = ""
            if probs.ndim == 2 and probs.shape[0] == NUM_CLASSES:
                hint = " It looks transposed."
            elif probs.ndim == 1:
                hint = (" A 1-D array means class indices were passed instead "
                        "of probabilities.")
            raise ValueError(
                f"probs must be (N, {NUM_CLASSES}) for run {self.run_id}, got "
                f"shape {probs.shape}.{hint}")
        n = int(probs.shape[0])
        if n == 0:
            raise ValueError(f"probs is empty for run {self.run_id}: nothing "
                             "was predicted, so there is nothing to store.")

        if labels.ndim != 1 or labels.shape[0] != n:
            raise ValueError(
                f"labels must be ({n},) to match probs for run {self.run_id}, "
                f"got shape {labels.shape}.")
        if not np.issubdtype(labels.dtype, np.integer):
            frac = np.asarray(labels, dtype=np.float64)
            if not np.all(np.isfinite(frac)) or np.any(frac != np.floor(frac)):
                raise ValueError(
                    f"labels must be integer class indices for run "
                    f"{self.run_id}, got dtype {labels.dtype} with "
                    "non-integral values (one-hot or probabilities?).")
        labels = labels.astype(np.int64)
        bad = (labels < 0) | (labels >= NUM_CLASSES)
        if bad.any():
            raise ValueError(
                f"{int(bad.sum())} label(s) outside 0..{NUM_CLASSES - 1} for "
                f"run {self.run_id}, e.g. {sorted(set(labels[bad].tolist()))[:5]}. "
                "Label order is contracts.CLASS_NAMES.")

        if isinstance(relpaths, (str, bytes)):
            raise TypeError(f"relpaths must be a sequence of {n} paths, not a "
                            "single string.")
        relpaths = [str(r) for r in np.asarray(relpaths, dtype=object).ravel()]
        if len(relpaths) != n:
            raise ValueError(
                f"len(relpaths)={len(relpaths)} but probs has {n} rows for run "
                f"{self.run_id}. sample_ids.csv is what makes probs.npy row i "
                "joinable to an image, so a mismatch is unrecoverable.")

        if not np.all(np.isfinite(probs)):
            n_bad = int((~np.isfinite(probs)).sum())
            raise ValueError(
                f"probs contains {n_bad} non-finite value(s) for run "
                f"{self.run_id}. Every metric would be NaN; fix the model "
                "output before storing the run.")

        optional = {}
        for name, arr, want in (("features", features, None),
                                ("evidence", evidence, NUM_CLASSES),
                                ("uncertainty", uncertainty, "1d")):
            arr = _to_numpy(arr)
            if arr is None:
                optional[name] = None
                continue
            if want == "1d":
                arr = arr.reshape(-1) if arr.ndim == 2 and arr.shape[1] == 1 else arr
                if arr.ndim != 1 or arr.shape[0] != n:
                    raise ValueError(f"{name} must be ({n},) to match probs, "
                                     f"got shape {arr.shape}.")
            elif want is None:
                if arr.ndim != 2 or arr.shape[0] != n:
                    raise ValueError(f"{name} must be ({n}, D) to match probs, "
                                     f"got shape {arr.shape}.")
            else:
                if arr.ndim != 2 or arr.shape != (n, want):
                    raise ValueError(f"{name} must be ({n}, {want}) to match "
                                     f"probs, got shape {arr.shape}.")
            if not np.all(np.isfinite(arr)):
                self._warn(f"{name} contains non-finite values")
            optional[name] = arr

        # Soft checks: warn and carry on.  Refusing to store a finished run
        # over one of these would throw away days of compute for something the
        # analysis can see and judge for itself.
        row_dev = float(np.abs(probs.sum(axis=1) - 1.0).max())
        if row_dev > 1e-3:
            self._warn(f"probs rows deviate from summing to 1 by up to "
                       f"{row_dev:.4g} (logits instead of probabilities?)")
        if probs.min() < 0.0:
            self._warn(f"probs has negative entries (min {probs.min():.4g})")
        dups = len(relpaths) - len(set(relpaths))
        if dups:
            self._warn(f"{dups} duplicate relpath(s) in sample_ids.csv - "
                       "row joins downstream will fan out")

        return probs, labels, relpaths, optional, n

    def _warn(self, message: str) -> None:
        """Soft problems: loud on stderr, and recorded in the registry notes."""
        self._warnings.append(message)
        print(f"[run_writer] WARNING {self.run_id}: {message}", file=sys.stderr)

    # -- finish -----------------------------------------------------------

    def finish(self, probs, labels, relpaths, *, features=None, evidence=None,
               uncertainty=None, efficiency=None, checkpoint_state=None,
               extra_metrics=None) -> dict:
        """
        Seal the run: write every RUN_FILES entry there is data for, compute
        the metrics, append the registry row, return the metrics dict.

        probs      (N, 5) predicted probabilities, rows summing to 1
        labels     (N,)   ground truth, indices into contracts.CLASS_NAMES
        relpaths   N image relpaths in the same row order as probs

        extra_metrics carries what only the trainer knows: n_train, n_val,
        epochs_run, best_epoch, train_minutes fill registry cells, and anything
        else is merged into metrics.json.  It can never override a value from
        compute_all - see the collision check below.

        The write order is deliberate: arrays and checkpoint first, metrics
        second.  If metric computation throws, the expensive part of the run is
        already durable and the registry row records status="metrics_failed".
        """
        if self._finished:
            raise RuntimeError(
                f"finish() already called for {self.run_id}. A run is written "
                "once; nothing appends to a sealed run.")

        probs, labels, relpaths, opt, n = self._validate(
            probs, labels, relpaths, features, evidence, uncertainty)

        # float32 on disk (house rule), and the metrics below are computed from
        # this same array, so recomputing them from probs.npy gives identical
        # numbers instead of ones that differ in the last decimal.
        probs32 = np.ascontiguousarray(probs, dtype=np.float32)
        self._save_array("probs.npy", probs32)
        self._save_array("labels.npy", np.ascontiguousarray(labels, np.int64))
        self._atomic("sample_ids.csv", lambda p: p.write_text(
            "relpath\n" + "".join(_csv_line(r) for r in relpaths)))

        for name, key in (("features.npy", "features"),
                          ("evidence.npy", "evidence"),
                          ("uncertainty.npy", "uncertainty")):
            if opt[key] is not None:
                self._save_array(
                    name, np.ascontiguousarray(opt[key], dtype=np.float32))

        if efficiency is not None:
            self._write_json("efficiency.json", dict(efficiency))
        if checkpoint_state is not None:
            self._save_checkpoint(checkpoint_state)
        self._write_config()
        self._write_json("env.json", env_info(self.run_id))
        if self._history_rows:
            self._flush_history()

        # ---- metrics: the one place they are computed ---------------------
        extra = {str(k): _py_scalar(v) for k, v in dict(extra_metrics or {}).items()}
        book = {k: extra.pop(k, None) for k in BOOKKEEPING_KEYS}

        status, failure = STATUS_OK, None
        computed = {}
        try:
            computed = self._compute_metrics(probs32, labels, opt["uncertainty"])
        except Exception as exc:                                   # noqa: BLE001
            status, failure = STATUS_METRICS_FAILED, exc
            self._warn(f"metric computation failed: {type(exc).__name__}: {exc}")

        clash = sorted(set(extra) & set(computed))
        if clash:
            self._warn(f"extra_metrics tried to override computed metric(s) "
                       f"{clash}; the compute_all values are kept")
            extra = {k: v for k, v in extra.items() if k not in clash}

        metrics = dict(computed)
        metrics.update(extra)
        metrics.update(self._identity(n, book, status))
        if failure is not None:
            metrics["metrics_error"] = f"{type(failure).__name__}: {failure}"
        self._write_json("metrics.json", metrics)

        row = self._registry_row(metrics, efficiency, status)
        self._append_registry(row)
        self._finished = True
        self._report(n)

        if failure is not None:
            # Artifacts and the registry row are durable at this point, so the
            # run is recoverable; the caller still has to see the failure.
            raise failure
        return metrics

    def _compute_metrics(self, probs32, labels, uncertainty) -> dict:
        """compute_all is the only implementation of any metric in this project."""
        try:
            from analysis.metrics import compute_all
        except ImportError as exc:
            raise RuntimeError(
                "Codes/src/analysis/metrics.py must expose compute_all(probs, "
                "labels, cost_matrix=None, uncertainty=None) - see contracts.py "
                f"section 7. Import failed: {exc}") from exc
        out = compute_all(probs32, labels, cost_matrix=COST_MATRIX,
                          uncertainty=uncertainty)
        if not isinstance(out, dict):
            raise TypeError(f"compute_all returned {type(out)!r}, expected dict")
        return {str(k): _py_scalar(v) for k, v in out.items()}

    def _save_checkpoint(self, state) -> Path:
        try:
            import torch
        except Exception as exc:                                   # noqa: BLE001
            raise RuntimeError("checkpoint_state was given but torch is not "
                               f"importable: {exc}") from exc
        return self._atomic("checkpoint.pt", lambda p: torch.save(state, p))

    def _identity(self, n, book, status) -> dict:
        """
        The non-metric registry cells, also stored in metrics.json so a lost
        registry can be rebuilt from the run directories alone.
        """
        epochs_run = book["epochs_run"]
        if epochs_run is None:
            epochs_run = len(self._history_rows) or None
        best_epoch = book["best_epoch"]
        if best_epoch is None:
            best_epoch = self._best_epoch_from_history()
        train_minutes = book["train_minutes"]
        if train_minutes is None:
            train_minutes = round((time.time() - self._t0) / 60.0, 3)
        return {
            "run_id": self.run_id,
            "model": self.cfg.model.name,
            "variant": self.cfg.variant,
            "dataset": self.cfg.dataset,
            "image_root": self.cfg.data.image_root,
            "fold": int(self.cfg.fold),
            "seed": int(self.cfg.seed),
            "n_train": book["n_train"],
            "n_val": book["n_val"],
            "n_test": int(n),
            "epochs_run": epochs_run,
            "best_epoch": best_epoch,
            "train_minutes": train_minutes,
            "timestamp": _now_iso(),
            "status": status,
        }

    def _best_epoch_from_history(self):
        """The checkpoint is best-by-val-macro-F1, so mirror that rule here."""
        for col in ("val_macro_f1", "val_f1", "val_macro_f1_ema"):
            vals = [(r[col], r["epoch"]) for r in self._history_rows
                    if isinstance(r.get(col), (int, float))
                    and math.isfinite(float(r[col]))]
            if vals:
                return int(max(vals)[1])
        return None


    # -- registry ---------------------------------------------------------

    def _efficiency_cells(self, efficiency) -> dict:
        """Pull the four efficiency registry cells out of efficiency.json."""
        eff = dict(efficiency or {})
        cells = {}
        for col, aliases in EFFICIENCY_ALIASES.items():
            cells[col] = None
            for key, scale in aliases:
                if eff.get(key) is not None:
                    value = _py_scalar(eff[key])
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        cells[col] = float(value) * scale
                        break
        return cells

    def _registry_row(self, metrics, efficiency, status) -> dict:
        eff = self._efficiency_cells(efficiency)
        notes = [n for n in [str(self.cfg.notes).strip()] if n]
        notes += [f"warn: {w}" for w in self._warnings]

        row = {
            "run_id": self.run_id,
            "model": self.cfg.model.name,
            "variant": self.cfg.variant,
            "dataset": self.cfg.dataset,
            "image_root": self.cfg.data.image_root,
            "fold": int(self.cfg.fold),
            "seed": int(self.cfg.seed),
            "n_train": metrics.get("n_train"),
            "n_val": metrics.get("n_val"),
            "n_test": metrics.get("n_test"),
            "params_m": eff["params_m"],
            "gflops": eff["gflops"],
            "latency_ms": eff["latency_ms"],
            "peak_vram_mb": eff["peak_vram_mb"],
            "train_minutes": metrics.get("train_minutes"),
            "epochs_run": metrics.get("epochs_run"),
            "best_epoch": metrics.get("best_epoch"),
            "timestamp": metrics.get("timestamp") or _now_iso(),
            "status": status,
            # Relative so the whole tree can be moved or archived and the
            # registry still points at the right place.
            "artifact_dir": _relative_to_root(self.run_dir),
            "notes": " | ".join(notes),
        }
        row.update({c: metrics.get(c) for c in REGISTRY_METRIC_COLUMNS})

        missing = sorted(set(REGISTRY_COLUMNS) - set(row))
        unknown = sorted(set(row) - set(REGISTRY_COLUMNS))
        if missing or unknown:
            raise RuntimeError(
                "registry row does not match contracts.REGISTRY_COLUMNS "
                f"(missing {missing}, unexpected {unknown}). Update this "
                "module to follow the contract.")
        return row

    def _append_registry(self, row: dict) -> None:
        """
        Append exactly one line under an exclusive lock.

        Five folds can finish inside the same second on this machine, and two
        unsynchronised appends to the same CSV interleave into one corrupt line.
        flock is held across the header check and the write, so the file either
        gains a whole row or nothing.
        """
        path = self.registry_csv
        path.parent.mkdir(parents=True, exist_ok=True)
        # Build both lines through csv.writer, never by joining on commas. A
        # single comma in `notes` or `variant` otherwise adds a phantom column
        # and the whole registry stops parsing - which is the one file in this
        # project that must never become unreadable.
        header = _csv_row(REGISTRY_COLUMNS)
        line = _csv_row([_cell(row[c]) for c in REGISTRY_COLUMNS])

        with open(path, "a+", newline="") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                if os.fstat(fh.fileno()).st_size == 0:
                    fh.write(header)
                else:
                    fh.seek(0)
                    first = fh.readline()
                    if first.strip() != header.strip():
                        raise ValueError(
                            f"{path} header is not contracts.REGISTRY_COLUMNS:\n"
                            f"  found:    {first.strip()}\n"
                            f"  expected: {header.strip()}\n"
                            f"All artifacts for {self.run_id} are already "
                            "written, so nothing is lost: move the stale "
                            "registry aside and re-add the row.")
                fh.write(line)
                fh.flush()
                os.fsync(fh.fileno())
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def _report(self, n: int) -> None:
        present = [f for f in RUN_FILES if (self.run_dir / f).exists()]
        absent = [f for f in RUN_FILES if f not in present]
        print(f"[run_writer] {self.run_id}: {n} test rows, "
              f"{len(present)}/{len(RUN_FILES)} run files -> {self.run_dir}")
        if absent:
            print(f"[run_writer]   not written (no data): {', '.join(absent)}")


def _csv_line(value) -> str:
    text = str(value)
    if any(ch in text for ch in ',"\n\r'):
        text = '"' + text.replace('"', '""') + '"'
    return text + "\n"


def _np_save(path, arr) -> None:
    """np.save on a path would append a second .npy to the temp name."""
    with open(path, "wb") as fh:
        np.save(fh, arr, allow_pickle=False)


# --------------------------------------------------------------------------
# the read side - what figures, tables and the Excel report use
# --------------------------------------------------------------------------

def read_registry(path=REGISTRY_CSV) -> pd.DataFrame:
    """
    Every run ever finished, one row, columns exactly REGISTRY_COLUMNS.

    Read under a shared lock so a concurrent append cannot be seen half
    written.  Before the first run exists the file is absent and an empty
    frame with the right columns is returned, so a report generator can render
    an empty table instead of crashing.
    """
    path = Path(path)
    if not path.exists():
        return pd.DataFrame({c: pd.Series(dtype="object")
                             for c in REGISTRY_COLUMNS})

    with open(path, "r", newline="") as fh:
        fcntl.flock(fh.fileno(), fcntl.LOCK_SH)
        try:
            df = pd.read_csv(fh)
        finally:
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    if tuple(df.columns) != REGISTRY_COLUMNS:
        raise ValueError(
            f"{path} columns {tuple(df.columns)} != contracts.REGISTRY_COLUMNS "
            f"{REGISTRY_COLUMNS}")
    return df


def load_run(run_id: str, runs_dir=RUNS_DIR) -> dict:
    """
    Everything stored for one run, as arrays and dicts.

    Keys: run_id, run_dir, probs (N,5) float32, labels (N,) int64, relpaths
    list[str], features / evidence / uncertainty (None when the run has none),
    metrics, efficiency, config, env, history.  Optional entries are None
    rather than absent, so a caller can test them without knowing which model
    produced the run.
    """
    run_dir = Path(runs_dir) / str(run_id)
    if not run_dir.is_dir():
        raise FileNotFoundError(
            f"no run directory {run_dir}. Available: "
            f"{sorted(p.name for p in Path(runs_dir).glob('*') if p.is_dir())[:10]}")

    required = [f for f in ("probs.npy", "labels.npy", "sample_ids.csv")
                if not (run_dir / f).exists()]
    if required:
        raise FileNotFoundError(
            f"run {run_id} is incomplete - missing {required}. It was probably "
            "interrupted before finish(); re-run it rather than reading it.")

    probs = np.load(run_dir / "probs.npy")
    labels = np.load(run_dir / "labels.npy")
    ids = pd.read_csv(run_dir / "sample_ids.csv")
    if "relpath" not in ids.columns:
        raise ValueError(f"{run_dir / 'sample_ids.csv'} has no relpath column")
    relpaths = ids["relpath"].astype(str).tolist()

    # Cross-check on read as well as on write: a truncated file is easier to
    # believe than a silently misaligned table three figures later.
    if not (probs.shape[0] == labels.shape[0] == len(relpaths)):
        raise ValueError(
            f"run {run_id} row counts disagree: probs {probs.shape}, labels "
            f"{labels.shape}, sample_ids {len(relpaths)}.")

    out = {
        "run_id": str(run_id),
        "run_dir": run_dir,
        "probs": probs,
        "labels": labels.astype(np.int64),
        "relpaths": relpaths,
    }
    for key, name in (("features", "features.npy"), ("evidence", "evidence.npy"),
                      ("uncertainty", "uncertainty.npy")):
        path = run_dir / name
        out[key] = np.load(path) if path.exists() else None
    for key, name in (("metrics", "metrics.json"), ("efficiency", "efficiency.json"),
                      ("env", "env.json")):
        path = run_dir / name
        out[key] = json.loads(path.read_text()) if path.exists() else None
    cfg_path = run_dir / "config.yaml"
    out["config"] = yaml.safe_load(cfg_path.read_text()) if cfg_path.exists() else None
    hist_path = run_dir / "history.csv"
    out["history"] = pd.read_csv(hist_path) if hist_path.exists() else None
    return out


# --------------------------------------------------------------------------
# CLI - inspection only, never writes
# --------------------------------------------------------------------------

def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="print the registry")
    ap.add_argument("--show", metavar="RUN_ID", help="summarise one run")
    args = ap.parse_args()

    if args.show:
        run = load_run(args.show)
        print(f"{run['run_id']}  ->  {run['run_dir']}")
        print(f"  probs {run['probs'].shape} {run['probs'].dtype}   "
              f"labels {run['labels'].shape}   ids {len(run['relpaths'])}")
        for key in ("features", "evidence", "uncertainty"):
            arr = run[key]
            print(f"  {key:<12}{'-' if arr is None else f'{arr.shape} {arr.dtype}'}")
        met = run["metrics"] or {}
        for key in ("accuracy", "balanced_accuracy", "macro_f1",
                    "auc_macro_ovr", "ece", "expected_cost", "status"):
            if key in met:
                print(f"  {key:<18}{met[key]}")
        return 0

    df = read_registry()
    if not args.list:
        print(f"{len(df)} run(s) in {_relative_to_root(REGISTRY_CSV)}; "
              "--list to print, --show RUN_ID for one run")
        return 0
    if df.empty:
        print(f"registry is empty ({REGISTRY_CSV})")
        return 0
    cols = ["run_id", "fold", "seed", "accuracy", "macro_f1", "auc_macro_ovr",
            "ece", "expected_cost", "status"]
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        print(df[cols].to_string(index=False))
    return 0


__all__ = ["RunWriter", "read_registry", "load_run", "env_info", "main",
           "source_hashes", "STATUS_OK", "STATUS_METRICS_FAILED",
           "REGISTRY_METRIC_COLUMNS", "BOOKKEEPING_KEYS"]
