"""Small, checked intermediate records for a gated market fit."""

import hashlib
import json
from datetime import datetime, timezone

import numpy as np


def json_digest(record):
    payload = json.dumps(record, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def write_checked(path, record):
    payload = record | {"checkpoint_sha256": json_digest(record)}
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def read_checked(path):
    record = json.loads(path.read_text(encoding="utf-8"))
    expected = record.pop("checkpoint_sha256")
    if json_digest(record) != expected:
        raise ValueError(f"Checkpoint checksum mismatch: {path}")
    return record


def fit_row(model, result, sse, *, with_sigma_v=True):
    def finite(value):
        return float(value) if value is not None and np.isfinite(value) else None

    row = {"model": model, "success": bool(result.success), "sse": finite(sse), "loglik": finite(result.loglik)}
    if with_sigma_v:
        row["sigma_v"] = finite(result.params.sigma_v)
    return row


def write_fit_progress(path, provenance, models, *, dates, n_trades, observed_lr=None):
    record = {"schema_version": 1, "status": "preliminary_unbootstrapped", **provenance,
              "updated_at_utc": datetime.now(timezone.utc).isoformat(), "n_trades": n_trades,
              "n_wednesdays": len(dates), "first_observed_date": str(dates[0]), "last_observed_date": str(dates[-1]),
              "fits": models}
    if observed_lr is not None and np.isfinite(observed_lr):
        record["observed_lr"] = float(observed_lr)
    write_checked(path, record)
