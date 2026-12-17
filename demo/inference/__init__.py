"""Application-facing single-booking API. No fitting or evaluation."""
from math import isfinite
import numpy as np
from demo.registry import LIVE, registry, defaults
from demo.services import artifacts, results
from .booking import BookingInput, normalize, frame


def _regression(entry, bundle, X):
    voter = bundle["voter"]
    if "member" in entry:
        pred = voter.named_estimators_[entry["member"]].predict(X)
    elif entry["id"] == "hybrid":
        from src.regression.hybrid_residual_model import add_base_prediction
        base = voter.predict(X)
        pred = base + bundle["weight"] * bundle["residual"].predict(add_base_prediction(X, base))
    elif entry["id"] == "voting":
        pred = voter.predict(X)
    else:
        raise ValueError("Unknown regression adapter")
    nights = int(X.StaysInWeekendNights.iloc[0] + X.StaysInWeekNights.iloc[0])
    adr = float(pred[0])
    if not isfinite(adr):
        raise ValueError("Invalid ADR output")
    return dict(adr=adr, nights=nights, accommodation_cost=adr*nights)


def _classification(model, X):
    index, = np.flatnonzero(model.classes_ == 1)
    label = int(model.predict(X)[0])
    p = float(model.predict_proba(X)[0, index])
    if label not in (0, 1) or not 0 <= p <= 1:
        raise ValueError("Invalid classifier response")
    return dict(canceled=bool(label), probability=p)


def _one(entries, task, mid, values, errors):
    out = dict(model=mid, warnings=[])
    if not isinstance(mid, str) or mid not in entries or entries[mid]["task"] != task:
        return dict(out, status="invalid", error=f"Choose a supported {task} model.")
    entry = entries[mid]
    out.update(display=entry["display"], selection=entry["selection"])
    try:
        out["evaluation"] = results.evaluation(entry)
    except Exception as exc:
        out["warnings"].append(f"Historical evaluation unavailable: {exc}")
    if not entry["artifact"]:
        return dict(out, status="analysis_only")
    try:
        obj, meta, provenance = artifacts.load(entry)
        out["provenance"] = provenance
        if provenance["changed_sources"]:
            out["warnings"].append("Historical files changed or disappeared since generation. "
                                   "Check provenance before interpreting recorded metrics.")
        X = frame(values, errors, entry, obj, meta)
    except artifacts.ArtifactError as exc:
        out["warnings"].append(str(exc))
        return dict(out, status="unavailable", error=str(exc))
    except ValueError as exc:
        return dict(out, status="invalid", error=str(exc))
    except Exception as exc:
        return dict(out, status="failed", error=f"Check the {mid} input schema: {exc}")
    try:
        if task == "regression":
            out.update(_regression(entry, obj, X))
        elif task == "classification":
            out.update(_classification(obj, X))
        else:
            label = int(obj.historical_labels_[int(obj.predict(X)[0])])
            out["cluster"] = label
            try:
                out.update(results.profile(label))
            except Exception as exc:
                out["warnings"].append(f"Profile unavailable: {exc}")
        return dict(out, status="ok")
    except Exception as exc:
        return dict(out, status="failed", error=f"Check the {mid} pipeline: {exc}")


def analyze_booking(booking: BookingInput, model_selection=None, comparison_options=None):
    """Omit selection for defaults. An explicit mapping requests only its tasks."""
    entries = registry()
    selected = defaults(entries) if model_selection is None else dict(model_selection)
    comparisons = comparison_options or {}
    values, errors = normalize(booking)
    report = dict(booking=values, selected=selected, tasks={}, warnings=[], errors={})
    if "ArrivalDate" in values:
        try:
            start, end = results.date_bounds()
            if not start <= values["ArrivalDate"] <= end:
                report["warnings"].append(f"Arrival outside historical range {start} to {end}. Predictions extrapolate.")
        except Exception as exc:
            report["warnings"].append(f"Historical dates unavailable: {exc}")
    for task, mid in selected.items():
        if task not in LIVE:
            report["errors"][task] = "Unsupported live task."
            continue
        row = _one(entries, task, mid, values, errors)
        report["tasks"][task] = row
        if "error" in row:
            report["errors"][task] = row["error"]
        row["comparisons"] = {}
        others = comparisons.get(task, [])
        if not isinstance(others, (list, tuple)) or not all(isinstance(i,str) for i in others):
            row["warnings"].append("Choose comparison models as a list of IDs.")
            others = []
        for other in others:
            if task == "clustering":
                row["warnings"].append("Live cluster comparisons are unsupported.")
                break
            if other != mid and other not in row["comparisons"]:
                row["comparisons"][other] = _one(entries, task, other, values, errors)
        for result in [row, *row["comparisons"].values()]:
            report["warnings"].extend(result["warnings"])
    return report
