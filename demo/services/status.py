from demo.registry import registry, ROOT
from . import artifacts, results


def system_status():
    entries = registry()
    for e in entries.values():
        e["analysis_available"] = all((ROOT / p).is_file() for p in e["sources"])
        if e["analysis_available"]:
            try:
                results.evaluation(e)
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                e["analysis_available"] = False
        e["availability"] = "analysis_only" if e["analysis_available"] else "unavailable"
        if e["artifact"]:
            try:
                _, meta, provenance = artifacts.load(e)
                e.update(availability="ready", features=meta[e["schema"]], provenance=provenance)
            except artifacts.ArtifactError as exc:
                e["warning"] = str(exc)
    return dict(models=entries, datasets={k:(ROOT / "data" / f).is_file() for k,f in results.DATA.items()},
                figures=results.figures())
