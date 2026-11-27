"""Compare explicit, source-backed version constraints with candidate source versions."""
from packaging.version import InvalidVersion, Version


def version_compatibility(source_version: str | None, minimum: str | None = None,
                          maximum_exclusive: str | None = None) -> str:
    """Return compatible, incompatible, or unknown; missing evidence is not a match."""
    if not source_version or not (minimum or maximum_exclusive):
        return 'unknown'
    try:
        version = Version(source_version)
        if minimum and version < Version(minimum):
            return 'incompatible'
        if maximum_exclusive and version >= Version(maximum_exclusive):
            return 'incompatible'
    except InvalidVersion:
        return 'unknown'
    return 'compatible'


def assess_source_version(requirements: list[dict], source: dict) -> dict:
    """Evaluate only matching package constraints carrying an explicit evidence location."""
    relevant = [r for r in requirements if r.get('package') == source.get('package') and r.get('evidence_url')]
    if not source.get('package') or not relevant:
        return {'status': 'unknown', 'evidence_urls': []}
    verdicts = [version_compatibility(source.get('document_version'), r.get('minimum_version'), r.get('maximum_version_exclusive')) for r in relevant]
    status = 'incompatible' if 'incompatible' in verdicts else 'compatible' if all(x == 'compatible' for x in verdicts) else 'unknown'
    return {'status': status, 'evidence_urls': [r['evidence_url'] for r in relevant]}
