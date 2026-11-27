"""Resolve model-proposed sources against explicit runtime constraints."""
from searchdata.version_match import assess_source_version


def resolve_sources(source_ids, catalog, requirements):
    by_id = {source['id']: source for source in catalog}
    selected, substitutions = [], []
    for source_id in source_ids:
        source = by_id[source_id]
        check = assess_source_version(requirements, source)
        candidate = source_id
        if check['status'] == 'incompatible' and source.get('package'):
            matches = [s for s in catalog if s.get('kind') == source.get('kind') and
                       s.get('package') == source['package'] and
                       assess_source_version(requirements, s)['status'] == 'compatible']
            if len(matches) == 1:
                candidate = matches[0]['id']
                substitutions.append({'proposed': source_id, 'selected': candidate,
                                      'reason': 'explicit_runtime_constraint'})
        if candidate not in selected:
            selected.append(candidate)
    return selected, substitutions
