from searchdata.source_routing import resolve_sources


def test_runtime_evidence_substitutes_unique_compatible_version():
    catalog = [{'id': 'v1', 'kind': 'documentation', 'package': 'pandas', 'document_version': '1.5'},
               {'id': 'v2', 'kind': 'documentation', 'package': 'pandas', 'document_version': '2.2'}]
    requirements = [{'package': 'pandas', 'minimum_version': '1.5', 'maximum_version_exclusive': '1.6',
                     'evidence_url': 'runtime-manifest:test'}]
    selected, substitutions = resolve_sources(['v2'], catalog, requirements)
    assert selected == ['v1']
    assert substitutions[0]['proposed'] == 'v2'
    assert resolve_sources(['v2'], catalog, [])[0] == ['v2']
