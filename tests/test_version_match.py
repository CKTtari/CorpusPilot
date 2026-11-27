from searchdata.version_match import version_compatibility, assess_source_version


def test_explicit_version_bounds_and_unknowns():
    assert version_compatibility('1.5.3', minimum='2.2') == 'incompatible'
    assert version_compatibility('2.2.0', minimum='2.2') == 'compatible'
    assert version_compatibility('3.0', minimum='2.2', maximum_exclusive='3.0') == 'incompatible'
    assert version_compatibility(None, minimum='2.2') == 'unknown'
    assert version_compatibility('not-a-version', minimum='2.2') == 'unknown'
    assert version_compatibility('1.5.3') == 'unknown'


def test_source_version_requires_matching_package_and_evidence():
    source = {'package': 'library', 'document_version': '1.5'}
    evidence = {'package': 'library', 'minimum_version': '2.2', 'evidence_url': 'https://docs.example/release'}
    assert assess_source_version([evidence], source)['status'] == 'incompatible'
    assert assess_source_version([{**evidence, 'evidence_url': ''}], source)['status'] == 'unknown'
    assert assess_source_version([{**evidence, 'package': 'other'}], source)['status'] == 'unknown'
