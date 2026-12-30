from schema import (
    CATEGORICAL_COLS, NUMERIC_COLS, FEATURES, EXCLUDED_COLUMNS,
    EXPECTED_ROWS, EXPECTED_COLUMNS, EXPECTED_SHA256,
)


def test_schema_counts_and_uniqueness():
    assert len(NUMERIC_COLS) == 33
    assert len(CATEGORICAL_COLS) == 18
    assert len(FEATURES) == 51
    assert len(set(FEATURES)) == len(FEATURES)
    assert not set(FEATURES).intersection(EXCLUDED_COLUMNS)


def test_audited_dataset_fingerprint_contract():
    assert EXPECTED_ROWS == 1659
    assert EXPECTED_COLUMNS == 54
    assert len(EXPECTED_SHA256) == 64
