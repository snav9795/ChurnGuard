"""Behavioral checks for invalid sources, preservation and repeat acquisition."""
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from churnguard.data.acquire import COLUMNS, acquire, validate_csv


def sample(rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=COLUMNS)
    writer.writeheader()
    for overrides in rows:
        row = dict.fromkeys(COLUMNS, 'No')
        row.update(customerID='a', tenure='1', SeniorCitizen='0',
                   MonthlyCharges='25', TotalCharges='25', Churn='No')
        row.update(overrides)
        writer.writerow(row)
    return stream.getvalue().encode()


VALID = sample([{'customerID': 'a', 'tenure': '0', 'TotalCharges': ' '},
                {'customerID': 'b', 'Churn': 'Yes'}])


class ValidationTests(unittest.TestCase):
    def test_preserves_blank_total_for_zero_tenure(self):
        result = validate_csv(VALID, expected_rows=2)
        self.assertEqual(result['blank_total_charges'], 1)
        self.assertEqual(result['target_counts'], {'No': 1, 'Yes': 1})

    def test_rejects_duplicate_identifier(self):
        data = sample([{'customerID': 'a'}, {'customerID': 'a', 'Churn': 'Yes'}])
        with self.assertRaisesRegex(ValueError, 'duplicate customer'):
            validate_csv(data, expected_rows=2)

    def test_rejects_unknown_target(self):
        with self.assertRaisesRegex(ValueError, 'Invalid target'):
            validate_csv(sample([{'Churn': 'unknown'}]), expected_rows=1)

    def test_rejects_html_and_truncated_schema(self):
        with self.assertRaisesRegex(ValueError, 'schema'):
            validate_csv(b'<html>Unavailable</html>')

    def test_rejects_missing_total_with_positive_tenure(self):
        with self.assertRaisesRegex(ValueError, 'numeric'):
            validate_csv(sample([{'TotalCharges': ' '}]), expected_rows=1)

    def test_rejects_nonfinite_numeric_values(self):
        with self.assertRaisesRegex(ValueError, 'numeric'):
            validate_csv(sample([{'MonthlyCharges': 'NaN'}]), expected_rows=1)

    def test_rejects_incomplete_row_count(self):
        with self.assertRaisesRegex(ValueError, 'Expected 7043'):
            validate_csv(VALID)


class AcquisitionTests(unittest.TestCase):
    def test_invalid_download_leaves_no_dataset(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch('churnguard.data.acquire.download', return_value=b'<html>error</html>'):
                with self.assertRaises(ValueError):
                    acquire(Path(folder))
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_conflicting_existing_file_is_preserved(self):
        with tempfile.TemporaryDirectory() as folder:
            dataset = Path(folder) / 'Telco-Customer-Churn.csv'
            dataset.write_bytes(b'keep existing file')
            with patch('churnguard.data.acquire.download', return_value=VALID), patch(
                    'churnguard.data.acquire.validate_csv', return_value={'row_count': 2}):
                with self.assertRaisesRegex(ValueError, 'not overwritten'):
                    acquire(Path(folder))
            self.assertEqual(dataset.read_bytes(), b'keep existing file')

    def test_repeat_run_preserves_provenance_timestamp(self):
        with tempfile.TemporaryDirectory() as folder:
            with patch('churnguard.data.acquire.download', return_value=VALID), patch(
                    'churnguard.data.acquire.validate_csv', return_value={'row_count': 2}):
                first = acquire(Path(folder))
                second = acquire(Path(folder))
            self.assertEqual(first, second)
            self.assertEqual((Path(folder) / 'Telco-Customer-Churn.csv').read_bytes(), VALID)


if __name__ == '__main__':
    unittest.main()
