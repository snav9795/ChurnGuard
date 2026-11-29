"""Acquire and validate a pinned copy of the original IBM Telco dataset."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import tempfile
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

SOURCE_COMMIT = 'd5371f5d83a446ad5673cbcca3b814b926491f8a'
SOURCE_URL = (
    'https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/'
    + SOURCE_COMMIT + '/data/Telco-Customer-Churn.csv'
)
MAX_BYTES = 5_000_000
COLUMNS = (
    'customerID', 'gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
    'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
    'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
    'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod',
    'MonthlyCharges', 'TotalCharges', 'Churn',
)


def validate_csv(content: bytes, *, expected_rows: int = 7043) -> dict:
    """Check the source schema and preserve legitimate blank TotalCharges."""
    reader = csv.DictReader(io.StringIO(content.decode('utf-8-sig'), newline=''))
    if tuple(reader.fieldnames or ()) != COLUMNS:
        raise ValueError('Unexpected dataset schema; the file was not accepted.')
    identifiers = set()
    targets = Counter()
    blanks = 0
    row_count = 0
    for line, row in enumerate(reader, 2):
        row_count += 1
        if None in row or any(value is None for value in row.values()):
            raise ValueError(f'Malformed CSV record at line {line}.')
        if not row['customerID'] or row['customerID'] in identifiers:
            raise ValueError(f'Missing or duplicate customer identifier at line {line}.')
        identifiers.add(row['customerID'])
        if row['Churn'] not in {'Yes', 'No'}:
            raise ValueError(f'Invalid target at line {line}.')
        targets[row['Churn']] += 1
        try:
            tenure = int(row['tenure'])
            senior = int(row['SeniorCitizen'])
            monthly = float(row['MonthlyCharges'])
            if tenure < 0 or senior not in {0, 1} or not math.isfinite(monthly) or monthly < 0:
                raise ValueError('Invalid numeric input.')
            if row['TotalCharges'].strip():
                total = float(row['TotalCharges'])
                if not math.isfinite(total) or total < 0:
                    raise ValueError('Invalid total charge.')
            else:
                if tenure != 0:
                    raise ValueError('Blank total charge outside zero-tenure records.')
                blanks += 1
        except (ValueError, OverflowError) as error:
            raise ValueError(f'Invalid numeric value at line {line}.') from error
    if row_count != expected_rows:
        raise ValueError(f'Expected {expected_rows} rows; received {row_count}.')
    if set(targets) != {'Yes', 'No'}:
        raise ValueError('The dataset must contain both target classes.')
    return {
        'row_count': row_count,
        'column_count': len(COLUMNS),
        'columns': list(COLUMNS),
        'unique_customer_ids': len(identifiers),
        'duplicate_customer_ids': row_count - len(identifiers),
        'target_counts': dict(sorted(targets.items())),
        'blank_total_charges': blanks,
        'blank_total_charges_policy': 'Preserved in raw data; learn imputation only from training folds.',
    }


def download() -> bytes:
    request = urllib.request.Request(SOURCE_URL, headers={'User-Agent': 'ChurnGuard/0.1'})
    with urllib.request.urlopen(request, timeout=45) as response:
        content = response.read(MAX_BYTES + 1)
    if len(content) > MAX_BYTES:
        raise ValueError('Source exceeds the expected download size limit.')
    return content


def atomic_write(path: Path, content: bytes) -> None:
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix='.acquire-')
    try:
        with os.fdopen(descriptor, 'wb') as stream:
            stream.write(content)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def acquire(output_dir: Path) -> dict:
    content = download()
    inventory = validate_csv(content)
    digest = hashlib.sha256(content).hexdigest()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = output_dir / 'Telco-Customer-Churn.csv'
    manifest = output_dir / 'provenance.json'
    if dataset.exists() and hashlib.sha256(dataset.read_bytes()).hexdigest() != digest:
        raise ValueError('An existing dataset differs from the pinned source; it was not overwritten.')
    if manifest.exists():
        previous = json.loads(manifest.read_text(encoding='utf-8'))
        if previous.get('sha256') != digest or previous.get('source_url') != SOURCE_URL:
            raise ValueError('Existing provenance differs from the pinned source; it was not overwritten.')
        if not dataset.exists():
            atomic_write(dataset, content)
        return previous
    record = {
        'source_url': SOURCE_URL,
        'source_commit': SOURCE_COMMIT,
        'retrieved_at': datetime.now(timezone.utc).isoformat(),
        'filename': dataset.name,
        'sha256': digest,
        'byte_count': len(content),
        **inventory,
    }
    if not dataset.exists():
        atomic_write(dataset, content)
    atomic_write(manifest, (json.dumps(record, indent=2) + '\n').encode('utf-8'))
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=Path('data/raw'))
    arguments = parser.parse_args()
    print(json.dumps(acquire(arguments.output_dir), indent=2))


if __name__ == '__main__':
    main()
