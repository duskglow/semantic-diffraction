import json
from collections import defaultdict

def is_valid_record(record):
    required = ['topic_1', 'topic_2', 'reasoning', 'cluster_1', 'cluster_2']
    for field in required:
        value = record.get(field)
        if not value or (isinstance(value, str) and not value.strip()):
            return False
    return True

def repair_record(record):
    string_fields = ['topic_1', 'topic_2', 'cluster_1', 'cluster_2', 'reasoning', 'confidence']
    for field in string_fields:
        if field in record and isinstance(record[field], list):
            if len(record[field]) == 1:
                record[field] = record[field][0]
            elif len(record[field]) > 1:
                record[field] = '\n'.join(str(item) for item in record[field])
    return record

# Read ALL source files into one pool
all_records = defaultdict(list)

source_files = [
    'diffraction_results.jsonl',
    'diffraction_results_repaired.jsonl',
]

for source in source_files:
    try:
        with open(source, 'r') as f:
            for line in f:
                try:
                    record = json.loads(line)
                    idx = record.get('pair_index')
                    if idx is not None:
                        all_records[idx].append(record)
                except:
                    pass
        print(f"Read {source}")
    except FileNotFoundError:
        print(f"Not found: {source}")

# For each pair index, pick the best record
final_records = {}
for idx, versions in all_records.items():
    # Repair all versions
    repaired = [repair_record(v) for v in versions]
    # Prefer valid over invalid
    valid = [r for r in repaired if is_valid_record(r)]
    if valid:
        final_records[idx] = valid[-1]  # take latest valid
    else:
        final_records[idx] = repaired[-1]  # take latest even if invalid

valid_count = sum(1 for r in final_records.values() if is_valid_record(r))
invalid_count = len(final_records) - valid_count

print(f"\nFinal dataset:")
print(f"Total unique pairs: {len(final_records)}")
print(f"Valid records: {valid_count}")
print(f"Still invalid: {invalid_count}")

# Write clean final file
with open('diffraction_final.jsonl', 'w') as f:
    for record in sorted(final_records.values(), key=lambda x: x['pair_index']):
        f.write(json.dumps(record) + '\n')

# Write invalid separately for inspection
with open('diffraction_invalid.jsonl', 'w') as f:
    for record in sorted(final_records.values(), key=lambda x: x['pair_index']):
        if not is_valid_record(record):
            f.write(json.dumps(record) + '\n')

print(f"\nWritten to diffraction_final.jsonl")
print(f"Invalid records in diffraction_invalid.jsonl")
