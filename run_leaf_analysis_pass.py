import json
import requests
import argparse
import os
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "glm-5.1:cloud"
INPUT_FILE = "diffraction_final.jsonl"
OUTPUT_FILE = "traversal_map.jsonl"
FAILED_FILE = "traversal_failed.log"
CHECKPOINT_FILE = "traversal_checkpoint.txt"

# Thread-safe locks
output_lock = threading.Lock()
failed_lock = threading.Lock()
checkpoint_lock = threading.Lock()

PROMPT_TEMPLATE = """You are analyzing a single result from a semantic diffraction experiment. The result contains Qwen3.5:9b's thinking tokens showing how it navigated between two domains, and the structured output showing what it found.
Extract the following in JSON format:
{{
  "leaf_1": "the first domain as Qwen approached it",
  "leaf_2": "the second domain as Qwen approached it",
  "schema_node": "the abstract concept where the two domains met - the highest point of abstraction in the traversal",
  "path_1": ["list", "of", "concepts", "climbed", "from", "leaf_1", "to", "schema_node"],
  "path_2": ["list", "of", "concepts", "climbed", "from", "leaf_2", "to", "schema_node"],
  "traversal_depth": "estimated number of abstraction steps from leaves to schema node - shallow/medium/deep",
  "confidence": "how clearly the schema node is identifiable - clear/ambiguous/absent",
  "additional_information": "information that does not fit in the other categories that you deem important. One or two sentences at most."
}}
Only extract what is clearly present in the thinking tokens. If the traversal is unclear or the schema node is ambiguous, say so. Do not invent structure that isn't there. Respond with a json output and no other text. Return a single JSON object, not an array. Do not wrap the result in square brackets. Check the result for parsable json before returning - if the entire result is not parsable, that must be corrected before returning the final result.
Result:
{record}"""

def load_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, 'r') as f:
            return set(int(x.strip()) for x in f.readlines() if x.strip())
    return set()

def save_checkpoint(pair_index):
    with checkpoint_lock:
        with open(CHECKPOINT_FILE, 'a') as f:
            f.write(f"{pair_index}\n")

def write_output(output):
    with output_lock:
        with open(OUTPUT_FILE, 'a') as f:
            f.write(json.dumps(output) + '\n')
            f.flush()

def write_failed(pair_index, topic1, topic2, error):
    with failed_lock:
        with open(FAILED_FILE, 'a') as f:
            f.write(f"{pair_index},{topic1},{topic2},{error}\n")

def parse_response(raw):
    raw = raw.strip()
    if '```' in raw:
        parts = raw.split('```')
        if len(parts) >= 3:
            raw = parts[1]
            if raw.startswith('json'):
                raw = raw[4:]
            raw = raw.strip()

    json_start = raw.find('{')
    json_end = raw.rfind('}') + 1
    array_start = raw.find('[')

    if array_start >= 0 and (json_start < 0 or array_start < json_start):
        json_start = array_start
        json_end = raw.rfind(']') + 1

    if json_start < 0:
        raise ValueError("No JSON object found in response")

    raw = raw[json_start:json_end]
    parsed = json.loads(raw)

    if isinstance(parsed, list):
        parsed = parsed[0]

    return parsed

def analyze_record(record, include_thinking=False):
    if not include_thinking:
        record = {k: v for k, v in record.items() if k != 'thinking'}

    raw = ''
    try:
        response = requests.post(OLLAMA_URL, json={
            "model": MODEL,
            "prompt": PROMPT_TEMPLATE.format(record=json.dumps(record, indent=2)),
            "stream": False
        }, timeout=300)

        result = response.json()
        raw = result.get('response', '')
        if not raw:
            raw = result.get('thinking', '')

        return parse_response(raw)

    except Exception as e:
        raise Exception(f"API call failed. Raw was: {repr(raw[:200])} Error: {str(e)}")

def process_record(record, include_thinking, worker_id):
    pair_index = record.get('pair_index')
    topic1 = record.get('topic_1', 'unknown')
    topic2 = record.get('topic_2', 'unknown')

    try:
        analysis = analyze_record(record, include_thinking=include_thinking)

        output = {
            'pair_index': pair_index,
            'topic_1': topic1,
            'topic_2': topic2,
            'code_1': record.get('code_1'),
            'code_2': record.get('code_2'),
            'traversal': analysis
        }

        write_output(output)
        save_checkpoint(pair_index)
        print(f"[Worker {worker_id}] Completed pair {pair_index}: {topic1} / {topic2}")
        return True

    except Exception as e:
        write_failed(pair_index, topic1, topic2, str(e))
        print(f"[Worker {worker_id}] Failed pair {pair_index}: {str(e)}")
        return False

def main():
    parser = argparse.ArgumentParser(description='Analyze diffraction results with Kimi')
    parser.add_argument('--one', action='store_true', help='Run only the first unprocessed pair')
    parser.add_argument('--pair', type=int, help='Run a specific pair index')
    parser.add_argument('--include-thinking', action='store_true',
                       help='Include thinking tokens in analysis')
    parser.add_argument('--workers', type=int, default=1,
                       help='Number of parallel workers (default: 1)')
    args = parser.parse_args()

    completed = load_checkpoint()
    print(f"Previously completed: {len(completed)} pairs")

    records = []
    with open(INPUT_FILE, 'r') as f:
        for line in f:
            try:
                record = json.loads(line)
                records.append(record)
            except:
                pass

    print(f"Loaded {len(records)} records")

    if args.pair is not None:
        records = [r for r in records if r.get('pair_index') == args.pair]
        if not records:
            print(f"Pair {args.pair} not found")
            return
    elif args.one:
        records = [r for r in records if r.get('pair_index') not in completed][:1]
    else:
        records = [r for r in records if r.get('pair_index') not in completed]

    print(f"Records to process: {len(records)}")
    print(f"Workers: {args.workers}")

    if args.pair is not None or args.one:
        # Single record - run directly and print result
        if records:
            record = records[0]
            try:
                analysis = analyze_record(record, include_thinking=args.include_thinking)
                output = {
                    'pair_index': record.get('pair_index'),
                    'topic_1': record.get('topic_1', 'unknown'),
                    'topic_2': record.get('topic_2', 'unknown'),
                    'code_1': record.get('code_1'),
                    'code_2': record.get('code_2'),
                    'traversal': analysis
                }
                write_output(output)
                save_checkpoint(record.get('pair_index'))
                print(f"\nTraversal result:")
                print(json.dumps(analysis, indent=2))
            except Exception as e:
                print(f"Failed: {str(e)}")
        return

    # Multi-record run with thread pool
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                process_record,
                record,
                args.include_thinking,
                i % args.workers
            ): record
            for i, record in enumerate(records)
        }

        completed_count = 0
        failed_count = 0

        for future in as_completed(futures):
            if future.result():
                completed_count += 1
            else:
                failed_count += 1

            if (completed_count + failed_count) % 100 == 0:
                print(f"Progress: {completed_count} completed, {failed_count} failed, "
                      f"{len(records) - completed_count - failed_count} remaining")

    print(f"\nDone. Completed: {completed_count}, Failed: {failed_count}")
    print(f"Results in {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
