import json
import requests
import time
import os
from itertools import combinations

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen3.5:9b"
OUTPUT_FILE = "diffraction_results_repaired.jsonl"
FAILED_FILE = "failed_pairs_rerun.log"
RERUN_CHECKPOINT = "rerun_checkpoint.txt"
DEWEY_FILE = "dewey.json"

PROMPT_TEMPLATE = """We are working with two unrelated topics: {topic1} and {topic2}. For this prompt, the definition of "probability cluster" is two concepts that have a specific probability of matching within the two topics. Find probability clusters that match both of these topics. Discard the highest and lowest probability, and return one or two of the remaining results of medium probability that these two topics have in common. If there are no matches, accept results of a slightly lower probability until you have results. Output format in json with fields: topic_1, topic_2, confidence using only the words "high", "medium", or "low", reasoning (may be free form, one or two sentences at most), cluster_1 and cluster_2 (Describe each cluster in two to three sentences explaining what the concept is and what its relation to the other domain is). Ensure all JSON field names are lowercase. cluster_1 should be the results for topic_1, and cluster_2 should be the results for topic_2. Respond with a json output and no other text. Return a single JSON object, not an array. Do not wrap the result in square brackets. Check the result for parsable json before returning - if the entire result is not parsable, that must be corrected before returning the final result."""

def load_dewey():
    with open(DEWEY_FILE, 'r') as f:
        divisions_raw = json.load(f)
    return {
        item['class']: item['description']
        for item in divisions_raw
        if int(item['class']) % 10 == 0
    }

def is_valid_record(record):
    required = ['topic_1', 'topic_2', 'confidence', 'reasoning', 'cluster_1', 'cluster_2']
    for field in required:
        value = record.get(field)
        if not value or (isinstance(value, str) and not value.strip()):
            return False
    return True

def find_needs_rerun(dewey_divisions):
    expected_pairs = {
        i: pair 
        for i, pair in enumerate(combinations(dewey_divisions.items(), 2))
    }
    
    completed = set()
    needs_rerun = set()
    
    with open(OUTPUT_FILE, 'r') as f:
        for line in f:
            try:
                record = json.loads(line)
                idx = record.get('pair_index')
                if idx is None:
                    continue
                if is_valid_record(record):
                    completed.add(idx)
                else:
                    needs_rerun.add(idx)
            except:
                pass
    
    missing = set(expected_pairs.keys()) - completed - needs_rerun
    needs_rerun |= missing
    
    print(f"Completed cleanly: {len(completed)}")
    print(f"Needs rerun (invalid/empty): {len(needs_rerun)}")
    print(f"Missing entirely: {len(missing)}")
    
    return needs_rerun, expected_pairs

def load_rerun_checkpoint():
    if os.path.exists(RERUN_CHECKPOINT):
        with open(RERUN_CHECKPOINT, 'r') as f:
            return set(int(x.strip()) for x in f.readlines())
    return set()

def save_rerun_checkpoint(completed_set):
    with open(RERUN_CHECKPOINT, 'w') as f:
        for idx in sorted(completed_set):
            f.write(f"{idx}\n")

def repair_record(record):
    string_fields = ['topic_1', 'topic_2', 'cluster_1', 'cluster_2', 'reasoning', 'confidence']
    for field in string_fields:
        if field in record and isinstance(record[field], list):
            if len(record[field]) == 1:
                record[field] = record[field][0]
            elif len(record[field]) > 1:
                record[field] = '\n'.join(str(item) for item in record[field])
    return record

def main():
    dewey_divisions = load_dewey()
    needs_rerun, expected_pairs = find_needs_rerun(dewey_divisions)
    
    if not needs_rerun:
        print("Nothing to rerun. Dataset is complete.")
        return
    
    # Load checkpoint of already rerun pairs
    already_rerun = load_rerun_checkpoint()
    remaining = needs_rerun - already_rerun
    
    print(f"Already rerun this session: {len(already_rerun)}")
    print(f"Remaining to rerun: {len(remaining)}")
    
    # Track pairs that fail twice - these are hard walls
    hard_walls = []
    
    with open(OUTPUT_FILE, 'a') as outfile:
        for idx in sorted(remaining):
            if idx not in expected_pairs:
                continue
                
            (code1, topic1), (code2, topic2) = expected_pairs[idx]
            result = None
            
            try:
                response = requests.post(OLLAMA_URL, json={
                    "model": MODEL,
                    "prompt": PROMPT_TEMPLATE.format(topic1=topic1, topic2=topic2),
                    "stream": False,
                }, timeout=300)
                
                result = response.json()
                raw = result.get('response', '')
                if not raw:
                    raw = result.get('thinking', '')
                
                json_start = raw.find('{')
                json_end = raw.rfind('}') + 1
                array_start = raw.find('[')
                if array_start >= 0 and (json_start < 0 or array_start < json_start):
                    json_start = array_start
                    json_end = raw.rfind(']') + 1
                
                raw = raw[json_start:json_end]
                parsed = json.loads(raw)
                
                if isinstance(parsed, list):
                    parsed = parsed[0]
                
                parsed = repair_record(parsed)
                parsed['code_1'] = code1
                parsed['code_2'] = code2
                parsed['pair_index'] = idx
                parsed['thinking'] = result.get('thinking', '')
                parsed['is_rerun'] = True
                
                if is_valid_record(parsed):
                    outfile.write(json.dumps(parsed) + '\n')
                    outfile.flush()
                    already_rerun.add(idx)
                    save_rerun_checkpoint(already_rerun)
                    print(f"Rerun success: pair {idx} ({topic1} / {topic2})")
                else:
                    # Valid JSON but empty content - hard wall
                    hard_walls.append({
                        'pair_index': idx,
                        'code_1': code1,
                        'topic_1': topic1,
                        'code_2': code2,
                        'topic_2': topic2
                    })
                    already_rerun.add(idx)
                    save_rerun_checkpoint(already_rerun)
                    print(f"Hard wall detected: pair {idx} ({topic1} / {topic2})")
                    
            except Exception as e:
                with open(FAILED_FILE, 'a') as errfile:
                    errfile.write(f"{idx},{code1},{code2},{str(e)}\n")
                print(f"Error on pair {idx}: {str(e)}")
            
            time.sleep(1)
    
    # Save hard walls separately - these are genuine topology data
    if hard_walls:
        with open('hard_walls.jsonl', 'w') as f:
            for wall in hard_walls:
                f.write(json.dumps(wall) + '\n')
        print(f"\nHard walls detected: {len(hard_walls)}")
        print("Saved to hard_walls.jsonl")
    
    print(f"\nRerun complete.")
    print(f"Successfully rerun: {len(already_rerun)}")
    print(f"Hard walls: {len(hard_walls)}")

if __name__ == "__main__":
    main()
