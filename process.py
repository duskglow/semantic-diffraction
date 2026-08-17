import requests
import json
import itertools
import os
import time

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen3.5:9b"
OUTPUT_FILE = "diffraction_results.jsonl"
FAILED_FILE = "failed_pairs.log"
CHECKPOINT_FILE = "checkpoint.txt"
DEWEY_FILE = "dewey.json"

PROMPT_TEMPLATE = """We are working with two unrelated topics: {topic1} and {topic2}. For this prompt, the definition of "probability cluster" is two concepts that have a specific probability of matching within the two topics. Find probability clusters that match both of these topics. Discard the highest and lowest probability, and return one or two of the remaining results of medium probability that these two topics have in common. If there are no matches, accept results of a slightly lower probability until you have results. Output format in json with fields: topic_1, topic_2, confidence using only the words "high", "medium", or "low", reasoning (may be free form, one or two sentences at most), cluster_1 and cluster_2 (Describe each cluster in two to three sentences explaining what the concept is and what its relation to the other domain is). Ensure all JSON field names are lowercase.  cluster_1 should be the results for topic_1, and cluster_2 should be the results for topic_2.  Respond with a json output and no other text. Return a single JSON object, not an array. Do not wrap the result in square brackets. Check the result for parsable json before returning - if the entire result is not parsable, that must be corrected before returning the final result."""

def load_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, 'r') as f:
            return int(f.read().strip())
    return 0

def save_checkpoint(index):
    with open(CHECKPOINT_FILE, 'w') as f:
        f.write(str(index))

def main():
    # Load and filter Dewey divisions
    with open(DEWEY_FILE, 'r') as f:
        divisions_raw = json.load(f)

    dewey_divisions = {
        item['class']: item['description']
        for item in divisions_raw
        if int(item['class']) % 10 == 0
    }

    pairs = list(itertools.combinations(dewey_divisions.items(), 2))

    print(f"Loaded {len(dewey_divisions)} divisions, {len(pairs)} pairs to process")

    # Load checkpoint
    start_index = load_checkpoint()
    if start_index > 0:
        print(f"Resuming from pair {start_index}")

    with open(OUTPUT_FILE, 'a') as outfile:
        for i, ((code1, topic1), (code2, topic2)) in enumerate(pairs):
            if i < start_index:
                continue

            try:
                response = requests.post(OLLAMA_URL, json={
                    "model": MODEL,
                    "prompt": PROMPT_TEMPLATE.format(topic1=topic1, topic2=topic2),
                    "stream": False,
                }, timeout=300)

                result = response.json()

                print(f"Status: {response.status_code}")
                print(f"Full result keys: {result.keys()}")
                print(f"Thinking length: {len(result.get('thinking', ''))}")
                print(f"Response length: {len(result.get('response', ''))}")
                print(f"Done reason: {result.get('done_reason', '')}")

                raw = result.get('response', '')
                if not raw:
                    raw = result.get('thinking', '')

                json_start = raw.find('{')
                json_end = raw.rfind('}') + 1

                # check for array first
                array_start = raw.find('[')
                if array_start >= 0 and (json_start < 0 or array_start < json_start):
                    json_start = array_start
                    json_end = raw.rfind(']') + 1

                raw = raw[json_start:json_end]
                parsed = json.loads(raw)

                # if model returned array, take first item
                if isinstance(parsed, list):
                    parsed = parsed[0]
                
                thinking = result.get('thinking', '')
                parsed['code_1'] = code1
                parsed['code_2'] = code2
                parsed['pair_index'] = i
                parsed['thinking'] = thinking

                outfile.write(json.dumps(parsed) + '\n')
                outfile.flush()

                save_checkpoint(i + 1)

                if i % 100 == 0:
                    print(f"Progress: {i}/{len(pairs)} pairs completed ({100*i//len(pairs)}%)")

                time.sleep(1)
            except Exception as e:
                with open(FAILED_FILE, 'a') as errfile:
                    errfile.write(f"{i},{code1},{code2},{str(e)}\n")
                continue

    print(f"Complete. Results in {OUTPUT_FILE}")
    # Clean up checkpoint on successful completion
    if os.path.exists(CHECKPOINT_FILE):
        os.remove(CHECKPOINT_FILE)

if __name__ == "__main__":
    main()
