import json
import requests
import argparse
import os
import time

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "kimi-k3:cloud"
INPUT_FILE = "diffraction_final.jsonl"
OUTPUT_FILE = "kimi_analysis.jsonl"
FAILED_FILE = "kimi_failed.log"
CHECKPOINT_FILE = "kimi_checkpoint.txt"

PROMPT_TEMPLATE = """You are a research assistant analyzing results from a semantic diffraction experiment. The experiment probed Qwen3.5:9b by asking it to find medium-probability conceptual connections between two unrelated domains, discarding both obvious high-probability and noise-level low-probability connections.

Analyze this single result and surface any interesting findings about Qwen's thought process and what the result reveals about its latent space structure. Be concise.

Result:
{record}"""

def analyze_record(record, include_thinking=False):
    if not include_thinking:
        record = {k: v for k, v in record.items() if k != 'thinking'}

    response = requests.post(OLLAMA_URL, json={
        "model": MODEL,
        "prompt": PROMPT_TEMPLATE.format(record=json.dumps(record, indent=2)),
        "stream": False
    }, timeout=300)

    result = response.json()
    return result.get('response', '')

def load_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        with open(CHECKPOINT_FILE, 'r') as f:
            return set(int(x.strip()) for x in f.readlines() if x.strip())
    return set()

def save_checkpoint(pair_index):
    with open(CHECKPOINT_FILE, 'a') as f:
        f.write(f"{pair_index}\n")

def main():
    parser = argparse.ArgumentParser(description='Analyze diffraction results with Kimi')
    parser.add_argument('--one', action='store_true', help='Run only the first pair as a test')
    parser.add_argument('--pair', type=int, help='Run a specific pair index')
    parser.add_argument('--include-thinking', action='store_true', 
                       help='Include thinking tokens in analysis (uses more context)')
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
    
    # Filter based on args
    if args.pair is not None:
        records = [r for r in records if r.get('pair_index') == args.pair]
        if not records:
            print(f"Pair {args.pair} not found")
            return
    elif args.one:
        # Find first not yet completed
        records = [r for r in records if r.get('pair_index') not in completed][:1]
    else:
        records = [r for r in records if r.get('pair_index') not in completed]
    
    print(f"Records to process: {len(records)}")
    
    with open(OUTPUT_FILE, 'a') as outfile:
        for record in records:
            pair_index = record.get('pair_index')
            topic1 = record.get('topic_1', 'unknown')
            topic2 = record.get('topic_2', 'unknown')
            
            try:
                # Optionally include thinking tokens
                if not args.include_thinking and 'thinking' in record:
                    analysis_record = {k: v for k, v in record.items() if k != 'thinking'}
                else:
                    analysis_record = record
                
                analysis = analyze_record(analysis_record)
                
                output = {
                    'pair_index': pair_index,
                    'topic_1': topic1,
                    'topic_2': topic2,
                    'code_1': record.get('code_1'),
                    'code_2': record.get('code_2'),
                    'analysis': analysis
                }
                
                outfile.write(json.dumps(output) + '\n')
                outfile.flush()
                save_checkpoint(pair_index)
                
                print(f"Completed pair {pair_index}: {topic1} / {topic2}")
                
                if args.one:
                    print("\nAnalysis result:")
                    print(analysis)
                    break
                
                time.sleep(0.5)  # Rate limiting
                
            except Exception as e:
                with open(FAILED_FILE, 'a') as errfile:
                    errfile.write(f"{pair_index},{topic1},{topic2},{str(e)}\n")
                print(f"Failed pair {pair_index}: {str(e)}")
                continue
    
    print(f"\nDone. Results in {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
