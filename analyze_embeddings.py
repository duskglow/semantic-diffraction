import json
import requests
import numpy as np
from collections import defaultdict, Counter

OLLAMA_URL = "http://localhost:11434/api/embeddings"
EMBED_MODEL = "nomic-embed-text"
TRAVERSAL_FILE = "traversal_map.jsonl"
OUTPUT_DIR = "analysis_070"

import os
os.makedirs(OUTPUT_DIR, exist_ok=True)

def get_embedding(text):
    response = requests.post(OLLAMA_URL, json={
        'model': EMBED_MODEL,
        'prompt': text
    })
    return response.json()['embedding']

def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

def load_traversal_data():
    records = []
    with open(TRAVERSAL_FILE, 'r') as f:
        for line in f:
            try:
                records.append(json.loads(line))
            except:
                pass
    return records

def get_class_distance(record):
    try:
        code1 = int(record.get('code_1', 0))
        code2 = int(record.get('code_2', 0))
        return abs(code1 // 100 - code2 // 100)
    except:
        return 0

def cluster_nodes(unique_nodes, threshold=0.70):
    print(f"Embedding {len(unique_nodes)} unique nodes...")
    embeddings = {}
    for i, node in enumerate(unique_nodes):
        embeddings[node] = get_embedding(node)
        if i % 100 == 0:
            print(f"  Embedded {i}/{len(unique_nodes)}")

    print("Clustering by cosine similarity...")
    clusters = []
    assigned = set()

    for node1 in unique_nodes:
        if node1 in assigned:
            continue
        cluster = [node1]
        assigned.add(node1)
        for node2 in unique_nodes:
            if node2 in assigned:
                continue
            sim = cosine_similarity(embeddings[node1], embeddings[node2])
            if sim >= threshold:
                cluster.append(node2)
                assigned.add(node2)
        clusters.append(cluster)

    return clusters, embeddings

def main():
    print("Loading traversal data...")
    records = load_traversal_data()
    print(f"Loaded {len(records)} records")

    # Extract schema nodes with metadata
    schema_node_data = []
    waypoint_data = []
    depth_data = []
    hard_walls = []

    for record in records:
        traversal = record.get('traversal', {})
        distance = get_class_distance(record)
        
        node = traversal.get('schema_node', '').strip()
        confidence = traversal.get('confidence', '')
        depth = traversal.get('traversal_depth', '')

        if node:
            schema_node_data.append({
                'node': node,
                'distance': distance,
                'pair_index': record.get('pair_index'),
                'topic_1': record.get('topic_1'),
                'topic_2': record.get('topic_2'),
                'confidence': confidence
            })

        # Waypoints - intermediate path concepts
        for path_key in ['path_1', 'path_2']:
            path = traversal.get(path_key, [])
            if len(path) > 2:
                for concept in path[1:-1]:
                    waypoint_data.append({
                        'concept': concept,
                        'distance': distance
                    })

        # Depth data
        depth_map = {'shallow': 1, 'medium': 2, 'deep': 3}
        depth_val = depth_map.get(depth, 0)
        if depth_val:
            depth_data.append({
                'distance': distance,
                'depth': depth_val
            })

        # Hard walls
        if confidence == 'absent':
            hard_walls.append(record)

    # --- Schema node clustering ---
    print("\nClustering schema nodes...")
    unique_nodes = list(set(d['node'] for d in schema_node_data))
    print(f"Unique schema nodes before clustering: {len(unique_nodes)}")

    clusters, embeddings = cluster_nodes(unique_nodes, threshold=0.85)
    
    # Build canonical mapping
    canonical = {}
    for cluster in clusters:
        # Pick most frequent member as canonical label
        freq = Counter(d['node'] for d in schema_node_data if d['node'] in cluster)
        label = freq.most_common(1)[0][0] if freq else cluster[0]
        for node in cluster:
            canonical[node] = label

    print(f"Unique schema nodes after clustering: {len(clusters)}")

    # Save cluster mapping
    with open(f'{OUTPUT_DIR}/node_clusters.jsonl', 'w') as f:
        for cluster in sorted(clusters, key=len, reverse=True):
            freq = Counter(d['node'] for d in schema_node_data if d['node'] in cluster)
            f.write(json.dumps({
                'canonical': canonical[cluster[0]],
                'members': cluster,
                'size': len(cluster),
                'total_appearances': sum(freq.values())
            }) + '\n')

    # --- Schema node frequency with clustering ---
    weighted = defaultdict(float)
    raw_count = Counter()
    distance_distribution = defaultdict(list)

    for d in schema_node_data:
        canon = canonical.get(d['node'], d['node'])
        weighted[canon] += (d['distance'] + 1)
        raw_count[canon] += 1
        distance_distribution[canon].append(d['distance'])

    ranked = sorted(weighted.items(), key=lambda x: x[1], reverse=True)

    with open(f'{OUTPUT_DIR}/schema_node_frequency.jsonl', 'w') as f:
        for node, weight in ranked:
            distances = distance_distribution[node]
            f.write(json.dumps({
                'schema_node': node,
                'weighted_frequency': round(weight, 2),
                'raw_count': raw_count[node],
                'avg_class_distance': round(sum(distances)/len(distances), 2),
                'max_class_distance': max(distances),
                'appears_at_max_distance': max(distances) == 9
            }) + '\n')

    print(f"\nTop 20 schema nodes (clustered, weighted by distance):")
    for node, weight in ranked[:20]:
        distances = distance_distribution[node]
        avg_dist = sum(distances)/len(distances)
        print(f"  {weight:8.1f} ({raw_count[node]:4d}x, avg dist {avg_dist:.1f}) {node}")

    # --- Waypoint frequency ---
    waypoint_weighted = defaultdict(float)
    waypoint_count = Counter()

    for d in waypoint_data:
        waypoint_weighted[d['concept']] += (d['distance'] + 1)
        waypoint_count[d['concept']] += 1

    waypoint_ranked = sorted(waypoint_weighted.items(), key=lambda x: x[1], reverse=True)

    with open(f'{OUTPUT_DIR}/waypoint_frequency.jsonl', 'w') as f:
        for concept, weight in waypoint_ranked[:500]:
            f.write(json.dumps({
                'concept': concept,
                'weighted_frequency': round(weight, 2),
                'raw_count': waypoint_count[concept]
            }) + '\n')

    print(f"\nTop 20 waypoints:")
    for concept, weight in waypoint_ranked[:20]:
        print(f"  {weight:8.1f} ({waypoint_count[concept]:4d}x) {concept}")

    # --- Depth by distance ---
    by_distance = defaultdict(list)
    for d in depth_data:
        by_distance[d['distance']].append(d['depth'])

    print(f"\nAverage traversal depth by class distance:")
    with open(f'{OUTPUT_DIR}/depth_by_distance.jsonl', 'w') as f:
        for distance in sorted(by_distance.keys()):
            values = by_distance[distance]
            avg = sum(values) / len(values)
            result = {
                'class_distance': distance,
                'avg_traversal_depth': round(avg, 3),
                'sample_count': len(values)
            }
            f.write(json.dumps(result) + '\n')
            print(f"  Distance {distance}: {avg:.3f} ({len(values)} pairs)")

    # --- Hard walls ---
    print(f"\nHard walls (confidence=absent): {len(hard_walls)}")
    with open(f'{OUTPUT_DIR}/hard_walls.jsonl', 'w') as f:
        for record in hard_walls:
            f.write(json.dumps(record) + '\n')
            print(f"  Pair {record['pair_index']}: {record['topic_1']} / {record['topic_2']}")

    print(f"\nAll analysis written to {OUTPUT_DIR}/")
    print(f"  schema_node_frequency.jsonl — ranked schema nodes")
    print(f"  node_clusters.jsonl — semantic clusters")
    print(f"  waypoint_frequency.jsonl — path waypoints")
    print(f"  depth_by_distance.jsonl — depth vs distance")
    print(f"  hard_walls.jsonl — traversal failures")

if __name__ == "__main__":
    main()
