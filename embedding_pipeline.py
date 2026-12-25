"""Index mission documents using overlapping character windows."""
import argparse
import os
import hashlib
from pathlib import Path
import chromadb
from openai import OpenAI

EMBED_MODEL = 'text-embedding-3-small'

def chunk_text(text, chunk_size=1200, chunk_overlap=200):
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError('Require 0 <= overlap < chunk size')
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + chunk_size])
        if start + chunk_size >= len(text):
            break
        start += chunk_size - chunk_overlap
    return chunks

def mission_for(path):
    name = ''.join(c for c in str(path).lower() if c.isalnum())
    for key, mission in [('apollo11', 'Apollo 11'), ('apollo13', 'Apollo 13'), ('challenger', 'Challenger'), ('sts51l', 'Challenger')]:
        if key in name:
            return mission
    raise ValueError(f'Cannot identify mission for {path}; place it in a mission-named folder.')

def collection_at(directory, name):
    return chromadb.PersistentClient(path=str(directory)).get_or_create_collection(name=name, configuration={'hnsw': {'space': 'cosine'}})

def stats(collection):
    metadata = collection.get(include=['metadatas'])['metadatas'] or []
    print(f'Chunks: {collection.count()} | Source documents: {len({m["source"] for m in metadata})}')
    for mission in sorted({m['mission'] for m in metadata}):
        print(mission, sum(m['mission'] == mission for m in metadata))

def ingest(data_dir, collection, chunk_size, chunk_overlap, update_mode):
    chunk_text('', chunk_size, chunk_overlap)
    paths = sorted(Path(data_dir).rglob('*.txt'))
    if not paths:
        raise ValueError('No NASA text files found. Supply the original mission corpus.')
    client = OpenAI()
    for path in paths:
        source = path.relative_to(data_dir).as_posix()
        mission = mission_for(source)
        raw = path.read_text(encoding='utf-8-sig', errors='replace')
        digest = hashlib.sha256(raw.encode()).hexdigest()
        old = collection.get(where={'source': source}, include=['metadatas'])
        if old['ids'] and update_mode == 'skip':
            continue
        if old['ids'] and update_mode == 'update' and all(m.get('digest') == digest and m.get('chunk_size') == chunk_size and m.get('overlap') == chunk_overlap for m in old['metadatas']):
            continue
        chunks = chunk_text(raw, chunk_size, chunk_overlap) if raw.strip() else []
        ids = [hashlib.sha256(f'{source}:{i}'.encode()).hexdigest() for i in range(len(chunks))]
        vectors = []
        for i in range(0, len(chunks), 64):
            result = client.embeddings.create(model=EMBED_MODEL, input=chunks[i:i+64])
            vectors.extend(x.embedding for x in sorted(result.data, key=lambda x: x.index))
        if update_mode == 'replace' and old['ids']:
            collection.delete(ids=old['ids'])
        for i in range(0, len(chunks), 64):
            end = min(i+64, len(chunks))
            collection.upsert(ids=ids[i:end], documents=chunks[i:end], embeddings=vectors[i:end], metadatas=[{'source':source,'mission':mission,'chunk':j,'digest':digest,'chunk_size':chunk_size,'overlap':chunk_overlap} for j in range(i,end)])
        stale = set(old['ids']) - set(ids)
        if stale and update_mode != 'replace':
            collection.delete(ids=list(stale))
        print(f'{source}: {len(chunks)} chunks')

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', '--data-path', default='data_text')
    p.add_argument('--openai-key', default=None)
    p.add_argument('--chroma-dir', default='chroma_db_openai')
    p.add_argument('--collection-name', default='nasa_space_missions_text')
    p.add_argument('--chunk-size', type=int, default=1200)
    p.add_argument('--chunk-overlap', type=int, default=200)
    p.add_argument('--update-mode', choices=['skip','update','replace'], default='update')
    p.add_argument('--stats-only', action='store_true')
    a = p.parse_args()
    if a.openai_key:
        os.environ['OPENAI_API_KEY'] = a.openai_key
    c = collection_at(a.chroma_dir, a.collection_name)
    if not a.stats_only:
        ingest(a.data_dir,c,a.chunk_size,a.chunk_overlap,a.update_mode)
    stats(c)

if __name__ == '__main__':
    main()
