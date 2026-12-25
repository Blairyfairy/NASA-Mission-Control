"""Semantic retrieval with source attribution and optional mission filtering."""
from openai import OpenAI
from embedding_pipeline import collection_at, EMBED_MODEL

class RAGClient:
    def __init__(self, chroma_dir='chroma_db_openai', collection_name='nasa_space_missions_text', top_k=5):
        self.collection = collection_at(chroma_dir, collection_name)
        self.client = OpenAI()
        self.top_k = top_k

    def search(self, question, mission=None, top_k=None):
        k = self.top_k if top_k is None else top_k
        if not question.strip() or k < 1:
            raise ValueError('Provide a question and positive top-k.')
        if not self.collection.count():
            return []
        vector = self.client.embeddings.create(model=EMBED_MODEL,input=question).data[0].embedding
        kwargs = {'where': {'mission': mission}} if mission and mission != 'All missions' else {}
        result = self.collection.query(query_embeddings=[vector], n_results=min(k,self.collection.count()), include=['documents','metadatas','distances'], **kwargs)
        rows = sorted(zip(result['documents'][0],result['metadatas'][0],result['distances'][0]),key=lambda x:x[2])
        seen = set()
        output = []
        for document, meta, distance in rows:
            if document.strip() in seen:
                continue
            seen.add(document.strip())
            output.append({'text':document,'source':meta['source'],'mission':meta['mission'],'chunk':meta['chunk'],'distance':distance})
        return output

    @staticmethod
    def format_context(rows):
        return '\n\n---\n\n'.join(f'[{i}] {r["mission"]} | {r["source"]} | chunk {r["chunk"]}\n{r["text"]}' for i,r in enumerate(rows,1))


def discover_chroma_backends():
    from pathlib import Path
    import chromadb
    backends = {}
    for directory in sorted(Path('.').glob('chroma*')):
        if not directory.is_dir() or not (directory / 'chroma.sqlite3').exists():
            continue
        try:
            client = chromadb.PersistentClient(path=str(directory))
            for item in client.list_collections():
                name = item if isinstance(item, str) else item.name
                count = client.get_collection(name).count()
                backends[f'{directory}:{name}'] = {'directory':str(directory),'collection_name':name,'display_name':f'{directory} / {name} ({count} chunks)','document_count':count}
        except Exception as exc:
            backends[str(directory)] = {'directory':str(directory),'collection_name':'','display_name':f'{directory}: {type(exc).__name__}','document_count':0}
    return backends

def initialize_rag_system(chroma_dir, collection_name):
    return collection_at(chroma_dir, collection_name)

def retrieve_documents(collection, query, n_results=3, mission_filter=None):
    if not query.strip() or n_results < 1:
        raise ValueError('Provide a question and positive top-k.')
    if not collection.count():
        return {'documents':[[]],'metadatas':[[]],'distances':[[]],'ids':[[]]}
    aliases = {'apollo11':'Apollo 11','apollo13':'Apollo 13','challenger':'Challenger'}
    mission = aliases.get(''.join(c for c in (mission_filter or '').lower() if c.isalnum()))
    vector = OpenAI().embeddings.create(model=EMBED_MODEL,input=query).data[0].embedding
    return collection.query(query_embeddings=[vector],n_results=min(n_results,collection.count()),include=['documents','metadatas','distances'],**({'where':{'mission':mission}} if mission else {}))

def format_context(documents, metadatas):
    rows = []
    seen = set()
    for document, meta in zip(documents,metadatas):
        if document.strip() not in seen:
            seen.add(document.strip())
            rows.append({'text':document,'mission':meta.get('mission','Unknown'),'source':meta.get('source','Unknown'),'chunk':meta.get('chunk',meta.get('chunk_index',0))})
    return RAGClient.format_context(rows)
