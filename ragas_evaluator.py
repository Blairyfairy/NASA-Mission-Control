"""Evaluate individual responses or a complete mission test set."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

class RAGASEvaluator:
    def __init__(self, model='gpt-4.1-mini'):
        self.model = model

    def evaluate(self, question, context, answer, reference=None):
        if isinstance(context,str):
            context = [context]
        if not isinstance(question,str) or not question.strip() or not isinstance(answer,str) or not answer.strip() or not isinstance(context,list) or not context or not all(isinstance(c,str) and c.strip() for c in context):
            return {'error':'Evaluation requires a nonempty question, answer and retrieved context.'}
        try:
            from ragas import EvaluationDataset, SingleTurnSample, evaluate
            from ragas.metrics import Faithfulness, ResponseRelevancy, LLMContextPrecisionWithReference
            from ragas.llms import LangchainLLMWrapper
            from ragas.embeddings import LangchainEmbeddingsWrapper
            from langchain_openai import ChatOpenAI, OpenAIEmbeddings
            metrics = [Faithfulness(),ResponseRelevancy()]
            if reference:
                metrics.append(LLMContextPrecisionWithReference())
            sample = SingleTurnSample(user_input=question,response=answer,retrieved_contexts=context,reference=reference)
            result = evaluate(dataset=EvaluationDataset(samples=[sample]),metrics=metrics,llm=LangchainLLMWrapper(ChatOpenAI(model=self.model,temperature=0)),embeddings=LangchainEmbeddingsWrapper(OpenAIEmbeddings(model='text-embedding-3-small')),raise_exceptions=True)
            row = result.scores[0]
            return {k:float(v) if math.isfinite(float(v)) else None for k,v in row.items()}
        except Exception as exc:
            return {'error':f'RAGAS evaluation failed ({type(exc).__name__}: {exc}). Check API access and configuration.'}

def batch(path, directory, collection, top_k, model):
    from rag_client import RAGClient
    from llm_client import LLMClient
    rag = RAGClient(directory,collection,top_k)
    evaluator = RAGASEvaluator(model)
    results = []
    for item in json.loads(Path(path).read_text()):
        question = item['question']
        try:
            rows = rag.search(question,item['mission'])
            answer = LLMClient(model).answer(question,rag.format_context(rows))
            scores = evaluator.evaluate(question,[r['text'] for r in rows],answer,item['expected_answer'])
        except Exception as exc:
            answer = None
            scores = {'error':type(exc).__name__}
        result = {'question':question,'answer':answer,'scores':scores}
        results.append(result)
        print(json.dumps(result,ensure_ascii=False))
    keys = {k for r in results for k,v in r['scores'].items() if isinstance(v,(int,float))}
    print(json.dumps({'aggregate':{k:{'mean':mean(values),'count':len(values)} for k in sorted(keys) if (values:=[r['scores'][k] for r in results if isinstance(r['scores'].get(k),(int,float))])},'questions':len(results),'errors':sum('error' in r['scores'] for r in results)},indent=2))

def evaluate_response_quality(question, answer, contexts):
    return RAGASEvaluator().evaluate(question, contexts, answer)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',default='evaluation_dataset.txt')
    p.add_argument('--chroma-dir',default='chroma_db_openai')
    p.add_argument('--collection-name',default='nasa_space_missions_text')
    p.add_argument('--top-k',type=int,default=5)
    p.add_argument('--model',default='gpt-4.1-mini')
    a=p.parse_args()
    batch(a.dataset,a.chroma_dir,a.collection_name,a.top_k,a.model)
