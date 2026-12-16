"""Streamlit interface for NASA archive questions."""
import streamlit as st
import os
from rag_client import RAGClient
from llm_client import LLMClient
from ragas_evaluator import RAGASEvaluator

st.set_page_config(page_title='NASA Mission Intelligence',page_icon='🚀')
st.title('NASA Mission Intelligence')
st.caption('Explore mission archives with source-grounded answers and quality evaluation.')
with st.sidebar:
    key = st.text_input('OpenAI API key', type='password')
    if key:
        os.environ['OPENAI_API_KEY'] = key
    mission = st.selectbox('Mission',['All missions','Apollo 11','Apollo 13','Challenger'])
    model = st.selectbox('Answer model',['gpt-4.1-mini','gpt-4.1','gpt-4o-mini'])
    top_k = st.slider('Retrieved chunks',1,15,5)
    directory = st.text_input('Chroma directory','chroma_db_openai')
    collection = st.text_input('Collection','nasa_space_missions_text')
    if st.button('Clear conversation'):
        st.session_state.pop('turns',None)
        st.session_state.pop('scope',None)
        st.rerun()
scope = (mission,directory,collection)
if st.session_state.get('scope') != scope:
    st.session_state.turns = []
    st.session_state.scope = scope
turns = st.session_state.setdefault('turns',[])

def display(turn):
    with st.chat_message('user'):
        st.write(turn['question'])
    with st.chat_message('assistant'):
        st.write(turn['answer'])
        scores = turn['scores']
        if 'error' in scores:
            st.warning(scores['error'])
        else:
            for key,value in scores.items():
                st.metric(key.replace('_',' ').title(),f'{value:.3f}' if value is not None else 'Unavailable')
        with st.expander('Retrieved sources'):
            for i,row in enumerate(turn['rows'],1):
                st.write(f'[{i}] {row["mission"]} — {row["source"]}, chunk {row["chunk"]}')
                st.text(row['text'])
for turn in turns:
    display(turn)
if question := st.chat_input('Ask about a NASA mission'):
    try:
        with st.spinner('Searching archives and evaluating answer…'):
            rag = RAGClient(directory,collection,top_k)
            llm = LLMClient(model)
            for turn in turns:
                llm.history.extend([{'role':'user','content':turn['question']},{'role':'assistant','content':turn['answer']}])
            rows = rag.search(llm.retrieval_query(question),mission)
            answer = llm.answer(question,rag.format_context(rows))
            scores = RAGASEvaluator().evaluate(question,[r['text'] for r in rows],answer)
            turn = {'question':question,'answer':answer,'scores':scores,'rows':rows}
            turns.append(turn)
        display(turn)
    except Exception as exc:
        st.error(f'Unable to complete request ({type(exc).__name__}). Verify API key, indexed documents and configuration.')
