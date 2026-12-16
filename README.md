# NASA Mission Intelligence
Blair Page | December 7, 2026

## Setup and operation
Use Python 3.10 or 3.11. Install dependencies in a virtual environment with `pip install -r requirements.txt`. Set `OPENAI_API_KEY` in your environment (never commit it). The 12 original course mission documents are included under `data_text/` in their original mission directories.

```bash
python embedding_pipeline.py --data-path data_text --chroma-dir chroma_db_openai --collection-name nasa_space_missions_text --chunk-size 1200 --chunk-overlap 200 --update-mode update
python embedding_pipeline.py --stats-only
streamlit run chat.py
python ragas_evaluator.py --dataset evaluation_dataset.txt
```

Use `skip` to preserve previously indexed sources, `update` to refresh changed sources or chunk settings and remove obsolete chunks, and `replace` to rebuild each supplied source. Statistics show total chunks, unique documents and mission counts. The UI supports model selection, mission filtering, top-k, source inspection and conversation reset. Batch evaluation reads the JSON array in evaluation_dataset.txt and reports per-question scores and aggregate means with valid sample counts. Context precision with reference is the additional batch metric; faithfulness and response relevancy are computed for live answers when evidence is available.

## Verification procedure
Run ingestion, inspect counts for all three missions, and ask the six dataset questions in the UI. Check that citations point to displayed excerpts. Ask a follow-up and an unsupported question. Change mission and verify source filtering. Run batch evaluation and inspect errors and valid metric counts. API calls incur usage charges. Do not interpret missing scores as zero or as successful evaluation.

### RAGAS 0.4.3 — VertexAI Import Compatibility Fix

#### Issue

```bash
python -W ignore -c "import ragas; print('RAGAS:', ragas.__version__)"
```

RAGAS `0.4.3` imports `ChatVertexAI` and `VertexAI` from the older `langchain-community` package paths.

With newer LangChain versions, these integrations are provided by `langchain-google-vertexai`, causing:

```text
ImportError: cannot import name 'ChatVertexAI'
```

#### Fix

Update the imports in RAGAS's `llms/base.py`. In the terminal you will use for the next steps, store its path (on the Udacity workspace it is under `/opt/venv/lib/python3.x/site-packages/ragas/`, and the Python version differs between workspaces):

```bash
RAGAS_BASE=$(python -c "import importlib.util, os; print(os.path.join(os.path.dirname(importlib.util.find_spec('ragas').origin), 'llms', 'base.py'))")
echo "$RAGAS_BASE"
```

Replace:

```python
from langchain_community.chat_models.vertexai import ChatVertexAI
from langchain_community.llms import VertexAI
```

with:

```python
from langchain_google_vertexai import ChatVertexAI
from langchain_google_vertexai import VertexAI
```

Using `sed`:

```bash
sed -i 's/from langchain_community.chat_models.vertexai import ChatVertexAI/from langchain_google_vertexai import ChatVertexAI/' "$RAGAS_BASE"

sed -i 's/from langchain_community.llms import VertexAI/from langchain_google_vertexai import VertexAI/' "$RAGAS_BASE"
```

#### Verification

Verify that the imports were updated:

```bash
grep -n "VertexAI" "$RAGAS_BASE"
```

Expected:

```text
12:from langchain_google_vertexai import ChatVertexAI
13:from langchain_google_vertexai import VertexAI
43:    ChatVertexAI,
44:    VertexAI,
```

Verify the VertexAI integration:

```bash
python -c "from langchain_google_vertexai import ChatVertexAI; print('Vertex import OK')"
```

Finally, verify RAGAS:

```bash
python -W ignore -c "import ragas; print('RAGAS:', ragas.__version__)"
```

Expected:

```text
RAGAS: 0.4.3
```

> **Note:** This modifies the installed RAGAS package under `/opt/venv`. The change may need to be reapplied if the virtual environment or RAGAS package is reinstalled or upgraded.




## Portfolio site / GitHub Pages
Upload this repository to GitHub, then select Settings → Pages → Deploy from a branch → main → / (root). The static site showcases mission objectives, architecture and an illustrative retrieval workflow; it does not perform live model inference or display assessment results. For Udacity/Vocareum credentials, configure `OPENAI_BASE_URL=https://openai.vocareum.com/v1` and `OPENAI_API_BASE` to the same value in your shell. Set `OPENAI_API_KEY` privately; never commit it. Standard OpenAI credentials use the default endpoint instead.
