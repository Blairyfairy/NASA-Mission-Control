# NASA Mission Intelligence — Technical Report
Blair Page | December 7, 2026

## Design
The central design choice is to separate archival retrieval from answer generation. A historical question should be answered from the relevant mission record rather than from a model's general recollection. The ingestion pipeline uses fixed character windows with an explicit overlap to preserve information at chunk boundaries. Each chunk retains its source, mission and position. Stable identifiers and content hashes support repeatable indexing. ChromaDB persists the embeddings locally and retrieves similar passages using cosine distance.

The language model receives a numbered context with source labels. Its prompt limits factual claims to that evidence and requires uncertainty when evidence is missing. Conversation history is bounded for generation; the preceding question also helps retrieval resolve follow-up references. Changing the mission clears the conversation to avoid carrying unrelated context into a new search.

## Evaluation approach
Faithfulness measures support for the answer in retrieved passages, while response relevancy measures alignment with the question. Reference-based context precision is included in batch evaluation. Six reference questions cover mission objectives, crew, chronology, emergency response, technical systems and disaster analysis. Expected answers are reference targets, not recorded model outputs. Scores are generated at runtime, and evaluation failures are reported separately from valid numeric results.

## Limitations and responsible use
A relevant excerpt is not necessarily a complete historical account. Fixed windows can split dialogue, and overlapping chunks may still contain similar material. Source citations should be checked against the original archive. Model-based evaluation is an imperfect proxy for historical accuracy. This application is intended for historical research and education, not operational flight decisions. API requests transmit retrieved text to the configured model provider; secrets must remain outside the source code.

## Verification status
The December 7 workspace batch evaluated six questions with zero reported errors. Recorded means were 0.9383 faithfulness, 0.7679 answer relevancy and 0.7750 reference-based context precision. The live Apollo 13 chat example returned 0.969 faithfulness and 0.882 answer relevancy. These are measured model-based metrics, not guarantees of factual accuracy. One batch question received zero answer relevancy. See evaluation_results.txt for the original batch output.
