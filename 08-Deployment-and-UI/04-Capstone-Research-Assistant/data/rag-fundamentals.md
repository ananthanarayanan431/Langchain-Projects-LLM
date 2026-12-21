# Retrieval-Augmented Generation (RAG)

## What RAG is
Retrieval-Augmented Generation answers a question in two steps. First it retrieves the passages most
relevant to the question from a knowledge base. Then it asks the language model to answer using only
those passages. RAG lets a model use private or recent information it was never trained on.

## Chunking
Documents are split into chunks before they are embedded. Chunks of 300 to 800 tokens with a small
overlap are a common starting point. Splitting on Markdown headings first keeps each chunk about one
topic, which improves retrieval quality.

## Embeddings and vector search
An embedding model turns each chunk into a vector. At question time the question is embedded too, and
the vector store returns the chunks whose vectors are closest, usually by cosine similarity.

## Reranking
Vector search is fast but approximate. A reranker, such as a cross-encoder, re-scores the top 20 to 50
candidates against the question and keeps the best few. Reranking typically improves answer accuracy
more than switching to a bigger embedding model.

## Citations and grounding
Every factual sentence in a RAG answer should cite the chunk it came from. Citations let users verify
answers and make hallucinations easy to spot: a claim without a valid citation is suspect.
