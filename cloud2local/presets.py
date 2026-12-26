"""Document and query prefixes, with model-card references."""

BACKENDS = ("llama", "openai", "none")

# name: (document prefix, query prefix, model-card note)
PRESETS = {
    "embeddinggemma": (
        "title: {title} | text: ", "task: search result | query: ",
        "Retrieval prompts in https://huggingface.co/google/embeddinggemma-300m",
    ),
    "nomic-embed-text-v1.5": (
        "search_document: ", "search_query: ",
        "Retrieval task prefixes in https://huggingface.co/nomic-ai/nomic-embed-text-v1.5",
    ),
    "e5": (
        "passage: ", "query: ",
        "Retrieval prefixes in https://huggingface.co/intfloat/e5-base-v2",
    ),
    "multilingual-e5": (
        "passage: ", "query: ",
        "Use the English prefixes in all languages per https://huggingface.co/intfloat/multilingual-e5-large",
    ),
    "bge-m3": (
        "", "", "Retrieval without instructions per https://huggingface.co/BAAI/bge-m3",
    ),
    "qwen3-embedding": (
        "", "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: ",
        "Query instruction template in https://huggingface.co/Qwen/Qwen3-Embedding-0.6B",
    ),
    "snowflake-arctic-embed-l-v2": (
        "", "query: ",
        "Query prompt in https://huggingface.co/Snowflake/snowflake-arctic-embed-l-v2.0",
    ),
    "mxbai-embed-large": (
        "", "Represent this sentence for searching relevant passages: ",
        "Query prompt in https://huggingface.co/mixedbread-ai/mxbai-embed-large-v1",
    ),
    "nemotron-embed": (
        "passage: {title}\n", "query: ",
        "Title template unverified against https://huggingface.co/nvidia/llama-nemotron-embed-1b-v2",
    ),
    "none": ("", "", "Pass text unchanged for models without a retrieval template."),
}
