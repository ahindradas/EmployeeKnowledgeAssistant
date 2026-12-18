from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from modules.utils import PROJECT_ROOT, get_api_key, load_config


def _provider(config=None):
    config = config or load_config()
    return config.get("llm_provider", "openai").lower()


def get_embeddings(provider=None):
    config = load_config()
    provider = provider or _provider(config)
    key = get_api_key(provider)
    if not key:
        variable = "GEMINI_API_KEY" if provider == "gemini" else "OPENAI_API_KEY"
        raise ValueError(f"{variable} is missing. Add it to your .env file.")
    if provider == "gemini":
        return GoogleGenerativeAIEmbeddings(
            model=config.get("gemini_embedding_model", "gemini-embedding-2"),
            google_api_key=key,
        )
    if provider == "openai":
        return OpenAIEmbeddings(
            model=config.get("openai_embedding_model", "text-embedding-3-small"),
            api_key=key,
        )
    raise ValueError(f"Unsupported embedding provider: {provider}")


def get_vectorstore():
    config = load_config()
    provider = _provider(config)
    root = PROJECT_ROOT / config.get("vector_store_path", "vectorstores/chroma")
    # Separate indexes for different providers so they don't conflict if the user switches providers.
    path = root / provider
    path.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=f"employee_knowledge_{provider}",
        embedding_function=get_embeddings(provider),
        persist_directory=str(path),
    )


def get_indexed_sources():
    stored = get_vectorstore().get(include=["metadatas"])
    return {
        metadata.get("source")
        for metadata in (stored.get("metadatas") or [])
        if metadata and metadata.get("source")
    }


def add_documents(chunks):
    if not chunks:
        return 0
    store = get_vectorstore()
    ids = []
    for chunk in chunks:
        source = chunk.metadata.get("source", "document")
        start = chunk.metadata.get("start_index", chunk.metadata.get("chunk", 0))
        page = chunk.metadata.get("page", "")
        ids.append(f"{source}:{page}:{start}")
    store.add_documents(chunks, ids=ids)
    return len(chunks)
