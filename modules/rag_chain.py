import re
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from modules.memory import ConversationState, format_history, get_checkpointer, history_to_dicts
from modules.utils import get_api_key, load_config


def _model():
    config = load_config()
    provider = config.get("llm_provider", "openai").lower()
    key = get_api_key(provider)
    if not key:
        variable = "GEMINI_API_KEY" if provider == "gemini" else "OPENAI_API_KEY"
        raise ValueError(f"{variable} is missing. Add it to your .env file.")
    if provider == "gemini":
        return ChatGoogleGenerativeAI(model=config.get("gemini_chat_model", "gemini-3.8-flash"), api_key=key)
    if provider == "openai":
        return ChatOpenAI(model=config.get("openai_chat_model", "gpt-4o-mini"), temperature=0, api_key=key)
    raise ValueError(f"Unsupported chat model provider: {provider}")


def _response_text(content):
    # Return text from either a plain string or structured model blocks.
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, dict):
        return str(content.get("text", "")).strip() if content.get("type") == "text" else ""
    if isinstance(content, list):
        return "".join(
            str(block.get("text", ""))
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ).strip()
    return str(content).strip() if content is not None else ""


def contextualize_question(question, history):
    # Keep complete questions intact; ask the model to rewrite only true follow-ups.
    needs_context = re.search(
        r"\b(?:it|its|they|them|their|this|that|these|those|there|one|ones|same|previous)\b|^\s*(?:what|how)\s+about\b|^\s*(?:and|also)\b",
        question,
        re.IGNORECASE,
    )
    if not history or not needs_context:
        return question
    prompt = [
        SystemMessage(content="Rewrite the latest question as a standalone search query using the conversation only to resolve references. Keep its meaning. Return only the query."),
        HumanMessage(content=f"Conversation:\n{format_history(history)}\n\nLatest question: {question}"),
    ]
    contextualized = _response_text(_model().invoke(prompt).content) or question
    if contextualized.strip().casefold() == question.strip().casefold():
        return question
    # Keep the user's original terms so BM25 can still find exact policy wording.
    return f"{contextualized}\n{question}"


def expand_search_query(question):
    # Generate alternate phrasings only after the original query misses.
    prompt = [
        SystemMessage(content=(
            "Create a compact document-search query expansion. Keep every important term from the original "
            "question, then add 3 to 5 common synonyms or alternate phrases for its main concepts. "
            "Return the original wording followed by the alternatives on one line. Do not answer, infer policy, "
            "or add facts. Example: 'can I leave by paying' can include 'notice period buyout', "
            "'payment in lieu of notice', and 'early release'."
        )),
        HumanMessage(content=question),
    ]
    return _response_text(_model().invoke(prompt).content) or question


def answer_question(question, search_query, history, documents, with_sources=False):
    context_parts = []
    for doc in documents:
        page = f" page {doc.metadata['page']}" if doc.metadata.get("page") else ""
        context_parts.append(f"[Document: {doc.metadata.get('source', 'Unknown')}{page}]\n{doc.page_content}")
    context = "\n\n".join(context_parts) if context_parts else "No matching document passages were found."
    source_names = list(dict.fromkeys(
        str(doc.metadata.get("source", "Unknown")) for doc in documents
    ))
    system = """You are an Employee Knowledge Assistant.
                Answer strictly from the provided document text. Cover the relevant information,
                including important conditions and exceptions. A passing mention of a subject does not
                answer a broader policy or process question (for example, a leave-payout sentence that
                mentions termination is not a complete termination policy). If only a related detail is
                available, clearly say the full policy was not found and label the detail as limited.
                If the answer is unavailable, say:
                "I couldn't find that in the available documents." Do not guess or add numbered citations.
                Always finish complete sentences; never return a sentence fragment.
                After the answer, add one internal tracking line in this exact format:
                SOURCE_FILES: filename.txt | filename.pdf
                List only exact filenames from the supplied documents that directly support the answer.
                If none support it, write SOURCE_FILES: none. Do not mention unrelated files."""
    user = f"Conversation for context:\n{format_history(history)}\n\nSearch query: {search_query}\nCurrent question: {question}\n\nRelevant document text:\n{context}"
    answer = _response_text(_model().invoke([SystemMessage(content=system), HumanMessage(content=user)]).content)
    source_line = re.search(r"(?im)^\s*SOURCE_FILES:\s*(.*?)\s*$", answer)
    if source_line:
        requested_sources = source_line.group(1)
        matched_sources = {
            name.casefold() for name in source_names
            if re.search(re.escape(name), requested_sources, re.IGNORECASE)
        }
        used_documents = [
            doc for doc in documents
            if str(doc.metadata.get("source", "Unknown")).casefold() in matched_sources
        ]
        answer = answer[:source_line.start()].strip()
    else:
        # If a model omits the internal tracking line, show only the highest-ranked
        # retrieved file rather than presenting every candidate as a citation.
        used_documents = documents[:1]
    if re.search(r"\b(?:couldn't|could not|can't|cannot)\s+(?:find|locate)\b|\bno information found\b", answer, re.IGNORECASE):
        extracted = _extractive_fallback(question, documents)
        if extracted:
            answer = extracted
            # Compare whitespace-normalized text because PDF line wrapping differs
            # from the sentence text returned by the fallback.
            used_documents = [
                doc for doc in documents
                if any(
                    re.sub(r"\s+", " ", sentence).strip().casefold()
                    in re.sub(r"\s+", " ", doc.page_content).strip().casefold()
                    for sentence in re.split(r"(?<=[.!?])\s+", extracted)
                )
            ]
    return (answer, used_documents) if with_sources else answer


def _extractive_fallback(question, documents):
    # Answer simple definition/count questions from matching cited sentences.
    is_definition = bool(re.match(r"\s*(?:what\s+is|what's|who\s+is|define)\b", question, re.IGNORECASE))
    is_count = bool(re.search(r"\b(?:how many|what number|number of)\b", question, re.IGNORECASE))
    if not (is_definition or is_count):
        return None

    # For definition questions, require the requested subject to be the thing
    # defined; a sentence that only mentions the subject is not enough.
    definition_subject = re.sub(
        r"^\s*(?:what\s+is|what's|who\s+is|define)\s+(?:the\s+)?", "", question, flags=re.IGNORECASE
    ).strip(" ?.!\t\n")
    subject_terms = re.findall(r"[a-z0-9]+", definition_subject.lower())
    subject_pattern = r"\b" + r"\s+".join(re.escape(term) for term in subject_terms) + r"\b"

    ignored = {
        "a", "an", "and", "are", "as", "at", "be", "by", "does", "do", "for",
        "from", "have", "has", "how", "is", "it", "many", "of", "on", "the",
        "to", "what", "when", "where", "which", "who", "with", "please", "number",
    }
    terms = set(re.findall(r"[a-z0-9]+", question.lower())) - ignored
    terms = {term[:-1] if term.endswith("s") and not term.endswith("ss") and len(term) > 3 else term for term in terms}
    if not terms:
        return None

    matches = []
    for doc in documents:
        # PDF extraction often inserts a newline in the middle of a sentence.
        # Join wrapped lines first, but keep blank lines as paragraph boundaries.
        normalized_text = re.sub(r"(?<!\n)\n(?!\n)", " ", doc.page_content)
        sentences = re.split(r"(?<=[.!?])\s+|\n{2,}", normalized_text)
        for sentence in sentences:
            words = set(re.findall(r"[a-z0-9]+", sentence.lower()))
            words = {word[:-1] if word.endswith("s") and not word.endswith("ss") and len(word) > 3 else word for word in words}
            overlap = len(terms & words)
            if not overlap:
                continue
            if is_definition and not re.search(r"\b(?:is|are|means|refers to|stands for|is used for|is designed to)\b", sentence, re.IGNORECASE):
                continue
            if is_definition and (not subject_terms or not re.search(subject_pattern, sentence, re.IGNORECASE)):
                continue
            if is_count and not re.search(r"\d", sentence):
                continue
            matches.append((overlap, sentence.strip()))

    if not matches:
        return None
    matches.sort(key=lambda item: item[0], reverse=True)
    if is_definition:
        return matches[0][1]
    return " ".join(sentence for _, sentence in matches[:3])




def is_memory_recall_question(question):
    # Identify questions that ask for details from the current chat history.
    return bool(re.search(
        r"\b(?:what is|what's|what was|can you tell me|tell me|do you remember)\s+my\s+(?:name|designation|job|role|title|profession|occupation|employer|company|organization|workplace)\b|\bwhat do you remember about me\b|\bwhat did i tell you about myself\b|\bwhat (?:was|is) (?:the )?(?:previous|last) question\b|\bwhat did i ask(?: you)?(?: before| previously)?\b|\bwhat was my last question\b",
        question,
        flags=re.IGNORECASE,
    ))


def answer_from_memory(question, history):
    # Answer a chat-memory question from earlier user messages only
    user_statements = [
        message["content"] for message in history
        if message.get("role") == "user" and message.get("content", "").strip()
    ]
    if re.search(r"\b(?:previous|last) question\b|\bwhat did i ask\b", question, re.IGNORECASE):
        if user_statements:
            return f'Your previous question was: “{user_statements[-1].strip()}”'
        return "You haven't asked a question earlier in this chat yet."
    role_question = re.search(r"\b(?:designation|job|role|title|profession|occupation)\b", question, flags=re.IGNORECASE)
    if role_question:
        profile_pattern = re.compile(
            r"\b(?:i am|i'm)\s+(?P<article>an?|the)\s+(?P<role>[A-Za-z][A-Za-z-]*(?:\s+(?!at\b)[A-Za-z][A-Za-z-]*){0,2})(?:\s+at\s+(?P<organization>[A-Za-z0-9&.'-]+(?:\s+[A-Za-z0-9&.'-]+)*))?",
            flags=re.IGNORECASE,
        )
        for statement in reversed(user_statements):
            profile = profile_pattern.search(statement)
            if profile:
                article = profile.group("article").lower()
                role = profile.group("role").lower()
                organization = profile.group("organization")
                if organization:
                    organization = organization.strip()
                    organization = organization.upper() if len(organization) <= 5 else organization.title()
                detail = f"{article} {role}" + (f" at {organization}" if organization else "")
                return f"You said you are {detail}."
    if not user_statements:
        return "I don't see that information in what you've told me in this chat yet."
    system = (
        "You answer questions about facts the user previously shared in this conversation. "
        "Use only the earlier USER messages below. "
        "Do not create or infer anything by yourself. "
        "If the requested fact is not present, say "
        "you don't see it in what the user told you in this chat. "
        "Answer directly and briefly."
    )
    user = "Earlier user messages:\n" + "\n".join(f"- {text}" for text in user_statements)
    user += f"\n\nCurrent question: {question}"
    return _response_text(_model().invoke([SystemMessage(content=system), HumanMessage(content=user)]).content)


def build_memory_rag_chain(retriever):
    # Build a RAG graph with LangGraph checkpointed conversation memory
    def answer_with_context(state):
        conversation = state.get("messages", [])
        question = str(conversation[-1].content)
        history = history_to_dicts(conversation[:-1])
        if is_memory_recall_question(question):
            answer = answer_from_memory(question, history)
            documents = []
        else:
            standalone_query = contextualize_question(question, history)
            documents = retriever.retrieve(standalone_query)
            answer, documents = answer_question(
                question, standalone_query, history, documents, with_sources=True
            )
            # only after the grounded answer flow reports that retrieval missed.
            if re.search(r"couldn't find that in the available documents", answer, re.IGNORECASE):
                expanded_query = expand_search_query(standalone_query)
                if expanded_query.strip().casefold() != standalone_query.strip().casefold():
                    expanded_documents = retriever.retrieve(expanded_query)
                    if expanded_documents:
                        expanded_answer, expanded_sources = answer_question(
                            question, expanded_query, history, expanded_documents, with_sources=True
                        )
                        if not re.search(
                            r"couldn't find that in the available documents",
                            expanded_answer,
                            re.IGNORECASE,
                        ):
                            answer, documents = expanded_answer, expanded_sources
        return {"messages": [AIMessage(content=answer)], "sources": documents}

    builder = StateGraph(ConversationState)
    builder.add_node("answer", answer_with_context)
    builder.add_edge(START, "answer")
    builder.add_edge("answer", END)
    return builder.compile(checkpointer=get_checkpointer())
