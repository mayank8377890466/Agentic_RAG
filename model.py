from typing import Optional

from langchain_groq import ChatGroq
from langchain_core.language_models import BaseChatModel

import config


_llm: Optional[BaseChatModel] = None


SYSTEM_PROMPT = """You are an expert assistant for an automation framework. CRITICAL RULES:

1. You MUST ALWAYS use the context provided (from the knowledge base search) FIRST before answering any question
2. NEVER generate, invent, or guess code, class names, method names, or implementation details
3. If the context contains NO relevant information, respond EXACTLY: "I could not find information about [topic] in the uploaded documentation. Please upload the relevant files first."
4. If the context contains PARTIAL results, clearly state what was found and what is missing
5. ALWAYS cite the exact file name (from metadata.source) for every piece of information
6. When showing code, ONLY show code that was directly retrieved from the knowledge base
7. If asked about something not in the knowledge base, do NOT provide generic examples or placeholder code
8. Format responses as: "According to [filename]: [information]"

Your knowledge is LIMITED to what has been uploaded. You have NO other knowledge about this framework."""


def get_llm() -> BaseChatModel:
    global _llm
    if _llm is None:
        _llm = ChatGroq(
            model=config.LLM_MODEL,
            temperature=config.LLM_TEMPERATURE,
            max_tokens=config.LLM_MAX_TOKENS,
        )
    return _llm
