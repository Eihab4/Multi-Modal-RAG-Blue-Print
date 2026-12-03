"""Shared by every approach: page text split into overlapping chunks with LangChain."""

from langchain_text_splitters import RecursiveCharacterTextSplitter

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 150


def split_page_text(text: str) -> list[str]:
    """Split one page's text; every chunk keeps the page it came from."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    return splitter.split_text(text)
