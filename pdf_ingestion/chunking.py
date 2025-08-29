from __future__ import annotations
import re
from typing import List, Optional
from dataclasses import dataclass
import tiktoken

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
except Exception as e:
    raise ImportError("langchain_text_splitters is required. Install with pip install langchain-text-splitters") from e


@dataclass
class Chunk:
    id: str
    text: str
    order: int
    token_count: int
    #optional page hints (may be Non if not avalable)
    page_from: Optional[int] = None
    page_to: Optional[int] = None


def clean_text(text: str, remove_page_headers: bool = True) ->str:
    """
    Clean PDF-extracted text.
    - replace nulls/tab/CR with spaces
    - collapse multiple blank lines
    - optionally attempt to remove repeated page headers/footers heuristically
    """
    if not text:
        return ""
    
    #normalize NULLs, tabs and acrriage returns
    s = text.replace("\x00"," ")
    s = s.replace("\r", "\n")
    s = re.sub(r"\t+"," ", s)

    #collapse spaces
    s = re.sub(r"[ \u00A0]{2,}"," ",s)

    #collapse many newlines to max two
    s = re.sub(r"\n{3,}", "\n\n", s)

    #strip Leading/trailing whitespace
    s = s.strip()
    return s
    # if remove_page_headers:
    #     #heuristic: remove repeated short lines that appear many times (likely headers/footers)
    #     lines = [ln for ln in s.splitlines()]

    #     #compute frequecy of short lines (<= 60 chars)
    #     freq ={}

    #     for ln in lines:
    #         ln_strip = ln.strip()
    #         if 0<len(ln_strip)<=60:
    #             freq[ln_strip] = freq.get(ln_strip,0)+1
            
    #         #candidates appearing on many pages - threshold: appears > 4 times
    #         candidates = {k for k, v in freq.items() if v > 4}
    #         if candidates:
    #             pattern = r"(?m)^("+r"|".join(re.escape(c) for c in candidates)+r")\s*$"
    #             s = re.sub(r"\n{3,}", "\n\n", s)

    #         #collapse resulting consecutive blank lines again
    #         s = re.sub(r"\n{3}","\n\n", s).strip()

    #     return s

def get_tokenizer(encoding_name: str = "cl100k_base"):
    """Return a tokenizer (cl100k_base works with GPT-4/3.5)"""
    return tiktoken.get_encoding(encoding_name)

def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    enc = get_tokenizer(encoding_name)
    return len(enc.encode(text))

def chunk_text_by_tokens(text: str, max_tokens: int = 500, overlap: int = 50, encoding_name: str = "cl100k_base") -> List[Chunk]:
    """
    Split text into token-based chunks.
    max_tokens: target tokens per chunk
    overlap: overlapping tokens between chunks
    """
    if not text:
        return []
    
    enc = get_tokenizer(encoding_name)
    tokens=enc.encode(text)

    chunks: List[Chunk] = []
    start = 0
    order = 1

    while start < len(tokens):
        end = start + max_tokens
        chunk_tokens = tokens[start:end]
        chunk_text = enc.decode(chunk_tokens)

        chunks.append(
            Chunk(
                id=f"chunk-{order}",
                text=chunk_text.strip(),
                order=order,
                token_count=len(chunk_tokens),
            )
        )

        # move start forward (with overlap)
        start += max_tokens - overlap
        order += 1

    return chunks



# def chunk_text(text: str, chunk_size: int = 1500, chunk_overlap: int=150, min_chunk_size: int = 40) -> List[Chunk]:
    """
    Chunk cleaned text into overlapping chunks using RecursiveCharacterTextSplitter.

    Returns list of Chunk dataclass instances with order and id fields.

    Parameters
    ----------
    text: str
    chunk_size: int  -- desired characters per chunk (not tokens)
    chunk_overlap: int -- overlap characters
    min_chunk_size: int -- discard pieces smaller than this unless it's the only piece
    """

    if not text:
        return []
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n","\n"," ",""],
    )

    pieces = splitter.split_text(text)
    # drop tiny pieces (but keep if only piece)
    if len(pieces) > 1:
        pieces = [p for p in pieces if len(p.strip()) >= min_chunk_size]

    out: List[Chunk] = []
    for i, p in enumerate(pieces, start=1):
        out.append(Chunk(id=f"chunk-{i}", text=p.strip(), order=i))

    return out