"""Token-budgeted chunking on paragraph/sentence boundaries with heading metadata.
Token counts come from a `count_tokens(text) -> int` callable (the LLM tokenizer)."""
import re

_SENT_RE = re.compile(r'(?:(?<=[.!?…])|(?<=[.!?…]["\'»”)\]]))\s+')


def split_sentences(text):
    return [s.strip() for s in _SENT_RE.split(text) if s and s.strip()]


def _split_by_words(text, max_tokens, count_tokens):
    """Last resort for one 'sentence' longer than a chunk: split on word boundaries."""
    pieces, cur, cur_n = [], [], 0
    for w in text.split():
        n = count_tokens(" " + w)
        if cur and cur_n + n > max_tokens:
            pieces.append(" ".join(cur)); cur, cur_n = [], 0
        cur.append(w); cur_n += n
    if cur:
        pieces.append(" ".join(cur))
    return pieces


def _tail_for_overlap(segs, overlap, count_tokens):
    """Trailing sentences of the finished chunk, up to `overlap` tokens, to start the next one."""
    carry, total = [], 0
    for text, n in reversed(segs):
        if total + n <= overlap:
            carry.insert(0, (text, n)); total += n
            continue
        for s in reversed(split_sentences(text)):   # take whole sentences from the end only
            ns = count_tokens(s)
            if total + ns > overlap:
                break
            carry.insert(0, (s, ns)); total += ns
        break
    return carry, total


def chunk_blocks(blocks, count_tokens, chunk_tokens, overlap):
    """blocks: [{'text', 'heading', ...}] → chunks: [{'heading', 'text', 'n_tokens'}]."""
    # 1) segments: whole paragraphs when they fit, otherwise sentences
    segs = []
    for b in blocks:
        text, head = b["text"], b["heading"]
        n = count_tokens(text)
        if n <= chunk_tokens:
            segs.append((text, n, head)); continue
        for s in split_sentences(text):
            ns = count_tokens(s)
            if ns <= chunk_tokens:
                segs.append((s, ns, head))
            else:
                for piece in _split_by_words(s, chunk_tokens, count_tokens):
                    segs.append((piece, count_tokens(piece), head))

    # 2) pack segments into chunks; prefer a new chunk when the section heading changes
    chunks, cur, cur_n, cur_head = [], [], 0, None
    def emit():
        chunks.append({"heading": cur_head or "", "text": "\n".join(t for t, _ in cur), "n_tokens": cur_n})
    for text, n, head in segs:
        if cur:
            heading_changed = head != cur_head
            if cur_n + n > chunk_tokens or (heading_changed and cur_n >= 0.3 * chunk_tokens):
                emit()
                carry, carry_n = ([], 0) if heading_changed else _tail_for_overlap(cur, overlap, count_tokens)
                if carry_n + n > chunk_tokens:
                    carry, carry_n = [], 0
                cur, cur_n, cur_head = carry, carry_n, head
        if not cur:
            cur_head = head
        cur.append((text, n)); cur_n += n
    if cur:
        emit()
    return chunks


def embed_text(chunk):
    """Text that gets embedded/reranked: heading path + chunk body."""
    return f"{chunk['heading']}\n{chunk['text']}" if chunk.get("heading") else chunk["text"]
