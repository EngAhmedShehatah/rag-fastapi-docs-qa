"""Trace: run the pipeline and record what every sub-step produced.

scripts/ui.py shows these records in the browser. The real pipeline functions
do the work here, so the UI shows what the pipeline does, not an imitation.

Indexing is traced for one page at a time, because 124 pages would be too much
to read: load, chunk, embed, store. Querying is traced for one question, which
goes through matching steps: load, chunk, embed, retrieve, and then generate.

A stage record is plain data, ready to be sent as JSON:
    {"stage": "load", "summary": "...", "ms": 12, "output": output, "steps": [step, ...]}
"output" is what the stage hands to the next one; the steps show how it got there.
A step has a name, a sentence on what it does, and its outputs:
    {"name": "...", "about": "...", "outputs": [output, ...]}
An output is {"kind": ..., ...}. The kinds are the functions below; ui/app.js
has one matching function per kind to draw it.
"""

import time

from langchain_core.documents import Document

from rag import config, pipeline
from rag.chunk import chunk_documents, split_by_headings
from rag.generate import NO_ANSWER, build_messages, cost_usd, generate
from rag.load import INCLUDE_RE, load_page, read_page
from rag.retrieve import (
    RetrievedChunk,
    complete,
    embed_question,
    load_question,
    merge,
    search,
    split_question,
)
from rag.store import chunk_ids

# How many chunks just below the cut to show, so you can see what k left out.
RUNNERS_UP = 4


# --- Outputs ------------------------------------------------------------------


def text(label: str, value: str) -> dict:
    return {"kind": "text", "label": label, "text": value}


def fields(**values) -> dict:
    """Name/value pairs. Underscores in the names become spaces."""
    return {"kind": "fields", "fields": {k.replace("_", " "): v for k, v in values.items()}}


def documents(docs: list[Document], labels: list[str], scores: list[float] | None = None) -> dict:
    """A list of sections or chunks, each with its text and link."""
    items = [
        {
            "label": label,
            "url": doc.metadata["url"],
            "source": doc.metadata["source"],
            "text": doc.page_content,
        }
        for doc, label in zip(docs, labels, strict=True)
    ]
    for item, score in zip(items, scores or []):
        item["score"] = round(score, 3)
    return {"kind": "documents", "items": items}


def rounded(vector: list[float]) -> list[float]:
    return [round(float(value), 3) for value in vector]


def pieces_of(names: list[str], pieces: list[str]) -> dict:
    """The pieces of a question, drawn like a list of chunks (but without links)."""
    items = [
        {"label": f"{name} ({len(piece)} characters)", "text": piece} for name, piece in zip(names, pieces)
    ]
    return {"kind": "documents", "items": items}


def vectors(rows: list[list[float]], labels: list[str]) -> dict:
    items = [{"label": label, "values": rounded(row)} for row, label in zip(rows, labels, strict=True)]
    return {"kind": "vectors", "items": items}


def index_records(saved: dict, ids: list[str]) -> dict:
    """What Chroma holds for each id: the vector, the text and the metadata."""
    position = {id_: i for i, id_ in enumerate(saved["ids"])}
    items = [
        {
            "label": id_,
            "values": rounded(saved["embeddings"][position[id_]]),
            "text": saved["documents"][position[id_]],
            "metadata": saved["metadatas"][position[id_]],
        }
        for id_ in ids
    ]
    return {"kind": "records", "items": items}


def scores(label: str, hits: list[RetrievedChunk], kept: int) -> dict:
    items = [
        {
            "label": hit.document.id,
            "url": hit.document.metadata["url"],
            "score": round(hit.similarity, 3),
            "kept": position < kept,
        }
        for position, hit in enumerate(hits)
    ]
    return {"kind": "scores", "label": label, "items": items}


def step(name: str, about: str, *outputs: dict) -> dict:
    return {"name": name, "about": about, "outputs": list(outputs)}


def stage(name: str, summary: str, started: float, output: dict, steps: list[dict]) -> dict:
    ms = round((time.perf_counter() - started) * 1000)
    return {"stage": name, "summary": summary, "ms": ms, "output": output, "steps": steps}


def count(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


# --- Indexing: follow one page ------------------------------------------------


def trace_page(source: str) -> list[dict]:
    """Stages 1 to 4 for one page, e.g. "tutorial/cors.md"."""
    started = time.perf_counter()
    raw = read_page(source)
    page = load_page(source)
    examples = len(INCLUDE_RE.findall(raw))
    page_text = text(f"{len(page.page_content):,} characters", page.page_content)
    load = stage(
        "load",
        f"{len(page.page_content):,} characters, {count(examples, 'code example')}",
        started,
        page_text,
        [
            step(
                "Read the Markdown file",
                "The page exactly as the FastAPI team wrote it. "
                "Code examples are only pointers, like {* ../../docs_src/... *}.",
                text(f"{source}, {len(raw):,} characters", raw),
            ),
            step(
                "Paste in the code examples",
                f"Each pointer is replaced by the file it points to ({count(examples, 'pointer')} "
                "here), so the code can be searched too.",
                page_text,
            ),
            step(
                "Attach metadata",
                "Every chunk inherits this, which is how an answer can link to its source.",
                fields(**page.metadata),
            ),
        ],
    )

    started = time.perf_counter()
    sections = split_by_headings(page)
    chunks = chunk_documents([page])
    ids = chunk_ids(chunks)
    cut = [(i, c) for i, c in zip(ids, chunks) if "full_text" in c.metadata]
    chunk_list = documents(chunks, [f"{i} ({len(c.page_content)} characters)" for i, c in zip(ids, chunks)])
    chunk = stage(
        "chunk",
        f"{count(len(sections), 'section')}, then {count(len(chunks), 'chunk')}",
        started,
        chunk_list,
        [
            step(
                "Split at headings",
                "One section per #, ## or ### heading, because a section is usually about one topic.",
                documents(
                    sections,
                    [f"{s.page_content.splitlines()[0]} ({len(s.page_content):,} characters)" for s in sections],
                ),
            ),
            step(
                "Split long sections",
                f"Sections over {config.CHUNK_SIZE} characters are cut again. Pieces of one section "
                f"can share up to {config.CHUNK_OVERLAP} characters, so less is lost at a cut.",
                chunk_list,
            ),
            step(
                "Remember the whole code examples",
                "A chunk that cuts a code example is saved with a second text that has all of it. "
                "Search uses the short text, and Claude gets the whole one.",
                fields(chunks=len(chunks), chunks_that_cut_an_example=len(cut)),
                documents(
                    [Document(page_content=c.metadata["full_text"], metadata=c.metadata) for _, c in cut],
                    [f"{i} ({len(c.metadata['full_text'])} characters)" for i, c in cut],
                ),
            ),
        ],
    )

    started = time.perf_counter()
    rows = pipeline.embeddings().embed_documents([c.page_content for c in chunks])
    vector_list = vectors(rows, ids)
    embed = stage(
        "embed",
        f"{count(len(rows), 'vector')} of {len(rows[0]) if rows else 0} numbers",
        started,
        vector_list,
        [
            step(
                "Pass each chunk to the model",
                "The model reads the text only. The metadata is not embedded.",
                fields(model=config.EMBEDDING_MODEL, chunks=len(chunks), runs_on="this computer, no API"),
            ),
            step(
                "Get one vector per chunk",
                "Each stripe is one number: blue is negative, orange is positive. A single number means "
                "nothing by itself, but texts with similar meaning get similar patterns.",
                vector_list,
            ),
        ],
    )

    started = time.perf_counter()
    index = pipeline.index()
    saved = index.get(where={"source": source}, include=["embeddings", "documents", "metadatas"])
    in_order = sorted(saved["ids"], key=lambda id_: int(id_.rsplit(":", 1)[1]))
    records = index_records(saved, in_order)
    total = len(index.get(include=[])["ids"])
    same_text = [r["text"] for r in records["items"]] == [c.page_content for c in chunks]
    # Not ==, because the last digits can depend on which chunks are embedded together.
    same_vectors = same_text and all(
        abs(a - b) < 0.002
        for record, row in zip(records["items"], rows)
        for a, b in zip(record["values"], row, strict=True)
    )
    store = stage(
        "store",
        f"{count(len(in_order), 'record')} of {total:,}, each with vector, text and link",
        started,
        records,
        [
            step(
                "Give every chunk an id",
                "The page plus a running number, so a search result can be traced back to its page.",
                fields(ids=", ".join(ids)),
            ),
            step(
                "Save to Chroma",
                "Each record holds the vector from step 3, the chunk's text and its metadata. "
                "Search compares the vectors. Claude is given the text. "
                "The records under Output are read back from the saved index.",
                fields(
                    collection=config.COLLECTION_NAME,
                    folder=config.CHROMA_DIR.name + "/",
                    distance="cosine",
                    records_from_all_pages=total,
                    saved_text_matches_step_2="yes" if same_text else "no, run scripts/ingest.py again",
                    saved_vectors_match_step_3="yes" if same_vectors else "no, run scripts/ingest.py again",
                ),
            ),
        ],
    )
    return [load, chunk, embed, store]


# --- Querying: follow one question --------------------------------------------


def trace_question(typed: str) -> tuple[list[dict], list[RetrievedChunk]]:
    """Everything that happens to a question before Claude is called. Free.

    Returns the records of load, chunk, embed, retrieve and the unsent prompt,
    and the retrieved chunks for trace_generate.
    """
    started = time.perf_counter()
    question = load_question(typed)
    load = stage(
        "question-load",
        f"{len(question):,} characters",
        started,
        text(f"{len(question):,} characters", question),
        [
            step(
                "Take the text from the question box",
                "A page is read from a file. A question arrives as typed text.",
                text(f"As typed, {len(typed):,} characters", typed),
            ),
            step(
                "Trim it",
                "Spaces and blank lines around the question are removed.",
                fields(characters_removed=len(typed) - len(question), characters_left=len(question)),
            ),
        ],
    )

    started = time.perf_counter()
    pieces = split_question(question)
    single = len(pieces) == 1
    names = ["Question"] if single else [f"Piece {n}" for n in range(1, len(pieces) + 1)]
    piece_list = pieces_of(names, pieces)
    chunk = stage(
        "question-chunk",
        "Fits in 1 piece" if single else f"Split into {len(pieces)} pieces",
        started,
        piece_list,
        [
            step(
                "Check the length",
                "The embedding model reads at most 512 tokens (about 2,000 characters) and silently "
                "ignores the rest, so a long question has to be split.",
                fields(
                    question=f"{len(question):,} characters",
                    limit_per_piece=f"{config.CHUNK_SIZE} characters, the same as for a page",
                    split_needed="no" if single else "yes",
                ),
            ),
            step(
                "Keep it whole" if single else "Split it",
                "It is short enough, so the only piece is the whole question."
                if single
                else "Cut between paragraphs first, then lines, then words. Pieces of one paragraph can "
                f"share up to {config.CHUNK_OVERLAP} characters.",
                piece_list,
            ),
        ],
    )

    started = time.perf_counter()
    question_vectors = [embed_question(piece, pipeline.embeddings()) for piece in pieces]
    vector_list = vectors(question_vectors, names)
    embed = stage(
        "question-embed",
        f"{count(len(pieces), 'vector')} of {len(question_vectors[0])} numbers",
        started,
        vector_list,
        [
            step(
                "Add the search instruction",
                f"{config.EMBEDDING_MODEL} expects this sentence in front of a question, "
                "but not in front of a chunk.",
                *(text(name, config.BGE_QUERY_INSTRUCTION + piece) for name, piece in zip(names, pieces)),
            ),
            step(
                "Get one vector per piece",
                "The same model embedded the chunks, so these vectors can be compared with the saved ones.",
                vector_list,
            ),
        ],
    )

    started = time.perf_counter()
    index = pipeline.index()
    hits_per_piece = [search(vector, index) for vector in question_vectors]
    hits = merge(hits_per_piece)
    chunks = complete(hits)
    total = len(index.get(include=[])["ids"])
    found = sum(len(hits) for hits in hits_per_piece)
    if single:
        kept = {hit.document.id for hit in hits}
        wider = search(question_vectors[0], index, k=config.TOP_K + RUNNERS_UP)
        ranking = hits + [hit for hit in wider if hit.document.id not in kept]
        comparisons = [scores("Question", ranking, kept=len(hits))]
    else:
        comparisons = [
            scores(f"{name}: {piece[:70]}...", found, kept=len(found))
            for name, piece, found in zip(names, pieces, hits_per_piece)
        ]
    found_chunks = documents(
        [hit.document for hit in hits], [hit.document.id for hit in hits], [hit.similarity for hit in hits]
    )
    sent_chunks = documents(
        [hit.document for hit in chunks],
        [f"[{n}] {hit.document.id}" for n, hit in enumerate(chunks, start=1)],
        [hit.similarity for hit in chunks],
    )
    retrieve = stage(
        "retrieve",
        f"{len(hits)} of {total:,} chunks, best similarity {hits[0].similarity:.2f}",
        started,
        sent_chunks,
        [
            step(
                "Compare with every saved vector",
                f"Chroma ranks all {total:,} chunks by cosine similarity and keeps the closest "
                f"{config.TOP_K} (k = {config.TOP_K}). "
                + ("The faded ones just missed the cut." if single else "Every piece gets its own search."),
                *comparisons,
            ),
            step(
                "Collect the chunks",
                "The chunks found by all searches in one list, best first, each kept once.",
                fields(chunks_found=found, found_more_than_once=found - len(hits), chunks_kept=len(hits)),
                found_chunks,
            ),
            step(
                "Complete the code examples",
                "A chunk that cuts a code example gets the whole example, and chunks that then overlap "
                "are joined. This is all Claude will see of the docs. If the answer isn't in here, "
                "it can't be found.",
                fields(
                    code_examples_completed=sum("full_text" in hit.document.metadata for hit in hits),
                    joined_with_another=len(hits) - len(chunks),
                    sources_for_claude=len(chunks),
                ),
                sent_chunks,
            ),
        ],
    )
    return [load, chunk, embed, retrieve, trace_prompt(question, chunks)], chunks


def prompt_steps(question: str, chunks: list[RetrievedChunk]) -> list[dict]:
    system, human = build_messages(question, chunks)
    return [
        step(
            "Set the rules",
            "The system prompt: use only the sources, cite them, and admit when they don't answer.",
            text("System prompt", system.content),
        ),
        step(
            "Add the sources and the question",
            "The retrieved chunks, numbered so Claude can cite them, then the question.",
            text("User message", human.content),
        ),
    ]


def trace_prompt(question: str, chunks: list[RetrievedChunk]) -> dict:
    """The generate stage before Claude is called: the finished prompt, not sent."""
    started = time.perf_counter()
    steps = prompt_steps(question, chunks)
    prompt = steps[1]["outputs"][0]["text"]
    record = stage(
        "generate",
        f"Prompt ready, {len(prompt):,} characters. Not sent.",
        started,
        text("The prompt, ready to send. Click Ask to get Claude's answer.", prompt),
        steps,
    )
    record["waiting"] = True
    return record


def usage_fields(usage: dict) -> dict:
    counts = {
        "model": usage["model"],
        "input_tokens": f"{usage['input_tokens']:,}",
        "output_tokens": f"{usage['output_tokens']:,}",
    }
    if usage["cost_usd"] is None:
        return counts | {"cost": "unknown, because config.LLM_PRICES doesn't list this model"}
    price_in, price_out = config.LLM_PRICES[usage["model"]]
    return {
        "model": usage["model"],
        "input": f"{usage['input_tokens']:,} tokens x ${price_in:.2f} per million "
        f"= ${usage['input_tokens'] * price_in / 1e6:.5f}",
        "output": f"{usage['output_tokens']:,} tokens x ${price_out:.2f} per million "
        f"= ${usage['output_tokens'] * price_out / 1e6:.5f}",
        "total_cost": f"${usage['cost_usd']:.5f}",
    }


def trace_generate(typed: str, chunks: list[RetrievedChunk]) -> dict:
    """The generate stage with the answer. Makes one billed call to Claude."""
    started = time.perf_counter()
    question = load_question(typed)
    answer = generate(question, chunks, pipeline.llm())
    sources = [
        {"number": n, "url": chunks[n - 1].document.metadata["url"], "id": chunks[n - 1].document.id}
        for n in answer.cited
    ]
    usage = {
        "model": config.LLM_MODEL,
        "input_tokens": answer.usage.get("input_tokens", 0),
        "output_tokens": answer.usage.get("output_tokens", 0),
        "cost_usd": cost_usd(answer.usage),
    }
    if answer.text == NO_ANSWER:
        summary = "Not in the docs, so no answer"
    else:
        summary = f"Answer cites {count(len(sources), 'source')}"
    return stage(
        "generate",
        summary,
        started,
        {"kind": "answer", "text": answer.text, "sources": sources, "usage": usage},
        [
            *prompt_steps(question, chunks),
            step(
                "Claude writes the answer",
                "Claude reads the prompt and writes the answer.",
                text("Reply, exactly as received", answer.text),
            ),
            step(
                "Count the tokens and the cost",
                "Claude's API reports the tokens but not the price, so the cost is worked out from the "
                "prices in config.py. Output tokens include the model's own thinking, which isn't shown.",
                fields(**usage_fields(usage)),
            ),
            step(
                "Match citations to sources",
                "Each [n] in the answer is looked up in the retrieved chunks. "
                "This shows where a claim should come from. It doesn't prove the claim is right.",
                fields(
                    **{f"[{s['number']}]": s["url"] for s in sources},
                    given_but_not_cited=", ".join(
                        f"[{n}]" for n in range(1, len(chunks) + 1) if n not in answer.cited
                    )
                    or "none",
                ),
            ),
        ],
    )
