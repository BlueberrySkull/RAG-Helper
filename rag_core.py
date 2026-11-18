"""Ядро RAG-пайплайна

Модели (эмбеддер, LLM) принимаются функциями как параметры - это позволяет
тестам подставлять лёгкие фейки вместо реальных моделей (см. test_rag_core.py).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# Порог подобран по реальным оценкам (cos + LEXICAL_WEIGHT * lex): вопросы не по теме
# дают до ~0.51, релевантные - от ~0.79.
RELEVANCE_THRESHOLD = 0.65
LEXICAL_WEIGHT = 0.3  # вклад совпадения по словам в итоговую оценку фрагмента
HISTORY_WEIGHT = 0.5  # вклад предыдущего вопроса пользователя в вектор запроса
LLM_TEMPERATURE = 0.1  # низкая, чтобы маленькая модель меньше выдумывала
STEM_LEN = 4  # грубый "стемминг" для русского: берём первые 4 буквы слова
STOPWORDS = frozenset({
    "как", "что", "это", "для", "или", "при", "если", "все", "его", "она",
    "они", "там", "так", "уже", "чем", "кто", "где", "когда", "мне", "мой",
    "можно", "нужно", "надо", "какой", "какая", "какие", "какую", "этом",
    "этой", "этих", "быть", "будет", "есть", "был", "была", "были", "чтобы",
    "после", "перед", "без", "над", "под", "про", "из", "на", "по", "от",
    "до", "за", "не", "но", "да", "нет", "же", "ли", "бы", "вот", "ещё",
    "еще", "именно", "такой",
})
NOT_FOUND_ANSWER = "В инструкциях этого нет, обратитесь в техническую поддержку"

SYSTEM_PROMPT = (
    "Ты - помощник по внутренней информационной системе ГБУ БДД. "
    "Отвечай на вопрос сотрудника подробно и по шагам, используя только "
    "приведённый ниже контекст из инструкций - объясни весь процесс, а не "
    "только один короткий факт. Ответ должен быть минимум 2-3 предложения. "
    "Если в контексте нет ответа на вопрос, честно скажи, что в инструкциях "
    "этого нет, и посоветуй обратиться в техническую поддержку. "
    "Не придумывай факты, которых нет в контексте."
)


@dataclass
class Chunk:
    text: str
    source: str  # имя файла в knowledge_base, откуда взят фрагмент

    @property
    def title(self) -> str:
        """Заголовок раздела (первая строка '## ...' без решёток)."""
        return self.text.splitlines()[0].lstrip("# ").strip()

    @property
    def body(self) -> str:
        """Текст раздела без строки заголовка."""
        return "\n".join(self.text.splitlines()[1:]).strip()


@dataclass
class Index:
    chunks: list[Chunk]
    vectors: np.ndarray  # (n_chunks, dim), нормализованные эмбеддинги


def load_documents(kb_path: str | Path) -> list[Chunk]:
    """Читает knowledge_base/*.txt и нарезает каждый файл на фрагменты по заголовкам '## '."""
    chunks: list[Chunk] = []
    for file in sorted(Path(kb_path).glob("*.txt")):
        text = file.read_text(encoding="utf-8")
        for section in re.split(r"\n(?=## )", text):
            section = section.strip()
            if section.startswith("##"):
                chunks.append(Chunk(text=section, source=file.name))
    return chunks


def embed_texts(texts: list[str], embedder) -> np.ndarray:
    """Обёртка над sentence-transformers: принимает уже загруженную модель."""
    return np.asarray(embedder.encode(list(texts), normalize_embeddings=True))


def build_index(kb_path: str | Path, embedder) -> Index:
    chunks = load_documents(kb_path)
    vectors = embed_texts([c.text for c in chunks], embedder)
    return Index(chunks=chunks, vectors=vectors)


def stems(text: str) -> set[str]:
    """Значимые слова текста, обрезанные до STEM_LEN букв (без стоп-слов)."""
    words = re.findall(r"[а-яёa-z0-9]+", text.lower())
    return {w[:STEM_LEN] for w in words if len(w) >= 3 and w not in STOPWORDS}


def lexical_scores(query: str, chunks: list[Chunk]) -> np.ndarray:
    """Доля (с весом idf) слов запроса, найденных во фрагменте: от 0 до 1.

    Слова, которых нет ни в одном фрагменте, в расчёт не берутся.
    """
    doc_stems = [stems(c.text) for c in chunks]
    weights = {}
    for stem in stems(query):
        df = sum(stem in d for d in doc_stems)
        if df:
            weights[stem] = np.log((len(chunks) + 1) / df)
    total = sum(weights.values())
    if total == 0:
        return np.zeros(len(chunks))
    return np.array(
        [sum(w for st, w in weights.items() if st in d) / total for d in doc_stems]
    )


def search(
    query_vec: np.ndarray,
    doc_vecs: np.ndarray,
    k: int = 3,
    threshold: float = RELEVANCE_THRESHOLD,
    lex_scores: np.ndarray | None = None,
) -> list[int]:
    """Топ-k по косинусному сходству (векторы нормализованы) плюс вклад
    совпадения по словам (если передан lex_scores), с отсечением по порогу."""
    if len(doc_vecs) == 0:
        return []
    scores = doc_vecs @ np.asarray(query_vec)
    if lex_scores is not None:
        scores = scores + LEXICAL_WEIGHT * np.asarray(lex_scores)
    top_k = np.argsort(-scores)[:k]
    return [int(i) for i in top_k if scores[i] >= threshold]


def build_prompt(question: str, chunks: list[Chunk]) -> str:
    context = "\n\n".join(f"[{c.source}]\n{c.text}" for c in chunks)
    user = f"Контекст:\n{context}\n\nВопрос: {question}"
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n"
    )


def answer(
    question: str,
    index: Index,
    embedder,
    llm,
    history: list[str] | None = None,
) -> dict:
    """Связывает пайплайн: поиск -> (если нашлось) промпт -> генерация -> ответ + источники.

    history - предыдущие вопросы пользователя (от старых к новым). Последний из них
    подмешивается в вектор запроса, чтобы уточняющие вопросы («а если она в этом
    статусе?») искались в той же теме.
    """
    query_vec = embed_texts([question], embedder)[0]
    if history:
        prev_vec = embed_texts([history[-1]], embedder)[0]
        query_vec = query_vec + HISTORY_WEIGHT * prev_vec
        query_vec = query_vec / np.linalg.norm(query_vec)
    lex = lexical_scores(question, index.chunks)
    hit_indices = search(query_vec, index.vectors, lex_scores=lex)
    if not hit_indices:
        return {"answer": NOT_FOUND_ANSWER, "sources": [], "fragments": []}

    chunks = [index.chunks[i] for i in hit_indices]
    prompt = build_prompt(question, chunks)
    completion = llm(
        prompt, max_tokens=512, temperature=LLM_TEMPERATURE, stop=["<|im_end|>"]
    )
    text = completion["choices"][0]["text"].strip()
    sources = sorted({c.source for c in chunks})
    fragments = [
        {"source": c.source, "title": c.title, "body": c.body} for c in chunks
    ]
    return {"answer": text, "sources": sources, "fragments": fragments}


def load_embedder(model_path: str | Path = "models/embedder"):
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(str(model_path))


def load_llm(model_path: str | Path = "models/llm/meno-tiny-0.1-fp16.gguf"):
    from llama_cpp import Llama

    return Llama(model_path=str(model_path), n_ctx=4096, verbose=False)
