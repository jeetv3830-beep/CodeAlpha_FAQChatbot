"""NLP engine for the CodeAlpha FAQ chatbot.

The engine indexes every primary FAQ question and its alternative phrasings,
then matches a user question with word-level and character-level TF-IDF plus
cosine similarity. All answers come from ``faqs.json``; nothing is generated.
"""

from dataclasses import asdict, dataclass
import difflib
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer as _WordNetLemmatizer
except ImportError:
    nltk = None
    stopwords = None
    _WordNetLemmatizer = None

logger = logging.getLogger(__name__)

DEFAULT_CONFIDENCE_THRESHOLD = 0.35
CHAR_CONFIDENCE_THRESHOLD = 0.44
WORD_NGRAM_RANGE = (1, 2)
CHAR_NGRAM_RANGE = (3, 5)
FUZZY_TOKEN_THRESHOLD = 0.75
MIN_CONTENT_COVERAGE = 0.4

DEFAULT_FALLBACK_MESSAGE = (
    "I'm sorry, I couldn't find a confident answer to your question in the FAQ knowledge base. "
    "Please try rephrasing your question, or contact CodeAlpha directly at services@codealpha.tech "
    "or via the official internship WhatsApp group for assistance."
)

NEGATION_WORDS = {"no", "not", "nor", "none", "neither", "never", "cannot"}

GENERIC_TERMS = {
    "tell", "explain", "describe", "give", "show", "info", "information",
    "question", "please", "want", "know", "ask", "something", "anything",
}

DOMAIN_SYNONYMS = {
    "finish": "complete", "finished": "complete", "finishes": "complete",
    "repo": "repository", "repos": "repository",
    "perk": "benefit", "perks": "benefit",
    "certification": "certificate",
}

FALLBACK_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
    "any", "are", "as", "at", "be", "because", "been", "before", "being", "below",
    "between", "both", "but", "by", "could", "did", "do", "does", "doing", "down",
    "during", "each", "few", "for", "from", "further", "had", "has", "have",
    "having", "he", "her", "here", "hers", "herself", "him", "himself", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "itself", "just", "me",
    "more", "most", "my", "myself", "of", "off", "on", "once", "only", "or",
    "other", "ought", "our", "ours", "ourselves", "out", "over", "own", "same",
    "she", "should", "so", "some", "such", "than", "that", "the", "their",
    "theirs", "them", "themselves", "then", "there", "these", "they", "this",
    "those", "through", "to", "too", "under", "until", "up", "very", "was",
    "we", "were", "what", "when", "where", "which", "while", "who", "whom",
    "why", "with", "would", "you", "your", "yours", "yourself", "yourselves",
}


class RuleLemmatizer:
    """Tiny offline stand-in for WordNet covering common English inflections."""

    IRREGULAR = {
        "is": "be", "are": "be", "was": "be", "were": "be", "am": "be",
        "has": "have", "had": "have", "does": "do", "did": "do",
        "goes": "go", "went": "go", "children": "child", "people": "person",
        "men": "man", "women": "woman",
    }
    KEEP_E = {"complet", "activat", "creat", "generat", "giv", "shar", "us", "clud", "volv"}

    def lemmatize(self, token: str, pos: str = "n") -> str:
        token = token.lower()
        if token in self.IRREGULAR:
            return self.IRREGULAR[token]

        if pos == "v":
            if token.endswith("ies") and len(token) > 4:
                return token[:-3] + "y"
            if token.endswith("ing") and len(token) > 5:
                stem = token[:-3]
            elif token.endswith("ed") and len(token) > 4:
                stem = token[:-2]
            else:
                stem = ""
            if stem:
                if len(stem) > 2 and stem[-1] == stem[-2] and stem[-1] not in "aeiou":
                    stem = stem[:-1]
                return stem + "e" if stem in self.KEEP_E else stem

        if token.endswith("ies") and len(token) > 4:
            return token[:-3] + "y"
        if len(token) <= 3 or token.endswith("ss") or not token.endswith("s"):
            return token
        return token[:-1]


def _nltk_resource_available(name: str) -> bool:
    """Accept either an extracted corpus directory or its downloaded zip."""
    if nltk is None:
        return False
    for path in (f"corpora/{name}", f"corpora/{name}.zip"):
        try:
            nltk.data.find(path)
            return True
        except LookupError:
            continue
    return False


def ensure_nltk_resources() -> List[str]:
    """Report optional NLTK corpora without downloading anything at startup.

    Returns the names of missing packages. Downloads are intentionally left to
    the user because they can stall on an offline machine; built-in fallbacks
    produce usable results in the meantime.
    """
    if nltk is None:
        logger.info("NLTK is not installed; using built-in text-processing fallbacks.")
        return ["nltk"]

    missing = [name for name in ("stopwords", "wordnet") if not _nltk_resource_available(name)]
    if missing:
        logger.info(
            "Optional NLTK data missing: %s. Using built-in fallbacks "
            "(install with: python -c \"import nltk; nltk.download('%s')\").",
            ", ".join(missing), missing[0],
        )
    return missing


@dataclass
class ChatbotResponse:
    """Structured representation of a chatbot query response."""

    answer: str
    matched_question: Optional[str]
    similarity_score: float
    faq_id: Optional[int]
    is_accepted: bool

    def to_dict(self) -> Dict[str, Any]:
        """Convert the response dataclass to a standard dictionary."""
        return asdict(self)


class FAQChatbot:
    """FAQ matcher built on word/character TF-IDF and cosine similarity."""

    def __init__(
        self,
        dataset_path: str = "faqs.json",
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        fallback_message: str = DEFAULT_FALLBACK_MESSAGE,
    ) -> None:
        """Load the dataset, validate it, and build the matching indexes.

        Raises:
            FileNotFoundError: If the dataset path does not exist.
            ValueError: If the dataset is empty, malformed, or invalid.
        """
        self.dataset_path = dataset_path
        self._confidence_threshold = float(confidence_threshold)
        self.fallback_message = fallback_message

        ensure_nltk_resources()
        self.lemmatizer = self._make_lemmatizer()
        self.stop_words = self._make_stopwords() - NEGATION_WORDS

        self.raw_faqs: List[Dict[str, Any]] = []
        self.indexed_questions: List[str] = []
        self.preprocessed_corpus: List[str] = []
        self.question_to_faq_map: List[Dict[str, Any]] = []
        self.faq_ids: List[int] = []
        self.faq_tokens: Dict[int, set] = {}

        self.vectorizer: Optional[TfidfVectorizer] = None
        self.tfidf_matrix: Optional[np.ndarray] = None
        self.char_vectorizer: Optional[TfidfVectorizer] = None
        self.char_tfidf_matrix: Optional[np.ndarray] = None

        self._load_and_index()

    @property
    def confidence_threshold(self) -> float:
        """Get the word-similarity threshold required to accept a match."""
        return self._confidence_threshold

    @confidence_threshold.setter
    def confidence_threshold(self, value: float) -> None:
        """Set a new threshold, clamped between 0.0 and 1.0."""
        self._confidence_threshold = max(0.0, min(1.0, float(value)))

    @staticmethod
    def _make_lemmatizer():
        """Use WordNet when its corpus is present, otherwise the built-in rules."""
        if _WordNetLemmatizer is not None and _nltk_resource_available("wordnet"):
            try:
                lemmatizer = _WordNetLemmatizer()
                if lemmatizer.lemmatize("tasks") == "task":
                    return lemmatizer
            except (LookupError, OSError):
                pass
        return RuleLemmatizer()

    @staticmethod
    def _make_stopwords() -> set:
        if stopwords is not None:
            try:
                return set(stopwords.words("english"))
            except (LookupError, OSError):
                pass
        return set(FALLBACK_STOPWORDS)

    def _load_and_validate_dataset(self) -> List[Dict[str, Any]]:
        """Load and validate FAQ records from the JSON dataset file."""
        if not os.path.exists(self.dataset_path):
            raise FileNotFoundError(f"FAQ dataset file not found at: '{self.dataset_path}'")

        try:
            with open(self.dataset_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (json.JSONDecodeError, UnicodeError) as exc:
            raise ValueError(f"Malformed JSON in dataset file '{self.dataset_path}': {exc}") from exc

        if not isinstance(data, list):
            raise ValueError(f"FAQ dataset root must be a JSON array (list), got {type(data).__name__}.")
        if not data:
            raise ValueError(f"FAQ dataset at '{self.dataset_path}' is empty.")

        validated: List[Dict[str, Any]] = []
        required = {"id", "question", "answer"}
        for idx, item in enumerate(data):
            if not isinstance(item, dict):
                raise ValueError(f"Record at index {idx} is not a JSON object.")
            missing = required - set(item.keys())
            if missing:
                raise ValueError(
                    f"Record at index {idx} (ID: {item.get('id', 'unknown')}) "
                    f"missing required fields: {missing}"
                )
            if not isinstance(item["question"], str) or not item["question"].strip():
                raise ValueError(f"Record at index {idx} has a missing or empty 'question' string.")
            if not isinstance(item["answer"], str) or not item["answer"].strip():
                raise ValueError(f"Record at index {idx} has a missing or empty 'answer' string.")

            variations = item.get("variations", [])
            if not isinstance(variations, list) or not all(isinstance(v, str) for v in variations):
                raise ValueError(f"Record at index {idx} 'variations' must be a list of strings.")

            validated.append({
                "id": item["id"],
                "question": item["question"].strip(),
                "variations": [v.strip() for v in variations if v.strip()],
                "answer": item["answer"].strip(),
            })
        return validated

    def preprocess_text(self, text: Optional[str]) -> str:
        """Lowercase, tokenize, strip stopwords, lemmatize, and normalize a string."""
        if not text or not isinstance(text, str):
            return ""

        tokens = re.findall(r"\b[a-zA-Z0-9']+\b", text.lower())
        cleaned: List[str] = []
        for token in tokens:
            token = token.strip("'")
            if not token or (len(token) == 1 and not token.isdigit()):
                continue
            if token in self.stop_words:
                continue
            lemma = self.lemmatizer.lemmatize(token, pos="v")
            lemma = self.lemmatizer.lemmatize(lemma, pos="n")
            cleaned.append(DOMAIN_SYNONYMS.get(lemma, lemma))
        return " ".join(cleaned)

    def _load_and_index(self) -> None:
        """Build both TF-IDF indexes over all primary questions and variations."""
        self.raw_faqs = self._load_and_validate_dataset()
        self.indexed_questions.clear()
        self.preprocessed_corpus.clear()
        self.question_to_faq_map.clear()
        self.faq_tokens.clear()

        for faq in self.raw_faqs:
            for question in [faq["question"]] + faq["variations"]:
                processed = self.preprocess_text(question)
                if not processed:
                    continue
                self.indexed_questions.append(question)
                self.preprocessed_corpus.append(processed)
                self.question_to_faq_map.append(faq)
                self.faq_tokens.setdefault(faq["id"], set()).update(processed.split())

        if not self.preprocessed_corpus:
            raise ValueError("No valid questions could be indexed from the dataset after preprocessing.")

        self.faq_ids = sorted(self.faq_tokens)
        self.vectorizer = TfidfVectorizer(ngram_range=WORD_NGRAM_RANGE, sublinear_tf=True)
        self.tfidf_matrix = self.vectorizer.fit_transform(self.preprocessed_corpus)
        self.char_vectorizer = TfidfVectorizer(
            analyzer="char_wb", ngram_range=CHAR_NGRAM_RANGE, sublinear_tf=True
        )
        self.char_tfidf_matrix = self.char_vectorizer.fit_transform(self.preprocessed_corpus)
        logger.debug(
            "FAQChatbot ready: %d question patterns from %d FAQ topics.",
            len(self.indexed_questions), len(self.raw_faqs),
        )

    @staticmethod
    def _content_coverage(query_tokens: set, faq_tokens: set) -> float:
        """Fraction of the query's topic words found in a FAQ's question patterns.

        Near-matches count too, so simple misspellings still cover their word.
        A low fraction means the rest of the question was ignored, which is how
        confident-but-wrong answers usually happen.
        """
        content_tokens = query_tokens - GENERIC_TERMS
        if not content_tokens:
            return 0.0
        faq_content = faq_tokens - GENERIC_TERMS
        covered = 0
        for query_token in content_tokens:
            if any(
                query_token == faq_token
                or difflib.SequenceMatcher(None, query_token, faq_token).ratio() >= FUZZY_TOKEN_THRESHOLD
                for faq_token in faq_content
            ):
                covered += 1
        return covered / len(content_tokens)

    def _fallback(self, score: float = 0.0) -> ChatbotResponse:
        return ChatbotResponse(
            answer=self.fallback_message,
            matched_question=None,
            similarity_score=round(max(0.0, score), 4),
            faq_id=None,
            is_accepted=False,
        )

    def get_response(self, user_question: Optional[str]) -> ChatbotResponse:
        """Return the best verified answer, or the fallback when confidence is low."""
        if not user_question or not isinstance(user_question, str) or not user_question.strip():
            return ChatbotResponse(
                answer="Please enter a valid question to receive an answer.",
                matched_question=None,
                similarity_score=0.0,
                faq_id=None,
                is_accepted=False,
            )

        cleaned = self.preprocess_text(user_question)
        if not cleaned:
            return self._fallback()
        if self.vectorizer is None or self.tfidf_matrix is None:
            raise RuntimeError("Chatbot vectorizer or index has not been initialized.")

        query_tokens = set(cleaned.split())
        word_scores = cosine_similarity(
            self.vectorizer.transform([cleaned]), self.tfidf_matrix
        ).flatten()
        char_scores = cosine_similarity(
            self.char_vectorizer.transform([cleaned]), self.char_tfidf_matrix
        ).flatten()

        best_word = {faq_id: 0.0 for faq_id in self.faq_ids}
        best_char = {faq_id: 0.0 for faq_id in self.faq_ids}
        word_row = {faq_id: -1 for faq_id in self.faq_ids}
        char_row = {faq_id: -1 for faq_id in self.faq_ids}
        for idx, faq in enumerate(self.question_to_faq_map):
            faq_id = faq["id"]
            if word_scores[idx] > best_word[faq_id]:
                best_word[faq_id] = float(word_scores[idx])
                word_row[faq_id] = idx
            if char_scores[idx] > best_char[faq_id]:
                best_char[faq_id] = float(char_scores[idx])
                char_row[faq_id] = idx

        best_id = max(self.faq_ids, key=lambda faq_id: max(best_word[faq_id], best_char[faq_id]))
        word_score = best_word[best_id]
        char_score = best_char[best_id]

        query_negated = bool(query_tokens & NEGATION_WORDS)
        faq_negated = bool(self.faq_tokens[best_id] & NEGATION_WORDS)
        if query_negated != faq_negated:
            return self._fallback()
        if self._content_coverage(query_tokens, self.faq_tokens[best_id]) < MIN_CONTENT_COVERAGE:
            return self._fallback()

        accepted = word_score >= self._confidence_threshold
        if accepted:
            matched_index = word_row[best_id]
            score = word_score
        elif char_score >= min(
            1.0, CHAR_CONFIDENCE_THRESHOLD + (self._confidence_threshold - DEFAULT_CONFIDENCE_THRESHOLD)
        ):
            accepted = True
            matched_index = char_row[best_id]
            score = char_score
        else:
            return self._fallback(word_score)

        faq = self.question_to_faq_map[matched_index]
        return ChatbotResponse(
            answer=faq["answer"],
            matched_question=self.indexed_questions[matched_index],
            similarity_score=round(score, 4),
            faq_id=best_id,
            is_accepted=True,
        )

    def get_faq_summary(self) -> List[Dict[str, Any]]:
        """Return a lightweight summary of all available FAQ topics."""
        return [
            {
                "id": faq["id"],
                "question": faq["question"],
                "variations_count": len(faq.get("variations", [])),
            }
            for faq in self.raw_faqs
        ]
