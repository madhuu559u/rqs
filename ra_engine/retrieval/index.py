"""TF-IDF search index over ICD-10 descriptions.

Wraps ``sklearn.feature_extraction.text.TfidfVectorizer`` and
``sklearn.metrics.pairwise.cosine_similarity`` to provide fast,
relevance-ranked retrieval of ICD codes given free-text clinical
queries.
"""

from __future__ import annotations

import logging
import re
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# Medical abbreviation expansions applied during preprocessing.
# Mapping: abbreviation -> expansion (lowercased).
_MEDICAL_ABBREVIATIONS: dict[str, str] = {
    "dm": "diabetes mellitus",
    "dm2": "diabetes mellitus type 2",
    "dm1": "diabetes mellitus type 1",
    "htn": "hypertension",
    "chf": "congestive heart failure",
    "copd": "chronic obstructive pulmonary disease",
    "ckd": "chronic kidney disease",
    "esrd": "end stage renal disease",
    "cad": "coronary artery disease",
    "afib": "atrial fibrillation",
    "mi": "myocardial infarction",
    "cva": "cerebrovascular accident stroke",
    "dvt": "deep vein thrombosis",
    "pe": "pulmonary embolism",
    "ra": "rheumatoid arthritis",
    "sle": "systemic lupus erythematosus",
    "ms": "multiple sclerosis",
    "als": "amyotrophic lateral sclerosis",
    "hiv": "human immunodeficiency virus",
    "aids": "acquired immunodeficiency syndrome",
    "bka": "below knee amputation",
    "aka": "above knee amputation",
    "tia": "transient ischemic attack",
    "pvd": "peripheral vascular disease",
    "pad": "peripheral arterial disease",
    "gi": "gastrointestinal",
    "uti": "urinary tract infection",
    "bmi": "body mass index",
    "nstemi": "non st elevation myocardial infarction",
    "stemi": "st elevation myocardial infarction",
    "hf": "heart failure",
    "cf": "cystic fibrosis",
    "ibd": "inflammatory bowel disease",
    "uc": "ulcerative colitis",
    "mg": "myasthenia gravis",
}


class ICDIndex:
    """TF-IDF search index over ICD descriptions.

    Builds a sparse TF-IDF matrix from the ``search_text`` of every
    entry in an :class:`~ra_engine.retrieval.icd_catalog.ICDCatalog` and
    ranks query results by cosine similarity.

    Usage
    -----
    >>> from ra_engine.retrieval.icd_catalog import ICDCatalog
    >>> catalog = ICDCatalog()
    >>> catalog.load_from_csv("data/reference/v28_icd_to_hcc.csv")
    >>> index = ICDIndex(catalog)
    >>> index.build()
    >>> results = index.search("diabetes chronic kidney", top_k=10)
    """

    def __init__(self, catalog) -> None:
        """
        Parameters
        ----------
        catalog : ICDCatalog
            A populated ICD catalog whose entries will be indexed.
        """
        from ra_engine.retrieval.icd_catalog import ICDCatalog

        if not isinstance(catalog, ICDCatalog):
            raise TypeError(f"Expected ICDCatalog, got {type(catalog).__name__}")

        self._catalog = catalog
        self._vectorizer = None
        self._tfidf_matrix = None
        self._code_order: list[str] = []
        self._built = False

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build(self, analyzer: str = "english") -> None:
        """Build the TF-IDF matrix from the catalog entries.

        Parameters
        ----------
        analyzer : str
            Strategy for the ``TfidfVectorizer``.  ``"english"`` applies
            English stop-word removal.  Alternatively ``"word"`` keeps
            all tokens.
        """
        from sklearn.feature_extraction.text import TfidfVectorizer

        entries = self._catalog.all_entries()
        if not entries:
            logger.warning("ICDIndex.build() called on an empty catalog.")
            self._built = False
            return

        # Assemble the corpus: one document per ICD code
        self._code_order = []
        corpus: list[str] = []
        for entry in entries:
            self._code_order.append(entry.code)
            corpus.append(self._preprocess(entry.search_text))

        # Configure the vectorizer
        stop_words = "english" if analyzer == "english" else None
        self._vectorizer = TfidfVectorizer(
            stop_words=stop_words,
            ngram_range=(1, 2),
            max_df=0.95,
            min_df=1,
            sublinear_tf=True,
            dtype=np.float32,
        )

        self._tfidf_matrix = self._vectorizer.fit_transform(corpus)
        self._built = True
        logger.info(
            "ICDIndex built: %d documents, %d features.",
            self._tfidf_matrix.shape[0],
            self._tfidf_matrix.shape[1],
        )

    # ------------------------------------------------------------------
    # Search
    # ------------------------------------------------------------------

    def search(self, query: str, top_k: int = 20) -> list[tuple[str, float]]:
        """Search the index for ICD codes relevant to *query*.

        Parameters
        ----------
        query : str
            Free-text clinical text or keyword query.
        top_k : int
            Maximum results to return.

        Returns
        -------
        list[tuple[str, float]]
            ``[(icd_code, cosine_score), ...]`` sorted by descending score.
        """
        if not self._built or self._vectorizer is None or self._tfidf_matrix is None:
            logger.warning("ICDIndex.search() called before build().")
            return []

        from sklearn.metrics.pairwise import cosine_similarity

        processed_query = self._preprocess(query)
        if not processed_query.strip():
            return []

        query_vec = self._vectorizer.transform([processed_query])
        scores = cosine_similarity(query_vec, self._tfidf_matrix).flatten()

        # Get top-k indices
        if top_k >= len(scores):
            top_indices = np.argsort(scores)[::-1]
        else:
            # Partial sort for efficiency
            top_indices = np.argpartition(scores, -top_k)[-top_k:]
            top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        results: list[tuple[str, float]] = []
        for idx in top_indices:
            score = float(scores[idx])
            if score <= 0.0:
                break
            results.append((self._code_order[idx], score))

        return results

    # ------------------------------------------------------------------
    # Preprocessing
    # ------------------------------------------------------------------

    def _preprocess(self, text: str) -> str:
        """Tokenize and expand medical abbreviations.

        Parameters
        ----------
        text : str
            Raw text to preprocess.

        Returns
        -------
        str
            Cleaned, lowered, abbreviation-expanded text.
        """
        text = text.lower()

        # Replace punctuation with spaces (keep alphanumeric)
        text = re.sub(r"[^a-z0-9\s]", " ", text)

        # Expand medical abbreviations: match whole words only
        tokens = text.split()
        expanded: list[str] = []
        for tok in tokens:
            if tok in _MEDICAL_ABBREVIATIONS:
                expanded.append(_MEDICAL_ABBREVIATIONS[tok])
            else:
                expanded.append(tok)

        return " ".join(expanded)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_built(self) -> bool:
        """Whether the index has been built."""
        return self._built

    @property
    def vocabulary_size(self) -> int:
        """Number of unique features in the TF-IDF vocabulary."""
        if self._vectorizer is not None and hasattr(self._vectorizer, "vocabulary_"):
            return len(self._vectorizer.vocabulary_)
        return 0

    def __repr__(self) -> str:
        n_docs = len(self._code_order) if self._code_order else 0
        return f"ICDIndex(documents={n_docs}, built={self._built})"
