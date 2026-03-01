"""Deterministic ConText/NegEx-style context tagger for clinical text.

Detects contextual attributes of clinical findings and conditions:
    - Negation       (ruled out, no evidence of, denied, etc.)
    - Historical     (history of, previous, prior, formerly, etc.)
    - Hypothetical   (rule out, consider, possible, differential, etc.)
    - Family         (family history, mother had, father with, etc.)
    - Uncertain      (uncertain, unclear, probable, likely, etc.)

Design follows the ConText algorithm (Harkema et al., 2009) with:
    - Pre-triggers:  terms that modify FOLLOWING text
    - Post-triggers: terms that modify PRECEDING text
    - Scope window:  configurable word count, bounded by sentence/conjunction
    - Conjunction terminators: "but", "however", "except" break scope

Typical usage::

    from ra_engine.context.context_tagger import ContextTagger

    tagger = ContextTagger()
    flags = tagger.get_context_flags(
        "Patient denies chest pain",
        span_start=16, span_end=26,
    )
    assert flags.negated is True

"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from ra_engine.verifier.schemas import ContextFlags

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass
class TriggerMatch:
    """A trigger term found in the text."""

    start: int
    end: int
    text: str
    category: str          # negation | historical | hypothetical | family | uncertain
    direction: str         # pre | post


@dataclass
class ContextResult:
    """Contextual attributes resolved for a single target span."""

    span_start: int
    span_end: int
    negated: bool = False
    historical: bool = False
    hypothetical: bool = False
    family: bool = False
    uncertain: bool = False
    trigger_text: str = ""
    trigger_category: str = ""


# ---------------------------------------------------------------------------
# Trigger term lists
# ---------------------------------------------------------------------------

# -- Negation pre-triggers (modify text AFTER the trigger) ------------------

NEGATION_PRE_TRIGGERS: list[str] = [
    r"no\s+evidence\s+of",
    r"no\s+signs?\s+of",
    r"no\s+findings?\s+of",
    r"no\s+indication\s+of",
    r"no\s+symptoms?\s+of",
    r"no\s+definite",
    r"no\s+definitive",
    r"no\s+acute",
    r"no\s+new",
    r"no\s+significant",
    r"no\s+convincing",
    r"no\s+radiographic\s+evidence\s+of",
    r"no\b",
    r"denies",
    r"denied",
    r"deny",
    r"negative\s+for",
    r"without\s+evidence\s+of",
    r"without\s+signs?\s+of",
    r"without",
    r"not\s+consistent\s+with",
    r"not\s+demonstrate",
    r"not\s+show",
    r"not\s+reveal",
    r"not\s+found",
    r"not\s+detected",
    r"not\s+identified",
    r"not\s+seen",
    r"not\s+confirmed",
    r"absence\s+of",
    r"absent",
    r"fails?\s+to\s+(?:demonstrate|reveal|show)",
    r"failed\s+to\s+(?:confirm|demonstrate|show)",
    r"free\s+of",
    r"never\s+had",
    r"never\s+developed",
    r"with\s+no",
    r"there\s+is\s+no",
    r"there\s+are\s+no",
    r"there\s+was\s+no",
    r"there\s+were\s+no",
    r"does\s+not\s+have",
    r"did\s+not\s+have",
    r"did\s+not\s+show",
    r"has\s+no",
    r"have\s+no",
    r"had\s+no",
    r"cannot\s+appreciate",
    r"unremarkable\s+for",
    r"test(?:s|ing)?\s+negative\s+for",
    r"workup\s+negative\s+for",
    r"screen(?:ing)?\s+negative\s+for",
    r"evaluation\s+negative\s+for",
    r"rules?\s+him\s+out\s+for",
    r"rules?\s+her\s+out\s+for",
    r"rules?\s+patient\s+out\s+for",
    r"rules?\s+the\s+patient\s+out\s+for",
]

# -- Negation post-triggers (modify text BEFORE the trigger) ----------------

NEGATION_POST_TRIGGERS: list[str] = [
    r"(?:is|was|are|were)\s+ruled\s+out",
    r"has\s+been\s+ruled\s+out",
    r"(?:is|was|are|were)\s+excluded",
    r"has\s+been\s+excluded",
    r"(?:is|was|are|were)\s+(?:un)?likely",
    r"(?:is|was)\s+absent",
    r"(?:is|was)\s+negative",
    r"(?:is|was)\s+not\s+(?:present|found|seen|identified|detected)",
    r"(?:is|was)\s+(?:un)?remarkable",
    r"not\s+appreciated",
    r"not\s+demonstrated",
    r"not\s+evident",
    r"ruled\s+out",
]

# -- Historical triggers ----------------------------------------------------

HISTORICAL_TRIGGERS: list[str] = [
    r"history\s+of",
    r"h/o\b",
    r"hx\s+of",
    r"hx\b",
    r"previous(?:ly)?",
    r"prior\s+(?:history\s+of|diagnosis\s+of|episode\s+of|to)",
    r"prior\b",
    r"past\s+(?:medical\s+)?history\s+(?:of|includes?|significant\s+for)",
    r"past\b",
    r"remote\s+history\s+of",
    r"formerly",
    r"resolved",
    r"in\s+remission",
    r"(?:was|were)\s+(?:treated|diagnosed)\s+(?:in|during)\s+\d{4}",
    r"years?\s+ago",
    r"months?\s+ago",
    r"childhood\s+history\s+of",
    r"status\s+post\b",
    r"s/p\b",
    r"no\s+longer\s+(?:active|present)",
    r"discontinued",
    r"completed\s+(?:treatment|course|therapy)",
    r"no\s+recurrence",
    r"no\s+active\s+(?:treatment|disease|symptoms?)",
    r"off\s+(?:medication|treatment|therapy)",
]

# -- Hypothetical triggers --------------------------------------------------

HYPOTHETICAL_TRIGGERS: list[str] = [
    r"rule\s+out\b",
    r"r/o\b",
    r"rule-out\b",
    r"if\s+(?:the\s+)?(?:patient|pt|she|he)\s+(?:develops?|has|experiences?|presents?)",
    r"should\s+(?:the\s+)?(?:patient|pt|she|he)",
    r"consider(?:ing)?",
    r"possible\b",
    r"possibly",
    r"suspected\b",
    r"suspecting",
    r"suspect\b",
    r"suspicious\s+for",
    r"differential\s+(?:includes?|diagnosis|diagnoses)",
    r"on\s+the\s+differential",
    r"ddx\s+includes?",
    r"evaluate\s+for",
    r"assess\s+for",
    r"to\s+be\s+(?:evaluated|assessed|worked\s+up)\s+for",
    r"pending\s+(?:evaluation|workup|testing|results?)",
    r"awaiting\s+(?:results?|testing|workup)",
    r"cannot\s+(?:exclude|rule\s+out)",
    r"could\s+(?:be|represent|indicate|suggest)",
    r"may\s+(?:be|represent|indicate|suggest)",
    r"might\s+(?:be|represent|indicate|suggest)",
    r"would\s+(?:be|represent|indicate|suggest)",
]

# -- Family triggers --------------------------------------------------------

FAMILY_TRIGGERS: list[str] = [
    r"family\s+history\s+of",
    r"family\s+hx\s+of",
    r"family\s+h/o",
    r"FH\s+of",
    r"FHx\b",
    r"mother\s+(?:had|has|with|diagnosed|was\s+diagnosed)",
    r"father\s+(?:had|has|with|diagnosed|was\s+diagnosed)",
    r"brother\s+(?:had|has|with|diagnosed|was\s+diagnosed)",
    r"sister\s+(?:had|has|with|diagnosed|was\s+diagnosed)",
    r"sibling\s+(?:had|has|with|diagnosed|was\s+diagnosed)",
    r"parent\s+(?:had|has|with|diagnosed|was\s+diagnosed)",
    r"grandmother\s+(?:had|has|with|diagnosed|was\s+diagnosed)",
    r"grandfather\s+(?:had|has|with|diagnosed|was\s+diagnosed)",
    r"maternal\s+(?:history|grandmother|grandfather|aunt|uncle)",
    r"paternal\s+(?:history|grandmother|grandfather|aunt|uncle)",
    r"(?:aunt|uncle)\s+(?:had|has|with|diagnosed|was\s+diagnosed)",
    r"runs?\s+in\s+(?:the\s+)?family",
    r"familial\s+(?:history|predisposition|tendency)",
    r"hereditary",
    r"inherited",
]

# -- Uncertain triggers -----------------------------------------------------

UNCERTAIN_TRIGGERS: list[str] = [
    r"uncertain",
    r"unclear",
    r"questionable",
    r"equivocal",
    r"indeterminate",
    r"probable\b",
    r"probably",
    r"likely\b",
    r"appears?\s+to\s+(?:be|have|show)",
    r"seems?\s+to\s+(?:be|have|show)",
    r"suggests?\b",
    r"suggestive\s+of",
    r"consistent\s+with\s+(?:possible|probable)",
    r"cannot\s+(?:exclude|rule\s+out)",
    r"cannot\s+be\s+(?:excluded|ruled\s+out|confirmed)",
    r"not\s+entirely\s+(?:clear|certain|excluded)",
    r"borderline",
    r"near[\s-]?diagnostic",
    r"presumed",
    r"presumptive",
    r"provisional",
    r"differential\s+includes?",
    r"in\s+question",
]

# -- Scope terminators (break trigger scope) --------------------------------

SCOPE_TERMINATORS: list[str] = [
    r"\bbut\b",
    r"\bhowever\b",
    r"\bexcept\b",
    r"\balthough\b",
    r"\bthough\b",
    r"\bnevertheless\b",
    r"\bnonetheless\b",
    r"\byet\b",
    r"\bstill\b",
    r"\binstead\b",
    r"\brather\b",
    r"\botherwise\b",
    r"\bon\s+the\s+other\s+hand\b",
    r"\bwhich\s+is\b",
    r"\bthat\s+said\b",
]

# -- Double-negation patterns (negate negation -> uncertain) ----------------

_DOUBLE_NEGATION_PATTERNS: list[str] = [
    r"cannot\s+rule\s+out",
    r"can(?:')?t\s+rule\s+out",
    r"cannot\s+exclude",
    r"can(?:')?t\s+exclude",
    r"cannot\s+be\s+ruled\s+out",
    r"can(?:')?t\s+be\s+ruled\s+out",
    r"cannot\s+be\s+excluded",
    r"can(?:')?t\s+be\s+excluded",
    r"not\s+(?:entirely|completely|fully)\s+ruled\s+out",
    r"not\s+(?:entirely|completely|fully)\s+excluded",
    r"unable\s+to\s+rule\s+out",
    r"unable\s+to\s+exclude",
    r"do\s+not\s+rule\s+out",
    r"does\s+not\s+rule\s+out",
    r"did\s+not\s+rule\s+out",
]

# -- Section headers that imply family context ------------------------------

_FAMILY_SECTION_HEADERS: list[str] = [
    r"family\s+history",
    r"family\s+medical\s+history",
    r"familial\s+history",
    r"fam\s+hx",
    r"fhx",
]


# ---------------------------------------------------------------------------
# Compiled patterns
# ---------------------------------------------------------------------------

def _compile_patterns(patterns: list[str], flags: int = re.IGNORECASE) -> re.Pattern:
    """Compile a list of regex strings into a single OR-ed pattern."""
    combined = "|".join(f"(?:{p})" for p in patterns)
    return re.compile(combined, flags)


_NEG_PRE_RE = _compile_patterns(NEGATION_PRE_TRIGGERS)
_NEG_POST_RE = _compile_patterns(NEGATION_POST_TRIGGERS)
_HIST_RE = _compile_patterns(HISTORICAL_TRIGGERS)
_HYPO_RE = _compile_patterns(HYPOTHETICAL_TRIGGERS)
_FAMILY_RE = _compile_patterns(FAMILY_TRIGGERS)
_UNCERTAIN_RE = _compile_patterns(UNCERTAIN_TRIGGERS)
_SCOPE_TERM_RE = _compile_patterns(SCOPE_TERMINATORS)
_DOUBLE_NEG_RE = _compile_patterns(_DOUBLE_NEGATION_PATTERNS)
_FAMILY_SECTION_RE = _compile_patterns(_FAMILY_SECTION_HEADERS)

# Sentence boundary: period/exclamation/question followed by whitespace or EOL
_SENTENCE_BOUNDARY_RE = re.compile(r"[.!?]\s+|[.!?]$|\n")


# ---------------------------------------------------------------------------
# ContextTagger
# ---------------------------------------------------------------------------

class ContextTagger:
    """Deterministic ConText/NegEx-style context tagger for clinical NLP.

    Parameters
    ----------
    scope_window : int
        Maximum number of words a trigger can reach.  Default 10.
    """

    def __init__(self, scope_window: int = 10) -> None:
        self.scope_window = scope_window
        logger.debug(
            "ContextTagger initialised (scope_window=%d)", scope_window
        )

    # ------------------------------------------------------------------
    # Public: tag_spans
    # ------------------------------------------------------------------

    def tag_spans(
        self,
        text: str,
        target_spans: list[Tuple[int, int]],
    ) -> list[ContextResult]:
        """Tag a list of target spans with contextual attributes.

        Parameters
        ----------
        text : str
            Full clinical note text.
        target_spans : list[tuple[int, int]]
            ``(start, end)`` character offsets of target concepts.

        Returns
        -------
        list[ContextResult]
            One ``ContextResult`` per input span, in the same order.
        """
        triggers = self._find_trigger_terms(text)

        # Pre-compute double-negation regions so they override negation
        # and hypothetical triggers that overlap them.
        double_neg_regions: list[Tuple[int, int]] = [
            (m.start(), m.end()) for m in _DOUBLE_NEG_RE.finditer(text)
        ]

        results: list[ContextResult] = []

        for span_start, span_end in target_spans:
            result = ContextResult(span_start=span_start, span_end=span_end)

            # Check for section-level family context
            if self._in_family_section(text, span_start):
                result.family = True
                result.trigger_category = "family"
                result.trigger_text = "(section header)"

            # Check double-negation patterns directly as uncertain triggers.
            # These take priority over any overlapping negation/hypothetical
            # triggers (e.g. "cannot rule out" should yield uncertain, not
            # hypothetical or negated).
            for dn_start, dn_end in double_neg_regions:
                dn_trigger = TriggerMatch(
                    start=dn_start, end=dn_end,
                    text=text[dn_start:dn_end],
                    category="uncertain", direction="pre",
                )
                if self._check_scope(dn_trigger, (span_start, span_end), text):
                    result.uncertain = True
                    if not result.trigger_text:
                        result.trigger_text = dn_trigger.text
                        result.trigger_category = "uncertain"

            # Evaluate each trigger against this span
            for trigger in triggers:
                if not self._check_scope(trigger, (span_start, span_end), text):
                    continue

                # Skip negation/hypothetical triggers that overlap a
                # double-negation region (already handled above).
                if trigger.category in ("negation", "hypothetical"):
                    in_double_neg = any(
                        trigger.start >= dn_s and trigger.start < dn_e
                        or dn_s >= trigger.start and dn_s < trigger.end
                        for dn_s, dn_e in double_neg_regions
                    )
                    if in_double_neg:
                        continue

                # Apply the trigger's category
                if trigger.category == "negation":
                    result.negated = True
                elif trigger.category == "historical":
                    result.historical = True
                elif trigger.category == "hypothetical":
                    result.hypothetical = True
                elif trigger.category == "family":
                    result.family = True
                elif trigger.category == "uncertain":
                    result.uncertain = True

                # Record the first matching trigger
                if not result.trigger_text:
                    result.trigger_text = trigger.text
                    result.trigger_category = trigger.category

            results.append(result)

        return results

    # ------------------------------------------------------------------
    # Public: individual convenience checkers
    # ------------------------------------------------------------------

    def is_negated(self, text: str, span_start: int, span_end: int) -> bool:
        """Return True if the span is negated."""
        flags = self.get_context_flags(text, span_start, span_end)
        return flags.negated

    def is_historical(self, text: str, span_start: int, span_end: int) -> bool:
        """Return True if the span is historical."""
        flags = self.get_context_flags(text, span_start, span_end)
        return flags.historical

    def is_hypothetical(self, text: str, span_start: int, span_end: int) -> bool:
        """Return True if the span is hypothetical."""
        flags = self.get_context_flags(text, span_start, span_end)
        return flags.hypothetical

    def is_family(self, text: str, span_start: int, span_end: int) -> bool:
        """Return True if the span refers to family context."""
        flags = self.get_context_flags(text, span_start, span_end)
        return flags.family

    def is_uncertain(self, text: str, span_start: int, span_end: int) -> bool:
        """Return True if the span is uncertain."""
        flags = self.get_context_flags(text, span_start, span_end)
        return flags.uncertain

    def tag(self, note_text: str, span_text: str) -> ContextFlags:
        """Return context flags for *span_text* within *note_text*.

        This is the interface expected by :class:`ra_engine.verifier.guardrails.Guardrails`.
        It locates the span in the note and delegates to :meth:`get_context_flags`.
        """
        idx = note_text.find(span_text)
        if idx == -1:
            return ContextFlags()
        return self.get_context_flags(note_text, idx, idx + len(span_text))

    def get_context_flags(
        self, text: str, span_start: int, span_end: int
    ) -> ContextFlags:
        """Return full ContextFlags for a single target span.

        Parameters
        ----------
        text : str
            Full clinical note text.
        span_start : int
            Character offset where the target span begins.
        span_end : int
            Character offset where the target span ends.

        Returns
        -------
        ContextFlags
            Pydantic model with boolean flags for each context category.
        """
        results = self.tag_spans(text, [(span_start, span_end)])
        r = results[0]
        return ContextFlags(
            negated=r.negated,
            historical=r.historical,
            hypothetical=r.hypothetical,
            family=r.family,
            uncertain=r.uncertain,
        )

    # ------------------------------------------------------------------
    # Public: gate logic
    # ------------------------------------------------------------------

    def has_active_evidence(
        self,
        text: str,
        target_spans: list[Tuple[int, int]],
        context_results: Optional[list[ContextResult]] = None,
    ) -> bool:
        """Determine if at least one target span is active (not modified).

        An *active* span is one that is NOT negated, NOT purely historical,
        NOT purely hypothetical, and NOT purely family.  Uncertain spans
        are still considered active (they are present in the patient, just
        with lower certainty).

        Parameters
        ----------
        text : str
            Full clinical note text.
        target_spans : list[tuple[int, int]]
            ``(start, end)`` character offsets of evidence spans.
        context_results : list[ContextResult], optional
            Pre-computed context results.  If ``None``, they will be
            computed from ``text`` and ``target_spans``.

        Returns
        -------
        bool
            ``True`` if at least one span qualifies as active evidence.
        """
        if context_results is None:
            context_results = self.tag_spans(text, target_spans)

        for cr in context_results:
            if not cr.negated and not cr.historical and not cr.hypothetical and not cr.family:
                return True
        return False

    # ------------------------------------------------------------------
    # Internal: find trigger terms
    # ------------------------------------------------------------------

    def _find_trigger_terms(self, text: str) -> list[TriggerMatch]:
        """Scan text for all trigger terms across all categories.

        Returns
        -------
        list[TriggerMatch]
            Sorted by start position ascending.
        """
        triggers: list[TriggerMatch] = []

        # Negation pre-triggers
        for m in _NEG_PRE_RE.finditer(text):
            triggers.append(TriggerMatch(
                start=m.start(), end=m.end(),
                text=m.group(), category="negation", direction="pre",
            ))

        # Negation post-triggers
        for m in _NEG_POST_RE.finditer(text):
            triggers.append(TriggerMatch(
                start=m.start(), end=m.end(),
                text=m.group(), category="negation", direction="post",
            ))

        # Historical
        for m in _HIST_RE.finditer(text):
            triggers.append(TriggerMatch(
                start=m.start(), end=m.end(),
                text=m.group(), category="historical", direction="pre",
            ))

        # Hypothetical
        for m in _HYPO_RE.finditer(text):
            triggers.append(TriggerMatch(
                start=m.start(), end=m.end(),
                text=m.group(), category="hypothetical", direction="pre",
            ))

        # Family
        for m in _FAMILY_RE.finditer(text):
            triggers.append(TriggerMatch(
                start=m.start(), end=m.end(),
                text=m.group(), category="family", direction="pre",
            ))

        # Uncertain
        for m in _UNCERTAIN_RE.finditer(text):
            triggers.append(TriggerMatch(
                start=m.start(), end=m.end(),
                text=m.group(), category="uncertain", direction="pre",
            ))

        # Remove duplicate / overlapping triggers, keeping longer matches
        triggers = self._deduplicate_triggers(triggers)

        triggers.sort(key=lambda t: t.start)
        return triggers

    # ------------------------------------------------------------------
    # Internal: scope checking
    # ------------------------------------------------------------------

    def _check_scope(
        self,
        trigger: TriggerMatch,
        target_span: Tuple[int, int],
        text: str,
    ) -> bool:
        """Determine if a target span falls within the scope of a trigger.

        Scope rules:
            - Pre-triggers affect text AFTER them (to the right).
            - Post-triggers affect text BEFORE them (to the left).
            - Scope is bounded by sentence boundaries, conjunctions, and
              the configured word window.

        Parameters
        ----------
        trigger : TriggerMatch
            The trigger term to check.
        target_span : tuple[int, int]
            ``(start, end)`` offsets of the target concept.
        text : str
            Full clinical note text.

        Returns
        -------
        bool
            ``True`` if the target span is within scope.
        """
        span_start, span_end = target_span

        if trigger.direction == "pre":
            # Pre-trigger: target must come AFTER trigger start.
            # Allow partial overlap where the trigger extends into the
            # target span (e.g., "no acute" trigger for "acute exacerbation").
            if span_start < trigger.start:
                return False

            # A trigger that fully contains the target span (or is
            # coextensive with it) should not modify itself.
            if span_start >= trigger.start and span_end <= trigger.end:
                return False

            # Extract the text between trigger end and target start.
            # When the trigger overlaps the target, between is empty (OK).
            gap_start = min(trigger.end, span_start)
            between = text[gap_start:span_start] if gap_start < span_start else ""

            # Check for sentence boundary
            if _SENTENCE_BOUNDARY_RE.search(between):
                return False

            # Check for scope terminators (conjunctions)
            if _SCOPE_TERM_RE.search(between):
                return False

            # Check word-count window
            words_between = len(between.split())
            if words_between > self.scope_window:
                return False

            return True

        elif trigger.direction == "post":
            # Post-trigger: target must come BEFORE trigger
            if span_end > trigger.start:
                return False

            # Extract the text between target end and trigger start
            between = text[span_end:trigger.start]

            # Check for sentence boundary
            if _SENTENCE_BOUNDARY_RE.search(between):
                return False

            # Check for scope terminators
            if _SCOPE_TERM_RE.search(between):
                return False

            # Check word-count window
            words_between = len(between.split())
            if words_between > self.scope_window:
                return False

            return True

        return False

    # ------------------------------------------------------------------
    # Internal: section detection
    # ------------------------------------------------------------------

    def _in_family_section(self, text: str, position: int) -> bool:
        """Check if the position falls within a Family History section.

        Looks backward from the position for a family section header that
        appears as an actual section heading (at start of line, followed
        by colon or end-of-line).  Inline phrases like "family history of
        diabetes" do NOT trigger section-level detection.

        The section is considered to extend until the next section header
        (a line starting with an uppercase word followed by a colon or
        all-caps line) or end of text.

        Parameters
        ----------
        text : str
            Full clinical note text.
        position : int
            Character offset of the target span start.

        Returns
        -------
        bool
            ``True`` if the position is under a family history section.
        """
        # Section headers must appear at start-of-line, followed by colon
        # or end-of-line.  This prevents inline "family history of X" from
        # being treated as a section header.
        family_section_header_re = re.compile(
            r"(?:^|\n)\s*(?:"
            + "|".join(f"(?:{p})" for p in _FAMILY_SECTION_HEADERS)
            + r")\s*(?::|\s*\n)",
            re.IGNORECASE | re.MULTILINE,
        )

        # General section header pattern (for detecting where the next
        # non-family section begins).
        section_header_re = re.compile(
            r"(?:^|\n)\s*([A-Z][A-Za-z\s/]+)\s*(?::|$)",
            re.MULTILINE,
        )

        preceding_text = text[:position]

        # Find the last family section header before this position
        family_header_end = -1
        for m in family_section_header_re.finditer(preceding_text):
            family_header_end = m.end()

        if family_header_end < 0:
            return False

        # Check if any other section header appears between the family
        # header and the current position
        text_after_family_header = text[family_header_end:position]
        for m in section_header_re.finditer(text_after_family_header):
            header_text = m.group(1).strip().lower()
            # If the intervening header is itself a family header, continue
            if _FAMILY_SECTION_RE.search(header_text):
                continue
            # Another section header was found -> position is outside family section
            return False

        return True

    # ------------------------------------------------------------------
    # Internal: trigger deduplication
    # ------------------------------------------------------------------

    @staticmethod
    def _deduplicate_triggers(triggers: list[TriggerMatch]) -> list[TriggerMatch]:
        """Remove overlapping triggers, keeping longer (more specific) ones.

        When two triggers overlap, the longer match wins.  If they have
        the same length, the first one in the list is kept.
        """
        if not triggers:
            return triggers

        # Sort by start, then by length descending (longer first)
        triggers.sort(key=lambda t: (t.start, -(t.end - t.start)))

        kept: list[TriggerMatch] = []
        for trigger in triggers:
            # Check overlap with every kept trigger
            overlaps = False
            for k in kept:
                if trigger.start < k.end and trigger.end > k.start:
                    # Overlapping: keep the longer one
                    if (trigger.end - trigger.start) > (k.end - k.start):
                        kept.remove(k)
                        kept.append(trigger)
                    overlaps = True
                    break
            if not overlaps:
                kept.append(trigger)

        return kept
