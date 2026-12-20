
"""Deterministic citation validation against retrieved evidence only."""
from __future__ import annotations

import re

CITATION_RE = re.compile(
    r"\[Source:\s*([^,\]]+),\s*(?:page\s*(\d+)|location\s*:\s*([^\]]+))\]",
    re.I,
)


def _citation_key(match):
    if match.group(2):
        return (
            match.group(1).strip(),
            "page",
            int(match.group(2)),
        )

    return (
        match.group(1).strip(),
        "location",
        (match.group(3) or "").strip(),
    )


def _document_citation_key(document):
    location = str(document.get("source_location", "")).strip()

    if location:
        return (
            str(document.get("source", "")).strip(),
            "location",
            location,
        )

    return (
        str(document.get("source", "")).strip(),
        "page",
        int(document.get("page", 0)),
    )


def _document_citation_keys(document):
    refs = [document]
    refs.extend(
        x
        for x in document.get("duplicate_sources", [])
        if isinstance(x, dict)
    )

    return {
        _document_citation_key(ref)
        for ref in refs
        if ref.get("source")
    }


def _split_sentences(text: str) -> list[str]:
    """Split sentences without treating common abbreviations as endings."""

    abbreviations = (
        "Ch",
        "Mr",
        "Mrs",
        "Ms",
        "Dr",
        "Prof",
        "Sr",
        "Jr",
        "St",
        "No",
    )

    protected = text or ""

    for abbreviation in abbreviations:
        protected = re.sub(
            rf"\b{re.escape(abbreviation)}\.",
            abbreviation + "<DOCUMIND_DOT>",
            protected,
            flags=re.IGNORECASE,
        )

    parts = re.split(
        r"(?<=[.!?])\s+(?!\[Source:)"
        r"|(?<=\])\s+(?=[A-Z0-9])"
        r"|\n(?=\s*[-*\d])",
        protected,
    )

    return [
        part.replace("<DOCUMIND_DOT>", ".").strip()
        for part in parts
        if part.strip()
    ]


def _is_non_factual_intro(sentence: str) -> bool:
    """Recognize narrow list-introduction phrases, not factual statements.

    These phrases only announce that a list follows. They do not exempt the
    list items themselves from citation or claim-level validation.
    """
    value = CITATION_RE.sub("", str(sentence or ""))
    value = re.sub(r"^\s*(?:[-*+]\s+|\d+[.)]\s+)", "", value)
    value = re.sub(r"\s+", " ", value).strip().casefold()

    patterns = (
        # Examples: "Based on the provided document, the compliance rules are:"
        # and "Based on the provided evidence, the compliance rules are:"
        r"^based on (?:the )?(?:provided )?(?:document|documents|evidence),? "
        r"the [a-z][a-z0-9 _-]{0,60} (?:are|include):$",
        # Examples: "The following compliance rules are:" and
        # "The compliance rules are:"
        r"^the following [a-z][a-z0-9 _-]{0,60} (?:are|include):$",
        r"^the [a-z][a-z0-9 _-]{0,60} (?:are|include):$",
        # Short neutral introductions ending in a colon.
        r"^(?:here are|these are) (?:the )?[a-z][a-z0-9 _-]{0,60}:$",
    )
    return any(re.fullmatch(pattern, value) for pattern in patterns)


def validate_citations(answer: str, documents: list[dict]) -> dict:
    """Validate citations against retrieved documents."""

    allowed = (
        set().union(
            *(_document_citation_keys(d) for d in documents)
        )
        if documents
        else set()
    )

    found = [
        _citation_key(match)
        for match in CITATION_RE.finditer(answer or "")
    ]

    invalid = [
        (
            {
                "document": item[0],
                "page": item[2],
            }
            if item[1] == "page"
            else {
                "document": item[0],
                "location": item[2],
            }
        )
        for item in found
        if item not in allowed
    ]

    sentences = _split_sentences(answer)

    uncited = []

    for sentence in sentences:
        if re.search(r"\[Source:", sentence, re.I):
            continue

        # Ignore narrowly recognized list-introduction framing only.
        if _is_non_factual_intro(sentence):
            continue

        # Ignore headings and short conversational labels.
        if (
            len(re.findall(r"\w+", sentence)) >= 5
            and not sentence.startswith("#")
        ):
            uncited.append(sentence)

    return {
        "valid": bool(found) and not invalid and not uncited,
        "citations": [
            (
                {
                    "document": item[0],
                    "page": item[2],
                }
                if item[1] == "page"
                else {
                    "document": item[0],
                    "location": item[2],
                }
            )
            for item in found
        ],
        "invalid": invalid,
        "uncited_sentences": uncited,
    }


def attach_claim_citations(claims, documents):
    output = []

    for index, item in enumerate(claims, 1):
        citations = []

        for idx in item.get("evidence_ids", []):
            if not (
                isinstance(idx, int)
                and 1 <= idx <= len(documents)
            ):
                continue

            document = documents[idx - 1]

            refs = [document]
            refs.extend(
                x
                for x in document.get("duplicate_sources", [])
                if isinstance(x, dict)
            )

            for ref in refs:
                citation = {
                    "document": ref.get("source", ""),
                    "evidence": document.get("content", ""),
                }

                if ref.get("source_location"):
                    citation["location"] = ref["source_location"]
                else:
                    citation["page"] = int(
                        ref.get("page", document.get("page", 0))
                    )

                if citation not in citations:
                    citations.append(citation)

        output.append({
            "claim_id": f"claim_{index}",
            "claim": item.get("claim", ""),
            "supported": (
                bool(item.get("supported"))
                and bool(citations)
            ),
            "citations": citations,
        })

    return output


def validate_claim_level_citations(
    answer: str,
    documents: list[dict],
    claims: list[dict],
    sentence_claim_mappings=None,
) -> dict:
    """Validate sentence-to-claim and claim-to-evidence mappings.

    Use the model-provided mappings first. If a mapping is missing or its
    sentence wording differs slightly from the final answer, allow a strict
    deterministic fallback only when every meaningful token in a supported
    claim appears in the answer sentence. Citation-to-evidence validation is
    still performed for every matched claim.
    """
    base = validate_citations(answer, documents)

    if not claims:
        return {
            **base,
            "valid": False,
            "claim_level_valid": False,
            "reason": "No verified claim-to-evidence mappings were supplied.",
        }

    by_id = {
        str(claim.get("claim_id")): claim
        for claim in claims
        if claim.get("supported") and claim.get("claim_id")
    }

    def norm(value):
        value = CITATION_RE.sub("", str(value or ""))
        value = value.casefold()
        value = re.sub(r"[^\w]+", " ", value)
        return re.sub(r"\s+", " ", value).strip()

    supplied_mappings = [
        mapping
        for mapping in (sentence_claim_mappings or [])
        if (
            isinstance(mapping, dict)
            and norm(mapping.get("sentence"))
            and isinstance(mapping.get("claim_ids"), list)
            and mapping.get("claim_ids")
        )
    ]
    mappings = {
        norm(mapping.get("sentence")): mapping.get("claim_ids", [])
        for mapping in supplied_mappings
    }

    # Conservative fallback vocabulary: remove only grammatical filler.
    stop_words = {
        "a", "an", "and", "are", "as", "at", "be", "been", "being",
        "by", "for", "from", "he", "her", "his", "i", "in", "is",
        "it", "its", "of", "on", "or", "she", "that", "the", "their",
        "them", "they", "this", "to", "was", "were", "who", "with",
    }

    def meaningful_tokens(value):
        return {
            token for token in norm(value).split()
            if token not in stop_words and len(token) > 1
        }

    sentences = _split_sentences(answer)
    failures = []

    for sentence in sentences:
        if (
            len(re.findall(r"\w+", sentence)) < 5
            or sentence.startswith("#")
            or _is_non_factual_intro(sentence)
        ):
            continue

        refs = {
            _citation_key(match)
            for match in CITATION_RE.finditer(sentence)
        }

        if not refs:
            failures.append({
                "sentence": sentence,
                "reason": "Factual sentence has no citation.",
            })
            continue

        claim_ids = mappings.get(norm(sentence), [])
        claim_ids = [str(cid) for cid in claim_ids if str(cid) in by_id]

        # A deterministic wording fallback is permitted only when the model
        # supplied at least one explicit sentence-to-claim mapping, but its
        # sentence text differs from the final answer. If no mappings were
        # supplied at all, fail closed (required by the reliability tests).
        if not claim_ids and supplied_mappings:
            sentence_tokens = meaningful_tokens(sentence)
            for claim_id, claim in by_id.items():
                claim_tokens = meaningful_tokens(claim.get("claim", ""))
                if claim_tokens and claim_tokens.issubset(sentence_tokens):
                    claim_ids.append(claim_id)

        if not claim_ids:
            failures.append({
                "sentence": sentence,
                "reason": "No explicit or deterministic sentence-to-claim mapping was found.",
            })
            continue

        allowed = set()

        for claim_id in claim_ids:
            claim = by_id.get(claim_id)

            if not claim:
                failures.append({
                    "sentence": sentence,
                    "reason": f"Unknown or unsupported claim ID: {claim_id}.",
                })
                continue

            for citation in claim.get("citations", []):
                if citation.get("location"):
                    allowed.add((
                        str(citation.get("document", "")).strip(),
                        "location",
                        str(citation["location"]).strip(),
                    ))
                elif citation.get("page") is not None:
                    allowed.add((
                        str(citation.get("document", "")).strip(),
                        "page",
                        int(citation["page"]),
                    ))

        if not refs.issubset(allowed):
            failures.append({
                "sentence": sentence,
                "reason": (
                    "Printed citation is not mapped to this sentence's "
                    "verified claim evidence."
                ),
            })

    return {
        **base,
        "valid": bool(base.get("valid")) and not failures,
        "claim_level_valid": not failures,
        "claim_level_failures": failures,
        "reason": (
            ""
            if not failures
            else "Explicit claim-to-citation validation failed."
        ),
    }


def _normalized_date_literals(value):
    from datetime import datetime

    patterns = [
        (
            r"\b\d{4}[-/]\d{1,2}[-/]\d{1,2}\b",
            ("%Y-%m-%d", "%Y/%m/%d"),
        ),
        (
            r"\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b",
            (
                "%d/%m/%Y",
                "%m/%d/%Y",
                "%d-%m-%Y",
                "%m-%d-%Y",
                "%d/%m/%y",
                "%m/%d/%y",
            ),
        ),
        (
            r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|"
            r"May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|"
            r"Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
            r"\s+\d{1,2},?\s+\d{4}\b",
            (
                "%B %d, %Y",
                "%B %d %Y",
                "%b %d, %Y",
                "%b %d %Y",
            ),
        ),
        (
            r"\b\d{1,2}\s+(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|"
            r"Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|"
            r"Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|"
            r"Dec(?:ember)?)\s+\d{4}\b",
            ("%d %B %Y", "%d %b %Y"),
        ),
    ]

    found = set()
    spans = []

    for pattern, formats in patterns:
        for match in re.finditer(pattern, str(value), flags=re.I):
            raw = match.group(0)
            normalized = None

            for fmt in formats:
                try:
                    normalized = datetime.strptime(
                        raw,
                        fmt,
                    ).date().isoformat()
                    break
                except ValueError:
                    continue

            found.add(
                normalized
                or re.sub(r"\s+", " ", raw.casefold())
            )

            spans.append(match.span())

    return found, spans


def validate_claim_evidence_literals(
    claim: str,
    evidence_text: str,
) -> dict:
    """Require dates and numeric literals in a claim to appear in evidence."""

    def numeric_literals(value, spans):
        normalized = re.sub(
            r"\bpercent\b",
            "%",
            str(value),
            flags=re.I,
        )

        masked = list(normalized)

        for start, end in spans:
            for pos in range(start, min(end, len(masked))):
                masked[pos] = " "

        return {
            re.sub(r"[\s,]+", "", token).casefold()
            for token in re.findall(
                r"(?<![A-Za-z])(?:[$₹€£]\s*)?"
                r"\d[\d,]*(?:\.\d+)?\s*%?",
                "".join(masked),
            )
        }

    claim_dates, claim_spans = _normalized_date_literals(claim)
    evidence_dates, evidence_spans = _normalized_date_literals(
        evidence_text
    )

    claim_numbers = numeric_literals(claim, claim_spans)
    evidence_numbers = numeric_literals(evidence_text, evidence_spans)

    missing_dates = sorted(claim_dates - evidence_dates)
    missing_numbers = sorted(claim_numbers - evidence_numbers)

    return {
        "valid": not missing_dates and not missing_numbers,
        "claim_literals": sorted(claim_numbers),
        "evidence_literals": sorted(evidence_numbers),
        "missing_literals": missing_numbers,
        "claim_dates": sorted(claim_dates),
        "evidence_dates": sorted(evidence_dates),
        "missing_dates": missing_dates,
    }


def validate_claim_numeric_evidence(
    claim: str,
    evidence_text: str,
) -> dict:
    """Backward-compatible numeric/date evidence validator."""

    return validate_claim_evidence_literals(claim, evidence_text)
