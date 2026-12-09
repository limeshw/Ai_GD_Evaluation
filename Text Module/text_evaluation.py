from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


# ============================================================================
# CONFIGURATION
# ============================================================================

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
OLLAMA_MODEL = "qwen3.5:9b"

OUTPUT_PATH = Path("text_evaluation.json")

# Parameters that always produce a numeric score.
# "Not Demonstrated" is NOT valid for these — the schema forces score: integer.
STANDARD_PARAMETERS = (
    "participation",
    "communication",
    "leadership",
    "analytical_skill",
    "topic_relevance",
)

# Parameters where "Not Demonstrated" + null score is allowed.
OPTIONAL_PARAMETERS = (
    "quantitative_knowledge",
)

# Keep insertion order: standard first, optional last (matches prompt order).
PARAMETERS = STANDARD_PARAMETERS + OPTIONAL_PARAMETERS

VALID_CONFIDENCE = {"high", "medium", "low"}

VALID_STATUS = {
    "Scored",
    "Not Demonstrated",
}

# Fixed rubric weights — must sum to 1.0.
# analytical_skill and topic_relevance are weighted higher as core GD criteria.
RUBRIC_WEIGHTS: dict[str, float] = {
    "participation":          0.15,
    "communication":          0.15,
    "leadership":             0.15,
    "analytical_skill":       0.20,
    "quantitative_knowledge": 0.15,
    "topic_relevance":        0.20,
}

# Valid rubric bands and their integer score ranges.
RUBRIC_BAND_RANGES: dict[str, tuple[int, int]] = {
    "0-2":  (0, 2),
    "3-4":  (3, 4),
    "5-6":  (5, 6),
    "7-8":  (7, 8),
    "9-10": (9, 10),
}

# Maximum number of Ollama call attempts per participant.
MAX_EVALUATION_ATTEMPTS = 2


# ============================================================================
# JSON SCHEMAS SENT TO OLLAMA
# ============================================================================

# Standard schema: score is always an integer 0-10.
# rubric_band is required — Python cross-validates score vs band.
# No "status" field — Qwen cannot choose "Not Demonstrated" for these.
STANDARD_PARAMETER_SCHEMA = {
    "type": "object",
    "required": [
        "score",
        "rubric_band",
        "confidence",
        "evidence",
        "justification",
    ],
    "properties": {
        "score": {
            "type": "integer",
            "minimum": 0,
            "maximum": 10,
        },
        "rubric_band": {
            "type": "string",
            "enum": ["0-2", "3-4", "5-6", "7-8", "9-10"],
        },
        "confidence": {
            "type": "string",
            "enum": ["high", "medium", "low"],
        },
        "evidence": {
            "type": "string",
            "maxLength": 300,
        },
        "justification": {
            "type": "string",
            "maxLength": 500,
        },
    },
}

# Optional schema: status + nullable score (quantitative_knowledge only).
# rubric_band is "Not Demonstrated" when status is Not Demonstrated.
OPTIONAL_PARAMETER_SCHEMA = {
    "type": "object",
    "required": [
        "status",
        "score",
        "rubric_band",
        "confidence",
        "evidence",
        "justification",
    ],
    "properties": {
        "status": {
            "type": "string",
            "enum": ["Scored", "Not Demonstrated"],
        },
        "score": {
            "anyOf": [
                {"type": "integer", "minimum": 0, "maximum": 10},
                {"type": "null"},
            ]
        },
        "rubric_band": {
            "type": "string",
            "enum": ["0-2", "3-4", "5-6", "7-8", "9-10", "Not Demonstrated"],
        },
        "confidence": {
            "type": "string",
            "enum": ["high", "medium", "low"],
        },
        "evidence": {
            "type": "string",
            "maxLength": 300,
        },
        "justification": {
            "type": "string",
            "maxLength": 500,
        },
    },
}


EVALUATION_SCHEMA = {
    "type": "object",
    "required": list(PARAMETERS),
    "properties": {
        **{p: STANDARD_PARAMETER_SCHEMA for p in STANDARD_PARAMETERS},
        **{p: OPTIONAL_PARAMETER_SCHEMA for p in OPTIONAL_PARAMETERS},
    },
}


# ============================================================================
# ERROR HELPERS
# ============================================================================

class EvidenceError(ValueError):
    """Raised when evidence cannot be found verbatim in the participant transcript."""


def fail(message: str) -> None:
    raise ValueError(message)


# ============================================================================
# LOAD INPUT JSON
# ============================================================================

def load_features(path: Path) -> dict:

    if not path.exists():
        fail(f"Text features file not found: {path}")

    try:
        data = json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )
    except json.JSONDecodeError as exc:
        fail(
            f"Invalid JSON in {path}: {exc}"
        )

    if not isinstance(data, dict):
        fail(
            "Input JSON must contain a JSON object."
        )

    if not isinstance(
        data.get("speakers"),
        dict,
    ):
        fail(
            "Input JSON must contain a 'speakers' object."
        )

    if not data["speakers"]:
        fail(
            "Input JSON contains no speakers."
        )

    return data


# ============================================================================
# SELECT USEFUL TEXT FEATURES
# ============================================================================

def selected_features(data: dict) -> dict:

    allowed = {
        # Lexical features
        "word_count",
        "sentence_count",
        "average_sentence_length",
        "max_sentence_length",
        "ttr",
        "lexical_diversity",
        "mtld",

        # Semantic features
        "topic_similarity",
        "topic_coverage",
        "semantic_similarity",

        # Quantitative features
        "numeric_entity_count",
        "quantity_count",
        "percentage_count",
        "date_count",
        "number_of_quantitative_statements",

        # Optional participation-related features
        # These are used only if they already exist.
        "speaking_turns",
        "turn_count",
        "speaking_duration",
    }

    return {
        key: data[key]
        for key in allowed
        if key in data
    }


# ============================================================================
# NORMALIZE TEXT FOR EVIDENCE VALIDATION
# ============================================================================

def normalize_text(text: str) -> str:

    text = text.strip()

    # Normalize Unicode/curly quotes to straight ASCII equivalents.
    # Whisper and the LLM may use different quote characters for the same text.
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u2032", "'").replace("\u2033", '"')

    # Remove surrounding quotation marks.
    text = text.strip("\"'")

    # Normalize whitespace.
    text = re.sub(
        r"\s+",
        " ",
        text,
    )

    return text.strip()


def evidence_exists_in_transcript(
    evidence: str,
    transcript: str,
) -> bool:

    evidence = normalize_text(evidence)
    transcript = normalize_text(transcript)

    if not evidence:
        return False

    if evidence.lower() in transcript.lower():
        return True

    return False


# ============================================================================
# BUILD EVALUATION PROMPT
# ============================================================================

def build_prompt(
    topic: str,
    participant: str,
    data: dict,
) -> str:

    transcript = str(
        data.get(
            "original_text",
            "",
        )
    ).strip()

    if not transcript:
        fail(
            f"Speaker '{participant}' has no original transcript text."
        )

    prompt_input = {
        "gd_topic": topic,
        "participant": participant,
        "transcript": transcript,
        "text_features": selected_features(data),
    }

    return f"""
You are evaluating ONE participant's TEXT contribution in a Group Discussion.

Evaluate exactly these six parameters:

1. participation
2. communication
3. leadership
4. analytical_skill
5. quantitative_knowledge
6. topic_relevance


============================================================
CRITICAL SCORING RULE
============================================================

Parameters 1, 2, 3, 4, and 6 (participation, communication,
leadership, analytical_skill, topic_relevance) MUST ALWAYS
produce a numeric score from 0 to 10.

They do NOT have a "Not Demonstrated" option.

Even if the evidence is weak, assign a low numeric score
(e.g. 1, 2, or 3). Never leave these as null.

"Not Demonstrated" with a null score is ONLY allowed for
parameter 5 (quantitative_knowledge), and only when the
participant's contribution contains absolutely no numbers,
statistics, or quantitative evidence.


============================================================
CORE EVALUATION RULE
============================================================

The participant transcript is the PRIMARY evidence.

Text features are SUPPORTING evidence only.

Do NOT convert a feature directly into a score.

For example:

topic_similarity = 0.65

does NOT mean:

topic_relevance = 6.5

Instead, interpret the transcript together with the relevant
supporting features.


============================================================
EVIDENCE RULE
============================================================

The "evidence" field MUST be an EXACT contiguous quote copied
from the participant's transcript.

Do NOT write:

"The participant demonstrates good analytical skill."

Do NOT write:

"The participant actively engages..."

Do NOT write:

"number_of_quantitative_statements: 0"

Those are interpretations, not transcript evidence.

The evidence must be an actual sentence or short phrase spoken
by the participant.

Maximum approximately 300 characters.

If there is no suitable direct transcript evidence:

"evidence": "Insufficient direct evidence in transcript."


============================================================
JUSTIFICATION RULE
============================================================

"justification" explains WHY the quoted evidence supports
the score.

Therefore:

evidence = WHAT DID THE PARTICIPANT SAY?

justification = WHY DOES THAT SUPPORT THE SCORE?


============================================================
SCORE SELECTION RULE
============================================================

First select the rubric band that best matches the evidence:

  0-2  /  3-4  /  5-6  /  7-8  /  9-10

Then choose one integer within that band.

Use the LOWER value of a band when evidence is weak within
that band. Use the HIGHER value only when the evidence
clearly satisfies the stronger description.

Examples:
  Strong but not exceptional evidence  → 7
  Strong and well-supported evidence   → 8
  Very strong evidence                 → 9
  Exceptional and repeated evidence    → 10

Do NOT choose a score based only on general impression.
The selected rubric_band and score MUST be consistent.


============================================================
FIXED EVALUATION RUBRIC
============================================================

You MUST use the following definitions when assigning scores.
Do not invent alternative meanings for the scores.


------------------------------------------------------------
1. PARTICIPATION
------------------------------------------------------------

9-10: Consistently makes meaningful contributions, introduces
  useful points, responds constructively to discussion, and
  helps maintain productive participation throughout.

7-8:  Makes several meaningful contributions and responds to
  the discussion constructively, but does not consistently
  drive the discussion.

5-6:  Participates adequately but contributions are
  intermittent, repetitive, or only moderately useful.

3-4:  Limited participation. Few meaningful contributions or
  mostly reactive responses.

0-2:  Very little meaningful contribution.

IMPORTANT: Word count alone cannot justify a high score.


------------------------------------------------------------
2. COMMUNICATION
------------------------------------------------------------

9-10: Ideas are consistently clear, coherent, logically
  organized, and expressed precisely with effective
  transitions throughout the contribution.

7-8:  Generally clear and organized, with minor problems in
  structure, repetition, or precision.

5-6:  Understandable but contains noticeable problems with
  organization, clarity, repetition, or sentence structure.

3-4:  Frequently unclear, fragmented, repetitive, or poorly
  organized.

0-2:  Communication is very difficult to understand.

IMPORTANT: Do NOT evaluate voice, pronunciation, pitch,
volume, or speaking speed. Text evaluation only.


------------------------------------------------------------
3. LEADERSHIP
------------------------------------------------------------

9-10: Repeatedly demonstrates initiative, introduces useful
  directions, connects viewpoints, synthesizes ideas, or
  constructively moves the discussion forward.

7-8:  Demonstrates clear initiative and contributes to the
  direction of the discussion.

5-6:  Shows some initiative but has limited influence on
  the direction of the discussion.

3-4:  Mostly reacts to other participants and rarely
  influences discussion direction.

0-2:  No observable leadership behavior in the text.

IMPORTANT: Speaking first or speaking most does NOT
automatically constitute leadership.


------------------------------------------------------------
4. ANALYTICAL SKILL
------------------------------------------------------------

9-10: Provides strong multi-step reasoning, considers
  multiple perspectives, explains causes/effects, evaluates
  implications, or synthesizes arguments.

7-8:  Provides clear reasoning with relevant explanations,
  comparisons, examples, or cause-effect relationships.

5-6:  Provides some reasoning but arguments are mainly
  descriptive or only partially developed.

3-4:  Limited reasoning; mostly unsupported opinions or
  simple statements.

0-2:  Little observable analytical reasoning.


------------------------------------------------------------
5. QUANTITATIVE KNOWLEDGE
------------------------------------------------------------

9-10: Uses multiple relevant quantitative facts, statistics,
  comparisons, or calculations and interprets them correctly.

7-8:  Uses relevant numerical evidence effectively to
  support an argument.

5-6:  Uses a meaningful numerical example or hypothetical
  quantitative comparison, but interpretation is limited.

3-4:  Uses weak, isolated, or poorly integrated numerical
  information.

0-2:  Quantitative information is used incorrectly or is
  essentially meaningless.

NOT DEMONSTRATED: If the participant provides no meaningful
  quantitative evidence at all, return:
    status = "Not Demonstrated"
    score  = null
    rubric_band = "Not Demonstrated"
  Do NOT assign 0 merely because no numbers appear.


------------------------------------------------------------
6. TOPIC RELEVANCE
------------------------------------------------------------

9-10: Consistently addresses the GD topic directly and
  develops highly relevant points throughout.

7-8:  Mostly relevant with only minor deviations.

5-6:  Generally related to the topic but includes some
  loosely connected discussion.

3-4:  Frequently moves away from the GD topic.

0-2:  Contribution is largely unrelated to the topic.


============================================================
1. PARTICIPATION
============================================================

Evaluate:

- meaningful contributions
- number/frequency of contributions if available
- continuity of participation
- adding new information
- responding to other participants
- constructive engagement

IMPORTANT:

More words alone do NOT mean better participation.


============================================================
2. COMMUNICATION
============================================================

Evaluate text-based:

- clarity
- organization
- coherence
- sentence structure
- vocabulary
- concise expression
- understandable presentation of ideas

Do NOT evaluate:

- voice
- pitch
- loudness
- speaking speed
- pauses
- vocal confidence
- audio quality


============================================================
3. LEADERSHIP
============================================================

Evaluate observable textual/conversational behavior such as:

- initiating useful discussion
- introducing meaningful directions
- connecting ideas
- responding constructively
- building on others' points
- summarizing
- guiding the discussion
- helping move discussion forward
- constructive disagreement
- consensus-building

IMPORTANT:

Speaking the most does NOT automatically mean leadership.

Do not infer leadership merely from word count.


============================================================
4. ANALYTICAL SKILL
============================================================

Look for:

- logical reasoning
- cause-effect relationships
- comparisons
- advantages/disadvantages
- problem analysis
- examples
- evidence
- assumptions
- implications
- counterarguments
- conclusions
- synthesis of ideas


============================================================
5. QUANTITATIVE KNOWLEDGE
============================================================

Look for:

- correct numbers
- statistics
- percentages
- ratios
- calculations
- numerical comparisons
- quantitative evidence
- numerical reasoning

IMPORTANT:

A lack of numbers does NOT automatically mean score = 0.

If the discussion/participant contribution does not provide
reasonable evidence to demonstrate quantitative knowledge,
return:

"status": "Not Demonstrated"
"score": null

Do NOT convert absence of quantitative evidence into a low
numerical score.


============================================================
6. TOPIC RELEVANCE
============================================================

Evaluate:

- direct relevance to the GD topic
- topic-specific concepts
- relevant examples
- staying focused
- avoiding unrelated discussion

Use semantic text features as supporting evidence only.

The transcript remains PRIMARY.


============================================================
CONFIDENCE
============================================================

Use:

"high"   = strong and clear evidence
"medium" = some evidence but interpretation has uncertainty
"low"    = limited evidence


============================================================
IMPORTANT RESTRICTIONS
============================================================

- Evaluate ONLY this participant.
- Do not compare participants.
- Do not rank participants.
- Do not evaluate audio characteristics.
- Do not invent evidence.
- Do not invent facts.
- Do not use embedding vectors.
- Do not directly map feature values to scores.
- Evidence must come from the transcript.
- Do not calculate an overall/text score.
- Python will calculate the aggregate score.
- Return ONLY JSON.


============================================================
INPUT
============================================================

{json.dumps(
    prompt_input,
    ensure_ascii=False,
    indent=2,
)}
""".strip()


# ============================================================================
# EXTRACT OLLAMA CONTENT
# ============================================================================

def extract_ollama_content(body: dict) -> str:

    if not isinstance(body, dict):
        fail(
            "Ollama returned a response that is not a JSON object."
        )

    message = body.get("message")

    if isinstance(message, dict):

        content = message.get("content")

        if (
            isinstance(content, str)
            and content.strip()
        ):
            return content.strip()

    response = body.get("response")

    if (
        isinstance(response, str)
        and response.strip()
    ):
        return response.strip()

    fail(
        "Ollama returned no evaluation response.\n"
        "Full Ollama response:\n"
        + json.dumps(
            body,
            indent=2,
            ensure_ascii=False,
        )
    )


# ============================================================================
# CLEAN MODEL JSON
# ============================================================================

def clean_json_response(text: str) -> str:

    text = text.strip()

    if text.startswith("```json"):
        text = text[len("```json"):].strip()

    elif text.startswith("```"):
        text = text[len("```"):].strip()

    if text.endswith("```"):
        text = text[:-3].strip()

    return text


# ============================================================================
# CALL OLLAMA
# ============================================================================

def request_ollama(prompt: str) -> dict:

    payload_dict = {

        "model": OLLAMA_MODEL,

        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a strict GD text evaluation extractor. "
                    "Return ONLY the requested JSON object. "
                    "Do not output markdown. "
                    "Do not output explanations outside JSON. "
                    "Do not output thinking or reasoning."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],

        "stream": False,

        # Structured JSON schema
        "format": EVALUATION_SCHEMA,

        # Qwen thinking disabled for this extraction task.
        "think": False,

        "options": {
            # temperature=0.0 for deterministic, reproducible output.
            "temperature": 0.0,
            "num_predict": 3000,
        },
    }

    payload = json.dumps(
        payload_dict,
        ensure_ascii=False,
    ).encode("utf-8")

    request = Request(
        OLLAMA_URL,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )

    print(
        f"\nCalling Ollama model '{OLLAMA_MODEL}'..."
    )

    try:

        with urlopen(
            request,
            timeout=600,
        ) as response:

            raw_response = response.read().decode(
                "utf-8",
                errors="replace",
            )

    except HTTPError as exc:

        detail = exc.read().decode(
            "utf-8",
            errors="replace",
        )

        fail(
            f"Ollama request failed with HTTP {exc.code}.\n"
            f"Model: {OLLAMA_MODEL}\n"
            f"URL: {OLLAMA_URL}\n"
            f"Response: {detail[:1000]}"
        )

    except URLError as exc:

        fail(
            "Ollama is unavailable.\n"
            f"URL: {OLLAMA_URL}\n"
            f"Model: {OLLAMA_MODEL}\n"
            f"Original error: {exc.reason}"
        )

    except TimeoutError:

        fail(
            "Ollama timed out while evaluating the transcript."
        )

    except OSError as exc:

        fail(
            f"Could not connect to Ollama: {exc}"
        )

    if not raw_response.strip():

        fail(
            "Ollama returned an empty HTTP response."
        )

    try:

        body = json.loads(
            raw_response
        )

    except json.JSONDecodeError as exc:

        fail(
            "Ollama returned invalid HTTP JSON.\n"
            f"JSON error: {exc}\n"
            f"Raw response:\n{raw_response[:2000]}"
        )

    # Check generation limit.
    done_reason = body.get(
        "done_reason"
    )

    if done_reason == "length":

        fail(
            "Ollama reached the generation limit before "
            "producing the complete evaluation JSON."
        )

    response_text = extract_ollama_content(
        body
    )

    cleaned_text = clean_json_response(
        response_text
    )

    try:

        result = json.loads(
            cleaned_text
        )

    except json.JSONDecodeError as exc:

        fail(
            "Ollama returned malformed evaluation JSON.\n"
            f"JSON error: {exc}\n\n"
            f"Model response:\n{cleaned_text}"
        )

    if not isinstance(result, dict):

        fail(
            "Ollama evaluation must be a JSON object."
        )

    return result


# ============================================================================
# VALIDATE ONE PARAMETER
# ============================================================================

def validate_parameter(
    parameter: str,
    item: dict,
    participant: str,
    transcript: str,
    strict_evidence: bool = True,
) -> dict:
    """Validate one parameter's evaluation dict.

    strict_evidence=True  → raise EvidenceError when quote not in transcript
                            (first attempt; triggers retry)
    strict_evidence=False → log a warning and set evidence_unverified=True
                            (second attempt fallback; do not abort)
    """

    is_optional = parameter in OPTIONAL_PARAMETERS

    if not isinstance(item, dict):
        fail(
            f"Evaluation for '{parameter}' "
            f"({participant}) is not an object."
        )

    score = item.get("score")
    rubric_band = item.get("rubric_band")
    confidence = item.get("confidence")
    evidence = item.get("evidence")
    justification = item.get("justification")

    # ------------------------------------------------------------
    # Status + Score
    # ------------------------------------------------------------

    if is_optional:
        status = item.get("status")
        if status not in VALID_STATUS:
            fail(
                f"Invalid status for '{parameter}' "
                f"({participant}): {status!r}"
            )
        if status == "Scored":
            if (
                isinstance(score, bool)
                or not isinstance(score, int)
                or not 0 <= score <= 10
            ):
                fail(
                    f"Invalid score for '{parameter}' ({participant}). "
                    f"Expected integer 0-10, got {score!r}"
                )
        elif status == "Not Demonstrated":
            if score is not None:
                fail(
                    f"'{parameter}' for {participant} is "
                    f"'Not Demonstrated' but score is not null."
                )
    else:
        status = "Scored"
        if (
            isinstance(score, bool)
            or not isinstance(score, int)
            or not 0 <= score <= 10
        ):
            fail(
                f"Invalid score for '{parameter}' ({participant}). "
                f"Expected integer 0-10, got {score!r}"
            )

    # ------------------------------------------------------------
    # Rubric band cross-validation
    # ------------------------------------------------------------

    if status == "Not Demonstrated":
        # quantitative_knowledge Not Demonstrated — band should match.
        if rubric_band not in ("Not Demonstrated", None):
            fail(
                f"rubric_band for Not Demonstrated '{parameter}' "
                f"({participant}) must be 'Not Demonstrated', got {rubric_band!r}"
            )
        rubric_band = "Not Demonstrated"
    else:
        # Scored — band must be a valid range and contain the score.
        if rubric_band not in RUBRIC_BAND_RANGES:
            fail(
                f"Invalid rubric_band '{rubric_band}' for "
                f"'{parameter}' ({participant}). "
                f"Must be one of {list(RUBRIC_BAND_RANGES)}."
            )
        lo, hi = RUBRIC_BAND_RANGES[rubric_band]
        if not lo <= score <= hi:
            fail(
                f"Score {score} is outside the declared "
                f"rubric_band '{rubric_band}' for "
                f"'{parameter}' ({participant}). "
                f"Expected a value in [{lo}, {hi}]."
            )

    # ------------------------------------------------------------
    # Confidence
    # ------------------------------------------------------------

    if confidence not in VALID_CONFIDENCE:
        fail(
            f"Invalid confidence for '{parameter}' "
            f"({participant}): {confidence!r}"
        )

    # ------------------------------------------------------------
    # Evidence
    # ------------------------------------------------------------

    if (
        not isinstance(evidence, str)
        or not evidence.strip()
    ):
        fail(
            f"Missing evidence for '{parameter}' "
            f"({participant})."
        )

    evidence = evidence.strip()
    evidence_unverified = False

    if evidence != "Insufficient direct evidence in transcript.":
        if not evidence_exists_in_transcript(evidence, transcript):
            if strict_evidence:
                # First attempt: raise EvidenceError to trigger a retry.
                raise EvidenceError(
                    f"Evidence not found verbatim in transcript for "
                    f"'{parameter}' ({participant}).\n"
                    f"Evidence supplied: {evidence}"
                )
            else:
                # Second attempt fallback: warn and flag, but keep score.
                evidence_unverified = True
                print(
                    f"  Warning: evidence quote still not found verbatim for "
                    f"'{parameter}' ({participant}). Score kept.",
                    file=sys.stderr,
                )

    # ------------------------------------------------------------
    # Justification
    # ------------------------------------------------------------

    if (
        not isinstance(justification, str)
        or not justification.strip()
    ):
        fail(
            f"Missing justification for '{parameter}' "
            f"({participant})."
        )

    result = {
        "status": status,
        "score": score,
        "rubric_band": rubric_band,
        "confidence": confidence,
        "evidence": evidence,
        "justification": justification.strip(),
    }
    if evidence_unverified:
        result["evidence_unverified"] = True
    return result


# ============================================================================
# VALIDATE COMPLETE EVALUATION
# ============================================================================

def validate_evaluation(
    value: dict,
    participant: str,
    transcript: str,
    strict_evidence: bool = True,
) -> dict:

    if not isinstance(value, dict):
        fail(
            f"Evaluation for '{participant}' "
            "is not a JSON object."
        )

    normalized = {}

    for parameter in PARAMETERS:

        item = value.get(parameter)

        if item is None:
            fail(
                f"Missing evaluation for "
                f"'{parameter}' ({participant})."
            )

        normalized[parameter] = validate_parameter(
            parameter,
            item,
            participant,
            transcript,
            strict_evidence=strict_evidence,
        )

    return normalized


# ============================================================================
# CALCULATE TEXT SCORE
# ============================================================================

def calculate_text_score(
    evaluation: dict,
) -> tuple[float | None, int, str]:
    """Compute a weighted text score over demonstrated parameters.

    'Not Demonstrated' parameters are excluded and the remaining
    weights are renormalized so they still sum to 1.0.  This means
    a participant who cannot demonstrate quantitative knowledge is
    not penalized with a 0; instead the score is calculated over
    the five dimensions they did demonstrate.

    Returns (text_score, scored_count, coverage_string).
    """

    total_weight = 0.0
    weighted_sum = 0.0
    scored_count = 0

    for parameter in PARAMETERS:
        score = evaluation[parameter]["score"]
        if score is not None:
            weight = RUBRIC_WEIGHTS[parameter]
            weighted_sum += score * weight
            total_weight += weight
            scored_count += 1

    if scored_count == 0 or total_weight == 0.0:
        return None, 0, f"0/{len(PARAMETERS)}"

    # Renormalize: divide by sum of demonstrated weights, not 1.0
    text_score = round(weighted_sum / total_weight, 3)
    coverage = f"{scored_count}/{len(PARAMETERS)}"

    return text_score, scored_count, coverage


# ============================================================================
# EVALUATE ONE PARTICIPANT
# ============================================================================

def build_evidence_retry_prompt(original_prompt: str) -> str:
    """Append an evidence correction note for the retry attempt."""
    note = (
        "\n\n"
        "============================================================\n"
        "EVIDENCE CORRECTION REQUIRED\n"
        "============================================================\n"
        "\n"
        "Your previous response contained 'evidence' fields that\n"
        "were NOT exact quotes from the participant transcript.\n"
        "\n"
        "Rules:\n"
        "- Copy the EXACT words from the transcript above.\n"
        "- Do NOT paraphrase, summarize, or describe behavior.\n"
        "- Do NOT reference text_features values as evidence.\n"
        "- If no suitable direct quote exists, write:\n"
        '  "Insufficient direct evidence in transcript."\n'
        "\n"
        "Re-evaluate the participant and return corrected JSON."
    )
    return original_prompt + note


# ============================================================================
# EVALUATE ONE PARTICIPANT
# ============================================================================

def evaluate_participant(
    topic: str,
    participant: str,
    participant_data: dict,
) -> dict:

    print(f"Evaluating participant: {participant}")

    transcript = str(
        participant_data.get("original_text", "")
    ).strip()

    if not transcript:
        fail(
            f"Participant '{participant}' "
            "has no original transcript."
        )

    prompt = build_prompt(topic, participant, participant_data)

    # ------------------------------------------------------------
    # Attempt loop: first attempt uses strict evidence validation.
    # If evidence quotes are not found verbatim, retry once with
    # a correction note appended to the prompt.
    # Second attempt uses lenient evidence validation (warn + flag).
    # All other validation errors (bad score, missing fields, etc.)
    # are hard failures that propagate immediately.
    # ------------------------------------------------------------

    evaluation: dict | None = None

    for attempt in range(MAX_EVALUATION_ATTEMPTS):

        is_first = attempt == 0
        raw_evaluation = request_ollama(prompt)

        try:
            evaluation = validate_evaluation(
                raw_evaluation,
                participant,
                transcript,
                strict_evidence=is_first,
            )
            break  # validation passed

        except EvidenceError as exc:
            if is_first:
                print(
                    f"  Attempt 1: evidence not verbatim — retrying with "
                    f"correction note.",
                    file=sys.stderr,
                )
                prompt = build_evidence_retry_prompt(prompt)
                # continue to attempt 2
            else:
                # Should not reach here: attempt 2 uses strict_evidence=False,
                # so EvidenceError is not raised. Guard just in case.
                print(
                    f"  Warning: evidence still unverified after retry "
                    f"for '{participant}'. Scores kept.",
                    file=sys.stderr,
                )
                evaluation = validate_evaluation(
                    raw_evaluation,
                    participant,
                    transcript,
                    strict_evidence=False,
                )
                break

    if evaluation is None:
        fail(f"Evaluation unexpectedly empty for '{participant}'.")

    # ------------------------------------------------------------
    # Python calculates the weighted aggregate score.
    # LLM does NOT calculate it.
    # ------------------------------------------------------------

    text_score, scored_count, coverage = calculate_text_score(evaluation)

    evaluation["text_score"] = text_score
    evaluation["rubric_coverage"] = coverage
    evaluation["scored_parameter_count"] = scored_count

    print(f"  Text score: {text_score}  (coverage: {coverage})")

    return evaluation


# ============================================================================
# MAIN
# ============================================================================

def evaluate_text_features(data: dict, progress_callback=None) -> dict:
    topic = str(data.get("topic", "")).strip()
    if not topic:
        fail("Input JSON is missing its GD topic.")

    output = {
        "topic": topic,
        "model": OLLAMA_MODEL,
        "evaluation_type": "text_only",
        "speakers": {},
    }

    speakers = data.get("speakers", {})
    total = len(speakers)

    for idx, (participant, participant_data) in enumerate(speakers.items()):
        if progress_callback:
            progress_callback(f"Evaluating {participant} ({idx+1}/{total}) with Ollama {OLLAMA_MODEL}...", (idx + 1) / total)

        if not isinstance(participant_data, dict):
            fail(f"Speaker '{participant}' data must be an object.")

        try:
            evaluation = evaluate_participant(topic, participant, participant_data)
            output["speakers"][participant] = {
                "speaker_id": str(participant_data.get("speaker_id", participant)),
                "text_evaluation": evaluation,
            }
        except Exception as exc:
            print(f"\n  Warning: Evaluation failed for '{participant}': {exc}")
            output["speakers"][participant] = {
                "speaker_id": str(participant_data.get("speaker_id", participant)),
                "text_evaluation": None,
                "evaluation_error": str(exc),
            }

    return output


def main() -> int:
    if len(sys.argv) != 2:
        print("Usage:\n  python text_evaluation.py text_features.json")
        return 1

    input_path = Path(sys.argv[1]).expanduser().resolve()
    try:
        data = load_features(input_path)
        output = evaluate_text_features(data)
        OUTPUT_PATH.write_text(
            json.dumps(output, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    except (OSError, ValueError) as exc:
        print(f"\nError: {exc}")
        return 1

    print(f"\nCreated: {OUTPUT_PATH}")
    print(f"Participants evaluated: {len(output['speakers'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
