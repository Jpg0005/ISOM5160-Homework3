#!/usr/bin/env python3
"""
ISOM5160 Homework 3 — Web-Attack Detection Streamlit Application.

Loads the fine-tuned CodeBERT web-attack classifier from Hugging Face Hub on
CPU and classifies pasted HTTP requests, query strings, URL paths, or log-like
text as either 'payload' (potential web attack) or 'benign', with a human-
readable confidence percentage. Also evaluates a held-out sample of 20 unseen
validation rows from YangYang-Research/web-attack-detection.

Student ID: 21318735
GenAI Acknowledgment: Antigravity assisted with structuring the Streamlit UI,
input validation helpers, and code documentation.
"""

from __future__ import annotations

import sys
from typing import Any

import streamlit as st
from transformers import pipeline

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------
PATCH_VERSION = "Patch v1"
STUDENT_ID = "21318735"
MODEL_ID = "jpg0005/isom5160-hw3-web-attack-codebert"
MODEL_URL = f"https://huggingface.co/{MODEL_ID}"
DATASET_ID = "YangYang-Research/web-attack-detection"
MAX_INPUT_CHARS = 8_000
MAX_TOKEN_LENGTH = 512

DISCLAIMER_TEXT = (
    "Teaching prototype only — not a production security control or web "
    "application firewall; always verify alerts with human security review."
)

LABEL_ALIASES: dict[str, str] = {
    "benign": "benign",
    "label_0": "benign",
    "0": "benign",
    "payload": "payload",
    "attack": "payload",
    "label_1": "payload",
    "1": "payload",
}

LABEL_DISPLAY: dict[str, dict[str, str]] = {
    "payload": {
        "title": "Attack Payload Detected (payload)",
        "action": (
            "Flag for security analyst inspection or hold behind a WAF "
            "challenge before forwarding to backend services."
        ),
    },
    "benign": {
        "title": "Benign Request (benign)",
        "action": (
            "No web-attack signature detected by this prototype; allow under "
            "normal monitoring."
        ),
    },
}

TOPIC_EXAMPLES: list[dict[str, str]] = [
    {
        "name": "(Type or paste your own request)",
        "text": "",
    },
    {
        "name": "SQL Injection in HTTP query string",
        "text": (
            "GET /search?q=456') AND 8379=(SELECT COUNT(*) FROM users) "
            "AND ('a'='a HTTP/1.1\nHost: shop.example.com\nUser-Agent: Mozilla/5.0"
        ),
    },
    {
        "name": "Cross-Site Scripting (XSS) in query parameter",
        "text": (
            'id_article=77&cat_article=news&language=2/"><script>'
            "alert(document.cookie)</script>"
        ),
    },
    {
        "name": "Path Traversal / Local File Inclusion (LFI)",
        "text": (
            "GET /download?file=../../../../etc/passwd HTTP/1.1\n"
            "Host: portal.example.edu\nConnection: close"
        ),
    },
    {
        "name": "Benign HTTP GET request (held-out CSIC-style log)",
        "text": (
            "GET, Mozilla/5.0 (compatible; Konqueror/3.5; Linux) KHTML/3.5.8 (like Gecko), "
            "no-cache, no-cache, text/xml,application/xml,application/xhtml+xml,text/html;q=0.9,"
            "text/plain;q=0.8,image/png,*/*;q=0.5, x-gzip, x-deflate, gzip, deflate, utf-8, "
            "utf-8;q=0.5, *;q=0.5, en, localhost:8080, JSESSIONID=618992488E522AFB25E34DEB060DAC5E, "
            "close, http://localhost:8080/tienda1/imagenes/nuestratierra.jpg HTTP/1.1"
        ),
    },
]

# 20 unbiased held-out validation rows (10 benign, 10 payload) sampled from the
# non-overlapping 10,000-row validation split of YangYang-Research/web-attack-detection
# (seed=42; never seen during model training).
HELD_OUT_VALIDATION_SAMPLES: list[dict[str, Any]] = [
    {
        "idx": 432940,
        "label": "benign",
        "text": 'The name of this country\'s capital city, Ulaanbaatar, means "red hero" in English',
    },
    {
        "idx": 61623,
        "label": "payload",
        "text": (
            'Content-Length: 104\r\nHost: \r\nCache-Control: max-age=0\r\n'
            'Sec-Ch-Ua: "-Not.A/Brand";v="8", "Chromium";v="102"\r\n'
            'Sec-Ch-Ua-Mobile: ?0\r\nSec-Ch-Ua-Platform: "macOS"\r\n'
            'Upgrade-Insecure-Requests: 1\r\nOrigin: http://:5000\r\n'
            'Content-Type: application/x-www-form-urlencoded\r\n'
            'User-Agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko)\r\n'
            'Accept: \r\nSec-Fetch-Site: same-origin\r\nSec-Fetch-Mode: navigate\r\n'
            'Sec-Fetch-User: ?1\r\nSec-Fetch-Dest: document\r\nReferer: http://:5000/login\r\n'
            'Accept-Encoding: gzip, deflate\r\nAccept-Language: en-US,en;q=0.9\r\n'
            'Cookie: \r\nConnection: close\r\n\r\n, POST, '
            'username=gemini%22%29%20AS%20WPef%20WHERE%201977%3D1977%20ORDER%20BY%201%23&password=gemini&redirect=%2F'
        ),
    },
    {
        "idx": 85351,
        "label": "benign",
        "text": "Roy Allen opened root beer stands in 1922 & introduced this brand name for his product",
    },
    {
        "idx": 304100,
        "label": "payload",
        "text": (
            "GET, Mozilla/5.0 (compatible; Konqueror/3.5; Linux) KHTML/3.5.8 (like Gecko), "
            "no-cache, no-cache, text/xml,application/xml,application/xhtml+xml,text/html;q=0.9,"
            "text/plain;q=0.8,image/png,*/*;q=0.5, x-gzip, x-deflate, gzip, deflate, utf-8, "
            "utf-8;q=0.5, *;q=0.5, en, localhost:8080, JSESSIONID=BD7AD242AC6D4F7F57BDDBF56892A0A7, "
            "close, http://localhost:8080/tienda1/publico/autenticar.jsp?modoA=entrar&login=hilliary"
            "&pwd=central2izaci%F3n&remember=on&B1=Entrar HTTP/1.1"
        ),
    },
    {
        "idx": 572426,
        "label": "benign",
        "text": "A reserved or restrained manner often resulting in fatal hesitation",
    },
    {
        "idx": 405431,
        "label": "payload",
        "text": (
            'Content-Length: 219\r\nHost: \r\nCache-Control: max-age=0\r\n'
            'Sec-Ch-Ua: "-Not.A/Brand";v="8", "Chromium";v="102"\r\n'
            'Sec-Ch-Ua-Mobile: ?0\r\nSec-Ch-Ua-Platform: "macOS"\r\n'
            'Upgrade-Insecure-Requests: 1\r\nOrigin: http://:5000\r\n'
            'Content-Type: application/x-www-form-urlencoded\r\n'
            'User-Agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko)\r\n'
            'Accept: \r\nSec-Fetch-Site: same-origin\r\nSec-Fetch-Mode: navigate\r\n'
            'Sec-Fetch-User: ?1\r\nSec-Fetch-Dest: document\r\nReferer: http://:5000/login\r\n'
            'Accept-Encoding: gzip, deflate\r\nAccept-Language: en-US,en;q=0.9\r\n'
            'Cookie: \r\nConnection: close\r\n\r\n, POST, '
            'username=gemini&password=gemini&redirect=%2F%25%27%20AND%209929%3D%28SELECT%20COUNT%28%2A%29'
            '%20FROM%20ALL_USERS%20T1%2CALL_USERS%20T2%2CALL_USERS%20T3%2CALL_USERS%20T4%2CALL_USERS%20T5%29'
            '%20AND%20%27fpXe%25%27%3D%27fpXe'
        ),
    },
    {
        "idx": 529305,
        "label": "benign",
        "text": "This 1928 Republican campaign slogan originated with a hope that Henry IV had for French peasants",
    },
    {
        "idx": 113095,
        "label": "payload",
        "text": (
            "campaign=1&type=iframe&color=%00'\"><%73%63%72%69%70%<br/>74>"
            "%77%68%69%6C%65(%74%72%75%65){%61%6C%65%72%74(%27%6B%65%72%7A%75%61%20%77%61%73%20%68%65%72%65%27"
            "<br/>)}</%73%63%72%69%70%74>"
        ),
    },
    {
        "idx": 33057,
        "label": "benign",
        "text": "William Howard's log vessels",
    },
    {
        "idx": 54289,
        "label": "payload",
        "text": (
            "id=198&page=233496%22%3E%3Cscript%3Ealert(document<br/>.cookie)%3C/script%3E"
            "%3Cmarquee%3E%3CH1%3EXSS%20BY%20XADOS%3CH1%3E%3C/marquee%3E&cid="
        ),
    },
    {
        "idx": 411591,
        "label": "benign",
        "text": '2 of this composer\'s big hits in 1889 were "The Thunderer" & "The Washington Post"',
    },
    {
        "idx": 108680,
        "label": "payload",
        "text": (
            "GET, Mozilla/5.0 (compatible; Konqueror/3.5; Linux) KHTML/3.5.8 (like Gecko), "
            "no-cache, no-cache, text/xml,application/xml,application/xhtml+xml,text/html;q=0.9,"
            "text/plain;q=0.8,image/png,*/*;q=0.5, x-gzip, x-deflate, gzip, deflate, utf-8, "
            "utf-8;q=0.5, *;q=0.5, en, localhost:8080, JSESSIONID=AC72D5DC4C9E0CE3796C2241C5432C32, "
            "close, http://localhost:8080/tienda1/publico/registro.jsp?modo=registro&login=ranjan"
            "&password=priscal&nombre=Richard&apellidos=Davins+Rinc%F3n&email=herrin%40tacticlinks.an"
            "&dni=07638177S&direccion=C%2F+Jardins+De+La+Campana+De+La+Maquinista%2C+129+"
            "&ciudadA=Mosqueruela&cp=16235&provincia=Burgos&ntc=9093197101431367&B1=Registrar HTTP/1.1"
        ),
    },
    {
        "idx": 452336,
        "label": "benign",
        "text": (
            "GET, Mozilla/5.0 (compatible; Konqueror/3.5; Linux) KHTML/3.5.8 (like Gecko), "
            "no-cache, no-cache, text/xml,application/xml,application/xhtml+xml,text/html;q=0.9,"
            "text/plain;q=0.8,image/png,*/*;q=0.5, x-gzip, x-deflate, gzip, deflate, utf-8, "
            "utf-8;q=0.5, *;q=0.5, en, localhost:8080, JSESSIONID=618992488E522AFB25E34DEB060DAC5E, "
            "close, http://localhost:8080/tienda1/imagenes/nuestratierra.jpg HTTP/1.1"
        ),
    },
    {
        "idx": 177123,
        "label": "payload",
        "text": (
            "..%01%%35%%63..%01%%35%%63..%01%%35%%63..%01%%35%%63windows%%35%%63system32"
            "%%35%%63drivers%%35%%63etc%%35%%63hosts"
        ),
    },
    {
        "idx": 10577,
        "label": "benign",
        "text": '"Anatomical" term for the part of a string instrument where you\'ll find the fingerboard',
    },
    {
        "idx": 555446,
        "label": "payload",
        "text": (
            'Content-Length: 44\r\nHost: \r\nCache-Control: max-age=0\r\n'
            'Sec-Ch-Ua: "-Not.A/Brand";v="8", "Chromium";v="102"\r\n'
            'Sec-Ch-Ua-Mobile: ?0\r\nSec-Ch-Ua-Platform: "macOS"\r\n'
            'Upgrade-Insecure-Requests: 1\r\nOrigin: http://:5000\r\n'
            'Content-Type: application/x-www-form-urlencoded\r\n'
            'User-Agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko)\r\n'
            'Accept: \r\nSec-Fetch-Site: same-origin\r\nSec-Fetch-Mode: navigate\r\n'
            'Sec-Fetch-User: ?1\r\nSec-Fetch-Dest: document\r\n'
            'Referer: http://:5000/login")) AND 8839=(SELECT UPPER(XMLType(CHR(60)||CHR(58)||'
            'CHR(113)||CHR(106)||CHR(113)||CHR(107)||CHR(113)||(SELECT (CASE WHEN (8839=8839) '
            'THEN 1 ELSE 0 END) FROM DUAL)||CHR(113)||CHR(106)||CHR(120)||CHR(120)||CHR(113)||'
            'CHR(62))) FROM DUAL) AND (("fsMT"="fsMT\r\n'
            'Accept-Encoding: gzip, deflate\r\nAccept-Language: en-US,en;q=0.9\r\n'
            'Cookie: \r\nConnection: close\r\n\r\n, POST, username=gemini&password=gemini&redirect=%2F'
        ),
    },
    {
        "idx": 48829,
        "label": "benign",
        "text": "This 4-letter weather phenomenon is a result of the uneven heating of the Earth's surface",
    },
    {
        "idx": 596576,
        "label": "payload",
        "text": (
            'Content-Length: 260\r\nHost: \r\nCache-Control: max-age=0\r\n'
            'Sec-Ch-Ua: "-Not.A/Brand";v="8", "Chromium";v="102"\r\n'
            'Sec-Ch-Ua-Mobile: ?0\r\nSec-Ch-Ua-Platform: "macOS"\r\n'
            'Upgrade-Insecure-Requests: 1\r\nOrigin: http://:5000\r\n'
            'Content-Type: application/x-www-form-urlencoded\r\n'
            'User-Agent: Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko)\r\n'
            'Accept: \r\nSec-Fetch-Site: same-origin\r\nSec-Fetch-Mode: navigate\r\n'
            'Sec-Fetch-User: ?1\r\nSec-Fetch-Dest: document\r\nReferer: http://:5000/login\r\n'
            'Accept-Encoding: gzip, deflate\r\nAccept-Language: en-US,en;q=0.9\r\n'
            'Cookie: \r\nConnection: close\r\n\r\n, POST, '
            'username=gemini%27%7C%7C%28SELECT%20BcvC%20WHERE%205824%3D5824%20OR%201262%3D'
            '%28SELECT%20COUNT%28%2A%29%20FROM%20RDB%24FIELDS%20AS%20T1%2CRDB%24TYPES%20AS%20T2'
            '%2CRDB%24COLLATIONS%20AS%20T3%2CRDB%24FUNCTIONS%20AS%20T4%29%29%7C%7C%27'
            '&password=gemini&redirect=%2F'
        ),
    },
    {
        "idx": 107057,
        "label": "benign",
        "text": "Abbreviated CFCs, these release chlorine, which binds to ozone, destroying it",
    },
    {
        "idx": 183517,
        "label": "payload",
        "text": (
            "1') and char(120)||char(106)||char(117)||char(85)="
            "regexp_substring(repeat(right(char(9981),0),5000000000),null) and ('rqyz'='rqyz"
        ),
    },
]


def print_version_banner() -> None:
    """Print the clearly labelled patch number to the command window."""
    print(
        f"[ISOM5160 HW3 Web-Attack Detector] Version: {PATCH_VERSION} | "
        f"Student ID: {STUDENT_ID} | Model: {MODEL_ID}",
        flush=True,
    )


def get_hf_token() -> str | None:
    """Read HF_TOKEN from Streamlit secrets when available, else return None.

    Returns:
        Hugging Face access token string if configured in secrets, otherwise None.
    """
    try:
        token = st.secrets.get("HF_TOKEN")
        return str(token).strip() if token else None
    except Exception:
        return None


def normalise_label(raw_label: str) -> str:
    """Map raw classifier or dataset labels to canonical 'benign' or 'payload'.

    Args:
        raw_label: Label string or integer returned by the model or dataset.

    Returns:
        Canonical class name ('benign' or 'payload'), or stripped input if unknown.
    """
    key = str(raw_label).strip().lower()
    return LABEL_ALIASES.get(key, str(raw_label).strip())


def truncate_preview(text: str, max_chars: int = 96) -> str:
    """Collapse whitespace and truncate long request strings for tabular display.

    Args:
        text: Raw request or log text.
        max_chars: Maximum length of the returned preview string.

    Returns:
        Single-line preview truncated with an ellipsis when exceeding max_chars.
    """
    single_line = " ".join(str(text).split())
    if len(single_line) <= max_chars:
        return single_line
    return single_line[: max_chars - 3] + "..."


def prepare_input_text(raw_text: str) -> tuple[str, bool]:
    """Validate and safely trim user input before tokenization.

    Args:
        raw_text: Unvalidated text entered by the user.

    Returns:
        Tuple of (cleaned_text, was_truncated). Empty or whitespace-only input
        returns ("", False).
    """
    cleaned = str(raw_text or "").strip()
    if not cleaned:
        return "", False
    if len(cleaned) > MAX_INPUT_CHARS:
        return cleaned[:MAX_INPUT_CHARS], True
    return cleaned, False


@st.cache_resource(show_spinner="Loading fine-tuned web-attack model from Hugging Face Hub...")
def load_classifier(model_id: str, token: str | None) -> Any:
    """Load and cache the fine-tuned Hugging Face text-classification pipeline on CPU.

    Args:
        model_id: Hugging Face Hub repository ID of the fine-tuned model.
        token: Optional Hugging Face access token from Streamlit secrets.

    Returns:
        Initialised transformers text-classification pipeline.

    Raises:
        RuntimeError: If the model cannot be downloaded or initialised.
    """
    try:
        return pipeline(
            "text-classification",
            model=model_id,
            token=token,
            device="cpu",
            truncation=True,
            max_length=MAX_TOKEN_LENGTH,
            model_kwargs={"low_cpu_mem_usage": False},
        )
    except Exception as exc:
        raise RuntimeError(
            f"Unable to load fine-tuned model '{model_id}' from Hugging Face Hub: {exc}"
        ) from exc


def classify_request(classifier: Any, raw_text: str) -> dict[str, Any]:
    """Classify one HTTP request or log string and return human-readable output.

    Args:
        classifier: Loaded Hugging Face text-classification pipeline.
        raw_text: Raw request, URL path, query string, or log entry.

    Returns:
        Dictionary containing canonical label, confidence score, truncation flag,
        and non-technical display guidance.

    Raises:
        ValueError: If raw_text is empty after stripping whitespace.
    """
    cleaned, char_truncated = prepare_input_text(raw_text)
    if not cleaned:
        raise ValueError("Please enter a non-empty HTTP request, query string, or log entry.")

    prediction = classifier(cleaned, truncation=True, max_length=MAX_TOKEN_LENGTH)[0]
    label = normalise_label(prediction["label"])
    confidence = float(prediction["score"])
    info = LABEL_DISPLAY.get(
        label,
        {"title": label, "action": "Review the request manually."},
    )
    return {
        "label": label,
        "confidence": confidence,
        "char_truncated": char_truncated,
        "title": info["title"],
        "action": info["action"],
    }


def evaluate_validation_samples(
    classifier: Any,
    samples: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run batch evaluation on held-out validation samples and summarise metrics.

    Args:
        classifier: Loaded Hugging Face text-classification pipeline.
        samples: List of dictionaries containing 'idx', 'label', and 'text'.

    Returns:
        Tuple of (summary_metrics_dict, table_rows_list).
    """
    rows: list[dict[str, Any]] = []
    correct = 0
    fp = 0
    fn = 0

    for rank, item in enumerate(samples, start=1):
        truth = normalise_label(item["label"])
        outcome = classify_request(classifier, item["text"])
        pred = outcome["label"]
        is_match = pred == truth
        if is_match:
            correct += 1
        elif truth == "benign" and pred == "payload":
            fp += 1
        elif truth == "payload" and pred == "benign":
            fn += 1

        rows.append(
            {
                "#": rank,
                "Dataset Idx": item["idx"],
                "Request Preview": truncate_preview(item["text"], max_chars=84),
                "Ground Truth": truth,
                "Prediction": pred,
                "Confidence": f"{outcome['confidence']:.2%}",
                "Match": "Yes" if is_match else "No",
            }
        )

    total = len(samples)
    metrics = {
        "total": total,
        "correct": correct,
        "accuracy": (correct / total) if total else 0.0,
        "fp": fp,
        "fn": fn,
    }
    return metrics, rows


def render_single_result(result: dict[str, Any]) -> None:
    """Display one classification result clearly for a non-technical reader.

    Args:
        result: Structured result dictionary from classify_request().
    """
    confidence_pct = f"{result['confidence']:.2%}"
    if result["label"] == "payload":
        st.error(f"**{result['title']}** — Confidence: **{confidence_pct}**")
    else:
        st.success(f"**{result['title']}** — Confidence: **{confidence_pct}**")

    st.progress(min(max(result["confidence"], 0.0), 1.0))
    st.write(f"**Recommended action:** {result['action']}")
    if result["char_truncated"]:
        st.info(
            f"Note: Input exceeded {MAX_INPUT_CHARS:,} characters and was trimmed "
            f"(model inspects up to {MAX_TOKEN_LENGTH} tokens)."
        )


def main() -> None:
    """Run the Streamlit web-attack detection interface."""
    print_version_banner()

    st.set_page_config(
        page_title="ISOM5160 HW3 — Web-Attack Detector",
        layout="centered",
    )
    st.title("Web-Attack Detection Prototype")
    st.markdown(
        f"**Student ID:** `{STUDENT_ID}` · **Version:** `{PATCH_VERSION}` · "
        f"**Model:** [`{MODEL_ID}`]({MODEL_URL})"
    )
    st.info(DISCLAIMER_TEXT)

    hf_token = get_hf_token()
    try:
        classifier = load_classifier(MODEL_ID, hf_token)
    except RuntimeError as exc:
        st.error(str(exc))
        st.stop()

    st.subheader("1. Classify an HTTP Request, Query String, or Log Entry")
    preset_names = [example["name"] for example in TOPIC_EXAMPLES]
    selected_name = st.selectbox("Choose a topic example or paste your own:", preset_names)
    selected_text = next(
        (item["text"] for item in TOPIC_EXAMPLES if item["name"] == selected_name),
        "",
    )
    request_text = st.text_area(
        "Request or log-like text",
        value=selected_text,
        height=150,
        placeholder="Paste an HTTP request line, query string, URL path, or log entry...",
    )

    if st.button("Classify Request", type="primary"):
        try:
            with st.spinner("Classifying request on CPU..."):
                result = classify_request(classifier, request_text)
            render_single_result(result)
        except ValueError as exc:
            st.warning(str(exc))
        except Exception as exc:
            st.error(f"Classification failed unexpectedly: {exc}")

    st.divider()
    st.subheader("2. Verify on Held-Out Validation Rows")
    st.write(
        f"Test the uploaded model on {len(HELD_OUT_VALIDATION_SAMPLES)} unseen rows "
        f"(10 benign, 10 payload) held out from `{DATASET_ID}` (`seed=42`)."
    )
    if st.button("Run Held-Out Validation Check"):
        try:
            with st.spinner("Evaluating 20 held-out validation samples on CPU..."):
                metrics, table_rows = evaluate_validation_samples(
                    classifier,
                    HELD_OUT_VALIDATION_SAMPLES,
                )
            col1, col2, col3 = st.columns(3)
            col1.metric("Sample Accuracy", f"{metrics['accuracy']:.2%}")
            col2.metric("False Positives", str(metrics["fp"]))
            col3.metric("False Negatives", str(metrics["fn"]))
            st.dataframe(table_rows, hide_index=True, use_container_width=True)
        except Exception as exc:
            st.error(f"Validation check failed: {exc}")


if __name__ == "__main__":
    try:
        main()
    except Exception as fatal_exc:
        print(f"Unhandled application error: {fatal_exc}", file=sys.stderr, flush=True)
        raise
