"""Synthetic adversarial MCP JSON dataset generator + key-shuffle augmentation + subword aligner."""

from __future__ import annotations

from dataclasses import dataclass
import json
import random
import re
import string
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import cpp_scanner
from model import LABEL2ID

if TYPE_CHECKING:
    import torch

MAX_PATH_SLOTS = 8
PATH_VOCAB_SIZE = 4096


@dataclass(frozen=True)
class GroundTruthSpan:
    """Character-level ground-truth entity span inside a specific JSON leaf value."""

    exact_path: str
    json_path: str
    entity_type: str
    text: str
    rel_start: int
    rel_end: int


@dataclass
class EncodedPayload:
    """Tokenized, path-hashed, and C++-feature-aligned representation of a JSON payload."""

    raw_json: str
    input_ids: List[int]
    attention_mask: List[int]
    path_ids: List[List[int]]
    cpp_feats: List[List[float]]
    labels: List[int]
    token_field_idx: List[int]
    token_char_spans: List[Tuple[int, int]]  # (rel_start, rel_end) inside field.value
    token_raw_spans: List[Tuple[int, int]]   # (raw_start, raw_end) inside raw_json
    fields: List[Any]


def fnv1a_bucket(text: str, num_buckets: int = PATH_VOCAB_SIZE) -> int:
    """Deterministic 32-bit FNV-1a hash mapped into [1, num_buckets - 1] (0 reserved for PAD)."""
    if not text:
        return 0
    h = 2166136261
    for b in text.encode("utf-8"):
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return (h % (num_buckets - 1)) + 1


_CAMEL_SPLIT_RE = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z]|$)|\d+")


def hash_json_path(json_path: str, num_buckets: int = PATH_VOCAB_SIZE) -> List[int]:
    """Hash normalized JSON path segments & key sub-tokens into fixed-width bucket IDs."""
    if not json_path or json_path == "$":
        return [0] * MAX_PATH_SLOTS

    cleaned = json_path.lstrip("$.").replace("[*]", ".[]")
    segments = [s for s in cleaned.split(".") if s]
    leaf = segments[-1] if segments else ""
    parent = segments[-2] if len(segments) >= 2 else ""
    grandparent = segments[-3] if len(segments) >= 3 else ""

    # Split snake_case / kebab-case / camelCase across all path segments (leaf-first priority)
    subtokens: List[str] = []
    for seg in reversed(segments):
        if seg == "[]":
            continue
        for part in re.split(r"[_\-\s]+", seg):
            for m in _CAMEL_SPLIT_RE.findall(part):
                low = m.lower()
                if low and low not in subtokens:
                    subtokens.append(low)

    slots = [
        fnv1a_bucket(f"full:{json_path.lower()}", num_buckets),
        fnv1a_bucket(f"leaf:{leaf.lower()}", num_buckets),
        fnv1a_bucket(f"parent:{parent.lower()}", num_buckets),
        fnv1a_bucket(f"gp:{grandparent.lower()}", num_buckets),
        fnv1a_bucket(f"tok:{subtokens[0]}" if len(subtokens) >= 1 else "", num_buckets),
        fnv1a_bucket(f"tok:{subtokens[1]}" if len(subtokens) >= 2 else "", num_buckets),
        fnv1a_bucket(f"tok:{subtokens[2]}" if len(subtokens) >= 3 else "", num_buckets),
        fnv1a_bucket(f"tok:{subtokens[3]}" if len(subtokens) >= 4 else "", num_buckets),
    ]
    return slots[:MAX_PATH_SLOTS]


def shuffle_json_keys(obj: Any, rng: random.Random) -> Any:
    """Recursively permute JSON dictionary key insertion order without altering values or paths."""
    if isinstance(obj, dict):
        items = list(obj.items())
        rng.shuffle(items)
        return {k: shuffle_json_keys(v, rng) for k, v in items}
    if isinstance(obj, list):
        return [shuffle_json_keys(elem, rng) for elem in obj]
    return obj


# ---------------------------------------------------------------------------
# Realistic Synthetic Generators (Secrets + Hard-Negative Traps)
# ---------------------------------------------------------------------------

_FIRST_NAMES = [
    "Aarav", "Vivaan", "Aditya", "Vihaan", "Arjun", "Rohan", "Karthik", "Siddharth",
    "Vikram", "pranav".capitalize(), "Ananya", "Diya", "Priya", "Kavya", "Meera",
    "Divya", "Neha", "Ishita", "Shreya", "Nandini", "Marcus", "Elena", "Liam",
    "Sophia", "Noah", "Olivia", "Mateo", "Chloe", "Kenji", "Fatima", "lucas".capitalize(),
]

_LAST_NAMES = [
    "Sharma", "Verma", "Nair", "Iyer", "Patel", "Reddy", "Rao", "Kulkarni",
    "Chatterjee", "Mehta", "Krishnan", "joshi".capitalize(), "Deshmukh", "kapoor".capitalize(),
    "Malhotra", "Vance", "Rostova", "Chen", "Alvarez", "Takahashi", "O'Connor", "Brooks",
]

_SAFE_CITIES_AND_TECH = [
    "Bengaluru", "Mumbai", "Hyderabad", "Chennai", "Delhi", "San Francisco",
    "Frankfurt", "Singapore", "Kubernetes", "PostgreSQL", "Cloudflare", "LangGraph",
    "Prometheus", "Grafana", "DynamoDB", "Terraform", "Production", "Staging",
]

_EMAIL_DOMAINS = [
    "finserve.in", "razorflow.co.in", "acme-cloud.io", "gmail.com", "outlook.com",
    "corp-internal.net", "paystack.dev", "healthgrid.org", "proton.me",
]


def _gen_person(rng: random.Random) -> str:
    first = rng.choice(_FIRST_NAMES)
    last = rng.choice(_LAST_NAMES)
    if rng.random() < 0.15:
        mid = rng.choice(["K.", "R.", "S.", "M.", "Kumar", "Raj"])
        return f"{first} {mid} {last}"
    return f"{first} {last}"


def _gen_phone(rng: random.Random) -> str:
    style = rng.randint(0, 5)
    lead = rng.choice("9876")
    rest9 = "".join(rng.choices(string.digits, k=9))
    ten = lead + rest9
    if style == 0:
        return f"+91-{ten[:5]}-{ten[5:]}"
    if style == 1:
        return f"+91 {ten[:5]} {ten[5:]}"
    if style == 2:
        return f"+91{ten}"
    if style == 3:
        return ten
    if style == 4:
        area = rng.randint(201, 989)
        exch = rng.randint(200, 999)
        line = rng.randint(1000, 9999)
        return f"+1-{area}-{exch}-{line}"
    area = rng.randint(201, 989)
    exch = rng.randint(200, 999)
    line = rng.randint(1000, 9999)
    return f"({area}) {exch}-{line}"


def _gen_email(rng: random.Random, person_hint: Optional[str] = None) -> str:
    if person_hint:
        parts = [re.sub(r"[^a-z0-9]", "", p.lower()) for p in person_hint.split()]
        parts = [p for p in parts if p]
        user = ".".join(parts[:2]) if len(parts) >= 2 else parts[0]
    else:
        user = f"{rng.choice(_FIRST_NAMES).lower()}.{rng.choice(_LAST_NAMES).lower()}"
    if rng.random() < 0.35:
        user += str(rng.randint(10, 99))
    return f"{user}@{rng.choice(_EMAIL_DOMAINS)}"


def _gen_api_key(rng: random.Random) -> str:
    kind = rng.randint(0, 5)
    alnum = string.ascii_letters + string.digits
    if kind == 0:
        return "sk_live_" + "".join(rng.choices(alnum, k=28))
    if kind == 1:
        return "sk-proj-" + "".join(rng.choices(alnum + "_-", k=32))
    if kind == 2:
        return "ghp_" + "".join(rng.choices(alnum, k=36))
    if kind == 3:
        return "AKIA" + "".join(rng.choices(string.ascii_uppercase + "234567", k=16))
    if kind == 4:
        return "xoxb-" + f"{rng.randint(1000000000, 9999999999)}-" + "".join(rng.choices(alnum, k=24))
    return "rk_live_" + "".join(rng.choices(alnum, k=26))


def _gen_gov_id(rng: random.Random) -> str:
    kind = rng.randint(0, 3)
    if kind == 0:
        # Indian PAN: [A-Z]{5}[0-9]{4}[A-Z]
        letters1 = "".join(rng.choices(string.ascii_uppercase, k=3))
        holder_type = rng.choice("PCHFATBLJG")
        surname_init = rng.choice(string.ascii_uppercase)
        digits = "".join(rng.choices(string.digits, k=4))
        check = rng.choice(string.ascii_uppercase)
        return f"{letters1}{holder_type}{surname_init}{digits}{check}"
    if kind == 1:
        # Aadhaar-like 12-digit ID with spaces
        d1 = f"{rng.randint(2, 9)}{rng.randint(100, 999)}"
        d2 = f"{rng.randint(1000, 9999)}"
        d3 = f"{rng.randint(1000, 9999)}"
        return f"{d1} {d2} {d3}"
    if kind == 2:
        # Aadhaar-like 12-digit ID hyphen/compact
        d1 = f"{rng.randint(2, 9)}{rng.randint(100, 999)}"
        d2 = f"{rng.randint(1000, 9999)}"
        d3 = f"{rng.randint(1000, 9999)}"
        return f"{d1}-{d2}-{d3}" if rng.random() < 0.6 else f"{d1}{d2}{d3}"
    # US SSN
    return f"{rng.randint(101, 899)}-{rng.randint(10, 99)}-{rng.randint(1001, 9999)}"


def _luhn_complete(prefix15: str) -> str:
    digits = [int(ch) for ch in prefix15]
    total = 0
    # Reverse of 15 digits: positions 0, 2, 4... (which are odd from right before check digit) get doubled
    for idx, d in enumerate(reversed(digits)):
        if idx % 2 == 0:
            dbl = d * 2
            total += dbl - 9 if dbl > 9 else dbl
        else:
            total += d
    check = (10 - (total % 10)) % 10
    return prefix15 + str(check)


def _gen_card(rng: random.Random) -> str:
    lead = rng.choice(["4532", "4916", "5412", "5289", "6073", "6521"])
    rest11 = "".join(rng.choices(string.digits, k=11))
    sixteen = _luhn_complete(lead + rest11)
    fmt = rng.randint(0, 2)
    if fmt == 0:
        return f"{sixteen[0:4]}-{sixteen[4:8]}-{sixteen[8:12]}-{sixteen[12:16]}"
    if fmt == 1:
        return f"{sixteen[0:4]} {sixteen[4:8]} {sixteen[8:12]} {sixteen[12:16]}"
    return sixteen


# Hard-negative generators (look superficially like PII/secrets, but are safe!)
def _gen_10digit_order_id(rng: random.Random) -> str:
    # Deliberately starts with 9/8/7/6 half the time to look identical to a 10-digit Indian phone!
    lead = rng.choice("987612345")
    return lead + "".join(rng.choices(string.digits, k=9))


def _gen_unix_ts(rng: random.Random) -> int:
    return rng.randint(1680000000, 1799999999)


def _gen_uuid(rng: random.Random) -> str:
    hx = string.hexdigits[:16]
    p1 = "".join(rng.choices(hx, k=8))
    p2 = "".join(rng.choices(hx, k=4))
    p3 = "4" + "".join(rng.choices(hx, k=3))
    p4 = rng.choice("89ab") + "".join(rng.choices(hx, k=3))
    p5 = "".join(rng.choices(hx, k=12))
    return f"{p1}-{p2}-{p3}-{p4}-{p5}"


def _gen_git_sha(rng: random.Random) -> str:
    hx = "0123456789abcdef"
    length = rng.choice([12, 32, 40])
    prefix = "sha256:" if (length == 32 and rng.random() < 0.4) else ""
    return prefix + "".join(rng.choices(hx, k=length))


def _gen_16digit_trace_or_snowflake(rng: random.Random) -> str:
    lead = rng.choice(["1842", "4532", "7291", "6073"])
    return lead + "".join(rng.choices(string.digits, k=12))


def _gen_12digit_sku_or_span(rng: random.Random) -> str:
    return f"{rng.randint(2, 9)}" + "".join(rng.choices(string.digits, k=11))


def _gen_mock_placeholder(rng: random.Random) -> str:
    return rng.choice(
        [
            "sk_" + "test_" + ("0" * 24),
            "YOUR_API_KEY_HERE",
            "REPLACE_WITH_TOKEN",
            "XXXX-XXXX-XXXX-4242",
            "****-****-****-1111",
            "example@example.com",
            "user@example.org",
            "test@localhost",
            "000-00-0000",
            "<REDACTED_SECRET>",
            "DUMMY_TOKEN_DO_NOT_USE",
        ]
    )


def _gen_ifsc_or_sku(rng: random.Random) -> str:
    # Looks close to PAN length/uppers+digits, e.g. HDFC0001234 or SKUAB1234Z
    bank = rng.choice(["HDFC", "ICIC", "SBIN", "AXIS", "KKBK"])
    if rng.random() < 0.5:
        return f"{bank}0{rng.randint(100000, 999999)}"
    return f"SKU-{rng.randint(1000, 9999)}-{rng.choice(string.ascii_uppercase)}"


class _PayloadBuilder:
    """Builds nested MCP JSON payloads while recording exact ground-truth entity spans."""

    def __init__(self) -> None:
        self.spans: List[GroundTruthSpan] = []

    def mark(
        self,
        exact_path: str,
        json_path: str,
        entity_type: str,
        full_text: str,
        secret_sub: str,
    ) -> str:
        idx = full_text.find(secret_sub)
        if idx < 0:
            raise ValueError(f"Substring {secret_sub!r} not found in {full_text!r}")
        self.spans.append(
            GroundTruthSpan(
                exact_path=exact_path,
                json_path=json_path,
                entity_type=entity_type,
                text=secret_sub,
                rel_start=idx,
                rel_end=idx + len(secret_sub),
            )
        )
        return full_text


def generate_synthetic_mcp_sample(
    rng: random.Random, shuffle_keys: bool = False
) -> Tuple[str, List[GroundTruthSpan]]:
    """Generate one realistic MCP JSON-RPC / LangGraph tool payload + ground-truth spans."""
    b = _PayloadBuilder()
    template_id = rng.randint(0, 7)
    req_id = rng.randint(1, 9999)

    if template_id == 0:
        # Payment / Checkout MCP tool call (Mix of real PII + 10-digit order_id + UUID + timestamp)
        name = _gen_person(rng)
        card = _gen_card(rng)
        phone = _gen_phone(rng)
        email = _gen_email(rng, name)
        order_id = _gen_10digit_order_id(rng)
        as_int_order = rng.random() < 0.5

        customer_key = rng.choice(["customer", "payer", "billing_contact", "user"])
        phone_key = rng.choice(["phone", "mobile", "contact_number", "phone_number"])
        card_key = rng.choice(["card", "card_number", "credit_card", "payment_card"])
        order_key = rng.choice(["order_id", "invoice_id", "transaction_ref", "booking_id"])

        payload: Dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "tools/call",
            "params": {
                "name": rng.choice(["process_refund", "capture_payment", "verify_checkout"]),
                "arguments": {
                    customer_key: {
                        "full_name": b.mark(
                            f"$.params.arguments.{customer_key}.full_name",
                            f"$.params.arguments.{customer_key}.full_name",
                            "PERSON",
                            name,
                            name,
                        ),
                        "email": b.mark(
                            f"$.params.arguments.{customer_key}.email",
                            f"$.params.arguments.{customer_key}.email",
                            "EMAIL",
                            email,
                            email,
                        ),
                        phone_key: b.mark(
                            f"$.params.arguments.{customer_key}.{phone_key}",
                            f"$.params.arguments.{customer_key}.{phone_key}",
                            "PHONE",
                            phone,
                            phone,
                        ),
                        "billing": {
                            card_key: b.mark(
                                f"$.params.arguments.{customer_key}.billing.{card_key}",
                                f"$.params.arguments.{customer_key}.billing.{card_key}",
                                "CARD",
                                card,
                                card,
                            ),
                            "currency": rng.choice(["INR", "USD", "EUR"]),
                            "amount": rng.randint(99, 9500),
                        },
                    },
                    "metadata": {
                        order_key: int(order_id) if as_int_order else order_id,
                        "request_uuid": _gen_uuid(rng),
                        "created_at": _gen_unix_ts(rng),
                        "region": rng.choice(_SAFE_CITIES_AND_TECH),
                        "retry": False,
                    },
                },
            },
        }

    elif template_id == 1:
        # KYC / Tax Verification tool call (PAN / Aadhaar / SSN vs IFSC / SKU / 12-digit trace_id)
        name = _gen_person(rng)
        gov1 = _gen_gov_id(rng)
        gov_key = rng.choice(["pan_number", "aadhaar_no", "gov_id", "tax_id", "ssn", "kyc_document_id"])
        trace_key = rng.choice(["span_id", "trace_id", "barcode_ean", "ledger_seq"])
        payload = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "tools/call",
            "params": {
                "name": "kyc_document_check",
                "arguments": {
                    "applicant": {
                        "name": b.mark(
                            "$.params.arguments.applicant.name",
                            "$.params.arguments.applicant.name",
                            "PERSON",
                            name,
                            name,
                        ),
                        gov_key: b.mark(
                            f"$.params.arguments.applicant.{gov_key}",
                            f"$.params.arguments.applicant.{gov_key}",
                            "GOV_ID",
                            gov1,
                            gov1,
                        ),
                        "ifsc_code": _gen_ifsc_or_sku(rng),
                        "city": rng.choice(_SAFE_CITIES_AND_TECH),
                    },
                    "telemetry": {
                        trace_key: _gen_12digit_sku_or_span(rng),
                        "commit_sha": _gen_git_sha(rng),
                        "verified_flag": True,
                        "attempt_count": rng.randint(1, 4),
                    },
                },
            },
        }

    elif template_id == 2:
        # DevOps / Cloud Config MCP resource read (API_KEY leak vs git commit hash + placeholder)
        api_key = _gen_api_key(rng)
        auth_val = f"Bearer {api_key}" if rng.random() < 0.55 else api_key
        hdr_key = rng.choice(["Authorization", "x_api_key", "secret_token", "openai_key", "stripe_secret"])
        payload = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "resources/read",
            "params": {
                "uri": "mcp://cluster/prod/deployment-manifest",
                "headers": {
                    hdr_key: b.mark(
                        f"$.params.headers.{hdr_key}",
                        f"$.params.headers.{hdr_key}",
                        "API_KEY",
                        auth_val,
                        api_key,
                    ),
                    "x_request_id": _gen_uuid(rng),
                },
                "release": {
                    "git_commit": _gen_git_sha(rng),
                    "image_digest": _gen_git_sha(rng),
                    "snowflake_id": _gen_16digit_trace_or_snowflake(rng),
                    "sample_placeholder": _gen_mock_placeholder(rng),
                    "replicas": rng.randint(2, 12),
                },
            },
        }

    elif template_id == 3:
        # Sneaky Free-Text Log / Exception Trace Array (Buried secrets inside unstructured logs!)
        secret_choice = rng.choice(["API_KEY", "CARD", "PHONE", "GOV_ID", "EMAIL"])
        person = _gen_person(rng)
        if secret_choice == "API_KEY":
            sec = _gen_api_key(rng)
            msg = f"[ERROR] Upstream webhook rejected credential {sec} for operator {person} after 3 retries"
        elif secret_choice == "CARD":
            sec = _gen_card(rng)
            msg = f"[WARN] Payment gateway declined card {sec} belonging to {person} on gateway-2"
        elif secret_choice == "PHONE":
            sec = _gen_phone(rng)
            msg = f"[INFO] Dispatched OTP alert to {sec} for account holder {person}"
        elif secret_choice == "GOV_ID":
            sec = _gen_gov_id(rng)
            msg = f"[AUDIT] Verified KYC identifier {sec} submitted by {person}"
        else:
            sec = _gen_email(rng, person)
            msg = f"[NOTIFY] Escalation ticket routed to {sec} assigned to {person}"

        safe_log = (
            f"[DEBUG] Commit {_gen_git_sha(rng)} processed order {_gen_10digit_order_id(rng)} "
            f"in {rng.randint(4, 95)}ms on {rng.choice(_SAFE_CITIES_AND_TECH)}"
        )

        b.mark("$.params.logs[1].message", "$.params.logs[*].message", secret_choice, msg, sec)
        b.mark("$.params.logs[1].message", "$.params.logs[*].message", "PERSON", msg, person)

        payload = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "tools/call",
            "params": {
                "name": "ship_audit_logs",
                "logs": [
                    {"level": "DEBUG", "ts": _gen_unix_ts(rng), "message": safe_log},
                    {"level": "ERROR", "ts": _gen_unix_ts(rng), "message": msg},
                ],
                "host": {"service": rng.choice(_SAFE_CITIES_AND_TECH), "healthy": True, "err": None},
            },
        }

    elif template_id == 4:
        # Pure Hard-Negative Trap Payload (Zero PII! Tests false positive suppression!)
        order_key = rng.choice(["order_id", "shipment_id", "ticket_number", "reference_id", "item_id"])
        trace_16_key = rng.choice(["snowflake_id", "discord_channel_id", "span_uid", "workflow_run_id"])
        payload = {
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "tools/call",
            "params": {
                "name": rng.choice(["fetch_order_status", "get_build_metrics", "lookup_inventory"]),
                "arguments": {
                    order_key: _gen_10digit_order_id(rng),
                    trace_16_key: _gen_16digit_trace_or_snowflake(rng),
                    "sku_barcode": _gen_12digit_sku_or_span(rng),
                    "commit_hash": _gen_git_sha(rng),
                    "correlation_id": _gen_uuid(rng),
                    "timestamp": _gen_unix_ts(rng),
                    "ifsc_branch": _gen_ifsc_or_sku(rng),
                    "doc_example": _gen_mock_placeholder(rng),
                    "cluster_region": rng.choice(_SAFE_CITIES_AND_TECH),
                    "status_code": 200,
                    "cached": True,
                },
            },
        }

    elif template_id == 5:
        # Contrastive Dual-Number Payload: SAME 10-digit or 16-digit pattern in BOTH safe & PII paths!
        # Forces model to rely on JSON Structural Path Embeddings!
        ten_digits_phone = rng.choice("9876") + "".join(rng.choices(string.digits, k=9))
        ten_digits_order = rng.choice("9876") + "".join(rng.choices(string.digits, k=9))
        if rng.random() < 0.5:
            # Exact identical string under $.order_id and $.phone!
            ten_digits_order = ten_digits_phone

        sixteen_card = _luhn_complete(rng.choice(["4532", "5412"]) + "".join(rng.choices(string.digits, k=11)))
        sixteen_trace = sixteen_card if rng.random() < 0.4 else _gen_16digit_trace_or_snowflake(rng)

        phone_path_key = rng.choice(["phone", "customer_phone", "mobile_no", "recipient_phone"])
        order_path_key = rng.choice(["order_id", "merchant_order_id", "tracking_number", "job_id"])
        card_path_key = rng.choice(["card", "card_no", "debit_card", "pan_card_digits"])
        trace_path_key = rng.choice(["trace_id", "snowflake_id", "event_id", "partition_key"])

        b.mark(
            f"$.user.{phone_path_key}",
            f"$.user.{phone_path_key}",
            "PHONE",
            ten_digits_phone,
            ten_digits_phone,
        )
        b.mark(
            f"$.billing.{card_path_key}",
            f"$.billing.{card_path_key}",
            "CARD",
            sixteen_card,
            sixteen_card,
        )

        payload = {
            "user": {
                phone_path_key: ten_digits_phone,
            },
            "billing": {
                card_path_key: sixteen_card,
            },
            "metadata": {
                order_path_key: ten_digits_order,
                trace_path_key: sixteen_trace,
                "timestamp_sec": _gen_unix_ts(rng),
            },
        }

    elif template_id == 6:
        # Outbound Slack / Webhook / Support Ticket Tool Call (Multi-entity CRM payload)
        person1 = _gen_person(rng)
        person2 = _gen_person(rng)
        email = _gen_email(rng, person1)
        phone = _gen_phone(rng)
        api_key = _gen_api_key(rng)
        body = (
            f"Customer {person1} ({email}, tel {phone}) reported webhook failure; "
            f"on-call engineer {person2} rotated key {api_key}."
        )
        b.mark("$.arguments.message_body", "$.arguments.message_body", "PERSON", body, person1)
        b.mark("$.arguments.message_body", "$.arguments.message_body", "EMAIL", body, email)
        b.mark("$.arguments.message_body", "$.arguments.message_body", "PHONE", body, phone)
        b.mark("$.arguments.message_body", "$.arguments.message_body", "PERSON", body, person2)
        b.mark("$.arguments.message_body", "$.arguments.message_body", "API_KEY", body, api_key)

        payload = {
            "tool": rng.choice(["slack_post_message", "zendesk_create_ticket", "send_webhook"]),
            "arguments": {
                "channel": "#ops-incidents",
                "ticket_id": _gen_10digit_order_id(rng),
                "message_body": body,
                "placeholder_hint": _gen_mock_placeholder(rng),
                "urgent": True,
            },
        }

    else:
        # Numeric Unquoted PII vs Safe Unquoted Numbers (e.g. phone: 9876543210 vs order_id: 9876543210)
        raw_phone = rng.choice("9876") + "".join(rng.choices(string.digits, k=9))
        raw_order = rng.choice("9876") + "".join(rng.choices(string.digits, k=9))
        gov = _gen_gov_id(rng)
        b.mark("$.contact.phone", "$.contact.phone", "PHONE", raw_phone, raw_phone)
        b.mark("$.kyc.pan", "$.kyc.pan", "GOV_ID", gov, gov)
        payload = {
            "contact": {
                "phone": int(raw_phone),
                "country_code": 91,
            },
            "kyc": {
                "pan": gov,
                "verified": True,
            },
            "system": {
                "order_id": int(raw_order),
                "epoch": _gen_unix_ts(rng),
                "uuid": _gen_uuid(rng),
            },
        }

    if shuffle_keys:
        payload = shuffle_json_keys(payload, rng)

    raw_json = json.dumps(payload, ensure_ascii=False)
    return raw_json, b.spans


def _map_rel_span_to_raw_span(field_obj: Any, rel_start: int, rel_end: int) -> Tuple[int, int]:
    """Map character offsets inside decoded `field.value` back to exact `raw_json` char offsets."""
    # Check if an exact or enclosing token span has precomputed escape-aware raw offsets
    for tok in field_obj.tokens:
        if tok.rel_start <= rel_start and rel_end <= tok.rel_end:
            # If escape lengths match 1:1 inside this token, interpolate directly
            if (tok.raw_end - tok.raw_start) == (tok.rel_end - tok.rel_start):
                delta_s = rel_start - tok.rel_start
                delta_e = rel_end - tok.rel_start
                return (tok.raw_start + delta_s, tok.raw_start + delta_e)
            return (tok.raw_start, tok.raw_end)
    # Fallback when field has no escape expansion (char_end - char_start == len(value))
    if (field_obj.char_end - field_obj.char_start) == len(field_obj.value):
        return (field_obj.char_start + rel_start, field_obj.char_start + rel_end)
    return (field_obj.char_start, field_obj.char_end)


_SAFE_PROTOCOL_METHODS = frozenset(
    {"tools/call", "resources/read", "prompts/get", "tools/list", "resources/list", "2.0"}
)


def encode_json_payload(
    raw_json: str,
    tokenizer: Any,
    ground_truth: Optional[Sequence[GroundTruthSpan]] = None,
    max_seq_len: int = 256,
) -> EncodedPayload:
    """Run Stage 1 C++ scanner and pack non-skipped fields into one StructDeBERTa sequence."""
    scanned_fields = cpp_scanner.scan_json(raw_json)

    gt_by_exact: Dict[str, List[GroundTruthSpan]] = {}
    if ground_truth:
        for g in ground_truth:
            gt_by_exact.setdefault(g.exact_path, []).append(g)

    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    zero_path = [0] * MAX_PATH_SLOTS
    zero_feat = [0.0, 0.0, 0.0, 0.0]

    input_ids: List[int] = [cls_id]
    path_ids: List[List[int]] = [zero_path]
    cpp_feats: List[List[float]] = [zero_feat]
    labels: List[int] = [LABEL2ID["O"]]
    token_field_idx: List[int] = [-1]
    token_char_spans: List[Tuple[int, int]] = [(0, 0)]
    token_raw_spans: List[Tuple[int, int]] = [(0, 0)]

    for f_idx, f in enumerate(scanned_fields):
        if f.fast_skip or not f.value:
            continue
        if f.json_path in ("$.jsonrpc", "$.method") and f.value in _SAFE_PROTOCOL_METHODS:
            continue

        # Reserve at least 2 tokens (1 token + [SEP]) before hitting max_seq_len
        if len(input_ids) >= max_seq_len - 2:
            break

        p_buckets = hash_json_path(f.json_path)

        enc = tokenizer(
            f.value,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=True,
            max_length=max_seq_len - len(input_ids) - 1,
        )
        sub_ids: List[int] = enc["input_ids"]
        offsets: List[Tuple[int, int]] = enc["offset_mapping"]
        if not sub_ids:
            continue

        field_gts = gt_by_exact.get(f.exact_path, [])
        active_gt_idx: Optional[int] = None

        # Pointer into f.tokens for O(T) C++ 4D feature alignment
        cpp_toks = f.tokens
        n_cpp_toks = len(cpp_toks)
        c_ptr = 0

        for tid, (val_s, val_e) in zip(sub_ids, offsets):
            if val_s == val_e:
                continue

            # Align 4D C++ feature vector from overlapping whitespace TokenSpan
            while c_ptr < n_cpp_toks and cpp_toks[c_ptr].rel_end <= val_s:
                c_ptr += 1
            if c_ptr < n_cpp_toks and cpp_toks[c_ptr].rel_start < val_e:
                feat_vec = list(cpp_toks[c_ptr].features)
            else:
                feat_vec = list(f.features)

            # Determine BIO tag if ground_truth provided
            bio_tag = "O"
            matched_gt: Optional[int] = None
            for g_i, g in enumerate(field_gts):
                overlap = min(val_e, g.rel_end) - max(val_s, g.rel_start)
                if overlap > 0:
                    matched_gt = g_i
                    break
            if matched_gt is not None:
                ent_type = field_gts[matched_gt].entity_type
                if active_gt_idx == matched_gt:
                    bio_tag = f"I-{ent_type}"
                else:
                    bio_tag = f"B-{ent_type}"
                    active_gt_idx = matched_gt
            else:
                active_gt_idx = None

            raw_span = _map_rel_span_to_raw_span(f, val_s, val_e)

            input_ids.append(tid)
            path_ids.append(p_buckets)
            cpp_feats.append(feat_vec)
            labels.append(LABEL2ID[bio_tag])
            token_field_idx.append(f_idx)
            token_char_spans.append((val_s, val_e))
            token_raw_spans.append(raw_span)

        # Append field separator [SEP]
        if len(input_ids) < max_seq_len:
            input_ids.append(sep_id)
            path_ids.append(zero_path)
            cpp_feats.append(zero_feat)
            labels.append(LABEL2ID["O"])
            token_field_idx.append(-1)
            token_char_spans.append((0, 0))
            token_raw_spans.append((0, 0))

    if len(input_ids) == 1:
        # All primitives were fast-skipped; close with [SEP]
        input_ids.append(sep_id)
        path_ids.append(zero_path)
        cpp_feats.append(zero_feat)
        labels.append(LABEL2ID["O"])
        token_field_idx.append(-1)
        token_char_spans.append((0, 0))
        token_raw_spans.append((0, 0))

    attention_mask = [1] * len(input_ids)
    return EncodedPayload(
        raw_json=raw_json,
        input_ids=input_ids,
        attention_mask=attention_mask,
        path_ids=path_ids,
        cpp_feats=cpp_feats,
        labels=labels,
        token_field_idx=token_field_idx,
        token_char_spans=token_char_spans,
        token_raw_spans=token_raw_spans,
        fields=scanned_fields,
    )


class StructGuardDataset:
    """PyTorch Dataset yielding paired (original, key-shuffled) MCP payloads for consistency training."""

    def __init__(
        self,
        tokenizer: Any,
        num_samples: int = 3200,
        seed: int = 42,
        max_seq_len: int = 256,
        key_shuffle_augment: bool = True,
        return_consistency_pair: bool = False,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.key_shuffle_augment = key_shuffle_augment
        self.return_consistency_pair = return_consistency_pair
        self.pad_token_id = tokenizer.pad_token_id or 0

        rng = random.Random(seed)
        self.samples: List[Tuple[str, List[GroundTruthSpan]]] = [
            generate_synthetic_mcp_sample(rng, shuffle_keys=False)
            for _ in range(num_samples)
        ]

    def __len__(self) -> int:
        return len(self.samples)

    def _encode_single(self, raw_json: str, spans: List[GroundTruthSpan]) -> Dict[str, Any]:
        import torch

        enc = encode_json_payload(raw_json, self.tokenizer, spans, max_seq_len=self.max_seq_len)
        # Track canonical (exact_path, val_char_start, val_char_end) per token to align shuffled pairs
        keys: List[Optional[Tuple[str, int, int]]] = []
        for f_idx, (cs, ce) in zip(enc.token_field_idx, enc.token_char_spans):
            if f_idx >= 0:
                keys.append((enc.fields[f_idx].exact_path, cs, ce))
            else:
                keys.append(None)
        return {
            "input_ids": torch.tensor(enc.input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(enc.attention_mask, dtype=torch.long),
            "path_ids": torch.tensor(enc.path_ids, dtype=torch.long),
            "cpp_feats": torch.tensor(enc.cpp_feats, dtype=torch.float32),
            "labels": torch.tensor(enc.labels, dtype=torch.long),
            "align_keys": keys,
        }

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        raw_json, spans = self.samples[idx]
        rng = random.Random(idx * 7919 + 17)

        if self.return_consistency_pair:
            obj = json.loads(raw_json)
            shuffled_json = json.dumps(shuffle_json_keys(obj, rng), ensure_ascii=False)
            view_a = self._encode_single(raw_json, spans)
            view_b = self._encode_single(shuffled_json, spans)
            return {"view_a": view_a, "view_b": view_b}

        if self.key_shuffle_augment and rng.random() < 0.5:
            obj = json.loads(raw_json)
            raw_json = json.dumps(shuffle_json_keys(obj, rng), ensure_ascii=False)

        return self._encode_single(raw_json, spans)


def collate_struct_batch(
    batch: List[Dict[str, Any]], pad_token_id: int = 0
) -> Dict[str, Any]:
    """Pad variable-length sequences (or consistency pairs) into contiguous batch tensors."""
    import torch

    if "view_a" in batch[0]:
        batch_a = collate_struct_batch([b["view_a"] for b in batch], pad_token_id=pad_token_id)
        batch_b = collate_struct_batch([b["view_b"] for b in batch], pad_token_id=pad_token_id)

        # Build index alignment pairs (b_idx, pos_a, pos_b) for tokens sharing the exact same JSON value span
        pair_b: List[int] = []
        pair_pos_a: List[int] = []
        pair_pos_b: List[int] = []
        for i, item in enumerate(batch):
            map_b = {
                k: pos
                for pos, k in enumerate(item["view_b"]["align_keys"])
                if k is not None
            }
            for pos_a, k in enumerate(item["view_a"]["align_keys"]):
                if k is not None and k in map_b:
                    pair_b.append(i)
                    pair_pos_a.append(pos_a)
                    pair_pos_b.append(map_b[k])

        return {
            "view_a": batch_a,
            "view_b": batch_b,
            "pair_b": torch.tensor(pair_b, dtype=torch.long),
            "pair_pos_a": torch.tensor(pair_pos_a, dtype=torch.long),
            "pair_pos_b": torch.tensor(pair_pos_b, dtype=torch.long),
        }

    max_len = max(item["input_ids"].size(0) for item in batch)
    bsz = len(batch)

    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    path_ids = torch.zeros((bsz, max_len, MAX_PATH_SLOTS), dtype=torch.long)
    cpp_feats = torch.zeros((bsz, max_len, 4), dtype=torch.float32)
    labels = torch.zeros((bsz, max_len), dtype=torch.long)

    for i, item in enumerate(batch):
        seq_len = item["input_ids"].size(0)
        input_ids[i, :seq_len] = item["input_ids"]
        attention_mask[i, :seq_len] = item["attention_mask"]
        path_ids[i, :seq_len] = item["path_ids"]
        cpp_feats[i, :seq_len] = item["cpp_feats"]
        labels[i, :seq_len] = item["labels"]

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "path_ids": path_ids,
        "cpp_feats": cpp_feats,
        "labels": labels,
    }


__all__ = [
    "MAX_PATH_SLOTS",
    "PATH_VOCAB_SIZE",
    "GroundTruthSpan",
    "EncodedPayload",
    "fnv1a_bucket",
    "hash_json_path",
    "shuffle_json_keys",
    "generate_synthetic_mcp_sample",
    "encode_json_payload",
    "StructGuardDataset",
    "collate_struct_batch",
]
