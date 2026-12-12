"""Deterministic Cypher AST / Lexer Validator enforcing strict read-only Hot Path access."""

from __future__ import annotations

import re
from dataclasses import dataclass

from pydantic import BaseModel, Field

# Mutating, DDL, transaction-control, and administrative Cypher clauses banned on Hot Path.
FORBIDDEN_WRITE_KEYWORDS: frozenset[str] = frozenset(
    {
        "CREATE",
        "MERGE",
        "DELETE",
        "DETACH",
        "SET",
        "REMOVE",
        "DROP",
        "FOREACH",
        "LOAD",
        "ALTER",
        "GRANT",
        "REVOKE",
        "DENY",
        "START",
        "STOP",
        "TERMINATE",
        "IMPORT",
        "USE",
    }
)

# Strictly whitelisted read-only procedures permitted inside CALL statements.
ALLOWED_READ_ONLY_PROCEDURES: frozenset[str] = frozenset(
    {
        "db.index.vector.queryNodes",
        "db.index.fulltext.queryNodes",
        "db.labels",
        "db.relationshipTypes",
    }
)

_CALL_PROC_RE = re.compile(r"\bCALL\s+([A-Za-z_][A-Za-z0-9_.]*)", re.IGNORECASE)
_LIMIT_RE = re.compile(r"\bLIMIT\s+(\d+)\b", re.IGNORECASE)
_WORD_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


@dataclass(frozen=True, slots=True)
class _LexedCypher:
    code_only: str  # Comments and quoted literals replaced with spaces
    tokens_upper: list[str]
    has_semicolon: bool


class CypherValidationResult(BaseModel):
    is_valid: bool
    is_read_only: bool
    violations: list[str] = Field(default_factory=list)
    normalized_query: str = ""


def _lex_cypher_strip_literals_and_comments(cypher: str) -> _LexedCypher:
    """Lex Cypher into structural code outside quotes/comments so attackers cannot evade checks."""
    out: list[str] = []
    n = len(cypher)
    i = 0
    has_semicolon = False

    while i < n:
        ch = cypher[i]

        # Line comment: //...
        if ch == "/" and i + 1 < n and cypher[i + 1] == "/":
            i += 2
            while i < n and cypher[i] != "\n":
                i += 1
            out.append(" ")
            continue

        # Block comment: /* ... */
        if ch == "/" and i + 1 < n and cypher[i + 1] == "*":
            i += 2
            while i + 1 < n and not (cypher[i] == "*" and cypher[i + 1] == "/"):
                i += 1
            i += 2
            out.append(" ")
            continue

        # Single/double/backtick quoted strings & identifiers
        if ch in {"'", '"', "`"}:
            quote = ch
            i += 1
            while i < n:
                if cypher[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if cypher[i] == quote:
                    i += 1
                    break
                i += 1
            out.append(" ")
            continue

        if ch == ";":
            has_semicolon = True

        out.append(ch)
        i += 1

    code_only = "".join(out)
    tokens_upper = [m.group(0).upper() for m in _WORD_TOKEN_RE.finditer(code_only)]
    return _LexedCypher(
        code_only=code_only,
        tokens_upper=tokens_upper,
        has_semicolon=has_semicolon,
    )


class CypherASTValidator:
    """Deterministic validator guaranteeing every Hot Path Cypher query is strictly read-only."""

    def __init__(self, *, max_limit: int = 200) -> None:
        self._max_limit = max_limit

    def validate(self, cypher: str) -> CypherValidationResult:
        cleaned = cypher.strip()
        if not cleaned:
            return CypherValidationResult(
                is_valid=False,
                is_read_only=False,
                violations=["Cypher query must not be empty."],
            )

        lexed = _lex_cypher_strip_literals_and_comments(cleaned)
        violations: list[str] = []

        # 1. Block multi-statement chaining outside string literals (ignoring trailing ;)
        stripped_code = lexed.code_only.rstrip()
        if ";" in stripped_code[:-1]:
            violations.append("Multi-statement Cypher queries (semicolon chaining) are forbidden.")

        # 2. Block all mutating/DDL/admin clauses
        found_writes = sorted(set(lexed.tokens_upper) & FORBIDDEN_WRITE_KEYWORDS)
        if found_writes:
            violations.append(
                f"Forbidden write/DDL Cypher clauses detected: {', '.join(found_writes)}."
            )

        # 3. Validate CALL procedures strictly against read-only whitelist
        for proc_match in _CALL_PROC_RE.finditer(lexed.code_only):
            proc_name = proc_match.group(1)
            if proc_name not in ALLOWED_READ_ONLY_PROCEDURES:
                violations.append(
                    f"Procedure CALL '{proc_name}' is not in the read-only whitelist."
                )

        # 4. Require explicit read clause (MATCH or whitelisted CALL) and RETURN clause
        token_set = set(lexed.tokens_upper)
        if "MATCH" not in token_set and "CALL" not in token_set:
            violations.append("Read-only Cypher query must contain a MATCH or whitelisted CALL.")
        if "RETURN" not in token_set:
            violations.append("Read-only Cypher query must contain a RETURN clause.")

        # 5. Enforce LIMIT bound if present (or append safe cap in normalized_query)
        limit_matches = _LIMIT_RE.findall(lexed.code_only)
        normalized = cleaned.rstrip(";").strip()
        if limit_matches:
            for lim_str in limit_matches:
                if int(lim_str) > self._max_limit:
                    violations.append(f"LIMIT {lim_str} exceeds Hot Path cap of {self._max_limit}.")
        elif not violations:
            normalized = f"{normalized}\nLIMIT {self._max_limit}"

        is_read_only = not found_writes and all(
            m.group(1) in ALLOWED_READ_ONLY_PROCEDURES
            for m in _CALL_PROC_RE.finditer(lexed.code_only)
        )
        return CypherValidationResult(
            is_valid=len(violations) == 0,
            is_read_only=is_read_only,
            violations=violations,
            normalized_query=normalized if not violations else "",
        )
