"""Entity normalization and keyed pseudonymization.

Person and organization names extracted from filings are replaced by keyed HMAC
pseudonyms. The key (``FORM990_ENTITY_SALT``) is a private, study-specific secret: the
same name maps to the same ID inside one study, but IDs cannot be joined across studies
or reversed by dictionary attack without the secret.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import re
import unicodedata

#: Public, *insecure* salt used only for demos and fixtures (opt-in via ``--allow-demo-salt``).
DEMO_SALT = "form990-xai-public-demo-salt-not-for-research"
MIN_SALT_LENGTH = 12
SALT_ENV_VAR = "FORM990_ENTITY_SALT"


def normalize_entity_name(name: str | None) -> str:
    """Lower-case, accent-fold, and strip punctuation: ``"  ACME, Inc. "`` -> ``"acme inc"``."""
    if not name:
        return ""
    text = unicodedata.normalize("NFKD", str(name))
    text = "".join(character for character in text if not unicodedata.combining(character))
    text = text.lower().replace("&", " and ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def hashed_entity_id(name: str | None, kind: str, salt: str | None) -> str:
    """Return a stable keyed pseudonym such as ``person:3fa1...``.

    Raises ``ValueError`` when the salt is missing or shorter than ``MIN_SALT_LENGTH``.
    """
    if salt is None or len(salt) < MIN_SALT_LENGTH:
        raise ValueError(
            f"entity salt must be at least {MIN_SALT_LENGTH} characters; set {SALT_ENV_VAR} "
            "to a private study-specific secret"
        )
    normalized = normalize_entity_name(name)
    if not normalized:
        raise ValueError("cannot pseudonymize an empty entity name")
    kind_key = re.sub(r"[^a-z_]", "", kind.lower()) or "entity"
    digest = hmac.new(salt.encode("utf-8"), f"{kind_key}|{normalized}".encode(), hashlib.sha256)
    return f"{kind_key}:{digest.hexdigest()[:24]}"


def resolve_entity_salt(explicit: str | None = None, *, allow_demo_salt: bool = False) -> str:
    """Pick the pseudonymization key: explicit value, then environment, then (opt-in) demo salt."""
    salt = explicit or os.environ.get(SALT_ENV_VAR)
    if salt:
        if len(salt) < MIN_SALT_LENGTH:
            raise ValueError(f"{SALT_ENV_VAR} must be at least {MIN_SALT_LENGTH} characters")
        return salt
    if allow_demo_salt:
        return DEMO_SALT
    raise ValueError(
        f"no entity salt configured: export {SALT_ENV_VAR}=<long random secret> "
        "or pass --allow-demo-salt for throwaway demos"
    )


def name_fingerprint(name: str | None) -> str:
    """Unkeyed short hash used only for de-duplication diagnostics, never for linkage."""
    normalized = normalize_entity_name(name)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16] if normalized else ""
