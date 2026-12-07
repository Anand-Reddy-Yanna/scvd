"""Label set used throughout the project (matches the thesis classes)."""

LABELS = ["BENIGN", "PRI", "VUR", "IRR"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}

DESCRIPTIONS = {
    "BENIGN": "No vulnerability of the three target types.",
    "PRI": "Access control / privilege issue: missing onlyOwner-style checks, tx.origin auth, "
           "unprotected selfdestruct, initializer or owner setters anyone can call.",
    "VUR": "Re-entrancy: an external call (call/send/transfer to untrusted address) happens "
           "before the contract updates its own state, so the callee can re-enter.",
    "IRR": "Integer overflow/underflow: unchecked arithmetic on uint/int (Solidity <0.8 without "
           "SafeMath, or inside an `unchecked` block) that can wrap around.",
}

# The thesis slides used "No, Benign" / "Yes, PRI" etc. Accept those spellings too.
_ALIASES = {
    "no": "BENIGN", "no, benign": "BENIGN", "benign": "BENIGN", "safe": "BENIGN", "none": "BENIGN",
    "yes, pri": "PRI", "pri": "PRI", "access control": "PRI", "access_control": "PRI",
    "yes, vur": "VUR", "vur": "VUR", "reentrancy": "VUR", "re-entrancy": "VUR",
    "yes, irr": "IRR", "irr": "IRR", "integer overflow": "IRR", "overflow": "IRR",
    "arithmetic": "IRR", "integer_overflow": "IRR",
}


def normalize_label(raw: str) -> str:
    key = str(raw).strip().lower()
    if key in _ALIASES:
        return _ALIASES[key]
    up = str(raw).strip().upper()
    if up in LABEL2ID:
        return up
    raise ValueError(f"Unknown label: {raw!r}. Expected one of {LABELS}")
