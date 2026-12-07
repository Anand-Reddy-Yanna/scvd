"""Few-shot prompt for the LLM API baseline."""

from __future__ import annotations

import json

from .data import number_lines
from .labels import DESCRIPTIONS, LABELS

SYSTEM_PROMPT = f"""You are a smart contract security auditor. You classify Solidity code into exactly one
primary class and report the lines involved.

Classes:
{chr(10).join(f"- {k}: {v}" for k, v in DESCRIPTIONS.items())}

Rules:
- The code is shown with line numbers as "  12| ...". Cite those numbers in "lines".
- Choose the single most severe class as "label". If several issues exist, list each in "findings".
- If nothing matches PRI, VUR or IRR, label is BENIGN and findings is an empty list.
- Solidity >=0.8.0 reverts on overflow by default; only flag IRR there for `unchecked` blocks.
- A state update before the external call (checks-effects-interactions) is NOT re-entrancy.
- Respond with ONLY a JSON object, no prose, matching:
{{"label": one of {LABELS}, "confidence": number 0-1,
  "findings": [{{"type": one of {LABELS[1:]}, "lines": [int], "explanation": string}}]}}"""

# Short, hand-written examples (one per class). Kept out of the evaluation data.
FEW_SHOT = [
    (
        """pragma solidity ^0.7.0;
contract Bank {
    mapping(address => uint) public balances;
    function withdraw() public {
        uint amount = balances[msg.sender];
        (bool ok, ) = msg.sender.call{value: amount}("");
        require(ok);
        balances[msg.sender] = 0;
    }
}""",
        {"label": "VUR", "confidence": 0.95, "findings": [{"type": "VUR", "lines": [6, 8],
         "explanation": "Ether is sent on line 6 before the balance is zeroed on line 8, so a malicious "
                        "receiver can re-enter withdraw() and drain funds."}]},
    ),
    (
        """pragma solidity ^0.8.0;
contract Wallet {
    address public owner;
    constructor() { owner = msg.sender; }
    function setOwner(address newOwner) public {
        owner = newOwner;
    }
}""",
        {"label": "PRI", "confidence": 0.93, "findings": [{"type": "PRI", "lines": [5, 6],
         "explanation": "setOwner has no access check, so any caller can take ownership."}]},
    ),
    (
        """pragma solidity ^0.4.24;
contract Token {
    mapping(address => uint256) public balanceOf;
    function transfer(address to, uint256 value) public {
        balanceOf[msg.sender] -= value;
        balanceOf[to] += value;
    }
}""",
        {"label": "IRR", "confidence": 0.9, "findings": [{"type": "IRR", "lines": [5, 6],
         "explanation": "No balance check or SafeMath on Solidity 0.4: line 5 underflows when value "
                        "exceeds the sender's balance, minting a huge balance."}]},
    ),
    (
        """pragma solidity ^0.8.0;
contract Vault {
    mapping(address => uint) public balances;
    function withdraw() external {
        uint amount = balances[msg.sender];
        balances[msg.sender] = 0;
        (bool ok, ) = msg.sender.call{value: amount}("");
        require(ok, "send failed");
    }
}""",
        {"label": "BENIGN", "confidence": 0.85, "findings": []},
    ),
]


def build_messages(code: str) -> list[dict]:
    """Chat messages in the generic {role, content} format (works for Claude and OpenAI)."""
    msgs: list[dict] = []
    for ex_code, ex_out in FEW_SHOT:
        msgs.append({"role": "user", "content": f"Classify this contract:\n\n{number_lines(ex_code)}"})
        msgs.append({"role": "assistant", "content": json.dumps(ex_out)})
    msgs.append({"role": "user", "content": f"Classify this contract:\n\n{number_lines(code)}"})
    return msgs
