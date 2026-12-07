# Data

`demo_dataset.jsonl` contains 18 short hand-written contracts (VUR/PRI/IRR/BENIGN) with gold line
numbers. It exists only to smoke-test the pipeline. It is **not** the thesis dataset and numbers
from it mean nothing.

To rebuild a real dataset (the thesis used 449 snippets from GitHub, Etherscan, the SWC Registry and
SmartBugs), see `scripts/build_dataset.py`.

Format (JSONL, one per line):

```json
{"id": "s0001", "label": "VUR", "code": "pragma solidity ...", "lines": [6, 8], "source": "smartbugs/reentrancy/x.sol"}
```

`lines` is optional and only used for the line-overlap metric.
