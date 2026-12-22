# Metal suite · Check 2

Revision `84d7c7b477d826071810c736f8293ec1690aa0b2` · Qwen4-35B-A3B · `stbl/libstbl-metal.dylib`
Host Mac17,13 · Apple M5 Pro · OS 27.3 · kernel 27.3.0 · page size 16384 bytes

Settings `STBL_BACKEND=metal`, `SUITE_NOSPEC=1`.

Each row starts a new process. The suite times decode after the first token of each turn.

All token ID files match byte for byte.
No timing flags.

Drafts off mean 22.474 tok/s, maximum spread 0.49%.

~~~text
suite: c-hashtable decode 21.638 tok/s over 511 tokens; prefill 60 tokens 3s (18.07 tok/s)
suite: en-story decode 23.245 tok/s over 511 tokens; prefill 53 tokens 3s (17.7 tok/s)
suite: en-story decode 23.36 tok/s over 511 tokens; prefill 53 tokens 3s (17.85 tok/s)
suite: c-hashtable decode 21.654 tok/s over 511 tokens; prefill 60 tokens 3s (18.11 tok/s)
~~~

| Round | Sample | Drafts | Generated | Decode tok/s | Peak swap MiB | Timing flags |
|---|---|---|---:|---:|---:|---|
| 1 | c-hashtable | off | 512 | 21.638 | 868.81 | — |
| 1 | en-story | off | 512 | 23.245 | 868.81 | — |
| 2 | en-story | off | 512 | 23.36 | 868.81 | — |
| 2 | c-hashtable | off | 512 | 21.654 | 868.81 | — |
