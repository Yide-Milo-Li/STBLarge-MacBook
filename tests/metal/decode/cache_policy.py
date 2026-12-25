"""Automatic cache settings for production Qwen4 captures on the 48 GiB M5 Pro."""

CURRENT_POLICY = 3
OTHER_SLOTS = 5120  # every other device, at any context
PROFILE_POLICIES = {"stbl-metal-prefill-1": 1, "stbl-metal-prefill-2": 2, "stbl-metal-prefill-3": 3,
                    "stbl-metal-prefill-4": 3}
HYBRID_POLICIES = {"stbl-metal-prefill-hybrid-abba-1": 2, "stbl-metal-prefill-hybrid-abba-2": 3}


def m5_pro_48g(host):
    return host["chip"] == "Apple M5 Pro" and host["memory_bytes"] == 48 << 30


def m5_defaults(context, policy=CURRENT_POLICY):
    """Return (slots, parallel_crc) for a zero-slot open. The caller must verify the argument separately."""
    if type(context) is not int or context <= 0 or type(policy) is not int or policy not in (1, 2, 3):
        raise ValueError("invalid context or M5 Pro cache policy")
    if context <= 16384:
        return (5120, 1) if policy == 1 else (4608, 0)
    return (3840, 0) if policy == 3 else (4096, 0)
