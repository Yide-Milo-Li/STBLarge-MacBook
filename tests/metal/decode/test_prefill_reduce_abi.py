"""Check the optional reduction library at open and across prefill calls on a converted fixture."""

import argparse
import ctypes as ct
import os
from pathlib import Path
from unittest.mock import patch

from check_forward import bind
from test_layer_prefill import check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--capacity", type=int, default=80)
    args = parser.parse_args()
    lib = bind(args.lib)
    ids = [int(i) for i in (args.ckpt / "ids.txt").read_text().split()]
    prompt = [ids[i % len(ids)] for i in range(17)]
    flag = "STBL_METAL_PREFILL_FUSED_REDUCE"

    def open_model():
        error = ct.create_string_buffer(2048)
        model = lib.stbl_open(os.fsencode(args.ckpt), 64, args.capacity, error, len(error))
        if not model:
            raise ValueError(error.value.decode(errors="replace"))
        return model

    with patch.dict(os.environ, STBL_DSPARK="0", STBL_METAL_LAYER_PREFILL="1", STBL_METAL_LAYER_PREFILL_BYTES="",
                    STBL_DUMP="", STBL_DUMP_ROUTES="", STBL_METAL_PREFILL_FUSED_REDUCE="01"):
        model = open_model()
        try:
            tokens = (ct.c_int * len(prompt))(*prompt)
            if lib.stbl_step_n(model, tokens, 5, None, (ct.c_int * 5)()) < 0:
                raise ValueError(lib.stbl_error(model))
            os.environ[flag] = "1"
            if lib.stbl_prefill(model, tokens, len(prompt), None) >= 0 or flag.encode() not in lib.stbl_error(model):
                raise ValueError("late activation did not request a reopen")
            if lib.stbl_pos(model) != 5 or lib.stbl_rollback(model, 3) < 0 or lib.stbl_pos(model) != 3:
                raise ValueError("late activation committed a pending verification block")
            print("PASS late activation preserved rollback", flush=True)
        finally:
            lib.stbl_close(model)

        for draft in (False, True):
            os.environ["STBL_DSPARK"] = os.environ["STBL_METAL_PREFILL_PIPELINE"] = str(int(draft))
            model = open_model()
            try:
                check(lib, model, prompt, draft, "", guards=False, batch_swiglu=True)
            finally:
                lib.stbl_close(model)


if __name__ == "__main__":
    main()
