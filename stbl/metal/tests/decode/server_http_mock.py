"""A small Qwen4 tokenizer and a CPU stand-in for the Metal library only."""
import ctypes
import json
import os
import string
import sys
import time
from unittest.mock import patch
import zlib

from test_server_entry import ServerLibrary
from test_suite_entry import API, EOS, VOCAB, exported


def checkpoint(root):
    from tokenizers import Tokenizer, decoders, models

    # A character per ordinary token keeps streamed replies reversible when
    # the real chat encoder tokenizes a history segment by segment.
    controls = ["<|im_start|>", "<think>", "</think>", "<|im_end|>"]
    chars = string.ascii_letters + string.digits + " \n" + string.punctuation
    vocab = {s: i for i, s in enumerate((controls + list(chars))[:VOCAB])}
    assert vocab["<|im_end|>"] == EOS
    tok = Tokenizer(models.BPE(vocab, []))
    tok.add_special_tokens(controls)
    tok.decoder = decoders.Fuse()
    (root / "tokenizer-compat").mkdir(parents=True)
    tok.save(str(root / "tokenizer-compat" / "tokenizer.json"))
    config = dict(model_type="qwen4_moe", vision_config={}, image_token_id=1)
    (root / "config.json").write_text(json.dumps(config))
    (root / "generation_config.json").write_text(json.dumps(dict(eos_token_id=EOS)))
    (root / "preprocessor_config.json").write_text("{}")


UNSAVABLE = "@"  # a sequence that generated and fed this letter cannot be saved
SAVE_ERROR = "MTP acquire: the mock's read failed"


class Library(ServerLibrary):
    def __init__(self):
        super().__init__(exported())
        self.keys.clear()
        self.draft = os.environ["STBL_DSPARK"] == "1"
        self.failed = False
        self.unsavable = 4 + (string.ascii_letters + string.digits + " \n" + string.punctuation).index(UNSAVABLE)

    def prediction(self, token):
        # Different histories of the same length must affect the next token.
        return 4 + zlib.crc32(bytes([*self.fed, token])) % 50

    def do_metal_kv_stats(self, *args):
        # This stand-in exercises the server's file transfers only.
        raise AssertionError("the HTTP stand-in cannot measure decoder KV reads")

    def feed(self, token):
        if not self.keys:
            self.keys.extend([5, (2 << 32) | 7])
        nxt = self.prediction(token)
        self.fed.append(token)
        return nxt

    # As in the Metal decoder, a save flushes the MTP layer first. A failed flush
    # leaves an engine that takes only a reset or a load and has no state size.
    def do_state_save(self, m, dst, size):
        if self.failed or self.unsavable in self.fed:
            self.err, self.failed = SAVE_ERROR, True
            return -1
        return super().do_state_save(m, dst, size)

    def do_state_size(self, m):
        return 0 if self.failed else super().do_state_size(m)

    def do_reset(self, m):
        self.failed = False
        super().do_reset(m)

    def do_state_load(self, m, src, length):
        self.failed = False
        return super().do_state_load(m, src, length)

    def forward(self, *args):
        if self.failed:
            self.err = "the decoder failed on an earlier token and takes no more"
            return -1
        return super().forward(*args)

    def do_draft_lazy(self, m):
        return self.draft

    def do_draft_auto(self, m, token, ids, conf, a, s, draft_s):
        # One greedy match and one guaranteed miss exercise partial rollback.
        assert self.draft
        ids[0], ids[1] = self.prediction(token), 70
        return 2

    def do_step_n(self, *args):
        time.sleep(0.005)  # give the loopback client time to disconnect mid-decode
        return super().do_step_n(*args)

    def do_rollback_path(self, m, keep, leaf, k, miss):
        assert not leaf and 1 <= keep <= self.last
        del self.fed[len(self.fed) - self.last + keep:]
        return 0

    def do_close(self, m):
        super().do_close(m)
        print("mock stbl_close", file=sys.stderr, flush=True)


def install():
    lib, load = Library(), ctypes.CDLL
    return patch.object(ctypes, "CDLL", lambda path, *a, **kw: lib if path == API else load(path, *a, **kw))
