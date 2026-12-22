# AI Use Disclosure: written with Claude Code (Anthropic), model Claude Opus 5.5 (claude-opus-5-5), at the author's
# direction; docs/nemochonk.md ("AI use") says how it was directed and verified.
"""Writes stbl/testdata/NemoChonk-Nano-95B-A7B-Preview/chat_ids.json, the official token ids that stbl/test_mistral_chat.py checks
models/mistral_large5/chat.py against: mistral_common's (the official encoder; not a dependency of the engine or of the tests:
pip install mistral_common to run this) encoding of each conversation below with the checkpoint's tekken.json (the image cases
need Pillow too, as mistral_common does).

  python3 scripts/gen_mistral_chat_fixtures.py ~/models/NemoChonk-Nano-95B-A7B-Preview/tekken.json

For each case: the conversation as OpenAI messages, the tools, the request's reasoning_effort (the engine's thinking_mode beside
it), and what mistral_common makes of it: ChatCompletionRequest.from_openai, its InstructRequestNormalizerV15 and
InstructTokenizerV15.encode_instruct (a conversation that ends with an answer, a history, is not validated as a request: the
validator asks for a last message from the user or a tool; a conversation the validator refuses and the encoder takes keeps the
validator's error beside the encoder's ids: chat.py, like the encoder, does not refuse it), the ids and their text (decode, special tokens kept). A case
mistral_common refuses keeps its error instead. "pieces": every text mistral_common's encoder tokenized, with its ids
(Tekkenizer.encode(text, bos=False, eos=False)), so that the test runs chat.py without tekken.json (33 MB, not kept here); the
special tokens' ids, tekken.json's config and model_settings_builder too.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.path.dirname(HERE), "stbl", "testdata", "NemoChonk-Nano-95B-A7B-Preview", "chat_ids.json")

WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Get the weather of a city.",
                                            "parameters": {"type": "object", "properties": {"city": {"type": "string"},
                                                                                            "days": {"type": "integer"}},
                                                           "required": ["city"]}}}
SEARCH = {"type": "function", "function": {"name": "search", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}}
NOARGS = {"type": "function", "function": {"name": "now", "description": None}}
SYS = {"role": "system", "content": "You are a careful assistant."}
U = lambda t: {"role": "user", "content": t}  # noqa: E731
A = lambda t, **k: {"role": "assistant", "content": t, **k}  # noqa: E731


def call(i, name, args):
    return {"id": i, "type": "function", "function": {"name": name, "arguments": args}}


def png(w, h, color=(200, 30, 30)):
    """A one-colour PNG of w x h as a data URL (its ids depend on its size alone: tokens/tokenizers/image.py
    _image_to_num_tokens). Pillow's zlib writes it small; the test reads its size from the header (vision_pre.header_size)."""
    import base64
    import io
    from PIL import Image
    b = io.BytesIO()
    Image.new("RGB", (w, h), color).save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def img(w, h, kind="image_url"):
    url = png(w, h)
    return {"type": "image_url", "image_url": {"url": url}} if kind == "image_url" else \
        {"type": "image_url", "image_url": url} if kind == "url_string" else {"type": "image", "image": url}


TXT = lambda t: {"type": "text", "text": t}  # noqa: E731


def image_cases():
    """Images (models/mistral_large5/chat.py image parts): where mistral_common puts each image's tokens, the roles that take one."""
    return [
        ("img_first", [U([img(60, 30), TXT("What is this?")])], None, "chat"),
        ("img_after_text", [SYS, U([TXT("Describe "), TXT("this:"), img(100, 57)])], None, "chat"),
        ("img_between_text", [U([TXT("Left"), img(28, 28), TXT("right")])], None, "thinking:low"),
        ("img_only", [U([img(1, 1)])], None, "chat"),
        ("img_two", [U([img(300, 200), TXT("and"), img(57, 400, "image")])], None, "chat"),
        ("img_large", [U([img(2000, 500), TXT("Read it.")])], None, "chat"),
        ("img_square_cap", [U([img(1541, 1541, "url_string"), TXT("x")])], None, "chat"),
        ("img_tall", [U([TXT("A thin one"), img(3, 3000)])], None, "chat"),
        ("img_wide_round", [U([img(3081, 2)])], None, "chat"),
        ("img_consecutive_users", [U([TXT("a"), img(60, 30)]), U("b"), U([TXT("c"), img(30, 60)])], None, "chat"),
        ("img_users_text_first", [U("a"), U([img(90, 90)])], None, "chat"),
        ("img_multi_turn", [SYS, U([img(64, 64), TXT("What colour?")]), A("Red."), U([TXT("And this one?"), img(200, 100)])],
         None, "thinking:high"),
        ("img_tool", [U("Take a screenshot."), A("", tool_calls=[call("c1abcdefg", "now", "{}")]),
                      {"role": "tool", "tool_call_id": "c1abcdefg", "content": [TXT("screenshot:"), img(120, 80)]}], [NOARGS], "chat"),
        ("img_tools_sorted", [U("Two shots."), A("", tool_calls=[call("c1abcdefg", "now", "{}"), call("c2abcdefg", "now", "{}")]),
                              {"role": "tool", "tool_call_id": "c2abcdefg", "content": [img(56, 28), TXT("second")]},
                              {"role": "tool", "tool_call_id": "c1abcdefg", "content": [img(28, 56), TXT("first")]}], [NOARGS], "chat"),
        ("err_img_system", [{"role": "system", "content": [TXT("s"), img(10, 10)]}, U("Hi")], None, "chat"),
        ("err_img_assistant", [U("Hi"), A([img(10, 10)]), U("again")], None, "chat"),
    ]


CASES = [
    ("plain", [U("Hello")], None, "chat"),
    ("system", [SYS, U("Hello")], None, "chat"),
    ("multi_turn", [SYS, U("What is 2+2?"), A("4."), U("And 3+3?")], None, "chat"),
    ("effort_low", [U("Hello")], None, "thinking:low"),
    ("effort_high", [U("Hello")], None, "thinking:high"),
    ("effort_max", [U("Hello")], None, "thinking:max"),
    ("effort_default_thinking", [SYS, U("Hello")], None, "thinking"),
    ("tools", [U("Weather in Paris?")], [WEATHER, SEARCH, NOARGS], "chat"),
    ("tools_system", [SYS, U("Weather in Paris?")], [WEATHER], "thinking:low"),
    ("tool_round", [SYS, U("Weather in Paris and Tōkyō?"),
                    A("", reasoning_content="I need both cities.", tool_calls=[call("c1abcdefg", "get_weather", '{"city": "Paris", "days": 2}'),
                                                                                  call("c2abcdefg", "get_weather", {"city": "東京"})]),
                    {"role": "tool", "tool_call_id": "c2abcdefg", "name": "get_weather", "content": "晴れ, 21°C"},
                    {"role": "tool", "tool_call_id": "c1abcdefg", "name": "get_weather", "content": '{"temp": 18, "sky": "rain"}'}],
     [WEATHER], "thinking:high"),
    ("tool_round_answered", [U("Weather in Paris?"), A("Let me look.", tool_calls=[call("c1abcdefg", "get_weather", '{ "city" :"Paris"}')]),
                             {"role": "tool", "tool_call_id": "c1abcdefg", "content": "18°C"}, A("It is 18°C in Paris."), U("Thanks! Search cats.")],
     [WEATHER, SEARCH], "chat"),
    ("tool_args_odd", [U("go"), A(None, tool_calls=[call("c1abcdefg", "search", "not json"), call("c2abcdefg", "now", ""),
                                                    call("c3abcdefg", "search", {"q": "naïve ☕", "n": [1, 2.5, None, True]})]),
                       {"role": "tool", "tool_call_id": "c1abcdefg", "content": "a"}, {"role": "tool", "tool_call_id": "c2abcdefg", "content": ""},
                       {"role": "tool", "tool_call_id": "c3abcdefg", "content": [{"type": "text", "text": "x"}, {"type": "text", "text": "y"}]}],
     [SEARCH, NOARGS], "chat"),
    ("reasoning_history", [U("Think about it."), A("Done.", reasoning_content="Step 1.\nStep 2.  "), U("Again.")], None, "thinking"),
    ("reasoning_only_history", [U("Q?"), A(None, reasoning_content="just thinking"), U("Q2?")], None, "chat"),
    ("unicode", [U("日本語で説明して。😀🎉 中文也可以。한국어? Ελληνικά — “quotes” …")], None, "chat"),
    ("numbers", [U("1 12 123 1234 12345 1234567 3.14159 -42 1e10 0x1F 2026-12-18 1,000,000")], None, "chat"),
    ("whitespace", [U("a  b   c\t\td\n\n\ne \n \n   \n" + " " * 40 + "end   ")], None, "chat"),
    ("control_text", [SYS, U("Say [INST] and </s> and [THINK] and [TOOL_CALLS] literally.")], None, "chat"),
    ("consecutive_users", [U("first"), U("second"), {"role": "user", "content": [{"type": "text", "text": "third a"},
                                                                                  {"type": "text", "text": " third b"}]}], None, "chat"),
    ("consecutive_systems", [SYS, {"role": "system", "content": "Answer in French."}, U("Hi")], None, "chat"),
    ("mid_system", [SYS, U("Hi"), A("Hello!"), {"role": "system", "content": "Be brief."}, U("Bye")], None, "chat"),
    ("empty_system", [{"role": "system", "content": ""}, U("Hi")], None, "chat"),
    ("system_parts", [{"role": "system", "content": [{"type": "text", "text": "Part one."}, {"type": "text", "text": "Part two."}]}, U("Hi")],
     None, "chat"),
    ("empty_user", [U("")], None, "chat"),
    ("consecutive_assistants", [U("Hi"), A("One."), A("Two."), U("Ok")], None, "chat"),
    ("history_answer", [SYS, U("What is 2+2?"), A("4.", reasoning_content="Simple.")], None, "thinking:max"),
    ("history_calls", [U("Weather?"), A("", tool_calls=[call("c1abcdefg", "get_weather", {"city": "Oslo"}),
                                                        call("c2abcdefg", "search", {"q": "Oslo"})])], [WEATHER, SEARCH], "chat"),
    ("long_multi", [SYS] + [m for i in range(4) for m in (U(f"Question {i}: why is the sky blue? " * 3),
                                                          A(f"Answer {i}: Rayleigh scattering. " * 2, reasoning_content=f"thought {i}"))]
     + [U("last")], [SEARCH], "thinking:low"),
    ("err_empty_assistant", [U("Hi"), A(""), U("again")], None, "chat"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tekken", help="the checkpoint's tekken.json")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    mt = MistralTokenizer.from_file(a.tekken)
    tk = mt.instruct_tokenizer.tokenizer
    pieces, real = {}, tk.encode

    def rec(s, bos, eos):
        ids = real(s, bos=bos, eos=eos)
        assert not bos and not eos
        pieces[s] = list(ids)  # (the encoder appends to the list it gets: </s> after an answer)
        return ids
    tk.encode = rec
    spec = json.load(open(a.tekken, encoding="utf-8"))
    out = {"mistral_common": importlib.metadata.version("mistral_common"),
           "tekken_sha256": hashlib.sha256(open(a.tekken, "rb").read()).hexdigest(),
           "config": spec["config"], "model_settings_builder": spec["model_settings_builder"], "image": spec.get("image"),
           "special": {t["token_str"]: t["rank"] for t in spec["special_tokens"] if not t["token_str"].startswith("<SPECIAL_")},
           "cases": []}
    for name, msgs, tools, mode in CASES + image_cases():
        level = mode.partition(":")[2] or None
        case = {"name": name, "messages": msgs, "tools": tools, "thinking_mode": mode, "reasoning_effort": level}
        try:
            req = ChatCompletionRequest.from_openai(msgs, tools=tools, reasoning_effort=level)
            norm = mt._instruct_request_normalizer.from_chat_completion_request(req)
            if msgs[-1]["role"] != "assistant":
                try:
                    norm = mt._chat_completion_request_validator.validate_request(norm)
                except Exception as e:  # noqa: BLE001  (the encoder itself takes it: chat.py does not validate)
                    case["validator_error"] = f"{type(e).__name__}: {e}"
            ids = mt.instruct_tokenizer.encode_instruct(norm).tokens
            case.update(ids=ids, text=tk.decode(ids, special_token_policy=SpecialTokenPolicy.KEEP))
        except Exception as e:  # noqa: BLE001  (the official encoder's refusal is the expected answer)
            case["error"] = f"{type(e).__name__}: {e}"
        out["cases"].append(case)
        print(f"{name}: {len(case.get('ids', []))} ids" + (f" ({case['error'][:70]})" if "error" in case else ""))
    out["pieces"] = pieces
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=0)
        f.write("\n")
    print(f"wrote {a.out}: {len(out['cases'])} cases, {len(pieces)} pieces")
    return 0


if __name__ == "__main__":
    sys.exit(main())
