"""One BF16 projection request per prefill experiment, fixed before the model opens."""
import os

VARIABLE = "STBL_METAL_BF16_TILES"
FIELD = "bf16_tiles_requested"


def add_option(parser):
    from prefill_arms import Once

    parser.add_argument("--bf16-tiles", choices=("0", "1", "auto"), action=Once,
                        help=f"pin BF16 tiles for every open (default: {VARIABLE} or auto)")


def resolve(parser, args):
    value = vars(args).pop("bf16_tiles")
    if value is None:
        value = os.environ.get(VARIABLE)
        if value not in (None, "", "0", "1"):
            parser.error(f"{VARIABLE} must be 0, 1 or unset")
    args.bf16_tiles_requested = value == "1" if value in ("0", "1") else None


def parse_args(parser):
    add_option(parser)
    args = parser.parse_args()
    resolve(parser, args)
    return args


def fields(record):
    # A missing field denotes an archive that did not observe the switch.
    # Only a recorded null means the worker left the choice to the decoder.
    if FIELD not in record:
        return {}
    value = record[FIELD]
    if value is not None and type(value) is not bool:
        raise ValueError(f"invalid {FIELD}")
    return {FIELD: value}


def match(reference, observed):
    if fields(reference) != fields(observed):
        raise ValueError("different or missing BF16 tile requests")


def option(record):
    value = record[FIELD]
    return "auto" if value is None else str(int(value))


def label(record):
    return "BF16 tiles requested " + option(record) if fields(record) else "BF16 tiles unrecorded"


def settings(record):
    value = fields(record).get(FIELD)
    return {} if value is None else {VARIABLE: option(record)}


def observed():
    value = os.environ.get(VARIABLE)
    if value not in (None, "0", "1"):
        raise ValueError(f"invalid {VARIABLE} before open")
    return {FIELD: None if value is None else value == "1"}


def observe(record):
    request = observed()
    match(record, request)
    return request


def check_library(record, library):
    # A string in the binary can rule out a stale build, but cannot prove dispatch.
    if settings(record) and VARIABLE.encode() not in library.read_bytes():
        raise ValueError(f"library does not recognize {VARIABLE}")
