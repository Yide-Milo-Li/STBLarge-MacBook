"""Which changed indexer selections compare_reference.py puts down to rounding. NumPy only."""
import numpy as np

import compare_reference


def words(values):
    return compare_reference.words(np.asarray(values, np.float32))


def change(scores, reference_groups, host_groups):
    """The selection change of one QSA layer at one position, for the host's score of every group
    of four tokens and the groups each side kept."""
    def tokens(groups):
        return np.array([t for g in sorted(groups) for t in range(4 * g, 4 * g + 4)], np.int32)

    reference = {"positions": np.array([0]), "streams": np.ones((1, 1, 1, 4), np.float32), "logits": np.array([[2.0, 1.0]], np.float32),
                 "router_logits": np.array([[[3.0, 2.0, 1.0]]], np.float32), "routes": np.array([[[0, 1]]]),
                 "selected_indices": tokens(reference_groups)[None, None]}
    host = {(0, 0, "router_logits"): words([3.0, 2.0, 1.0]), (0, 0, "routes"): np.array([0, 1], np.int32), (0, 0, "stream"): words(np.ones(4)),
            (0, 0, "qsa_tokens"): tokens(host_groups), (0, 0, "qsa_scores"): np.array(scores, np.float32), (0, 1, "logits"): words([2.0, 1.0])}
    report = compare_reference.compare_run(reference, host, [0])
    assert len(report["changes"]) == 1 and report["unexplained"] == (not report["changes"][0]["explained"])
    return report["changes"][0]


def main():
    # Groups 0 and 1 tie at the cut below group 2.
    assert change([5.0, 5.0, 9.0, 0.1], {0, 2}, {1, 2})["explained"]
    assert change([5.0, 5.001, 9.0, 0.1], {0, 2}, {1, 2})["explained"]
    assert not change([5.0, 5.1, 9.0, 0.1], {0, 2}, {1, 2})["explained"]
    # A host that kept the lowest groups made a mistake, however far below the others they score.
    assert not change([0.01, 0.02, 8.0, 9.0], {2, 3}, {0, 1})["explained"]
    # A near tie (groups 1 and 2) does not excuse the exchange of group 3 for group 0.
    assert not change([9.0, 5.001, 5.0, 0.1], {2, 3}, {0, 1})["explained"]
    print("PASS selection changes within and beyond rounding")


if __name__ == "__main__":
    main()
