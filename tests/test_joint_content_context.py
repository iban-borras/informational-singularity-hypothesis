import copy
import json
from pathlib import Path

import pytest

from v2.predictive_growth import joint_content_context as producer
from v2.predictive_growth import joint_content_context_validation as checker


VOCABULARY = Path(__file__).resolve().parents[1] / "results/hsi_v2/path_rule_extension/B22_B23_B24_two_new_paths_20261106/vocabulary.json"


@pytest.mark.parametrize("word,expected", [
    ("(0)", "0"), ("(111)", "1"), ("(10)", "0"),
    ("((10)1)", "(01)"), ("(0(1)(0)1)", "(0101)"),
    ("((0))", "(0)"),
])
def test_independent_simultaneous_semantics(word, expected):
    assert producer.prune(word) == checker.prune(word) == expected


@pytest.mark.parametrize("word", ["()", "(0", "0)", "(x)"])
def test_invalid_finite_domain(word):
    with pytest.raises(ValueError):
        checker.parse(word)


def test_full_declared_synthetic_domain_and_tampering():
    vocabulary = json.loads(VOCABULARY.read_text(encoding="utf-8"))
    result = producer.build(vocabulary)
    receipt = checker.validate(vocabulary, result)
    assert receipt["exact_joint_images"] == 70
    changes = [
        lambda r: r["fixtures"].pop(),
        lambda r: r["links"][0].update(matching_inner_indices=[0]),
        lambda r: r["fixtures"][0]["cases"][0].update(marked_start=0),
        lambda r: r["fixtures"][0]["cases"].__setitem__(2, dict(r["fixtures"][0]["cases"][0], kind="exterior_mutation")),
        lambda r: r.update(historical_sources_parsed=1),
        lambda r: r.update(prior_B6dv_verdict="passed"),
    ]
    for alter in changes:
        bad = copy.deepcopy(result)
        alter(bad)
        with pytest.raises(ValueError):
            checker.validate(vocabulary, bad)
