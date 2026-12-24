import random

from tabgym.prompting.render import _fit_to_budget


def test_fit_to_budget_finds_the_largest_fitting_prefix():
    rng = random.Random(0)
    for _ in range(5000):
        lengths = [rng.randint(1, 50) for _ in range(rng.randint(1, 60))]
        header = rng.randint(0, 80)
        budget = rng.randint(0, header + sum(lengths) + 20)
        count = lambda k: header + sum(lengths[:k])
        expected = max([k for k in range(len(lengths) + 1) if count(k) <= budget], default=0)
        got, text, tokens = _fit_to_budget(lambda k: k, count, len(lengths), budget)
        assert (got, text, tokens) == (expected, expected, count(expected))


def test_a_prompt_far_over_the_budget_gets_the_same_prefix_without_a_full_count():
    rng = random.Random(1)
    for _ in range(3000):
        lengths = [rng.randint(1, 400) for _ in range(rng.randint(1, 80))]
        header = rng.randint(0, 80)
        budget = rng.randint(0, 300)
        per_token = rng.choice([1, 2, 3, 7])
        counted = []

        def count(text):
            counted.append(len(text))
            return -(-len(text) // per_token)

        assemble = lambda k: "x" * (header + sum(lengths[:k]))
        expected = max([k for k in range(len(lengths) + 1) if count(assemble(k)) <= budget], default=0)
        counted.clear()
        got, text, tokens = _fit_to_budget(assemble, count, len(lengths), budget)
        assert (got, text, tokens) == (expected, assemble(expected), count(assemble(expected)))
        if len(assemble(len(lengths))) > 40 * max(budget, 1) and per_token <= 3 and len(lengths) > 8:
            assert len(assemble(len(lengths))) not in counted[:-1]
