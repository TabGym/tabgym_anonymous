import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from figures.legend_order import column_major, ordered_legend, strongest_first


def test_strongest_first_orients_and_falls_back():
    scores = {"a": 1.0, "b": 3.0, "c": None, "d": float("nan"), "e": 3.0}
    order = strongest_first(scores, fallback={"c": 0.5, "d": 2.0}, extras=["anchor"])
    assert order == ["b", "e", "a", "d", "c", "anchor"]
    assert strongest_first({"x": 0.2, "y": 0.1}, higher_is_better=False) == ["y", "x"]


def test_column_major_reads_row_by_row_in_matplotlib():
    for n, ncol in [(7, 3), (5, 4), (6, 2), (3, 5)]:
        labels = [f"m{i}" for i in range(n)]
        fig, ax = plt.subplots()
        lines = [ax.plot([0], [0], label=label)[0] for label in labels]
        _, ordered = ordered_legend(lines, labels, labels, ncol=ncol)
        legend = ax.legend(lines, ordered, ncol=ncol)
        fig.canvas.draw()
        texts = legend.get_texts()
        positions = {t.get_text(): t.get_window_extent() for t in texts}
        reading = sorted(labels, key=lambda label: (-round(positions[label].y0), positions[label].x0))
        assert reading == labels, (n, ncol, reading)
        plt.close(fig)
    assert column_major([1, 2, 3], 1) == [1, 2, 3]
