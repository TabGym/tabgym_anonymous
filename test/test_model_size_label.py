from figures.plot_baseline_leaderboard import SizeLabel, display_name, scale_label, size_label


def test_size_label_reads_every_size_and_keeps_others_off_the_table_ladder():
    assert size_label("qwen35-27b-scale-end-256000-tables-1-epoch-01622d40") == SizeLabel(27.0, 256000, 1)
    assert size_label("qwen35-9b-scale-end-256000-tables-1-epoch-357a032d") == SizeLabel(9.0, 256000, 1)
    assert size_label("qwen35-9b-chat-scale-end-256000-tables-1-epoch-04ceb092") is None
    assert size_label("qwen35-2b-scale-end-256000-tables-1-epoch-b7d3b83d-step1000") is None
    assert scale_label("qwen35-2b-scale-end-256000-tables-1-epoch-b7d3b83d") is None
    assert scale_label("qwen35-9b-scale-end-256000-tables-1-epoch-357a032d") is not None


def test_size_display_name():
    assert (display_name("qwen35-4b-scale-end-256000-tables-1-epoch-930d5fd8")
            == "Qwen 3.5 4B Instruct, SFT on 256k tables")
