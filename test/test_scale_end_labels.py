
import figures.plot_baseline_leaderboard as lb


def test_chat_labels_parse_into_their_own_families():
    for label, family in (
        ("llama31-8b-instruct-chat-scale-end-8000-tables-1-epoch-deadbeef", "llama31-8b-instruct-chat"),
        ("qwen35-9b-chat-scale-end-8000-tables-1-epoch-deadbeef", "qwen35-9b-chat"),
        ("llama31-8b-instruct-scale-end-8000-tables-1-epoch-deadbeef", "llama31-8b-instruct"),
    ):
        match = lb.SCALE_END_PATTERN.match(label)
        assert match is not None, label
        assert match.group(1) == family
        assert family in lb.SCALE_END_FAMILIES


def test_chat_display_names_mention_chat():
    name = lb.display_name("llama31-8b-instruct-chat-scale-end-8000-tables-1-epoch-deadbeef")
    assert "Instruct" in name and "chat" in name.lower()
