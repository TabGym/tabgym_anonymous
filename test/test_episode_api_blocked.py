import pytest
from tabgym.benchmark.episode_api import BlockedPrompt, _response_text

def test_block_reason_raises_blocked_prompt():
    payload = {"promptFeedback": {"blockReason": "PROHIBITED_CONTENT"}}
    with pytest.raises(BlockedPrompt) as info:
        _response_text(payload)
    assert info.value.reason == "PROHIBITED_CONTENT"

def test_missing_candidate_without_reason_is_still_retryable():
    with pytest.raises(ValueError) as info:
        _response_text({"promptFeedback": {}})
    assert not isinstance(info.value, BlockedPrompt)
