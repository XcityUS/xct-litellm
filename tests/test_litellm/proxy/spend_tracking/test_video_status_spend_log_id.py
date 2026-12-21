from litellm.proxy.spend_tracking.spend_tracking_utils import get_spend_logs_id


def test_each_video_status_poll_gets_its_own_spend_log_row():
    a = get_spend_logs_id("avideo_status", {"id": "video_1"}, {"litellm_call_id": "c1"})
    b = get_spend_logs_id("avideo_status", {"id": "video_1"}, {"litellm_call_id": "c2"})
    assert a != b and a.startswith("video_1")


def test_other_call_types_keep_response_id():
    assert get_spend_logs_id("acompletion", {"id": "x"}, {"litellm_call_id": "c1"}) == "x"
    assert get_spend_logs_id("avideo_generation", {"id": "v"}, {"litellm_call_id": "c1"}) == "v"
