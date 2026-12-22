"""Logs describe received requests and actual transport publication boundaries."""

import logging
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from lerobot.remote_inference import SessionWorker
from lerobot.remote_inference.protocol import Envelope, MessageType
from lerobot.remote_inference.codec import decode_message, encode_message
from lerobot.transport import ZenohTransport
from lerobot_policy_humanego import server
from lerobot_policy_humanego.runtime_logging import (
    LoggedSessionWorker,
    LoggedZenohTransport,
    record_done_probability,
    record_grasp_assisted,
    request_tag,
    rtc_request_metadata,
)


def message(kind=MessageType.OBSERVATION, body=None):
    return Envelope(kind, "instance", "session", 2, "request-7", body or {})


def test_ctrl_c_during_startup_exits_before_creating_worker(tmp_path, caplog):
    config = SimpleNamespace(
        deployment={"log_dir": str(tmp_path)}, source=tmp_path / "params.yaml"
    )
    server_config = SimpleNamespace(
        log_level="INFO",
        deployment="humanego-test",
        model=SimpleNamespace(repo_or_path="latest.pt", device="cuda"),
    )
    with (
        caplog.at_level(logging.INFO),
        patch.object(server, "server_config", return_value=server_config),
        patch.object(server, "init_logging"),
        patch.object(server, "load_runner", side_effect=KeyboardInterrupt),
        patch.object(server, "LoggedSessionWorker") as worker,
    ):
        server.serve(config)
    worker.assert_not_called()
    assert "收到 Ctrl+C，已取消启动" in caplog.text
    assert "server_initialization_failed" not in caplog.text


def test_receive_log_precedes_admission(caplog):
    worker = LoggedSessionWorker.__new__(LoggedSessionWorker)
    received = message(
        body={
            "features": {"observation.state": np.zeros(9, np.float32)},
            "observation_id": "frame\n7",
        }
    )
    with (
        caplog.at_level(logging.INFO),
        patch.object(SessionWorker, "submit", return_value="rejected"),
    ):
        assert worker.submit(received) == "rejected"
    assert "observation_received request=request-7" in caplog.text
    assert "(9,)/float32" in caplog.text
    assert "frame\\n7" in caplog.text
    assert "frame\n7" not in caplog.text
    assert "action_ready" not in caplog.text


def test_done_probability_travels_with_the_action_and_is_request_scoped():
    worker = LoggedSessionWorker.__new__(LoggedSessionWorker)
    worker.trace_root = None
    actions = np.zeros((3, 10), np.float32)

    def execute(self, request):
        if "done_prob" in request.body:
            record_done_probability(request.body["done_prob"])
        if "grasp_assisted" in request.body:
            record_grasp_assisted(
                request.body["grasp_assisted"], request.body.get("grasp_assisted_by_side")
            )
        return request.reply(MessageType.ACTION, {"canonical_actions": actions})

    with patch.object(SessionWorker, "_execute", execute):
        reply = worker._execute(
            message(
                body={
                    "done_prob": 0.995,
                    "grasp_assisted": True,
                    "grasp_assisted_by_side": {"right": True, "left": False},
                }
            )
        )
        next_reply = worker._execute(message())
    decoded = decode_message(encode_message(reply))
    assert decoded.body["done_prob"] == 0.995
    assert decoded.body["grasp_assisted"] is True
    assert decoded.body["grasp_assisted_by_side"] == {"right": True, "left": False}
    np.testing.assert_array_equal(decoded.body["canonical_actions"], actions)
    assert "done_prob" not in next_reply.body
    assert "grasp_assisted" not in next_reply.body


@pytest.mark.parametrize("failed", [False, True])
def test_context_follows_request_and_is_cleared_on_failure(caplog, failed):
    worker = LoggedSessionWorker.__new__(LoggedSessionWorker)
    worker.trace_root = None
    response = message(
        MessageType.ACTION, {"canonical_actions": np.zeros((3, 10), np.float32)}
    )
    rtc_meta = {
        "rtc_prefix_len_by_side": {"right": 0, "left": 15},
        "rtc_delay_by_side": {"right": 0, "left": 4},
        "rtc_prev_assisted_by_side": {"left": True},
    }

    def execute(self, request):
        assert "request=request-7 session=session generation=2" == request_tag()
        assert rtc_request_metadata() == (rtc_meta if request.body else None)
        if failed:
            raise ValueError("test failure")
        return response

    with (
        caplog.at_level(logging.INFO),
        patch.object(SessionWorker, "_execute", execute),
    ):
        if failed:
            with pytest.raises(ValueError, match="test failure"):
                worker._execute(message(body=rtc_meta))
        else:
            assert worker._execute(message(body=rtc_meta)) is response
            assert worker._execute(message()) is response
    assert request_tag() == "request=local"
    assert rtc_request_metadata() is None
    assert ("inference_failed" if failed else "action_ready") in caplog.text
    assert "action_published" not in caplog.text


@pytest.mark.parametrize("failed", [False, True])
def test_action_publication_is_logged_only_after_transport_success(caplog, failed):
    transport = LoggedZenohTransport.__new__(LoggedZenohTransport)
    response = message(
        MessageType.ACTION, {"canonical_actions": np.zeros((3, 10), np.float32)}
    )
    payload = encode_message(response)
    with (
        caplog.at_level(logging.INFO),
        patch.object(
            ZenohTransport, "publish", side_effect=OSError("closed") if failed else None
        ),
    ):
        if failed:
            with pytest.raises(OSError, match="closed"):
                transport.publish("session/act", payload)
        else:
            transport.publish("session/act", payload)
    assert ("action_published" in caplog.text) is not failed
    assert ("reply_publish_failed" in caplog.text) is failed
    if not failed:
        assert "delivery_ack=false" in caplog.text
        assert "request=request-7 session=session generation=2" in caplog.text
