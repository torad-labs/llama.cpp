import json
import os
import random
import re
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, wait
from typing import Generator, cast

import pytest
import requests
from utils import *

server = ServerPreset.tinyllama2()

class LogReader:
    def __init__(self, path):
        self.path = path
        self.pos = 0
    def drain(self):
        with open(self.path) as f:
            f.seek(self.pos)
            content = f.read()
            self.pos = f.tell()
        return content
    def wait_for(self, text):
        content = ""
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            content += self.drain()
            if text in content:
                return content
            time.sleep(0.01)
        return content

@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()
    server.n_slots = 2
    server.n_predict = 4
    server.temperature = 0.0
    server.server_slots = True
    server.cache_ram = 100
    server.kv_unified = True
    server.debug = True
    fd, server.log_path = tempfile.mkstemp(suffix='.log')
    os.close(fd)
    yield


LONG_PROMPT = (
    "Once upon a time in a land far away, there lived a brave knight "
    "who traveled across mountains and rivers to find the legendary "
    "golden sword hidden deep within the enchanted forest of whispers. "
    "He met many creatures along the way including dragons and fairies "
    "and wizards who helped him on his noble quest to save the kingdom."
)


# idle slot cleared on launch should restore from cache-ram
def test_clear_and_restore():
    global server
    server.start()
    log = LogReader(server.log_path)

    # verify feature is enabled
    assert "__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__" in log.wait_for("__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__")

    res = server.make_request("POST", "/completion", data={
        "prompt": LONG_PROMPT,
        "id_slot": 0,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    original_prompt_n = res.body["timings"]["prompt_n"]

    # Slot 0 is the only slot with KV — should NOT be cleared
    assert "__TEST_TAG_CACHE_IDLE_SLOT__" not in log.drain()

    # Launching slot 1 clears idle slot 0
    res = server.make_request("POST", "/completion", data={
        "prompt": "The quick brown fox",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert "__TEST_TAG_CACHE_IDLE_SLOT__" in log.wait_for("__TEST_TAG_CACHE_IDLE_SLOT__")

    # Re-send same prompt — should restore from cache-ram
    res = server.make_request("POST", "/completion", data={
        "prompt": LONG_PROMPT,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert "updating prompt cache" in log.wait_for("updating prompt cache")
    assert res.body["timings"]["cache_n"] > 0
    assert res.body["timings"]["prompt_n"] < original_prompt_n

    # Follow-up — slot 0 kept its KV, no clearing needed
    res = server.make_request("POST", "/completion", data={
        "prompt": LONG_PROMPT + " The knight finally reached the castle gates.",
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert "__TEST_TAG_CACHE_IDLE_SLOT__" not in log.drain()


# the same, with the returning request naming the slot it was on: the slot is empty, and its prompt comes from cache-ram
def test_clear_and_restore_named_slot():
    global server
    server.start()
    log = LogReader(server.log_path)

    res = server.make_request("POST", "/completion", data={
        "prompt": LONG_PROMPT,
        "id_slot": 0,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    original_prompt_n = res.body["timings"]["prompt_n"]

    # Launching slot 1 clears idle slot 0
    res = server.make_request("POST", "/completion", data={
        "prompt": "The quick brown fox",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert "__TEST_TAG_CACHE_IDLE_SLOT__" in log.wait_for("__TEST_TAG_CACHE_IDLE_SLOT__")

    # Re-send the same prompt to slot 0 by id: it restores from cache-ram
    res = server.make_request("POST", "/completion", data={
        "prompt": LONG_PROMPT,
        "id_slot": 0,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert "updating prompt cache" in log.wait_for("updating prompt cache")
    assert res.body["timings"]["cache_n"] > 0
    assert res.body["timings"]["prompt_n"] < original_prompt_n


# LLAMA_STATE_RESTORE_ASYNC=1: the restore's rows are copied on a thread of the context while the server goes on. The
# returning request reuses as much of its prompt and replies as it does after a blocking restore
def test_clear_and_restore_async(monkeypatch):
    global server
    replies = []
    for switch in ("0", "1"):
        monkeypatch.setenv("LLAMA_STATE_RESTORE_ASYNC", switch)
        server.start()
        log = LogReader(server.log_path)

        res = server.make_request("POST", "/completion", data={
            "prompt": LONG_PROMPT,
            "id_slot": 0,
            "cache_prompt": True,
        })
        assert res.status_code == 200

        # Launching slot 1 clears idle slot 0
        res = server.make_request("POST", "/completion", data={
            "prompt": "The quick brown fox",
            "id_slot": 1,
            "cache_prompt": True,
        })
        assert res.status_code == 200
        assert "__TEST_TAG_CACHE_IDLE_SLOT__" in log.wait_for("__TEST_TAG_CACHE_IDLE_SLOT__")

        # Slot 0 restores from cache-ram
        res = server.make_request("POST", "/completion", data={
            "prompt": LONG_PROMPT,
            "id_slot": 0,
            "cache_prompt": True,
        })
        assert res.status_code == 200
        assert res.body["timings"]["cache_n"] > 0
        restored = log.wait_for("cache_restore reason=restored")
        assert ("async=1" in restored) == (switch == "1")
        # the line gives the entry's size: its tokens, its bytes and the checkpoints among them, and the copies the restore makes
        assert re.search(r"cache_restore reason=restored slot=0 tokens=\d+ bytes=\d+ checkpoints=\d+ copies=[1-9]\d* ", restored)
        replies.append((res.body["content"], res.body["timings"]["cache_n"]))
        server.stop()

    assert replies[0] == replies[1]


OTHER_PROMPT = (
    "The lighthouse keeper counted the ships each evening and wrote their "
    "names in a ledger bound in green cloth, and on the night of the great "
    "storm he counted one more ship than had ever sailed from the harbour, "
    "a vessel with no lanterns that moved against the wind toward the rocks."
)


# LLAMA_STATE_SAVE_ASYNC=1: a conversation that takes the one slot from another has the slot's state copied to the prompt
# cache on a thread of the context, its task deferred until the copy is done. Both conversations come back from the cache
# with as many tokens reused and the same replies as after blocking saves
def test_exchange_save_async(monkeypatch):
    global server
    replies = []
    for switch in ("0", "1"):
        monkeypatch.setenv("LLAMA_STATE_SAVE_ASYNC", switch)
        server.n_slots = 1
        server.start()
        log = LogReader(server.log_path)

        turns = []
        for prompt in (LONG_PROMPT, OTHER_PROMPT, LONG_PROMPT, OTHER_PROMPT):
            res = server.make_request("POST", "/completion", data={
                "prompt": prompt,
                "cache_prompt": True,
            })
            assert res.status_code == 200
            turns.append((res.body["content"], res.body["timings"]["cache_n"]))
        # the third and the fourth come back from the cache
        assert turns[2][1] > 0 and turns[3][1] > 0
        assert turns[0][0] == turns[2][0] and turns[1][0] == turns[3][0]
        content = log.wait_for("cache_restore reason=restored")
        assert ("cache_save reason=saving" in content) == (switch == "1")
        assert ("save=saving" in content) == (switch == "1")
        replies.append(turns)
        server.stop()

    assert replies[0] == replies[1]


@pytest.fixture
def hold_victim_save(tmp_path, monkeypatch):
    if not hasattr(os, "mkfifo"):
        pytest.skip("requires a FIFO for the state transfer latch")
    fifo = tmp_path / "release"
    os.mkfifo(fifo)
    monkeypatch.setenv("LLAMA_STATE_SAVE_ASYNC", "1")
    monkeypatch.setenv("LLAMA_STATE_RESTORE_ASYNC", "1")
    monkeypatch.setenv("LLAMA_TEST_STATE_SAVE_HOLD", str(fifo))
    return fifo


def _exchange_turn(prompt, **kwargs):
    res = server.make_request("POST", "/completion", data={
        "prompt": prompt, "cache_prompt": True, "n_predict": 1, **kwargs}, timeout=30)
    assert res.status_code == 200, res.body
    return res.body


def _held_exchange(fifo, pool, prompt):
    log = LogReader(server.log_path)
    displaced = pool.submit(_exchange_turn, prompt, id_slot=0)
    assert "save=saving" in log.wait_for("save=saving")
    _wait_held_save(fifo)
    return displaced


def _wait_held_save(fifo):
    held = fifo.with_suffix(".held")
    deadline = time.monotonic() + 2
    while (not held.exists() or not held.read_text().strip()) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert held.read_text().strip() == "0"


def _release_exchange(fifo):
    if (fifo.parent / "release.held").exists():
        with fifo.open("w") as release:
            release.write("1")


def _launch_span_ms(log):
    times = []
    for line in log.splitlines():
        if "processing task, is_child =" in line and not re.search(r"\bid\s+0 \|", line):
            stamp = re.match(r"(\d+)\.(\d+)\.(\d+)\.(\d+)", line)
            assert stamp, line
            minutes, seconds, millis, micros = map(int, stamp.groups())
            times.append(((minutes * 60 + seconds) * 1000 + millis) * 1000 + micros)
    assert len(times) >= 4, log
    return (times[-1] - times[0]) / 1000


def test_free_slots_admit_a_burst_during_a_victim_save(hold_victim_save, monkeypatch):
    fifo = hold_victim_save
    monkeypatch.setenv("LLAMA_ARG_LOG_TIMESTAMPS", "1")
    monkeypatch.setenv("LLAMA_ARG_LOG_PREFIX", "1")
    server.no_cache_idle_slots = True
    server.n_slots, server.n_ctx = 6, 2048
    resume = LONG_PROMPT + " Then he saw a castle."
    server.start()
    _exchange_turn(LONG_PROMPT, id_slot=0)
    control = _exchange_turn(resume, id_slot=0)
    server.stop()
    server.start()
    _exchange_turn(LONG_PROMPT, id_slot=0)
    log = LogReader(server.log_path)
    log.drain()

    with ThreadPoolExecutor(max_workers=8) as pool:
        try:
            _exchange_turn("Before the wave, a red kite.", id_slot=1)
            displaced = _held_exchange(fifo, pool, OTHER_PROMPT)
            requests = [pool.submit(_exchange_turn, text) for text in (
                "A zebra walks home.", "Candles burn brightly.", "Winter arrives early.")]
            _, blocked = wait(requests, timeout=2)
            if not blocked:
                observed = log.drain()
                print(f"victim-save burst first-to-last launch: {_launch_span_ms(observed):.3f} ms", flush=True)
                log = LogReader(server.log_path)
                log.drain()
                assert "cache_save reason=saved slot=0" not in observed
        finally:
            _release_exchange(fifo)
        assert displaced.result()["id_slot"] == 0
        for request in requests:
            request.result()
        if blocked:
            print(f"victim-save burst first-to-last launch: {_launch_span_ms(log.drain()):.3f} ms", flush=True)
        assert not blocked, "an empty slot waited for an unrelated save"
    returned = _exchange_turn(resume, id_slot=5)
    assert returned["id_slot"] == 5
    assert "cache_restore reason=restored slot=5" in log.wait_for("cache_restore reason=restored slot=5")
    assert returned["content"] == control["content"]
    assert {key: returned["timings"][key] for key in ("cache_n", "prompt_n")} == {
        key: control["timings"][key] for key in ("cache_n", "prompt_n")}


def test_victim_saves_use_credit_without_blocking_ready_slots(hold_victim_save, monkeypatch):
    fifo = hold_victim_save
    monkeypatch.setenv("LLAMA_STATE_SAVE_CONCURRENCY", "2")
    monkeypatch.setenv("LLAMA_SLOT_PREFIX_COPY", "0")
    server.no_cache_idle_slots = True
    server.n_slots, server.n_ctx = 4, 4096
    server.start()
    resident = ("Crocodiles guard the river. " * 16).strip()
    for slot, prompt in enumerate((LONG_PROMPT * 2, "Sparrows sing.", resident, OTHER_PROMPT * 2)):
        _exchange_turn(prompt, id_slot=slot)

    with ThreadPoolExecutor(max_workers=6) as pool:
        try:
            first = _held_exchange(fifo, pool, "Dragons soar above the village.")
            log = LogReader(server.log_path)
            second = pool.submit(_exchange_turn, "A blue whale swims north.")
            assert "cache_save reason=saving slot=1" in log.wait_for("cache_save reason=saving slot=1")
            third = pool.submit(_exchange_turn, "Unrelated food: tomatoes.", id_slot=3)
            assert "save=deferred_credit" in log.wait_for("save=deferred_credit")
            named = pool.submit(_exchange_turn, "A patient visitor.", id_slot=0)
            returning = pool.submit(_exchange_turn, LONG_PROMPT * 2 + " The knight returned.")
            assert "for saving prefix" in log.wait_for("for saving prefix")

            ready = pool.submit(_exchange_turn, resident + " They watch for boats.").result(timeout=2)
            assert ready["id_slot"] == 2 and ready["timings"]["cache_n"] > 0
            assert all(not request.done() for request in (first, second, third, named, returning))
        finally:
            _release_exchange(fifo)
        assert first.result()["id_slot"] == named.result()["id_slot"] == 0
        second.result()
        assert third.result()["id_slot"] == 3
        assert returning.result()["timings"]["cache_n"] > 0


# LLAMA_PROMPT_CACHE_DIR: the sessions of a server that is stopped are files in the directory, and the server started next
# with the same model takes them into its prompt cache. Both conversations come back with as many tokens reused and the
# same replies as on a server that never stopped
def test_sessions_survive_a_stop(monkeypatch, tmp_path):
    global server
    prompts = (LONG_PROMPT, OTHER_PROMPT)

    def turn(prompt):
        res = server.make_request("POST", "/completion", data={"prompt": prompt, "cache_prompt": True})
        assert res.status_code == 200
        return res.body["content"], res.body["timings"]["cache_n"]

    def files():
        return list(tmp_path.glob("*/*.state"))

    # without the directory: each conversation's second turn on the server that had its first
    monkeypatch.delenv("LLAMA_PROMPT_CACHE_DIR", raising=False)
    server.start()
    first = [turn(prompt) for prompt in prompts]
    again = [turn(prompt) for prompt in prompts]
    server.stop()
    assert all(cache_n > 0 for _, cache_n in again)
    assert not files()

    monkeypatch.setenv("LLAMA_PROMPT_CACHE_DIR", str(tmp_path))
    server.start()
    assert [turn(prompt) for prompt in prompts] == first
    server.stop()
    assert len(files()) == 2
    assert all(path.stat().st_mode & 0o077 == 0 for path in files())

    # the second turns, on a server started after the stop
    server.start()
    log = LogReader(server.log_path)
    assert re.search(r"prompt cache: 2 snapshots, .* taken from", log.wait_for("taken from"))
    assert not files()
    assert [turn(prompt) for prompt in prompts] == again
    assert "cache_restore reason=restored" in log.wait_for("cache_restore reason=restored")
    server.stop()
    # and that server left them again, for the one after it
    assert len(files()) == 2


# a request for a busy slot waits for it: the prompt cache does not save or replace the slot's state under the running request
def test_named_busy_slot_left_alone():
    global server
    server.start()
    log = LogReader(server.log_path)

    other = {"prompt": "The little dog ran to the park with a red ball.", "id_slot": 0, "cache_prompt": True}
    res = server.make_request("POST", "/completion", data=other)
    assert res.status_code == 200

    # Launching slot 1 saves idle slot 0 to cache-ram and clears it
    res = server.make_request("POST", "/completion", data={
        "prompt": "The quick brown fox",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    long_run = {"prompt": LONG_PROMPT, "id_slot": 0, "n_predict": 160, "ignore_eos": True, "cache_prompt": False}
    res = server.make_request("POST", "/completion", data=long_run)
    assert res.status_code == 200
    expected = res.body["content"]
    log.drain()

    # the same run streamed, and once slot 0 generates, the other prompt asks for slot 0: its cached state is the best match
    other_res = []
    thread = None
    content = ""
    for data in server.make_stream_request("POST", "/completion", data={**long_run, "stream": True}):
        if thread is None:
            thread = threading.Thread(target=lambda: other_res.append(server.make_request("POST", "/completion", data=other)))
            thread.start()
        if not data["stop"]:
            content += data["content"]
    assert thread is not None
    thread.join()
    assert other_res[0].status_code == 200

    if "requested slot is unavailable" not in log.drain():
        pytest.skip("the other request did not reach the server while slot 0 was generating")  # ty: ignore[too-many-positional-arguments]
    assert content == expected


def test_disabled_with_flag():
    global server
    server.no_cache_idle_slots = True
    server.start()
    log = LogReader(server.log_path)

    # Feature should not be enabled
    assert "__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__" not in log.drain()

    res = server.make_request("POST", "/completion", data={
        "prompt": LONG_PROMPT,
        "id_slot": 0,
        "cache_prompt": True,
    })
    assert res.status_code == 200

    # Request on different slot — should NOT trigger clearing
    res = server.make_request("POST", "/completion", data={
        "prompt": "The quick brown fox",
        "id_slot": 1,
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert "__TEST_TAG_CACHE_IDLE_SLOT__" not in log.drain()


def test_ram_prefix_beats_short_resident_prefix():
    server.start()
    long_prompt = LONG_PROMPT * 2
    short_prompt = LONG_PROMPT[:90]
    first = server.make_request("POST", "/completion", data={
        "prompt": long_prompt, "id_slot": 0, "cache_prompt": True,
    })
    assert first.status_code == 200
    # Admission of slot 1 happens before idle slot 0 is saved. This leaves the
    # long prefix in RAM and the short exact prefix resident in slot 1.
    short = server.make_request("POST", "/completion", data={
        "prompt": short_prompt, "id_slot": 1, "cache_prompt": True, "n_predict": 1,
    })
    assert short.status_code == 200
    resumed = server.make_request("POST", "/completion", data={
        "prompt": long_prompt + " The tool returned the location of the sword.",
        "cache_prompt": True,
    })
    assert resumed.status_code == 200
    assert resumed.body["timings"]["cache_n"] >= first.body["timings"]["prompt_n"] - 1


def test_idle_slot_kept_when_snapshot_exceeds_ram_limit():
    server.cache_ram = 1
    server.n_ctx = 4096
    server.start()
    log = LogReader(server.log_path)
    first = server.make_request("POST", "/completion", data={
        "prompt": LONG_PROMPT * 10, "id_slot": 0, "cache_prompt": True, "n_predict": 1,
    })
    assert first.status_code == 200
    other = server.make_request("POST", "/completion", data={
        "prompt": "A different conversation", "id_slot": 1, "cache_prompt": True,
    })
    assert other.status_code == 200
    assert "exceeds cache size limit" in log.wait_for("exceeds cache size limit")
    for _ in range(2):
        other = server.make_request("POST", "/completion", data={
            "prompt": "A different conversation", "id_slot": 1, "cache_prompt": True,
        })
        assert other.status_code == 200
        unchanged = log.wait_for("cache_save reason=unchanged_refusal")
        assert "cache_save reason=unchanged_refusal" in unchanged
        assert "exceeds cache size limit" not in unchanged

    resumed = server.make_request("POST", "/completion", data={
        "prompt": LONG_PROMPT * 10 + " The tool returned successfully.",
        "id_slot": 0, "cache_prompt": True,
    })
    assert resumed.status_code == 200
    assert resumed.body["timings"]["cache_n"] >= first.body["timings"]["prompt_n"] - 1

    # Reusing the slot changes its target, draft and checkpoint state, even when the cache budget does not change.
    shortened = server.make_request("POST", "/completion", data={
        "prompt": "A small replacement", "id_slot": 0, "cache_prompt": True, "n_predict": 1,
    })
    assert shortened.status_code == 200
    log.drain()
    other = server.make_request("POST", "/completion", data={
        "prompt": "A different conversation", "id_slot": 1, "cache_prompt": True,
    })
    assert other.status_code == 200
    assert "__TEST_TAG_CACHE_IDLE_SLOT__" in log.wait_for("__TEST_TAG_CACHE_IDLE_SLOT__")


def test_pool_pressure_purges_idle_before_rejecting():
    server.server_metrics = True
    server.no_cache_idle_slots = True
    server.n_ctx = 512
    server.n_batch = 128
    server.n_ubatch = 128
    server.start()
    log = LogReader(server.log_path)
    tokenized = server.make_request("POST", "/tokenize", data={"content": LONG_PROMPT * 5})
    assert tokenized.status_code == 200
    tokens = tokenized.body["tokens"]
    assert len(tokens) > 400
    first = server.make_request("POST", "/completion", data={
        "prompt": tokens[:350], "id_slot": 0, "cache_prompt": True, "n_predict": 1,
    })
    assert first.status_code == 200
    other = server.make_request("POST", "/completion", data={
        "prompt": list(reversed(tokens[:350])), "id_slot": 1, "cache_prompt": True, "n_predict": 1,
    })
    assert other.status_code == 200
    assert "reason=pressure" in log.wait_for("slot_offload slot=0")
    metrics = server.make_request("GET", "/metrics")
    assert metrics.status_code == 200
    assert 'llamacpp:slot_offloads_total{reason="pressure"} 1\n' in metrics.body
    resumed = server.make_request("POST", "/completion", data={
        "prompt": tokens[:370], "id_slot": 0, "cache_prompt": True, "n_predict": 1,
    })
    assert resumed.status_code == 200
    assert resumed.body["timings"]["cache_n"] >= 349
    metrics = server.make_request("GET", "/metrics").body
    assert "llamacpp:requests_rejected_pool_pressure_total 0\n" in metrics


@pytest.mark.parametrize("save_reason", ["exchange", "idle"])
def test_pool_pressure_reuses_slot_after_its_save(hold_victim_save, save_reason):
    fifo = hold_victim_save
    server.server_metrics = True
    server.no_cache_idle_slots = True
    server.slot_idle_offload = int(save_reason == "idle")
    server.n_ctx = 512
    server.n_batch = server.n_ubatch = 128
    server.start()
    tokenized = server.make_request("POST", "/tokenize", data={"content": LONG_PROMPT * 5})
    assert tokenized.status_code == 200
    tokens = tokenized.body["tokens"]
    assert len(tokens) > 370

    _exchange_turn(tokens[:350], id_slot=0)
    displaced = None
    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            if save_reason == "exchange":
                displaced = _held_exchange(fifo, pool, "A violet flower.")
            else:
                _wait_held_save(fifo)
            log = LogReader(server.log_path)
            log.drain()
            request = pool.submit(_exchange_turn, list(reversed(tokens[:350])), id_slot=1)
            assert "processing task, is_child =" in log.wait_for("processing task, is_child =")
            done, _ = wait([request], timeout=0.5)
            assert not done, "admission rejected a request while its chosen victim was still saving"
        finally:
            _release_exchange(fifo)
        assert request.result()["id_slot"] == 1
        if displaced is not None:
            assert displaced.result()["id_slot"] == 0

    resumed = _exchange_turn(tokens[:370], id_slot=0)
    assert resumed["timings"]["cache_n"] >= 349
    assert "llamacpp:requests_rejected_pool_pressure_total 0\n" in server.make_request("GET", "/metrics").body


@pytest.mark.parametrize("stream,ctx_size", [(False, 512), (True, 512), (False, 1024)])
def test_pool_pressure_preserves_generators(stream, ctx_size):
    server.no_cache_idle_slots = True
    server.server_metrics = True
    server.n_ctx = ctx_size
    server.n_slots = 3
    server.n_threads = 1
    server.n_batch = 128
    server.n_ubatch = 128
    server.start()

    tokens = server.make_request("POST", "/tokenize", data={"content": LONG_PROMPT * 9}).body["tokens"]
    assert len(tokens) >= 450
    generators = [
        cast(Generator[dict, None, None], server.make_stream_request("POST", "/completion", data={
            "prompt": tokens[i * 90:(i + 1) * 90], "id_slot": i,
            "stream": True, "ignore_eos": True, "n_predict": 145,
        }))
        for i in range(2)
    ]
    try:
        for generation in generators:
            assert next(generation)["stop"] is False

        with requests.post(server.make_url("/completion"), stream=stream, json={
            "prompt": tokens[:450][::-1], "id_slot": 2, "stream": stream, "n_predict": 1,
        }) as response:
            if ctx_size == 512:
                assert response.status_code == 503
                assert 1 <= int(response.headers["Retry-After"]) <= 5
                assert response.json()["error"]["type"] == "pool_pressure_error"
            else:
                assert response.status_code == 200

        for generation in generators:
            final = list(generation)[-1]
            assert final["stop"] is True
            assert final["tokens_predicted"] == 145
    finally:
        for generation in generators:
            generation.close()

    metrics = server.make_request("GET", "/metrics").body
    assert f"llamacpp:requests_rejected_pool_pressure_total {int(ctx_size == 512)}\n" in metrics


# With one row of growth reserved per request (the legacy admission), a prompt admitted next to a long generation
# runs out of room while it is still prefilling, and is rejected in its open stream before any token.
def test_pool_pressure_open_stream_error():
    server.no_cache_idle_slots = True
    server.n_ctx = 512
    server.n_threads = 1
    server.n_batch = 128
    server.n_ubatch = 128
    server.prompt_step = 1
    server.kv_unified_growth_reserve = 0
    server.start()

    tokens = server.make_request("POST", "/tokenize", data={"content": LONG_PROMPT * 5}).body["tokens"]
    older = cast(Generator[dict, None, None], server.make_stream_request("POST", "/completion", data={
        "prompt": tokens[:230], "id_slot": 0, "stream": True, "ignore_eos": True, "n_predict": 270,
    }))
    try:
        assert next(older)["stop"] is False
        newer = server.make_stream_request("POST", "/completion", data={
            "prompt": tokens[-160:][::-1], "id_slot": 1, "stream": True, "return_progress": True,
            "ignore_eos": True, "n_predict": 1,
        })
        first = next(newer)
        assert "error" not in first
        error = list(newer)[-1]["error"]
        assert error["type"] == "pool_pressure_error"
        assert 1 <= error["retry_after"] <= 5
        final = list(older)[-1]
        assert final["stop"] is True
        assert final["tokens_predicted"] == 270
    finally:
        older.close()


# Two generations whose growth does not fit the pool together. With growth reserved at admission the second is
# refused up front, before its stream opens. With the legacy admission it is admitted, both stall when the pool is
# full, and the newer one, whose client has read text, is ended where the pool ran out rather than given an error.
@pytest.mark.parametrize("reserve", [None, 0])
def test_pool_pressure_never_errors_a_streamed_generation(reserve):
    server.no_cache_idle_slots = True
    server.server_metrics = True
    server.n_ctx = 512
    server.n_threads = 1
    server.n_batch = 128
    server.n_ubatch = 128
    server.kv_unified_growth_reserve = reserve
    server.start()

    tokens = server.make_request("POST", "/tokenize", data={"content": LONG_PROMPT * 5}).body["tokens"]
    older = cast(Generator[dict, None, None], server.make_stream_request("POST", "/completion", data={
        "prompt": tokens[:120], "id_slot": 0, "stream": True, "ignore_eos": True, "n_predict": 220,
    }))
    try:
        assert next(older)["stop"] is False
        with requests.post(server.make_url("/completion"), stream=True, json={
            "prompt": tokens[-160:][::-1], "id_slot": 1, "stream": True, "return_tokens": True,
            "ignore_eos": True, "n_predict": 220,
        }) as response:
            if reserve is None:
                assert response.status_code == 503
                assert 1 <= int(response.headers["Retry-After"]) <= 5
                assert response.json()["error"]["type"] == "pool_pressure_error"
            else:
                assert response.status_code == 200
                events = [json.loads(line[6:]) for line in response.iter_lines() if line.startswith(b"data: ")]
                assert all("error" not in ev for ev in events), events[-1]
                final = events[-1]
                assert final["stop"] is True
                assert final["truncated"] is True
                assert final["stop_type"] == "limit"
                assert 0 < final["tokens_predicted"] < 220
                assert sum(len(ev.get("tokens", [])) for ev in events) == final["tokens_predicted"]
        final = list(older)[-1]
        assert final["stop"] is True
        assert final["tokens_predicted"] == 220
    finally:
        older.close()

    metrics = server.make_request("GET", "/metrics").body
    assert f"llamacpp:requests_rejected_pool_pressure_total {int(reserve is None)}\n" in metrics
    assert f"llamacpp:requests_truncated_pool_pressure_total {int(reserve == 0)}\n" in metrics


# A request that named no n_predict reserves one row, not its whole context: two uncapped streams that physically
# fit a small pool both run at the default reserve, instead of the second being refused while the first is active.
def test_uncapped_generations_still_share_the_pool():
    server.no_cache_idle_slots = True
    server.server_metrics = True
    server.n_ctx = 512
    server.n_predict = None
    server.n_batch = 128
    server.n_ubatch = 128
    server.start()

    tokens = server.make_request("POST", "/tokenize", data={"content": LONG_PROMPT}).body["tokens"]
    streams = [
        cast(Generator[dict, None, None], server.make_stream_request("POST", "/completion", data={
            "prompt": tokens[i * 24:(i + 1) * 24], "id_slot": i, "stream": True,
        }))
        for i in range(2)
    ]
    try:
        for stream in streams:
            assert next(stream)["stop"] is False
        for stream in streams:
            events = list(stream)
            assert all("error" not in ev for ev in events), events[-1]
            assert events[-1]["stop"] is True
    finally:
        for stream in streams:
            stream.close()
    metrics = server.make_request("GET", "/metrics").body
    assert "llamacpp:requests_rejected_pool_pressure_total 0\n" in metrics


# One HTTP request can carry several prompts, and one error ends the whole response. So a later prompt that does not
# fit yet is held until the earlier one frees its cells, never rejected after the response has streamed tokens.
def test_second_prompt_of_a_request_is_held_not_rejected():
    server.no_cache_idle_slots = True
    server.server_metrics = True
    server.n_ctx = 512
    server.n_threads = 1
    server.n_batch = 128
    server.n_ubatch = 128
    server.start()

    tokens = server.make_request("POST", "/tokenize", data={"content": LONG_PROMPT * 5}).body["tokens"]
    with requests.post(server.make_url("/completion"), stream=True, json={
        "prompt": [tokens[:24], tokens[:480]], "n_predict": 24, "stream": True,
        "ignore_eos": True, "cache_prompt": False, "return_tokens": True,
    }) as response:
        assert response.status_code == 200
        # a stream sends "data: null" when it opens, one per prompt
        events = [json.loads(line[6:]) for line in response.iter_lines() if line.startswith(b"data: ")]
        events = [ev for ev in events if ev is not None]
    assert all("error" not in ev for ev in events), events[-1]
    finals = [ev for ev in events if ev.get("stop")]
    assert len(finals) == 2
    assert all(ev["tokens_predicted"] == 24 for ev in finals), finals
    assert all(ev["truncated"] is False for ev in finals), finals
    metrics = server.make_request("GET", "/metrics").body
    assert "llamacpp:requests_rejected_pool_pressure_total 0\n" in metrics
    assert "llamacpp:requests_truncated_pool_pressure_total 0\n" in metrics


# A request's choices (n_cmpl) and a prefix copy take their prompt from the slot they wait for, by copy or by
# sharing its cells, so admission must not charge them for it, and must never charge a waiter against the very
# prompt that makes it runnable: that would refuse a request the pool fits, or hold a parent against its own child.
def test_choices_are_not_charged_for_the_prompt_they_share():
    server.no_cache_idle_slots = True
    server.server_metrics = True
    server.n_ctx = 512
    server.n_batch = 128
    server.n_ubatch = 128
    server.start()

    tokens = server.make_request("POST", "/tokenize", data={"content": LONG_PROMPT * 5}).body["tokens"]
    res = server.make_request("POST", "/completion", data={
        "prompt": tokens[:320], "n_cmpl": 2, "n_predict": 24, "ignore_eos": True, "cache_prompt": False,
    })
    assert res.status_code == 200, res.body
    choices = res.body if isinstance(res.body, list) else [res.body]
    assert len(choices) == 2
    assert all(c["timings"]["predicted_n"] == 24 for c in choices), choices
    metrics = server.make_request("GET", "/metrics").body
    assert "llamacpp:requests_rejected_pool_pressure_total 0\n" in metrics


# The same, where the waiting choices belong to a request's later prompt: holding that prompt for its own waiting
# child would never resolve, because the child cannot free anything until the prompt it waits for has run.
def test_every_choice_of_every_prompt_of_a_request_finishes():
    server.no_cache_idle_slots = True
    server.server_metrics = True
    server.n_ctx = 512
    server.n_slots = 4
    server.n_batch = 128
    server.n_ubatch = 128
    server.start()

    tokens = server.make_request("POST", "/tokenize", data={"content": LONG_PROMPT * 5}).body["tokens"]
    with requests.post(server.make_url("/completion"), stream=True, timeout=60, json={
        "prompt": [tokens[:8], tokens[:320]], "n_cmpl": 2, "n_predict": 24, "stream": True,
        "ignore_eos": True, "cache_prompt": False,
    }) as response:
        assert response.status_code == 200
        events = [json.loads(line[6:]) for line in response.iter_lines() if line.startswith(b"data: ")]
        events = [ev for ev in events if ev is not None]
    assert all("error" not in ev for ev in events), events[-1]
    finals = [ev for ev in events if ev.get("stop")]
    assert len(finals) == 4, [ev.get("index") for ev in finals]
    assert all(ev["tokens_predicted"] == 24 for ev in finals), finals


# A request copying another slot's prefix waits for that slot: charging the donor for the prefix the recipient is
# waiting to copy would refuse a pair the pool fits.
def test_prefix_copy_recipient_is_not_charged_for_the_donor_prefix(monkeypatch):
    monkeypatch.setenv("LLAMA_SLOT_PREFIX_COPY", "1")
    server.no_cache_idle_slots = True
    server.server_metrics = True
    server.n_ctx = 512
    server.n_batch = 128
    server.n_ubatch = 128
    server.start()

    tokens = server.make_request("POST", "/tokenize", data={"content": LONG_PROMPT * 5}).body["tokens"]
    shared = tokens[:300]
    first = server.make_request("POST", "/completion", data={
        "prompt": shared + tokens[300:301], "n_predict": 24, "ignore_eos": True, "cache_prompt": True,
    })
    assert first.status_code == 200, first.body
    second = server.make_request("POST", "/completion", data={
        "prompt": shared + tokens[310:311], "n_predict": 24, "ignore_eos": True, "cache_prompt": True,
    })
    assert second.status_code == 200, second.body
    assert first.body["timings"]["predicted_n"] == 24
    assert second.body["timings"]["predicted_n"] == 24
    metrics = server.make_request("GET", "/metrics").body
    assert "llamacpp:requests_rejected_pool_pressure_total 0\n" in metrics


# A response's first prompt can finish and release its slot while a later prompt of the same response is still
# being read. The response has delivered that text, so the later prompt must not be sent an error: the flag the
# tasks of one response share outlives the slot that sent the tokens.
def test_later_prompt_is_protected_after_its_sibling_released_the_slot():
    server.no_cache_idle_slots = True
    server.server_metrics = True
    server.n_ctx = 512
    server.n_slots = 3
    server.n_threads = 1
    server.n_batch = 128
    server.n_ubatch = 128
    server.prompt_step = 1  # read the long prompt a token at a time, so its sibling finishes first
    server.start()

    tokens = server.make_request("POST", "/tokenize", data={"content": LONG_PROMPT * 5}).body["tokens"]
    hog = cast(Generator[dict, None, None], server.make_stream_request("POST", "/completion", data={
        "prompt": tokens[:120], "id_slot": 2, "stream": True, "ignore_eos": True, "n_predict": 300,
    }))
    try:
        assert next(hog)["stop"] is False
        with requests.post(server.make_url("/completion"), stream=True, timeout=120, json={
            "prompt": [tokens[:8], tokens[:400]], "n_predict": 8, "stream": True,
            "ignore_eos": True, "cache_prompt": False,
        }) as response:
            assert response.status_code == 200
            events = [json.loads(line[6:]) for line in response.iter_lines() if line.startswith(b"data: ")]
            events = [ev for ev in events if ev is not None]
        assert all("error" not in ev for ev in events), events[-1]
        assert len([ev for ev in events if ev.get("stop")]) == 2
    finally:
        hog.close()


# A response that is one object takes an error in place of itself, so pool pressure may refuse it as before. It
# must never be held or ended like a stream: holding a prompt that has finished reading would leave its slot with
# no row in the batch, and a final completion result sent for a task of another kind would abort the server.
# (The same holds for embedding, rerank and decision responses, which never stream; no fixture serves both those
# and generation, so the pressure here is driven against a non-streaming multi-prompt completion.)
def test_one_object_response_survives_pool_pressure():
    server.no_cache_idle_slots = True
    server.server_metrics = True
    server.n_ctx = 512
    server.n_slots = 3
    server.n_threads = 1
    server.n_batch = 128
    server.n_ubatch = 128
    server.start()

    tokens = server.make_request("POST", "/tokenize", data={"content": LONG_PROMPT * 5}).body["tokens"]
    hog = cast(Generator[dict, None, None], server.make_stream_request("POST", "/completion", data={
        "prompt": tokens[:400], "id_slot": 2, "stream": True, "ignore_eos": True, "n_predict": 100,
    }))
    try:
        assert next(hog)["stop"] is False
        res = server.make_request("POST", "/completion", data={
            "prompt": [tokens[:200], tokens[:240]], "n_predict": 8, "ignore_eos": True, "cache_prompt": False,
        })
        # refused or served, never a hang and never a dead server
        assert res.status_code in (200, 503), res.body
        if res.status_code == 503:
            assert res.body["error"]["type"] == "pool_pressure_error"
        else:
            assert len(res.body) == 2
        final = list(hog)[-1]
        assert final["stop"] is True
    finally:
        hog.close()
    assert server.make_request("GET", "/health").status_code == 200


# Sustained overload of a small pool: clients keep admitting long generations, more than the pool holds at once, and
# retry each refusal. A request is refused only before its first token: none that has streamed text gets a
# pool_pressure_error. With growth reserved at admission no generation is cut short either; with the legacy admission
# a stalled pool ends its newest stream where the pool ran out.
@pytest.mark.parametrize("reserve", [None, 0])
def test_sustained_overload_never_errors_a_streamed_generation(reserve):
    server.no_cache_idle_slots = True
    server.server_metrics = True
    server.n_ctx = 1024
    server.n_slots = 4
    server.n_batch = 128
    server.n_ubatch = 128
    server.kv_unified_growth_reserve = reserve
    server.start()

    tokens = server.make_request("POST", "/tokenize", data={"content": LONG_PROMPT * 9}).body["tokens"]
    assert len(tokens) >= 400
    cut_after_tokens = []
    finals = []
    refusals = []
    errors = []

    def client(seed):
        rng = random.Random(seed)
        for _ in range(4):
            n_prompt = rng.randrange(60, 200)
            start = rng.randrange(0, len(tokens) - n_prompt)
            n_predict = rng.randrange(150, 400)
            body = {
                "prompt": tokens[start:start + n_prompt], "n_predict": n_predict, "stream": True,
                "ignore_eos": True, "cache_prompt": False, "return_tokens": True,
            }
            while True:
                with requests.post(server.make_url("/completion"), json=body, stream=True, timeout=DEFAULT_REQUEST_TIMEOUT) as response:
                    if response.status_code == 503:
                        refusals.append(response.json()["error"]["type"])
                        time.sleep(0.05)
                        continue
                    if response.status_code != 200:
                        errors.append((response.status_code, response.text))
                        return
                    n_streamed = 0
                    final = None
                    error = None
                    for line in response.iter_lines():
                        if not line.startswith(b"data: "):
                            continue
                        ev = json.loads(line[6:])
                        if "error" in ev:
                            error = ev["error"]
                            break
                        n_streamed += len(ev.get("tokens", []))
                        if ev.get("stop"):
                            final = ev
                if error is not None:
                    if n_streamed > 0:
                        cut_after_tokens.append((n_streamed, error))
                        return
                    refusals.append(error["type"])
                    time.sleep(0.05)
                    continue
                if final is None:
                    errors.append("stream ended without a final event")
                    return
                finals.append((n_predict, final["tokens_predicted"], final.get("truncated"), n_streamed))
                break

    threads = [threading.Thread(target=client, args=(seed,)) for seed in range(6)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert cut_after_tokens == []
    assert errors == []
    assert len(finals) == 24
    assert set(refusals) <= {"pool_pressure_error"}
    assert all(n_streamed == predicted for _, predicted, _, n_streamed in finals)
    metrics = server.make_request("GET", "/metrics").body
    rejected = int(re.search(r"llamacpp:requests_rejected_pool_pressure_total (\d+)", metrics).group(1))
    truncated = int(re.search(r"llamacpp:requests_truncated_pool_pressure_total (\d+)", metrics).group(1))
    assert rejected == len(refusals) > 0, "the pool was never under pressure"
    assert truncated == sum(1 for _, _, cut, _ in finals if cut)
    if reserve is None:
        assert truncated == 0
        assert all(predicted == n_predict for n_predict, predicted, _, _ in finals)


# A conversation parked in RAM stays recoverable whatever takes its slot next: restoring it for a few shared tokens
# and then cutting it to that prefix would leave it in neither KV nor RAM.
def _park_long_prompt_in_ram(log):
    res = server.make_request("POST", "/completion", data={"prompt": LONG_PROMPT, "id_slot": 0, "cache_prompt": True})
    assert res.status_code == 200
    prompt_n = res.body["timings"]["prompt_n"]
    res = server.make_request("POST", "/completion", data={"prompt": "The quick brown fox", "id_slot": 1, "cache_prompt": True})
    assert res.status_code == 200
    assert "__TEST_TAG_CACHE_IDLE_SLOT__" in log.wait_for("__TEST_TAG_CACHE_IDLE_SLOT__")
    return prompt_n


def test_parked_conversation_survives_a_short_shared_prefix():
    global server
    server.start()
    log = LogReader(server.log_path)
    original_prompt_n = _park_long_prompt_in_ram(log)
    # a new conversation shares only its first few tokens with the parked one
    res = server.make_request("POST", "/completion", data={
        "prompt": "Once upon a time there was a small grey cat who liked fish and slept in the sun all day long",
        "cache_prompt": True,
    })
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] < original_prompt_n // 4
    # the parked conversation returns whole
    res = server.make_request("POST", "/completion", data={"prompt": LONG_PROMPT, "cache_prompt": True})
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] >= original_prompt_n - 2, res.body["timings"]


def test_parked_conversation_survives_a_partial_restore():
    global server
    server.start()
    log = LogReader(server.log_path)
    original_prompt_n = _park_long_prompt_in_ram(log)
    # a new conversation shares its first half with the parked one: the half is restored, the rest cut
    half = " ".join(LONG_PROMPT.split()[:28]) + " and then everything changed for the better and nothing was the same again"
    res = server.make_request("POST", "/completion", data={"prompt": half, "cache_prompt": True})
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] > original_prompt_n // 4, res.body["timings"]
    # the parked conversation returns whole
    res = server.make_request("POST", "/completion", data={"prompt": LONG_PROMPT, "cache_prompt": True})
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] >= original_prompt_n - 2, res.body["timings"]


# With no byte limit the context size caps the parked tokens. A save that cannot fit beside the protected incoming
# snapshot is refused before it evicts anyone: other conversations never pay for a save that stores nothing.
def test_unlimited_byte_budget_refuses_a_save_that_cannot_fit_before_evicting():
    global server
    server.cache_ram = -1
    server.n_ctx = 256  # the smallest context llama.cpp allows (n_ctx is padded to a multiple of 256)
    server.start()
    x = " ".join(["alpha beta gamma delta"] * 8)
    y = " ".join(["red green blue"] * 3)
    i = " ".join(["north south east west"] * 12)
    rx = server.make_request("POST", "/completion", data={"prompt": x, "id_slot": 0, "cache_prompt": True})
    ry = server.make_request("POST", "/completion", data={"prompt": y, "id_slot": 1, "cache_prompt": True})
    ri = server.make_request("POST", "/completion", data={"prompt": i, "id_slot": 0, "cache_prompt": True})
    assert rx.status_code == 200 and ry.status_code == 200 and ri.status_code == 200
    nx, ny, ni = (r.body["timings"]["prompt_n"] for r in (rx, ry, ri))
    assert nx + ni > 256, (nx, ny, ni)        # X and I cannot be parked together
    assert nx + ny <= 256 - 16, (nx, ny, ni)  # X and Y can
    # X returns to the slot holding I: I cannot be parked beside the protected X; Y must not pay for the attempt
    res = server.make_request("POST", "/completion", data={"prompt": x, "id_slot": 0, "cache_prompt": True})
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] >= nx - 2, res.body["timings"]
    res = server.make_request("POST", "/completion", data={"prompt": y, "cache_prompt": True})
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] >= ny - 2, res.body["timings"]


def test_consumed_restore_does_not_inflate_future_token_evictions():
    global server
    server.cache_ram = -1
    server.n_ctx = 512
    server.n_slots = 2
    server.start()

    a = " ".join(["alpha beta gamma delta"] * 12)
    b = " ".join(["red green blue"] * 15)
    c = " ".join(["north south east west"] * 10)

    def complete(prompt):
        res = server.make_request("POST", "/completion", data={"prompt": prompt, "cache_prompt": True, "n_predict": 1})
        assert res.status_code == 200
        return res.body["timings"]

    cold_a = complete(a)
    complete(b)
    # A consumes its RAM snapshot on return. Its tokens must leave the cache-wide total before the prompt moves out.
    assert complete(a)["cache_n"] >= cold_a["prompt_n"] - 2
    complete(c)
    # A and B still fit beside one another, so B must not be evicted by A's already-consumed tokens.
    assert complete(b)["cache_n"] > 0


def test_consumed_restore_retries_idle_cache_refusal():
    server.cache_ram = -1
    server.n_ctx = 512
    server.n_slots = 3
    server.start()
    log = LogReader(server.log_path)

    def complete(tokens, slot):
        res = server.make_request("POST", "/completion", data={
            "prompt": tokens, "id_slot": slot, "cache_prompt": True, "n_predict": 1,
        })
        assert res.status_code == 200
        return res.body["timings"]

    # Two RAM snapshots nearly fill the 512-token budget; each fits beside the idle resident in KV.
    complete([12] * 300, 2)
    complete([11] * 200, 1)
    complete([13] * 200, 0)
    log.drain()
    complete([14], 2)
    refused = log.drain()
    assert "cache_idle action=retain reason=no_space" in refused

    # Restoring into empty slot 1 consumes its snapshot. Slot 0 is checked before slot 2 can change the cache.
    restored = complete([11] * 200 + [15], 1)
    assert restored["cache_n"] >= 199
    retried = log.wait_for("cache_save reason=saved slot=0")
    assert "consumed=1" in retried
    assert "cache_save reason=saved slot=0" in retried
    assert "cache_save reason=unchanged_refusal slot=0" not in retried


def test_admission_eviction_preserves_recent_snapshot():
    global server
    server.cache_ram = 2
    server.n_slots = 1
    server.n_ctx = 2048
    server.start()
    log = LogReader(server.log_path)

    prompts = [
        "alpha beta gamma delta " * 70,
        "red green blue " * 60,
        "north south east west " * 40,
        "orange purple silver gold " * 50,
        "one two three four " * 60,
        "silver bronze copper iron " * 50,
        "black white gray " * 40,
    ]
    for prompt in prompts:
        res = server.make_request("POST", "/completion", data={"prompt": prompt, "cache_prompt": True, "n_predict": 1})
        assert res.status_code == 200
    assert "cache_evict" in log.drain(), log.path

    # The previous prompt is no longer resident. It must survive bounded update() eviction in RAM.
    res = server.make_request("POST", "/completion", data={"prompt": prompts[-2], "cache_prompt": True, "n_predict": 1})
    assert res.status_code == 200
    assert res.body["timings"]["cache_n"] > 0


# Conversations that start with the same system prompt.
# A request that shares only that prefix with a slot does not continue the slot's conversation: it keeps under half of what the slot holds.
SHARED_PREFIX = LONG_PROMPT
TAIL_A = " The knight rode north for many days and many nights." * 12
TAIL_C = " A wizard read old books by the fire every evening." * 12


def _shared_prefix_server(n_slots):
    global server
    server.no_cache_idle_slots = True
    server.n_slots = n_slots
    server.n_ctx = 2048
    server.start()
    return LogReader(server.log_path)


def _one_token(prompt):
    res = server.make_request("POST", "/completion", data={"prompt": prompt, "cache_prompt": True, "n_predict": 1})
    assert res.status_code == 200
    return res


# With an empty slot free, the request takes it: the conversation in the other slot is not saved and cut.
def test_shared_prefix_takes_an_empty_slot():
    log = _shared_prefix_server(3)
    first = _one_token(SHARED_PREFIX + TAIL_A)
    log.drain()
    other = _one_token(SHARED_PREFIX + " A small grey cat slept in the sun all day.")
    content = log.wait_for("selected slot by LRU")
    assert other.body["id_slot"] != first.body["id_slot"]
    assert "an empty slot is free" in content
    assert "selected slot by LCP similarity" not in content
    assert "cache_save reason=saved" not in content
    # the first conversation continues in its slot, from the cards
    again = _one_token(SHARED_PREFIX + TAIL_A + " Then he saw the castle.")
    content = log.wait_for("selected slot by LCP similarity")
    assert again.body["id_slot"] == first.body["id_slot"]
    assert "cache_restore" not in content
    assert again.body["timings"]["cache_n"] >= first.body["timings"]["prompt_n"] - 1


TAIL_E = " A small grey cat slept in the sun all day." * 12


def _held(res):
    return res.body["timings"]["cache_n"] + res.body["timings"]["prompt_n"]


# Cost includes both resident tokens and idle age. The legacy switch keeps LRU.
# The age counts by the chance of a return, which fades over LLAMA_SLOT_VICTIM_RETURN_S seconds (90 by default): half a second here, so a few seconds age a conversation.
def test_shared_prefix_takes_the_slot_that_costs_least_to_cut(monkeypatch):
    monkeypatch.setenv("LLAMA_SLOT_VICTIM_RETURN_S", "0.5")
    for legacy in (None, "1"):
        if legacy is None:
            monkeypatch.delenv("LLAMA_SLOT_VICTIM_LRU_LEGACY", raising=False)
        else:
            monkeypatch.setenv("LLAMA_SLOT_VICTIM_LRU_LEGACY", legacy)
        log = _shared_prefix_server(2)
        long = _one_token(SHARED_PREFIX + TAIL_A * 3)
        short = _one_token(SHARED_PREFIX + TAIL_C)
        assert short.body["id_slot"] != long.body["id_slot"]
        # Refresh both cached prompts in one batch so model load and prefill time do not separate their last uses.
        refreshed = server.make_request("POST", "/completion", data={
            "prompt": [SHARED_PREFIX + TAIL_A * 3, SHARED_PREFIX + TAIL_C],
            "cache_prompt": True, "n_predict": 1,
        })
        assert refreshed.status_code == 200
        assert [item["id_slot"] for item in refreshed.body] == [long.body["id_slot"], short.body["id_slot"]]
        log.drain()
        # Both are recent: the short conversation costs less, but the long one is LRU.
        cut = long if legacy else short
        other = _one_token(SHARED_PREFIX + TAIL_E)
        content = log.wait_for("cache_save reason=saved")
        assert other.body["id_slot"] == cut.body["id_slot"]
        assert ("selected slot by LRU" if legacy else "selected slot by cost") in content
        assert ("selected slot by cost" if legacy else "selected slot by LRU") not in content
        assert re.search(rf"cache_save reason=saved slot={cut.body['id_slot']} tokens=\d+ bytes=\d+ checkpoints=\d+ copies=[1-9]\d* offload_reason=exchange elapsed_ms=", content)
        if legacy is None:
            # Age the long conversation enough to outweigh its size, then refresh the short one: after 6 s its chance of a
            # return is 0.17 + 0.83 / 13 = 0.23, and the refreshed one's is over 0.76 for its first 200 ms, so the long one
            # costs less while it holds under 3.2 times the tokens.
            assert _held(long) < 3 * _held(other)
            time.sleep(6)
            more = _one_token(SHARED_PREFIX + TAIL_E + " Then it woke up.")
            assert more.body["id_slot"] == other.body["id_slot"]
            log.drain()
            third = _one_token(SHARED_PREFIX + " A wizard read a letter and then went to sleep in the tower.")
            content = log.wait_for("cache_save reason=saved")
            assert third.body["id_slot"] == long.body["id_slot"]
            assert "selected slot by cost" in content
        back = _one_token(SHARED_PREFIX + (TAIL_A * 3 if legacy else TAIL_C) + " Then the fire went out.")
        assert back.body["timings"]["cache_n"] >= _held(cut) - 1
        server.stop()


# A few seconds away take little from a conversation's chance of a return (0.97 of it is left after 3 s at the default 90 s),
# so the conversation of twice the size stays and the one just used is cut. LLAMA_SLOT_VICTIM_IDLE_LEGACY=1 divides the tokens
# by the seconds idle instead, and those seconds outweigh the size.
def test_shared_prefix_weighs_idle_seconds_by_the_chance_of_a_return(monkeypatch):
    monkeypatch.delenv("LLAMA_SLOT_VICTIM_LRU_LEGACY", raising=False)
    monkeypatch.delenv("LLAMA_SLOT_VICTIM_RETURN_S", raising=False)
    for legacy in (None, "1"):
        if legacy is None:
            monkeypatch.delenv("LLAMA_SLOT_VICTIM_IDLE_LEGACY", raising=False)
        else:
            monkeypatch.setenv("LLAMA_SLOT_VICTIM_IDLE_LEGACY", legacy)
        log = _shared_prefix_server(2)
        long = _one_token(SHARED_PREFIX + TAIL_A * 3)
        short = _one_token(SHARED_PREFIX + TAIL_C)
        assert short.body["id_slot"] != long.body["id_slot"]
        assert _held(long) > 1.5 * _held(short)
        time.sleep(_held(long) / _held(short) + 0.5)
        more = _one_token(SHARED_PREFIX + TAIL_C + " Then the fire went out.")
        assert more.body["id_slot"] == short.body["id_slot"]
        log.drain()
        third = _one_token(SHARED_PREFIX + TAIL_E)
        content = log.wait_for("cache_save reason=saved")
        assert third.body["id_slot"] == (long if legacy else short).body["id_slot"]
        assert "selected slot by cost" in content
        server.stop()


def _reply(prompt):
    res = server.make_request("POST", "/completion", data={"prompt": prompt, "cache_prompt": True, "n_predict": 8})
    assert res.status_code == 200
    return res


# LLAMA_SLOT_PREFIX_COPY=1: the request that takes an empty slot starts from a copy of the slot it shares the prefix with, and reads only what follows the prefix.
# Both conversations then continue in their slots, and every reply is the one the server gives without the copy.
def test_shared_prefix_is_copied_to_the_empty_slot(monkeypatch):
    replies = []
    for switch in ("0", "1"):
        monkeypatch.setenv("LLAMA_SLOT_PREFIX_COPY", switch)
        log = _shared_prefix_server(3)
        n_shared = len(server.make_request("POST", "/tokenize", data={"content": SHARED_PREFIX}).body["tokens"])
        first = _reply(SHARED_PREFIX + TAIL_A)
        log.drain()
        other = _reply(SHARED_PREFIX + TAIL_C)
        content = log.wait_for("selected slot by LRU")
        assert other.body["id_slot"] != first.body["id_slot"]
        assert "an empty slot is free" in content
        assert "cache_save reason=saved" not in content
        assert ("copied the prompt of slot %d," % first.body["id_slot"] in content) == (switch == "1")
        if switch == "1":
            assert other.body["timings"]["cache_n"] >= n_shared - 2
        else:
            assert other.body["timings"]["cache_n"] == 0
        n_other = other.body["timings"]["cache_n"] + other.body["timings"]["prompt_n"]
        # the slot copied from keeps everything, and the copy keeps what its own request read
        again = _reply(SHARED_PREFIX + TAIL_A + " Then he saw the castle.")
        assert again.body["id_slot"] == first.body["id_slot"]
        assert again.body["timings"]["cache_n"] >= first.body["timings"]["prompt_n"] - 1
        more = _reply(SHARED_PREFIX + TAIL_C + " Then the fire went out.")
        assert more.body["id_slot"] == other.body["id_slot"]
        assert more.body["timings"]["cache_n"] >= n_other - 1
        replies.append([res.body["content"] for res in (first, other, again, more)])
        server.stop()
    assert replies[0] == replies[1]


def test_young_branches_keep_separate_slots(monkeypatch):
    monkeypatch.setenv("LLAMA_SLOT_PREFIX_COPY", "1")
    log = _shared_prefix_server(3)
    prefix = SHARED_PREFIX * 4
    first = _reply(prefix + " The red bird sings.")
    log.drain()
    sibling = _reply(prefix + " The blue cat sleeps.")
    assert sibling.body["id_slot"] != first.body["id_slot"]
    assert "cache_save reason=saved" not in log.drain()
    again = _reply(prefix + " The red bird sings. What happens next?")
    assert again.body["id_slot"] == first.body["id_slot"]
    assert again.body["timings"]["cache_n"] >= first.body["timings"]["prompt_n"] - 1
    assert sibling.body["timings"]["cache_n"] > first.body["timings"]["prompt_n"] // 2


@pytest.mark.parametrize("copy_prefix", [False, True])
def test_editing_the_last_prompt_keeps_its_prefix(monkeypatch, copy_prefix):
    monkeypatch.setenv("LLAMA_SLOT_PREFIX_COPY", "1" if copy_prefix else "0")
    log = _shared_prefix_server(2)
    prefix = SHARED_PREFIX * 6
    first = _reply(prefix + " The red bird sings.")
    log.drain()
    edited = _reply(prefix + " The blue cat sleeps.")
    assert edited.body["timings"]["cache_n"] > first.body["timings"]["prompt_n"] // 2
    assert (edited.body["id_slot"] != first.body["id_slot"]) == copy_prefix
    assert "cache_save reason=saved" not in log.drain()


@pytest.mark.parametrize("async_state", [False, True])
def test_prefix_donor_does_not_choose_the_victim(monkeypatch, async_state):
    monkeypatch.setenv("LLAMA_SLOT_PREFIX_COPY", "1")
    monkeypatch.setenv("LLAMA_STATE_SAVE_ASYNC", "1" if async_state else "0")
    monkeypatch.setenv("LLAMA_STATE_RESTORE_ASYNC", "1" if async_state else "0")
    log = _shared_prefix_server(3)
    prefix = SHARED_PREFIX * 4
    prompts = [prefix + TAIL_A * 2, prefix + TAIL_C, "Once upon a time there was a small cat."]
    held = [_one_token(prompt) for prompt in prompts]
    assert len({res.body["id_slot"] for res in held}) == 3
    refreshed = server.make_request("POST", "/completion", data={
        "prompt": prompts, "cache_prompt": True, "n_predict": 1,
    })
    assert refreshed.status_code == 200
    log.drain()
    branch = _reply(prefix + TAIL_E)
    assert branch.body["id_slot"] == held[2].body["id_slot"]
    n_shared = len(server.make_request("POST", "/tokenize", data={"content": prefix}).body["tokens"])
    assert branch.body["timings"]["cache_n"] >= n_shared - 2
    assert "cache_save reason=saved" in log.drain()
    for prompt, previous in zip(prompts[:2], held[:2]):
        continued = _reply(prompt + " What happens next?")
        assert continued.body["id_slot"] == previous.body["id_slot"]
        assert continued.body["timings"]["cache_n"] >= _held(previous) - 1


def test_restored_input_boundary_uses_the_existing_reuse_rule(monkeypatch, tmp_path):
    monkeypatch.setenv("LLAMA_SLOT_PREFIX_COPY", "1")
    server.slot_save_path = str(tmp_path)
    log = _shared_prefix_server(2)
    prefix = SHARED_PREFIX * 6
    first = _reply(prefix + " The red bird sings.")
    slot = first.body["id_slot"]
    for action in ("save", "restore"):
        res = server.make_request("POST", f"/slots/{slot}?action={action}", data={"filename": "boundary.bin"})
        assert res.status_code == 200
    log.drain()
    edited = _reply(prefix + " The blue cat sleeps.")
    assert edited.body["id_slot"] == slot
    assert edited.body["timings"]["cache_n"] > first.body["timings"]["prompt_n"] // 2
    assert "cache_save reason=saved" not in log.drain()


def test_young_branch_is_saved_when_every_slot_is_occupied(monkeypatch):
    monkeypatch.setenv("LLAMA_SLOT_PREFIX_COPY", "1")
    log = _shared_prefix_server(1)
    prefix = SHARED_PREFIX * 4
    first = _reply(prefix + " The red bird sings.")
    log.drain()
    _reply(prefix + " The blue cat sleeps.")
    assert "cache_save reason=saved" in log.drain()
    again = _reply(prefix + " The red bird sings. What happens next?")
    assert again.body["timings"]["cache_n"] >= first.body["timings"]["prompt_n"] - 1


@pytest.mark.parametrize("cache_prompt", [False, True])
@pytest.mark.parametrize("identical", [False, True])
def test_simultaneous_requests_read_the_shared_prefix_once(monkeypatch, cache_prompt, identical):
    replies = []
    for copy_prefix in (False, True):
        monkeypatch.setenv("LLAMA_SLOT_PREFIX_COPY", "1" if copy_prefix else "0")
        server.no_cache_idle_slots = True
        server.n_slots = 4
        server.n_ctx = 8192
        server.n_batch = 128
        server.n_ubatch = 128
        server.start()
        prefix = SHARED_PREFIX * 6
        n_shared = len(server.make_request("POST", "/tokenize", data={"content": prefix}).body["tokens"])
        tails = [" The red bird sings.", " The blue cat sleeps.", " The green frog jumps."]
        prompts = [prefix + (tails[0] if identical else tail) for tail in tails]
        res = server.make_request("POST", "/completion", data={
            "prompt": prompts, "cache_prompt": cache_prompt, "n_predict": 8,
        })
        assert res.status_code == 200
        assert len(res.body) == len(prompts)
        assert len({item["id_slot"] for item in res.body}) == len(prompts)
        cached = sorted(item["timings"]["cache_n"] for item in res.body)
        if copy_prefix and cache_prompt:
            assert cached[0] == 0
            assert cached[1] >= n_shared - 2
            assert cached[2] >= n_shared - 2
        else:
            assert cached == [0, 0, 0]
        replies.append([item["content"] for item in res.body])
        server.stop()
    assert replies[0] == replies[1]


def test_cancelled_prefix_source_releases_its_waiter(monkeypatch):
    monkeypatch.setenv("LLAMA_SLOT_PREFIX_COPY", "1")
    server.no_cache_idle_slots = True
    server.n_slots = 2
    server.n_ctx = 4096
    server.n_batch = 2
    server.n_ubatch = 2
    server.n_threads = 1
    server.start()
    log = LogReader(server.log_path)
    prefix = SHARED_PREFIX * 8
    result = []
    errors = []

    def finish_follower():
        try:
            result.append(_reply(prefix + " The blue cat sleeps."))
        except Exception as error:
            errors.append(error)

    follower = threading.Thread(target=finish_follower)
    try:
        with requests.post(server.make_url("/completion"), json={
            "prompt": prefix + " The red bird sings.",
            "cache_prompt": True, "n_predict": 256,
            "stream": True, "return_progress": True,
        }, stream=True, timeout=DEFAULT_REQUEST_TIMEOUT) as source:
            assert source.status_code == 200, source.text
            follower.start()
            assert "prefix tokens from slot" in log.wait_for("prefix tokens from slot")
        assert "prefix source ended" in log.wait_for("prefix source ended")
    finally:
        if follower.ident is not None:
            follower.join(timeout=DEFAULT_REQUEST_TIMEOUT)
    assert not follower.is_alive()
    assert not errors
    assert len(result) == 1
    assert result[0].body["timings"]["cache_n"] == 0


# A slot that holds cells another slot holds is never shifted: with the switch a request's n_cache_reuse is ignored.
# The request below repeats the first conversation's tail a few tokens later, which is what cache reuse shifts, and the first conversation then replies as it does without the copy.
def test_copied_prefix_is_not_shifted(monkeypatch):
    replies = []
    for switch in ("0", "1"):
        monkeypatch.setenv("LLAMA_SLOT_PREFIX_COPY", switch)
        log = _shared_prefix_server(3)
        first = _reply(SHARED_PREFIX + TAIL_A)
        log.drain()
        other = server.make_request("POST", "/completion", data={
            "prompt": SHARED_PREFIX + " A wizard read old books by the fire." + TAIL_A,
            "cache_prompt": True,
            "n_predict": 8,
            "n_cache_reuse": 4,
        })
        assert other.status_code == 200
        content = log.wait_for("ignoring n_cache_reuse")
        assert other.body["id_slot"] != first.body["id_slot"]
        assert ("copied the prompt of slot %d," % first.body["id_slot"] in content) == (switch == "1")
        assert ("ignoring n_cache_reuse" in content) == (switch == "1")
        again = _reply(SHARED_PREFIX + TAIL_A + " Then he saw the castle.")
        assert again.body["id_slot"] == first.body["id_slot"]
        assert again.body["timings"]["cache_n"] >= first.body["timings"]["prompt_n"] - 1
        replies.append([res.body["content"] for res in (first, other, again)])
        server.stop()
    assert replies[0] == replies[1]


def _idle_offload_turn(prompt, slot=0, **options):
    response = server.make_request("POST", "/completion", data={
        "prompt": prompt, "id_slot": slot, "cache_prompt": True, "n_predict": 4, **options,
    })
    assert response.status_code == 200
    return response.body


def test_pressure_with_timer_off_preserves_parked_conversation(monkeypatch):
    monkeypatch.delenv("LLAMA_ARG_SLOT_IDLE_OFFLOAD", raising=False)
    server.no_cache_idle_slots = True
    server.cache_ram = -1
    server.n_ctx = 512
    server.n_batch = server.n_ubatch = 128
    server.start()
    for token, slot in ((13, 0), (23, 0), (33, 1)):
        _idle_offload_turn([token] * 350, slot, n_predict=1)
    resumed = _idle_offload_turn([13] * 350 + [42], 1, n_predict=1)
    assert resumed["timings"]["cache_n"] == 350
    assert resumed["timings"]["prompt_n"] == 1


def test_pressure_prefers_unrelated_idle_slot_to_active_prefix_donor(monkeypatch):
    monkeypatch.setenv("LLAMA_SLOT_PREFIX_COPY", "1")
    server.slot_idle_offload = 10
    server.no_cache_idle_slots = True
    server.n_slots = 3
    server.n_ctx = 512
    server.n_batch = server.n_ubatch = 128
    server.start()
    log = LogReader(server.log_path)
    prefix = [33, 34, 35, 36] * 65
    _idle_offload_turn(prefix + [13] * 70, 0, n_predict=1)
    _idle_offload_turn([47] * 115, 1, n_predict=1)
    branch = _idle_offload_turn(prefix + [23] * 150, -1, n_predict=1)
    assert branch["id_slot"] == 2
    assert branch["timings"]["cache_n"] == len(prefix)
    events = log.wait_for("slot_offload slot=1")
    assert re.findall(r"slot_offload slot=(\d+) .*reason=pressure", events) == ["1"]
    assert _idle_offload_turn(prefix + [13] * 70 + [42], 0, n_predict=1)["timings"]["cache_n"] == 330


def _offload_metrics():
    result = server.make_request("GET", "/metrics")
    assert result.status_code == 200, result.body
    return {key: int(re.search(rf"^llamacpp:{key} (\d+)$", result.body, re.MULTILINE)[1])
            for key in ("slots_resident", "slots_offloaded", "prompt_cache_entries", "slot_restores_total")}


def _wait_for_offloaded(count):
    deadline = time.monotonic() + 6
    while time.monotonic() < deadline:
        metrics = _offload_metrics()
        if metrics["slots_offloaded"] == count:
            return metrics
        time.sleep(0.05)
    pytest.fail(f"expected {count} offloaded slots, got {metrics}")


@pytest.mark.parametrize("operation", ["erase", "replace", "resume"])
def test_idle_offload_deduplicated_snapshot_keeps_each_slot_claim(tmp_path, operation):
    server.slot_save_path = str(tmp_path)
    server.server_metrics = server.no_cache_idle_slots = True
    server.n_ctx = 1024
    if operation == "replace":
        server.start()
        _idle_offload_turn([44] * 157, 0, n_predict=1)
        saved = server.make_request("POST", "/slots/0?action=save", data={"filename": "replacement.bin"})
        assert saved.status_code == 200, saved.body
        server.stop()

    server.slot_idle_offload = 1
    server.start()
    prompt = [35] * 140
    for slot in (0, 1):
        _idle_offload_turn(prompt, slot, n_predict=1)
    assert _wait_for_offloaded(2)["prompt_cache_entries"] == 1

    if operation == "erase":
        result = server.make_request("POST", "/slots/0?action=erase")
        assert result.status_code == 200, result.body
        assert result.body["n_erased"] == 140
    elif operation == "replace":
        result = server.make_request("POST", "/slots/0?action=restore", data={"filename": "replacement.bin"})
        assert result.status_code == 200, result.body
        assert result.body["n_restored"] == 157
    else:
        assert _idle_offload_turn(prompt + [73], 0, n_predict=1)["timings"]["cache_n"] == 140
    after = _offload_metrics()
    assert after["slots_offloaded"] == after["prompt_cache_entries"] == 1

    peer = server.make_request("POST", "/slots/1?action=save", data={"filename": "peer.bin"})
    assert peer.status_code == 200, peer.body
    assert peer.body["n_saved"] == 140
    assert _idle_offload_turn(prompt + [74], 1, n_predict=1)["timings"]["cache_n"] == 140
    assert _offload_metrics()["prompt_cache_entries"] == 0


def test_idle_offload_exports_snapshot_without_free_kv(tmp_path):
    server.slot_save_path = str(tmp_path)
    server.server_metrics = server.no_cache_idle_slots = True
    server.slot_idle_offload = 2
    server.n_ctx = 512
    server.n_batch = server.n_ubatch = 128
    server.start()
    prompt = [35] * 350
    _idle_offload_turn(prompt, 0, n_predict=1)
    warm = server.make_request("POST", "/slots/0?action=save", data={"filename": "warm.bin"})
    assert warm.status_code == 200, warm.body
    _wait_for_offloaded(1)
    _idle_offload_turn([44] * 350, 1, n_predict=1)
    before = _offload_metrics()
    assert before["slots_resident"] == before["slots_offloaded"] == 1

    saved = server.make_request("POST", "/slots/0?action=save", data={"filename": "parked.bin"})
    assert saved.status_code == 200, saved.body
    assert saved.body["n_saved"] == 350
    assert saved.body["n_written"] == warm.body["n_written"]
    assert _offload_metrics() == before

    server.stop()
    server.slot_idle_offload = None
    server.start()
    restored = server.make_request("POST", "/slots/0?action=restore", data={"filename": "parked.bin"})
    assert restored.status_code == 200, restored.body
    assert restored.body["n_restored"] == 350
    resumed = _idle_offload_turn(prompt + [42], 0, n_predict=1)
    assert resumed["timings"]["cache_n"] == 350
    assert resumed["timings"]["prompt_n"] == 1


def test_idle_offload_default_off():
    server.no_cache_idle_slots = True
    server.start()
    log = LogReader(server.log_path)
    _idle_offload_turn(LONG_PROMPT)
    time.sleep(1.2)
    again = _idle_offload_turn(LONG_PROMPT + " Then he saw the castle.")
    assert again["timings"]["cache_n"] > 0
    assert "slot_offload" not in log.drain()


def test_idle_offload_timer_restores_continuation(monkeypatch):
    monkeypatch.setenv("LLAMA_STATE_SAVE_ASYNC", "0")
    server.no_cache_idle_slots = True
    extension = LONG_PROMPT + " Then he saw the castle."
    server.start()
    _idle_offload_turn(LONG_PROMPT)
    expected = _idle_offload_turn(extension)
    server.stop()

    server.slot_idle_offload = 1
    server.start()
    log = LogReader(server.log_path)
    begin = time.monotonic()
    _idle_offload_turn(LONG_PROMPT)
    parked = log.wait_for("slot_offload slot=0")
    assert "cache_save reason=saving slot=0" in parked
    assert re.search(r"slot_offload slot=0 tokens=\d+ bytes=[1-9]\d* reason=idle elapsed_ms=", parked)
    assert time.monotonic() - begin >= 1
    resumed = _idle_offload_turn(extension)
    assert resumed["content"] == expected["content"]
    assert resumed["timings"]["cache_n"] == expected["timings"]["cache_n"] > 0
    assert re.search(r"cache_restore reason=restored slot=0 .*offload_reason=idle elapsed_ms=",
                     log.wait_for("cache_restore reason=restored"))


def test_idle_offload_one_copy_at_a_time():
    server.slot_idle_offload = 1
    server.no_cache_idle_slots = True
    server.n_slots = 3
    server.start()
    log = LogReader(server.log_path)
    for slot, prompt in enumerate((LONG_PROMPT, OTHER_PROMPT, "An unrelated prompt.")):
        _idle_offload_turn(prompt, slot)
    events = log.wait_for("slot_offload slot=2")
    assert re.findall(r"cache_save reason=saving slot=(\d+)|slot_offload slot=(\d+)", events) == [
        ("0", ""), ("", "0"), ("1", ""), ("", "1"), ("2", ""), ("", "2"),
    ]


def test_idle_offload_skips_slots_with_active_sharers(monkeypatch):
    monkeypatch.setenv("LLAMA_SLOT_PREFIX_COPY", "1")
    server.slot_idle_offload = 1
    server.no_cache_idle_slots = True
    server.n_ctx = 8192
    server.n_batch = 2
    server.n_ubatch = 2
    server.n_threads = 1
    server.start()
    log = LogReader(server.log_path)
    prefix = SHARED_PREFIX * 3
    long_branch = server.make_request("POST", "/tokenize", data={"content": prefix + TAIL_C * 5, "add_special": True})
    assert long_branch.status_code == 200
    first = _one_token(prefix + TAIL_A)
    first_id = first.body["id_slot"]
    deadline = time.monotonic() + 1
    log.drain()
    time.sleep(0.75)
    # The sharer starts before the deadline and reads a long suffix within the model's 2048-token context.
    second = _idle_offload_turn(long_branch.body["tokens"][:1900], n_predict=96, ignore_eos=True, id_slot=-1)
    assert time.monotonic() > deadline
    second_id = second["id_slot"]
    events = log.wait_for(f"slot_offload slot={first_id}")
    assert f"copied the prompt of slot {first_id}," in events
    assert second_id != first_id
    first_offload = events.index(f"slot_offload slot={first_id}")
    assert re.search(rf"slot +release: id {second_id:2} .*stop processing", events[:first_offload])


def test_idle_offload_drops_oldest_when_cache_is_full():
    server.slot_idle_offload = 1
    server.server_metrics = True
    server.no_cache_idle_slots = True
    server.cache_ram = 1
    server.n_ctx = 2048
    server.start()
    log = LogReader(server.log_path)
    for slot, prompt in enumerate((LONG_PROMPT * 9, OTHER_PROMPT * 9)):
        _idle_offload_turn(prompt, slot)
    events = log.wait_for("slot_offload slot=1")
    assert len(re.findall(r"slot_offload slot=\d+", events)) == 2
    assert "cache_evict reason=admission" in events
    result = server.make_request("GET", "/metrics")
    assert result.status_code == 200
    assert "llamacpp:prompt_cache_evictions_total 1\n" in result.body


def test_idle_offload_keeps_resident_state_when_snapshot_cannot_fit():
    server.slot_idle_offload = 1
    server.no_cache_idle_slots = True
    server.cache_ram = 1
    server.n_ctx = 4096
    server.start()
    log = LogReader(server.log_path)
    prompt = LONG_PROMPT * 10
    first = _idle_offload_turn(prompt)
    assert "exceeds cache size limit" in log.wait_for("exceeds cache size limit")
    time.sleep(0.25)
    events = log.drain()
    assert "slot_offload slot=0" not in events
    assert "exceeds cache size limit" not in events
    assert _idle_offload_turn(prompt + " Then he saw the castle.")["timings"]["cache_n"] >= first["timings"]["prompt_n"] - 1


def test_idle_offload_inkling_dspark_continuation(tmp_path, monkeypatch):
    import inkling_fixture as fx

    monkeypatch.setenv("LLAMA_ARG_CHECKPOINT_EVERY", "16")
    server.model_hf_file = server.model_hf_repo = None
    server.model_file = fx.write_model(str(tmp_path))
    server.model_draft = str(tmp_path / "draft.gguf")
    fx.write_dspark_draft(server.model_draft, server.model_file)
    server.spec_type = "draft-dspark"
    server.spec_draft_n_max = 3
    server.slot_save_path = str(tmp_path)
    server.no_cache_idle_slots = True
    server.n_slots = 1
    server.n_ctx = 512
    tokens = [3 + (i * 17) % 80 for i in range(96)]

    def complete(prompt):
        return _idle_offload_turn(prompt, n_predict=8, ignore_eos=True, return_tokens=True)

    server.start()
    first = complete(tokens)
    extension = tokens + first["tokens"] + [14, 51, 27]
    expected = complete(extension)
    server.stop()

    server.slot_idle_offload = 1
    server.start()
    log = LogReader(server.log_path)
    assert complete(tokens)["tokens"] == first["tokens"]
    assert "reason=idle" in log.wait_for("slot_offload slot=0")
    saved = server.make_request("POST", "/slots/0?action=save", data={"filename": "inkling.bin"})
    assert saved.status_code == 200, saved.body
    restored = complete(extension)
    assert restored["tokens"] == expected["tokens"]
    assert restored["timings"]["cache_n"] == expected["timings"]["cache_n"] >= len(tokens)

    server.stop()
    server.slot_idle_offload = None
    server.start()
    loaded = server.make_request("POST", "/slots/0?action=restore", data={"filename": "inkling.bin"})
    assert loaded.status_code == 200, loaded.body
    assert loaded.body["n_restored"] == saved.body["n_saved"]
    restored = complete(extension)
    assert restored["tokens"] == expected["tokens"]
    assert restored["timings"]["cache_n"] == expected["timings"]["cache_n"]


PIN_PATH = "/prefix-cache"
PIN_KEY = {"Authorization": "Bearer test-prefix-cache"}
PIN_TOKENS = [3 + (17 * i) % 80 for i in range(300)]
PIN_SUFFIX = [14, 51, 27]


def _pin_server(monkeypatch, limit):
    if limit:
        monkeypatch.setenv("LLAMA_ARG_PREFIX_CACHE_PINS", str(limit))
    else:
        monkeypatch.delenv("LLAMA_ARG_PREFIX_CACHE_PINS", raising=False)
    monkeypatch.setenv("LLAMA_SLOT_PREFIX_COPY", "1")
    server.n_ctx = 2048
    server.n_threads = 2
    server.no_cache_idle_slots = True
    server.api_key = "test-prefix-cache"
    server.server_metrics = True


def _pins():
    res = server.make_request("GET", PIN_PATH, headers=PIN_KEY)
    assert res.status_code == 200
    return res.body["pins"]


def _set_pin(tokens):
    res = server.make_request("POST", PIN_PATH, data={"tokens": tokens}, headers=PIN_KEY)
    assert res.status_code == 200
    return res.body


def _pin_turn(tokens, **options):
    res = server.make_request("POST", "/completion", headers=PIN_KEY, data={
        "prompt": tokens, "cache_prompt": True, "n_predict": 4, "return_tokens": True, **options,
    })
    assert res.status_code == 200
    return res.body


@pytest.mark.parametrize("limit", [0, 2])
def test_prefix_pin_detected_on_donor_copy(monkeypatch, limit):
    _pin_server(monkeypatch, limit)
    server.start()
    log = LogReader(server.log_path)
    _pin_turn(PIN_TOKENS + [81, 82])
    second = _pin_turn(PIN_TOKENS + PIN_SUFFIX)
    assert second["timings"]["cache_n"] == len(PIN_TOKENS)
    if limit:
        assert "prefix_pin action=create" in log.wait_for("prefix_pin action=create")
        assert [pin["tokens"] for pin in _pins()] == [len(PIN_TOKENS)]
    else:
        assert "prefix_pin action=" not in log.drain()
        assert server.make_request("GET", PIN_PATH, headers=PIN_KEY).status_code == 501


def test_prefix_pin_detected_on_live_copy(monkeypatch):
    _pin_server(monkeypatch, 2)
    server.n_batch = server.n_ubatch = 64
    server.start()
    replies = _pin_turn([PIN_TOKENS + [81, 82], PIN_TOKENS + PIN_SUFFIX])
    assert sorted(reply["timings"]["cache_n"] for reply in replies) == [0, len(PIN_TOKENS)]
    assert [pin["tokens"] for pin in _pins()] == [len(PIN_TOKENS)]


def test_prefix_pin_detected_survives_offload_and_cache_churn(monkeypatch):
    _pin_server(monkeypatch, 2)
    server.cache_ram = 1
    server.start()
    expected = _pin_turn(PIN_TOKENS + PIN_SUFFIX, cache_prompt=False)
    server.stop()

    server.slot_idle_offload = 1
    server.start()
    log = LogReader(server.log_path)
    _pin_turn(PIN_TOKENS + [81, 82])
    _pin_turn(PIN_TOKENS + [83, 84])
    events = log.wait_for("slot_offload slot=1")
    assert "slot_offload slot=0" in events
    assert "reason=idle" in events
    for i in range(2):
        _pin_turn([90 + i] * 400, id_slot=0)
        assert "slot_offload slot=0" in log.wait_for("slot_offload slot=0")
    stats = server.make_request("GET", "/metrics", headers=PIN_KEY).body
    assert "llamacpp:prompt_cache_pins 1\n" in stats
    assert re.search(r"llamacpp:prompt_cache_evictions_total [1-9]\d*", stats)
    assert re.search(r"llamacpp:prompt_cache_pin_bytes [1-9]\d*", stats)

    restored = _pin_turn(PIN_TOKENS + PIN_SUFFIX)
    assert restored["timings"]["prompt_n"] == len(PIN_SUFFIX)
    assert restored["tokens"] == expected["tokens"]
    assert "llamacpp:prompt_cache_pin_hits_total 1\n" in server.make_request("GET", "/metrics", headers=PIN_KEY).body


def test_prefix_pin_parallel_requests_share_restored_cells(monkeypatch):
    _pin_server(monkeypatch, 2)
    monkeypatch.setenv("LLAMA_KV_CACHE_DEBUG", "1")
    server.n_slots = 3
    server.slot_idle_offload = 1
    server.start()
    _set_pin(PIN_TOKENS)
    log = LogReader(server.log_path)
    assert "reason=idle" in log.wait_for("slot_offload slot=0")

    tails = [[81, 82], [83, 84], [85, 86]]
    results = _pin_turn([PIN_TOKENS + tail for tail in tails], n_predict=8, ignore_eos=True)
    assert [res["timings"]["prompt_n"] for res in results] == [len(tail) for tail in tails]
    events = log.drain()
    cells = [int(n) for n in re.findall(r"find_slot: stream\[0\].*used =\s*(\d+)", events)]
    assert cells and max(cells) <= len(PIN_TOKENS) + sum(map(len, tails)) + 3 * 8
    assert events.count("prefix_pin action=hit") == 1


def _pin_inkling(tmp_path):
    import inkling_fixture as fx

    server.model_hf_file = server.model_hf_repo = None
    server.model_file = fx.write_model(str(tmp_path))
    server.model_draft = str(tmp_path / "draft.gguf")
    fx.write_dspark_draft(server.model_draft, server.model_file)
    server.spec_type = "draft-dspark"
    server.spec_draft_n_max = 3
    server.override_kv = "inkling2.context_length=int:1024"


def test_prefix_pin_detected_at_exact_hybrid_fork(tmp_path, monkeypatch):
    _pin_server(monkeypatch, 2)
    _pin_inkling(tmp_path)
    server.n_slots = 4
    server.n_batch = server.n_ubatch = 64
    server.slot_save_path = str(tmp_path)
    prompt = PIN_TOKENS + PIN_SUFFIX
    server.start()
    cold = _pin_turn(prompt, cache_prompt=False, ignore_eos=True)
    server.stop()
    server.start()
    _pin_turn(PIN_TOKENS + [81, 82], ignore_eos=True)
    _pin_turn(PIN_TOKENS + [83, 84, 85], ignore_eos=True)
    assert [pin["tokens"] for pin in _pins()] == [len(PIN_TOKENS)]
    for slot in range(server.n_slots):
        res = server.make_request("POST", f"/slots/{slot}?action=erase", data={}, headers=PIN_KEY)
        assert res.status_code == 200
    restored = _pin_turn(prompt, ignore_eos=True)
    assert restored["timings"]["prompt_n"] == len(PIN_SUFFIX)
    assert restored["tokens"] == cold["tokens"]


def test_prefix_pin_resident_use_refreshes_lru(monkeypatch):
    _pin_server(monkeypatch, 2)
    server.n_slots = 4
    server.start()
    first = _set_pin(PIN_TOKENS)
    _set_pin([91] * 180)
    warm = _pin_turn(PIN_TOKENS + PIN_SUFFIX)
    assert warm["timings"]["cache_n"] == len(PIN_TOKENS)
    assert next(pin["hits"] for pin in _pins() if pin["id"] == first["id"]) == 0
    third = _set_pin([92] * 130)
    assert {pin["id"] for pin in _pins()} == {first["id"], third["id"]}


def test_prefix_pin_prefill_yields_the_only_slot(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    _pin_server(monkeypatch, 2)
    server.n_slots = 1
    server.n_threads = 1
    server.n_batch = server.n_ubatch = 8
    server.start()
    log = LogReader(server.log_path)
    log.drain()
    with ThreadPoolExecutor(max_workers=2) as pool:
        background = pool.submit(_set_pin, PIN_TOKENS * 5)
        assert "new prompt," in log.wait_for("new prompt,")
        assert not background.done()
        result = _pin_turn([12, 18, 33], n_predict=1)
        assert result["timings"]["prompt_n"] == 3
        background.result()
    events = log.drain()
    assert "no slot is available, defer task" not in events
    assert events.index("stop processing: n_tokens = 3,") < events.index("prefix_pin action=create")


def test_prefix_pin_rejects_empty_text(monkeypatch):
    _pin_server(monkeypatch, 2)
    server.start()
    assert server.make_request("POST", PIN_PATH, data={"content": ""}, headers=PIN_KEY).status_code == 400


def test_prefix_pin_shared_checkpoint_fits_idle_budget(tmp_path, monkeypatch):
    _pin_server(monkeypatch, 2)
    _pin_inkling(tmp_path)
    server.cache_ram = 1
    server.n_ctx = 1536
    server.n_batch = server.n_ubatch = 64
    server.slot_idle_offload = 1
    server.start()

    prefix = PIN_TOKENS[:208]
    log = LogReader(server.log_path)
    pin = _set_pin(prefix)
    assert "reason=idle" in log.wait_for("slot_offload slot=0")
    _pin_turn(prefix + PIN_SUFFIX, n_predict=1, ignore_eos=True, id_slot=0)
    assert "reason=idle" in log.wait_for("slot_offload slot=0")
    stats = server.make_request("GET", "/metrics", headers=PIN_KEY).body
    assert "llamacpp:slots_resident 0\n" in stats
    assert "llamacpp:prompt_cache_entries 2\n" in stats
    charged = int(re.search(r"llamacpp:prompt_cache_bytes (\d+)", stats).group(1))
    assert pin["bytes"] < charged <= 1024 * 1024


def test_prefix_pin_runtime_set_delete_and_limit(tmp_path, monkeypatch):
    _pin_server(monkeypatch, 1)
    _pin_inkling(tmp_path)
    server.slot_idle_offload = 1
    server.n_ctx = 512
    server.n_slots = 1
    prefix = PIN_TOKENS[:96]
    server.start()
    expected = _pin_turn(prefix + PIN_SUFFIX, cache_prompt=False, ignore_eos=True)
    server.stop()
    server.start()

    log = LogReader(server.log_path)
    assert server.make_request("POST", PIN_PATH, data={"tokens": prefix}).status_code == 401
    pin = _set_pin(prefix)
    assert "reason=idle" in log.wait_for("slot_offload slot=0")
    restored = _pin_turn(prefix + PIN_SUFFIX, ignore_eos=True)
    assert restored["timings"]["prompt_n"] == len(PIN_SUFFIX)
    assert restored["tokens"] == expected["tokens"]
    assert "prefix_pin action=hit" in log.wait_for("prefix_pin action=hit")

    newer = _set_pin([77] * 80)
    assert newer["id"] != pin["id"]
    assert [entry["id"] for entry in _pins()] == [newer["id"]]
    assert server.make_request("DELETE", f"{PIN_PATH}/{newer['id']}", headers=PIN_KEY).status_code == 200
    assert _pins() == []
