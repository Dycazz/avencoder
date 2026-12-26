import pytest

from tests.fake_llama import FakeLlama
from vm.reader import Reader, ReaderError, check_local, root_url


@pytest.mark.parametrize("url", ["http://8.8.8.8/v1", "http://1.1.1.1:4000/v1", "https://[2606:4700::1111]/v1"])
def test_public_addresses_are_refused(url):
    with pytest.raises(ReaderError, match="not this PC or the local network"):
        check_local(url)


@pytest.mark.parametrize("url", ["http://127.0.0.1:8080/v1", "http://localhost:8080/v1", "http://192.168.1.20:8080/v1", "http://[::1]:8080/v1"])
def test_local_addresses_are_allowed(url):
    assert check_local(url)


def test_root_url():
    assert root_url("http://127.0.0.1:8080/v1/") == "http://127.0.0.1:8080"
    assert root_url("http://127.0.0.1:8080") == "http://127.0.0.1:8080"


def test_a_server_without_llama_props_is_refused():
    # Stands in for a local proxy such as LiteLLM, which could forward frames to a hosted model.
    with FakeLlama(props=None) as fake:
        reader = Reader("test", fake.url, timeout=5)
        with pytest.raises(ReaderError, match="llama-server"):
            reader.chat("hello")
        assert fake.requests == []  # nothing was sent


def test_a_server_whose_props_look_wrong_is_refused():
    with FakeLlama(props={"object": "list", "data": []}) as fake:
        with pytest.raises(ReaderError, match="didn't answer like llama.cpp"):
            Reader("test", fake.url, timeout=5).connect()
        assert fake.requests == []


def test_chat_sends_images_before_text_and_reads_usage():
    with FakeLlama(answer="a red circle") as fake:
        reader = Reader("test", fake.url, timeout=5)
        reply = reader.chat("what is this?", images=["data:image/jpeg;base64,AAAA"], max_tokens=50)
        assert reply.text == "a red circle"
        assert reply.prompt_tokens == 3 + 920
        body = fake.requests[0]["body"]
        assert [part["type"] for part in body["messages"][0]["content"]] == ["image_url", "text"]
        assert body["temperature"] == 0.0 and body["max_tokens"] == 50
        info = reader.info()
        assert info == {
            "model_path": "/models/Qwen3VL-8B-Instruct-Q4_K_M.gguf",
            "build": "b9999-abc1234",
            "context": 16384,
            "vision": True,
            "router": False,
        }


def test_nothing_running_gives_a_hint():
    reader = Reader("test", "http://127.0.0.1:9/v1", timeout=2)
    with pytest.raises(ReaderError, match="vm reader start"):
        reader.connect()
