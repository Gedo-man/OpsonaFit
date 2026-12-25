from starlette.requests import Request

from opsonafit.api.ratelimit import SlidingWindowLimiter, client_key


def request(xff: str | None = None, peer: str = "10.0.0.1") -> Request:
    headers = [(b"x-forwarded-for", xff.encode())] if xff is not None else []
    return Request({"type": "http", "headers": headers, "client": (peer, 1234)})


def test_spoofed_first_entry_is_ignored():
    # The visitor sent "1.2.3.4"; the proxy appended the real address.
    assert client_key(request("1.2.3.4, 203.0.113.7")) == "203.0.113.7"
    assert client_key(request("203.0.113.7")) == "203.0.113.7"


def test_two_proxies_take_the_second_entry_from_the_end():
    assert client_key(request("1.2.3.4, 203.0.113.7, 10.1.1.1"), trusted_hops=2) == "203.0.113.7"


def test_zero_hops_uses_the_connecting_address():
    assert client_key(request("1.2.3.4"), trusted_hops=0) == "10.0.0.1"
    assert client_key(request()) == "10.0.0.1"


def test_changing_the_header_does_not_escape_the_limit():
    limiter = SlidingWindowLimiter(2, 60)
    keys = [client_key(request(f"9.9.9.{i}, 203.0.113.7")) for i in range(3)]
    assert [limiter.allow(k, now=0) for k in keys] == [True, True, False]
