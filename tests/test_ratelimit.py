from src.server.ratelimit import TokenBucketLimiter


def test_refills_over_time():
    now = [0.0]
    lim = TokenBucketLimiter(per_minute=60, burst=1, clock=lambda: now[0])
    assert lim.allow("a")[0] is True
    ok, retry = lim.allow("a")
    assert ok is False and retry > 0
    now[0] += 1.0  # 60/min = 1 token per second
    assert lim.allow("a")[0] is True
