import pytest
from fastapi.testclient import TestClient

from assistant.api.main import create_app
from assistant.config import RateLimit, Settings
from assistant.errors import RateLimitedError
from assistant.security.auth import ROLES, User, create_access_token
from assistant.security.rate_limit import RateLimitedUser, RateLimiter, TokenBucket

from conftest import TEST_JWT_SECRET


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def limited_settings(**limits: str) -> Settings:
    """Settings with small limits, e.g. viewer="3/60"."""
    return Settings(
        _env_file=None,
        jwt_secret=TEST_JWT_SECRET,
        **{f"rate_limit_{role}": value for role, value in limits.items()},
    )


def user(role: str = "viewer", username: str | None = None) -> User:
    return User(username=username or f"demo-{role}", role=role)


@pytest.fixture
def clock() -> FakeClock:
    return FakeClock()


def allowed(limiter: RateLimiter, who: User) -> bool:
    try:
        limiter.check(who)
    except RateLimitedError:
        return False
    return True


def retry_after(limiter: RateLimiter, who: User) -> int:
    with pytest.raises(RateLimitedError) as raised:
        limiter.check(who)
    return raised.value.retry_after


# --- the bucket


def test_bucket_allows_capacity_requests_then_refuses(clock):
    limiter = RateLimiter(limited_settings(viewer="3/60"), clock)

    assert [allowed(limiter, user()) for _ in range(4)] == [True, True, True, False]


def test_bucket_refills_over_time(clock):
    limiter = RateLimiter(limited_settings(viewer="3/60"), clock)  # 1 token every 20 s
    for _ in range(3):
        limiter.check(user())

    clock.advance(19)
    assert not allowed(limiter, user())
    clock.advance(1)
    assert allowed(limiter, user())
    assert not allowed(limiter, user())


def test_bucket_never_refills_past_capacity(clock):
    limiter = RateLimiter(limited_settings(viewer="3/60"), clock)

    clock.advance(3600)

    assert [allowed(limiter, user()) for _ in range(4)] == [True, True, True, False]


def test_refused_requests_do_not_use_tokens(clock):
    limiter = RateLimiter(limited_settings(viewer="3/60"), clock)
    for _ in range(3):
        limiter.check(user())
    for _ in range(5):
        assert not allowed(limiter, user())

    clock.advance(20)

    assert allowed(limiter, user())


def test_token_bucket_reports_the_wait():
    bucket = TokenBucket(RateLimit(capacity=2, refill_seconds=10), now=0.0)  # 1 token / 5 s

    assert bucket.take(0.0) == 0
    assert bucket.take(0.0) == 0
    assert bucket.take(0.0) == pytest.approx(5.0)
    assert bucket.take(3.0) == pytest.approx(2.0)


def test_clock_going_backwards_does_not_add_tokens(clock):
    limiter = RateLimiter(limited_settings(viewer="1/60"), clock)
    limiter.check(user())

    clock.advance(-100)

    assert not allowed(limiter, user())


# --- retry_after


def test_retry_after_is_whole_seconds_until_the_next_token(clock):
    limiter = RateLimiter(limited_settings(viewer="3/60"), clock)  # 1 token every 20 s
    for _ in range(3):
        limiter.check(user())

    assert retry_after(limiter, user()) == 20
    clock.advance(12.5)
    assert retry_after(limiter, user()) == 8  # 7.5 s, rounded up


def test_retry_after_is_at_least_one_second(clock):
    limiter = RateLimiter(limited_settings(viewer="3/60"), clock)
    for _ in range(3):
        limiter.check(user())

    clock.advance(19.9)

    assert retry_after(limiter, user()) == 1


def test_waiting_retry_after_is_enough(clock):
    limiter = RateLimiter(limited_settings(viewer="7/60"), clock)  # an uneven refill rate
    for _ in range(7):
        limiter.check(user())

    clock.advance(retry_after(limiter, user()))

    assert allowed(limiter, user())


# --- per user and per role


def test_users_have_separate_buckets(clock):
    limiter = RateLimiter(limited_settings(viewer="2/60"), clock)
    alice, bob = user(username="alice"), user(username="bob")
    for _ in range(2):
        limiter.check(alice)

    assert not allowed(limiter, alice)
    assert [allowed(limiter, bob) for _ in range(3)] == [True, True, False]


def test_limits_differ_per_role(clock):
    limiter = RateLimiter(limited_settings(viewer="2/60", analyst="4/60", admin="6/60"), clock)

    granted = {}
    for role in ROLES:
        granted[role] = 0
        while allowed(limiter, user(role)):
            granted[role] += 1

    assert granted == {"viewer": 2, "analyst": 4, "admin": 6}


def test_default_limits_follow_the_settings(clock):
    limiter = RateLimiter(Settings(_env_file=None), clock)

    for role, capacity in {"viewer": 10, "analyst": 20, "admin": 40}.items():
        assert sum(allowed(limiter, user(role)) for _ in range(capacity + 5)) == capacity


# --- the dependency and the 429 response


@pytest.fixture
def limited(clock) -> tuple[TestClient, Settings]:
    """An app with a 2-request viewer limit and a route that uses the dependency."""

    settings = limited_settings(viewer="2/60")
    app = create_app(settings)
    app.state.rate_limiter = RateLimiter(settings, clock)

    @app.post("/limited")
    def limited_route(user: RateLimitedUser):
        return {"user": user.username}

    return TestClient(app), settings


def bearer(settings: Settings, username: str, role: str) -> dict[str, str]:
    token = create_access_token(User(username=username, role=role), settings)
    return {"Authorization": f"Bearer {token}"}


def test_route_returns_429_with_header_and_body(limited):
    client, settings = limited
    headers = bearer(settings, "viewer", "viewer")

    assert [client.post("/limited", headers=headers).status_code for _ in range(2)] == [200, 200]
    response = client.post("/limited", headers=headers)

    assert response.status_code == 429
    body = response.json()
    assert body["code"] == "rate_limited"
    assert body["retry_after"] == 30
    assert response.headers["Retry-After"] == str(body["retry_after"])
    assert "30 seconds" in body["message"]


def test_route_recovers_after_retry_after(limited, clock):
    client, settings = limited
    headers = bearer(settings, "viewer", "viewer")
    for _ in range(2):
        client.post("/limited", headers=headers)
    wait = client.post("/limited", headers=headers).json()["retry_after"]

    clock.advance(wait)

    assert client.post("/limited", headers=headers).status_code == 200


def test_auth_runs_before_the_limit(limited):
    client, _ = limited

    for _ in range(5):
        response = client.post("/limited")
        assert response.status_code == 401


def test_rate_limit_is_logged_with_the_user(limited, logs):
    client, settings = limited
    headers = bearer(settings, "viewer", "viewer")
    for _ in range(3):
        client.post("/limited", headers=headers)

    (line,) = logs.events("rate_limited")
    assert line["user"] == "viewer"
    assert line["retry_after"] == 30


def test_each_app_has_its_own_limiter(settings):

    assert create_app(settings).state.rate_limiter is not create_app(settings).state.rate_limiter
