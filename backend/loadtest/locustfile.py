"""Load test: simulated employees asking questions, searching and browsing.

    pip install -e ".[loadtest]"
    export LOADTEST_EMAIL=eval-staff@example.com LOADTEST_PASSWORD=...
    locust -f loadtest/locustfile.py --host http://localhost:8000 --headless \\
        --users 20 --spawn-rate 2 --run-time 5m --csv ../eval/reports/loadtest/run
    python loadtest/summarise.py ../eval/reports/loadtest/run

Each user mostly asks questions (a new conversation, sometimes a follow-up), sometimes runs a
reranked search, and occasionally browses the library, with 2-6 s between actions. Besides
Locust's per-request statistics, an answer reports two timings of its own:

    chat: first token     question sent -> first answer text (what the user waits for)
    chat: complete        question sent -> `done` event
    chat: sources         question sent -> `sources` event (retrieval done)

An answer that ends in an `error` event counts as a failure even though the HTTP status is 200.
Run the API with LLM_PROVIDER=simulated to measure this system without spending on Claude,
and raise RATE_LIMIT_CHAT_PER_MINUTE / RATE_LIMIT_SEARCH_PER_MINUTE: every user shares one
account, which the per-user limits would otherwise throttle (docs/performance.md).
"""

import json
import os
import random
import threading
import time
from pathlib import Path
from typing import Any

from locust import HttpUser, between, events, task
from locust.env import Environment

QUESTIONS_FILE = Path(
    os.environ.get(
        "LOADTEST_QUESTIONS",
        Path(__file__).resolve().parents[2] / "eval" / "datasets" / "qa.jsonl",
    )
)
FOLLOW_UPS = ["Can you say more about that?", "Are there any exceptions?", "Where is that stated?"]


def _questions() -> list[str]:
    lines = QUESTIONS_FILE.read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["question"] for line in lines if line.strip()]


QUESTIONS = _questions()


class _Token:
    """One sign-in shared by every simulated user; renewed when it expires."""

    def __init__(self) -> None:
        self.value: str | None = None
        self._lock = threading.Lock()

    def get(self, user: HttpUser, *, renew: bool = False) -> str:
        with self._lock:
            if self.value is None or renew:
                response = user.client.post(
                    "/auth/login",
                    data={
                        "username": os.environ["LOADTEST_EMAIL"],
                        "password": os.environ["LOADTEST_PASSWORD"],
                    },
                    name="/auth/login",
                )
                response.raise_for_status()
                self.value = response.json()["access_token"]
            return self.value


TOKEN = _Token()


@events.init_command_line_parser.add_listener
def _check_environment(parser: Any) -> None:
    missing = [v for v in ("LOADTEST_EMAIL", "LOADTEST_PASSWORD") if not os.environ.get(v)]
    if missing:
        raise SystemExit(f"Set {', '.join(missing)} (an account that can read the corpus).")


class Employee(HttpUser):
    wait_time = between(2, 6)

    def on_start(self) -> None:
        self.headers = {"Authorization": f"Bearer {TOKEN.get(self)}"}
        self.conversation: str | None = None

    def _authorised(self, method: str, path: str, **kw: Any) -> Any:
        response = self.client.request(method, path, headers=self.headers, **kw)
        if response.status_code == 401:  # token expired mid-run
            self.headers = {"Authorization": f"Bearer {TOKEN.get(self, renew=True)}"}
            response = self.client.request(method, path, headers=self.headers, **kw)
        return response

    def _ask(self, question: str) -> None:
        if self.conversation is None:
            created = self._authorised("POST", "/chat", json={}, name="/chat")
            if created.status_code != 201:
                return
            self.conversation = created.json()["id"]
        started = time.perf_counter()
        marks: dict[str, float] = {}
        error: str | None = None
        size = 0
        response = self._authorised(
            "POST",
            f"/chat/{self.conversation}/messages",
            json={"content": question},
            stream=True,  # recorded by Locust when the headers arrive; the body is read below
            name="/chat/[id]/messages",
        )
        try:
            if response.status_code != 200:
                return  # already recorded as a failed request
            event = None
            for line in response.iter_lines(decode_unicode=True):
                size += len(line or "")
                if not line:
                    continue
                if line.startswith("event:"):
                    event = line.removeprefix("event:").strip()
                    now = (time.perf_counter() - started) * 1000
                    if event == "sources":
                        marks.setdefault("sources", now)
                    elif event == "delta":
                        marks.setdefault("first token", now)
                    elif event == "done":
                        marks["complete"] = now
                elif line.startswith("data:") and event == "error":
                    error = json.loads(line.removeprefix("data:")).get("code", "error")
        finally:
            response.close()
        for name in ("sources", "first token", "complete"):
            failed = error is not None or (name == "complete" and name not in marks)
            self.environment.events.request.fire(
                request_type="SSE",
                name=f"chat: {name}",
                response_time=marks.get(name, (time.perf_counter() - started) * 1000),
                response_length=size,
                exception=RuntimeError(error or "no done event") if failed else None,
                context={},
            )

    @task(6)
    def ask_new_question(self) -> None:
        self.conversation = None
        self._ask(random.choice(QUESTIONS))

    @task(2)
    def ask_follow_up(self) -> None:
        if self.conversation is None:
            self._ask(random.choice(QUESTIONS))
        self._ask(random.choice(FOLLOW_UPS))

    @task(3)
    def search(self) -> None:
        self._authorised(
            "POST",
            "/search",
            json={"query": random.choice(QUESTIONS), "top_k": 10, "rerank": True},
            name="/search",
        )

    @task(1)
    def browse(self) -> None:
        self._authorised("GET", "/documents", params={"limit": 20}, name="/documents")
        self._authorised("GET", "/chat", name="/chat (list)")


@events.quitting.add_listener
def _fail_on_errors(environment: Environment, **_: Any) -> None:
    """Exit code 1 when more than 1 % of requests failed (for CI)."""
    stats = environment.stats.total
    if stats.num_requests and stats.fail_ratio > 0.01:
        environment.process_exit_code = 1
