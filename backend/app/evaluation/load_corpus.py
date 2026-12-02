"""Upload documents through the running API and wait until they are processed.

    # The labelled evaluation corpus: organisation, users, group and access rules included.
    python -m app.evaluation.load_corpus --manifest

    # The 4-document sample, set up the same way (a quick demo on a small machine).
    python -m app.evaluation.load_corpus --sample

    # Any folder, as an existing account.
    python -m app.evaluation.load_corpus ../eval/corpus/sample --email you@example.com

Passwords come from --password or the RAG_PASSWORD variable (with --manifest, the same one is
used for the three evaluation accounts; at least 12 characters).

With --manifest it creates (or reuses) the "Evaluation" organisation and its accounts
(app.evaluation.users), the Finance group with the finance account in it, uploads every file
in eval/corpus/manifest.json from eval/corpus/public/, then shares each document as the
manifest says: `organisation` with everyone, `finance` with the Finance group only.

With --sample it does the same for the four documents in eval/corpus/sample: three shared with
everyone, the travel policy with the Finance group only. Signed in as eval-staff, "what is the
hotel limit?" is not found; as eval-finance it is answered.

Uses the normal upload path (validation, storage, worker), so it needs `docker compose up`.
Re-running is safe: files already uploaded come back as duplicates and sharing is idempotent.
"""

import argparse
import json
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx

from app.evaluation.users import EVAL_GROUP, EVAL_ORGANISATION, EVAL_USERS
from app.ingestion.validation import EXTENSIONS

_DONE = {"ready", "failed"}
ROOT = Path(__file__).resolve().parents[3]
MANIFEST = ROOT / "eval" / "corpus" / "manifest.json"
SAMPLE = ROOT / "eval" / "corpus" / "sample"
SAMPLE_ACCESS = {"travel-expenses.md": "finance"}  # the rest: organisation


def _message(response: httpx.Response) -> str:
    try:
        return str(response.json().get("message", response.text))
    except ValueError:
        return response.text


class SessionAuth(httpx.Auth):
    """Bearer token that signs in again when it expires (access tokens last 15 minutes, and
    processing a large corpus takes much longer)."""

    requires_response_body = True

    def __init__(self, email: str, password: str, token: str | None = None) -> None:
        self.email, self.password, self.token = email, password, token

    def auth_flow(self, request: httpx.Request) -> Any:
        if self.token:
            request.headers["Authorization"] = f"Bearer {self.token}"
        response = yield request
        if response.status_code != 401 or request.url.path.startswith("/auth/"):
            return
        login = yield httpx.Request(
            "POST",
            request.url.copy_with(path="/auth/login", query=None),
            data={"username": self.email, "password": self.password},
        )
        if login.status_code == 200:
            self.token = login.json()["access_token"]
            request.headers["Authorization"] = f"Bearer {self.token}"
            yield request


def sign_in(client: httpx.Client, email: str, password: str) -> bool:
    response = client.post("/auth/login", data={"username": email, "password": password})
    if response.status_code != 200:
        print(f"Sign-in as {email} failed: {_message(response)}")
        return False
    client.auth = SessionAuth(email, password, response.json()["access_token"])
    return True


def upload_and_wait(client: httpx.Client, files: Sequence[Path], timeout: float) -> dict[str, str]:
    """Upload files and wait for processing. Returns filename -> document id (ready ones)."""
    pending: dict[str, str] = {}
    ids: dict[str, str] = {}
    for path in files:
        response = client.post("/documents", files={"file": (path.name, path.read_bytes())})
        if response.status_code not in (200, 202):
            print(f"FAILED  {path.name}: {_message(response)}")
            continue
        body = response.json()
        doc = body["document"]
        ids[path.name] = doc["id"]
        if doc["status"] in _DONE:
            print(f"exists  {path.name} ({doc['status']})")
        else:
            pending[doc["id"]] = path.name
            print(f"{'exists ' if body['duplicate'] else 'queued '} {path.name}")

    failed = 0
    deadline = time.monotonic() + timeout
    while pending and time.monotonic() < deadline:
        for doc_id, name in list(pending.items()):
            doc = client.get(f"/documents/{doc_id}").json()
            if doc["status"] in _DONE:
                del pending[doc_id]
                if doc["status"] == "failed":
                    failed += 1
                    print(f"FAILED  {name}: {doc['error']}")
                else:
                    chunks = doc["metadata"].get("chunking", {}).get("chunk_count")
                    print(f"ready   {name} ({doc['page_count']} pages, {chunks} chunks)")
        if pending:
            time.sleep(3)
    for name in pending.values():
        print(f"TIMEOUT {name}")
    if failed or pending:
        raise SystemExit(1)
    return ids


def ensure_organisation(client: httpx.Client, password: str) -> None:
    """Register the evaluation organisation, or sign in to it if it exists."""
    admin = EVAL_USERS["admin"]
    response = client.post(
        "/auth/register",
        json={"organisation": EVAL_ORGANISATION, "email": admin, "password": password},
    )
    if response.status_code == 201:
        client.auth = SessionAuth(admin, password, response.json()["access_token"])
        print(f"Created the {EVAL_ORGANISATION} organisation ({admin})")
    elif not sign_in(client, admin, password):
        raise SystemExit(1)


def ensure_accounts(client: httpx.Client, password: str) -> str:
    """staff and finance accounts plus the Finance group. Returns the group id."""
    existing = {u["email"]: u for u in client.get("/admin/users").json()}
    for name in ("staff", "finance"):
        email = EVAL_USERS[name]
        if email not in existing:
            response = client.post(
                "/admin/users", json={"email": email, "password": password, "role": "viewer"}
            )
            if response.status_code != 201:
                raise SystemExit(f"Could not create {email}: {_message(response)}")
            existing[email] = response.json()
            print(f"Created {email}")
    groups = {g["name"]: g for g in client.get("/admin/groups").json()}
    group = groups.get(EVAL_GROUP)
    if group is None:
        group = client.post("/admin/groups", json={"name": EVAL_GROUP}).json()
        print(f"Created the {EVAL_GROUP} group")
    finance_id = existing[EVAL_USERS["finance"]]["id"]
    if finance_id not in group.get("member_ids", []):
        client.put(f"/admin/groups/{group['id']}/members/{finance_id}").raise_for_status()
    return str(group["id"])


def apply_access(
    client: httpx.Client, documents: Sequence[dict[str, Any]], ids: dict[str, str], group_id: str
) -> None:
    for doc in documents:
        doc_id = ids.get(doc["file"])
        if doc_id is None:
            continue
        if doc["access"] == "organisation":
            client.patch(f"/documents/{doc_id}", json={"visibility": "tenant"}).raise_for_status()
        else:  # finance: private, shared with the group only
            client.patch(f"/documents/{doc_id}", json={"visibility": "private"}).raise_for_status()
            client.post(
                f"/documents/{doc_id}/access",
                json={"principal_type": "group", "principal_id": group_id, "permission": "read"},
            ).raise_for_status()
    print(f"Applied access rules to {len(ids)} documents")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("directory", type=Path, nargs="?")
    parser.add_argument("--manifest", nargs="?", const=MANIFEST, type=Path)
    parser.add_argument(
        "--sample", action="store_true", help="the 4-document sample, with the same accounts"
    )
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument("--timeout", type=float, default=4 * 3600, help="seconds to wait")
    parser.add_argument("--email", help="an editor or admin account (folder mode)")
    parser.add_argument("--password", default=os.environ.get("RAG_PASSWORD"))
    args = parser.parse_args(argv)
    if not args.password:
        parser.error("give --password or set RAG_PASSWORD")

    with httpx.Client(base_url=args.api, timeout=300) as client:
        if args.sample:
            files = sorted(p for p in SAMPLE.iterdir() if p.suffix.lower() in EXTENSIONS)
            documents = [
                {"file": f.name, "access": SAMPLE_ACCESS.get(f.name, "organisation")} for f in files
            ]
            ensure_organisation(client, args.password)
            group_id = ensure_accounts(client, args.password)
            ids = upload_and_wait(client, files, args.timeout)
            apply_access(client, documents, ids, group_id)
            return 0
        if args.manifest:
            manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
            folder = args.manifest.parent / "public"
            files = [folder / d["file"] for d in manifest["documents"]]
            if missing := [f.name for f in files if not f.exists()]:
                print(f"Missing files ({len(missing)}): run python -m app.evaluation.fetch_corpus")
                return 1
            ensure_organisation(client, args.password)
            group_id = ensure_accounts(client, args.password)
            ids = upload_and_wait(client, files, args.timeout)
            apply_access(client, manifest["documents"], ids, group_id)
            return 0

        if not args.directory or not args.email:
            parser.error("give a directory and --email, or --manifest")
        files = sorted(p for p in args.directory.iterdir() if p.suffix.lower() in EXTENSIONS)
        if not files:
            print(f"No supported files in {args.directory}", file=sys.stderr)
            return 1
        if not sign_in(client, args.email, args.password):
            return 1
        upload_and_wait(client, files, args.timeout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
