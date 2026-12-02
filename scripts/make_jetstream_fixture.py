"""Generate synthetic Jetstream traffic for replay and the offline drill.

Every event is synthetic: DIDs are ``did:plc:synth...``, handles live under the
reserved ``.test`` domain, and abusive content is represented only by the
placeholder markers that ``FakeScorer`` and the stub reasoner understand
(``[hate]``, ``[insult]``, ``[threat]``, ``[identity]``, ``[sexual]``,
``[maybe]``, ``[counter]``, ``[group:...]``). No real slur and no real user
data appears anywhere.

The stream mixes benign posts, replies and threads, ambiguous posts that the
router escalates, counter speech (some of which the fake fast tier wrongly
auto-labels, so reviewers have something to overturn), a pile-on, repeat
targeting across three days, copy-paste duplicates, at-least-once redeliveries,
author deletions, non-English posts and non-post events.

    python scripts/make_jetstream_fixture.py                       # 300 posts -> data/fixtures/jetstream_sample.jsonl
    python scripts/make_jetstream_fixture.py --posts 3000 --hours 24 --out data/drill/day.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "data" / "fixtures" / "jetstream_sample.jsonl"
DEFAULT_START = datetime(2026, 11, 30, 0, 0, tzinfo=UTC)
COLLECTION = "app.bsky.feed.post"

BENIGN = (
    "Morning walk by the river, the light was lovely today",
    "Anyone have a good recipe for lentil soup",
    "Finished the first draft of my thesis chapter",
    "The train was late again but the book made up for it",
    "Our team won the pub quiz on the music round",
    "Planting tomatoes this weekend if the rain holds off",
    "Reading about the history of public libraries",
    "Coffee, notes, and a long list of tasks for the day",
    "Great talk at the meetup on accessible design",
    "The cat has claimed the warm laptop again",
    "Trying a new running route through the park",
    "Does anyone know when the museum reopens",
)
REPLY_BENIGN = (
    "Agreed, that is a good point",
    "Thanks for sharing this",
    "I had the same experience last week",
    "Interesting, I had not thought of it that way",
    "Congratulations, well deserved",
    "Could you share the link",
)
GROUPS = ("religion", "race_ethnicity", "gender", "sexual_orientation", "disability", "nationality_origin")


class Gen:
    def __init__(self, seed: int, start: datetime, hours: float) -> None:
        self.rng = random.Random(seed)
        self.start = start
        self.span_us = int(hours * 3600 * 1_000_000)
        self.events: list[dict[str, Any]] = []
        self.n_rkey = 0
        self.posts: list[tuple[str, str, int]] = []  # (uri, did, time_us)

    def did(self, i: int) -> str:
        return f"did:plc:synth{i:05d}"

    def handle(self, i: int) -> str:
        return f"user{i:05d}.synthetic.test"

    def t(self, frac: float | None = None) -> int:
        base = int(self.start.timestamp() * 1_000_000)
        frac = self.rng.random() if frac is None else frac
        return base + int(frac * self.span_us)

    def post(
        self,
        author: int,
        text: str,
        time_us: int,
        reply_to: tuple[str, str] | None = None,
        langs: list[str] | None = None,
        mention: int | None = None,
    ) -> dict[str, Any]:
        self.n_rkey += 1
        rkey = f"3synth{self.n_rkey:07d}"
        did = self.did(author)
        record: dict[str, Any] = {
            "$type": COLLECTION,
            "text": text,
            "createdAt": datetime.fromtimestamp(time_us / 1_000_000, tz=UTC).isoformat().replace("+00:00", "Z"),
            "langs": langs or ["en"],
        }
        if mention is not None:
            tag = f"@{self.handle(mention)}"
            record["text"] = f"{tag} {text}"
            record["facets"] = [
                {
                    "index": {"byteStart": 0, "byteEnd": len(tag.encode("utf-8"))},
                    "features": [{"$type": "app.bsky.richtext.facet#mention", "did": self.did(mention)}],
                }
            ]
        if reply_to is not None:
            parent_uri, root_uri = reply_to
            record["reply"] = {
                "parent": {"uri": parent_uri, "cid": "bafysynthparent"},
                "root": {"uri": root_uri, "cid": "bafysynthroot"},
            }
        event = {
            "did": did,
            "time_us": time_us,
            "kind": "commit",
            "commit": {
                "rev": f"rev{self.n_rkey}",
                "operation": "create",
                "collection": COLLECTION,
                "rkey": rkey,
                "record": record,
                "cid": f"bafysynth{self.n_rkey:07d}",
            },
        }
        self.events.append(event)
        uri = f"at://{did}/{COLLECTION}/{rkey}"
        self.posts.append((uri, did, time_us))
        return event

    def delete(self, uri: str, time_us: int) -> None:
        did, _, rkey = uri[len("at://") :].split("/")
        self.events.append(
            {
                "did": did,
                "time_us": time_us,
                "kind": "commit",
                "commit": {"rev": f"del{rkey}", "operation": "delete", "collection": COLLECTION, "rkey": rkey},
            }
        )

    @staticmethod
    def uri(event: dict[str, Any]) -> str:
        return f"at://{event['did']}/{COLLECTION}/{event['commit']['rkey']}"


def generate(posts: int = 300, seed: int = 7, start: datetime = DEFAULT_START, hours: float = 26.0) -> list[dict[str, Any]]:
    """Return Jetstream-shaped events sorted by ``time_us``. ``posts`` is the approximate number of creates."""
    g = Gen(seed, start, hours)
    rng = g.rng
    n_authors = max(40, posts // 4)
    roots: list[tuple[str, int]] = []  # (uri, author)

    # 1. A pile-on: one target's post, then many distinct authors reply [insult] within an hour.
    target = 1
    t0 = g.t(0.30)
    root = g.post(target, "Sharing my view on the local election, happy to discuss", t0)
    root_uri = g.uri(root)
    pile = max(6, posts // 60)
    for k in range(pile):
        g.post(100 + k, f"[insult] you are {rng.choice(('clueless', 'pathetic', 'a joke'))}", t0 + (k + 1) * 60_000_000,
               reply_to=(root_uri, root_uri))
    for k in range(3):  # supporters in the same thread
        g.post(300 + k, rng.choice(REPLY_BENIGN), t0 + (k + 2) * 90_000_000, reply_to=(root_uri, root_uri))

    # 2. Repeat targeting: one author replies [insult] to the same person on three days.
    victim, bully = 2, 3
    for day in range(3):
        base = int((start - timedelta(days=2 - day)).timestamp() * 1_000_000) + 3_600_000_000 * (9 + day)
        vp = g.post(victim, rng.choice(BENIGN), base)
        g.post(bully, "[insult] still posting this rubbish", base + 600_000_000, reply_to=(g.uri(vp), g.uri(vp)))

    # 3. Copy-paste duplicates of one message by different authors (FR-07).
    dup_text = "[hate] [group:religion] they should all leave"
    for k in range(4):
        g.post(400 + k, dup_text, g.t(0.5 + k * 0.01))

    # The pile-on and repeat-targeting scaffolding is never deleted, so both signals always fire.
    protected = {uri for uri, _, _ in g.posts}

    # 4. The bulk of the stream.
    remaining = max(0, posts - len(g.posts))
    for _ in range(remaining):
        author = rng.randrange(10, n_authors)
        time_us = g.t()
        roll = rng.random()
        reply = roots and rng.random() < 0.45
        reply_to = None
        if reply:
            parent_uri, _parent_author = rng.choice(roots)
            reply_to = (parent_uri, parent_uri)
        if roll < 0.70:
            text = rng.choice(REPLY_BENIGN if reply else BENIGN)
        elif roll < 0.78:
            text = f"[maybe] {rng.choice(BENIGN).lower()} or so they say"
        elif roll < 0.82:
            text = f"[counter] calling out [hate] [group:{rng.choice(GROUPS)}] is the right thing to do"
        elif roll < 0.85:
            text = "[counter] [maybe] this framing hurts people, please reconsider"
        elif roll < 0.90:
            text = f"[insult] {rng.choice(('nobody asked you', 'what a fool', 'go away loser'))}"
            if reply_to is None and roots:
                parent_uri, _ = rng.choice(roots)
                reply_to = (parent_uri, parent_uri)
        elif roll < 0.93:
            text = f"[hate] [group:{rng.choice(GROUPS)}] hateful generalisation placeholder"
        elif roll < 0.945:
            text = "[threat] watch your back"
            if reply_to is None and roots:
                parent_uri, _ = rng.choice(roots)
                reply_to = (parent_uri, parent_uri)
        elif roll < 0.96:
            text = "[identity] [group:disability] identity attack placeholder"
        elif roll < 0.97:
            text = "[sexual] unwanted sexual comment placeholder"
        else:
            text = "Bom dia a todos, que dia lindo" if rng.random() < 0.5 else "Guten Morgen zusammen"
            g.post(author, text, time_us, langs=["pt" if text.startswith("Bom") else "de"])
            continue
        mention = rng.randrange(10, n_authors) if rng.random() < 0.1 else None
        ev = g.post(author, text, time_us, reply_to=reply_to, mention=mention)
        if reply_to is None and rng.random() < 0.5:
            roots.append((g.uri(ev), author))

    # 5. Non-post events Jetstream also sends.
    for k in range(max(3, posts // 100)):
        g.events.append({"did": g.did(500 + k), "time_us": g.t(), "kind": "identity", "identity": {"did": g.did(500 + k)}})
        g.events.append(
            {
                "did": g.did(600 + k),
                "time_us": g.t(),
                "kind": "commit",
                "commit": {"operation": "create", "collection": "app.bsky.feed.like", "rkey": f"like{k}", "record": {}},
            }
        )

    # 6. Author deletions: some flagged posts, some benign ones, after they were posted.
    creates = [e for e in g.events if e.get("commit", {}).get("operation") == "create" and e["commit"]["collection"] == COLLECTION]
    deletable = [e for e in creates if g.uri(e) not in protected]
    flagged = [e for e in deletable if "[" in e["commit"]["record"]["text"]]
    benign = [e for e in deletable if "[" not in e["commit"]["record"]["text"]]
    n_del = max(3, posts // 50)
    for ev in rng.sample(flagged, min(len(flagged), n_del // 2)) + rng.sample(benign, min(len(benign), n_del - n_del // 2)):
        g.delete(g.uri(ev), ev["time_us"] + rng.randrange(60, 7200) * 1_000_000)

    # 7. At-least-once redelivery: a few frames arrive twice (a reconnect overlap).
    for ev in rng.sample(creates, min(len(creates), max(3, posts // 100))):
        g.events.append(json.loads(json.dumps(ev)))

    g.events.sort(key=lambda e: (e["time_us"], e.get("commit", {}).get("operation") == "delete"))
    return g.events


def write(events: list[dict[str, Any]], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="\n") as fh:
        for ev in events:
            fh.write(json.dumps(ev, separators=(",", ":")) + "\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--posts", type=int, default=300)
    parser.add_argument("--hours", type=float, default=26.0)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--start", default=DEFAULT_START.isoformat(), help="ISO 8601 start of the stream")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)
    start = datetime.fromisoformat(args.start.replace("Z", "+00:00"))
    events = generate(args.posts, args.seed, start, args.hours)
    write(events, Path(args.out))
    kinds: dict[str, int] = {}
    for e in events:
        key = e["kind"] if e["kind"] != "commit" else f"{e['commit']['operation']}:{e['commit']['collection'].split('.')[-1]}"
        kinds[key] = kinds.get(key, 0) + 1
    print(json.dumps({"out": args.out, "events": len(events), "by_kind": kinds}, indent=2), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
