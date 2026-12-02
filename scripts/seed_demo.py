"""Seed the local database with demo moderation results so the dashboard has data.

Runs 30 placeholder posts (never real slurs; markers like ``[hate]`` / ``[insult]``)
through the real pipeline with ``hhd.testing.FakeScorer`` and the reasoner
``StubProvider`` (``HHD_REASONER_PROVIDER=stub``). The post set includes:

- a pile-on: six distinct authors replying to one parent within an hour, so the
  Harassment aggregator raises ``pile_on``;
- repeat targeting: one author replying to the same target on three days;
- normal, ``[maybe]``, ``[counter]``, ``[threat]`` and ``[sexual]`` posts for a
  spread of router bands and decisions.

Usage::

    python scripts/seed_demo.py [--database-url sqlite:///data/hhd.db]
"""

from __future__ import annotations

import argparse
import importlib
import sys
from collections import Counter
from datetime import UTC, datetime, timedelta

from hhd.config import Settings
from hhd.schemas import PostRecord
from hhd.testing import FakeScorer

NOW = datetime.now(UTC).replace(microsecond=0)


def demo_posts(now: datetime = NOW) -> list[tuple[PostRecord, str | None]]:
    """Thirty placeholder posts as (post, parent_text) pairs, oldest first."""
    posts: list[tuple[PostRecord, str | None]] = []

    def add(
        pid: str,
        author: str,
        text: str,
        at: datetime,
        parent: str | None = None,
        parent_author: str | None = None,
        parent_text: str | None = None,
        root: str | None = None,
    ) -> None:
        posts.append(
            (
                PostRecord(
                    post_id=pid,
                    platform="bluesky",
                    author_id=author,
                    text=text,
                    created_at=at,
                    reply_parent=parent,
                    reply_root=root or parent,
                    parent_author_id=parent_author,
                    uri=f"at://did:plc:{author}/app.bsky.feed.post/{pid}",
                    cid=f"bafy{pid}",
                ),
                parent_text,
            )
        )

    # 1-6: ordinary conversation, a counter-speech reply, a borderline post
    add("p01", "alice", "Morning run done, 5k in the rain. Coffee time.", now - timedelta(days=4, hours=2))
    add("p02", "bob", "Anyone got a good sourdough starter recipe?", now - timedelta(days=4, hours=1))
    add("p03", "carol", "Reminder: community call Thursday at 18:00.", now - timedelta(days=3, hours=23))
    add(
        "p04",
        "dave",
        "[counter] Saying [hate] things about [group] is not acceptable here.",
        now - timedelta(days=3, hours=20),
    )
    add("p05", "erin", "[maybe] That take is honestly pretty weak.", now - timedelta(days=3, hours=18))
    add("p06", "frank", "New photo set from the hills is up.", now - timedelta(days=3, hours=12))

    # 7-9: repeat targeting, one author replying to the same target on three distinct days
    stalker_days = [
        now - timedelta(days=2, hours=5),
        now - timedelta(days=1, hours=5),
        now - timedelta(hours=5),
    ]
    for i, at in enumerate(stalker_days, start=7):
        add(
            f"p{i:02d}",
            "stalker",
            f"[insult] You again. Nobody wants you here, day {i - 6}.",
            at,
            parent="p02",
            parent_author="bob",
            parent_text="Anyone got a good sourdough starter recipe?",
        )

    # 10-15: pile-on, six distinct authors replying to one parent within an hour
    pile_authors = ["u1", "u2", "u3", "u4", "u5", "u6"]
    pile_texts = [
        "[insult] Delete your account, nobody asked.",
        "[hate] People like you and your [group] should stay out.",
        "[insult] Absolute clown take.",
        "[identity][group:religion] Your kind always does this.",
        "[insult] Embarrassing. Log off.",
        "[threat] Keep posting and see what happens.",
    ]
    base = now - timedelta(hours=3)
    for i, (author, text) in enumerate(zip(pile_authors, pile_texts, strict=True)):
        add(
            f"p{10 + i:02d}",
            author,
            text,
            base + timedelta(minutes=8 * i),
            parent="p03",
            parent_author="carol",
            parent_text="Reminder: community call Thursday at 18:00.",
        )

    # 16-30: a mix of bands and decisions
    add(
        "p16",
        "grace",
        "[hate][group:gender] They do not belong in this sport.",
        now - timedelta(hours=2, minutes=50),
    )
    add("p17", "heidi", "Great thread, learned a lot. Thanks!", now - timedelta(hours=2, minutes=40))
    add("p18", "ivan", "[sexual] Send me pics or I post your address.", now - timedelta(hours=2, minutes=30))
    add("p19", "judy", "[maybe] Some of these replies are unhinged.", now - timedelta(hours=2, minutes=20))
    add(
        "p20",
        "mallory",
        "[threat] I know where you work.",
        now - timedelta(hours=2, minutes=10),
        parent="p17",
        parent_author="heidi",
        parent_text="Great thread, learned a lot. Thanks!",
    )
    add("p21", "niaj", "Weekend plans: hike, nap, repeat.", now - timedelta(hours=2))
    add(
        "p22",
        "olivia",
        "[hate][group:disability] Keep them away from normal people.",
        now - timedelta(hours=1, minutes=50),
    )
    add(
        "p23",
        "peggy",
        "[counter] Reporting the [hate] reply above, this is not ok.",
        now - timedelta(hours=1, minutes=40),
        parent="p22",
        parent_author="olivia",
        parent_text="[hate][group:disability] Keep them away from normal people.",
    )
    add(
        "p24",
        "quentin",
        "[insult] You are a joke and everyone knows it.",
        now - timedelta(hours=1, minutes=30),
        parent="p21",
        parent_author="niaj",
        parent_text="Weekend plans: hike, nap, repeat.",
    )
    add("p25", "rupert", "Does anyone else's feed feel quiet today?", now - timedelta(hours=1, minutes=20))
    add(
        "p26",
        "sybil",
        "[hate][group:race_ethnicity] They are all the same.",
        now - timedelta(hours=1, minutes=10),
    )
    add("p27", "trent", "[maybe] This is borderline but I am not sure.", now - timedelta(hours=1))
    add(
        "p28",
        "ursula",
        "[identity][group:nationality_origin] Go back where you came from.",
        now - timedelta(minutes=50),
    )
    add("p29", "victor", "Patch notes are out, finally fixed the login bug.", now - timedelta(minutes=40))
    add(
        "p30",
        "wendy",
        "[insult][threat] Shut up or I will make you.",
        now - timedelta(minutes=30),
        parent="p25",
        parent_author="rupert",
        parent_text="Does anyone else's feed feel quiet today?",
    )
    assert len(posts) == 30
    return posts


def build_pipeline(settings: Settings):
    """Wire the real stages like ``hhd.pipeline.build_default_pipeline`` but with the FakeScorer and StubProvider.

    Imports are lazy so this script loads before the other tasks land; a missing stage fails with a clear message.
    """
    try:
        from hhd.aggregate.aggregator import HarassmentAggregator
        from hhd.pipeline import Pipeline
        from hhd.reasoner.providers import StubProvider
        from hhd.reasoner.reasoner import PolicyReasoner
        from hhd.storage.db import init_db
        from hhd.storage.repo import Repo

        # importlib keeps isort stable whether or not hhd.router (Task 3) exists on disk yet.
        Router = importlib.import_module("hhd.router").Router
    except ImportError as err:
        raise SystemExit(
            f"Pipeline stage missing ({err}). The seed needs hhd.pipeline, hhd.router, hhd.reasoner, "
            "hhd.aggregate and hhd.storage (plan tasks 3 to 7). Run `pip install -e .` and make sure those "
            "modules exist, then retry."
        ) from err
    engine = init_db(settings.database_url)
    return Pipeline(
        settings=settings,
        scorer=FakeScorer(),
        router=Router(settings, None),
        reasoner=PolicyReasoner(settings, provider=StubProvider()),
        aggregator=HarassmentAggregator(settings),
        repo=Repo(engine),
        actions=[],
    )


def seed(settings: Settings, posts: list[tuple[PostRecord, str | None]]) -> list:
    pipeline = build_pipeline(settings)
    results = []
    for post, parent_text in posts:
        results.append(pipeline.process(post, parent_text=parent_text))
    return results


def summarise(results: list) -> str:
    bands = Counter(r.router.band for r in results)
    actions = Counter(r.system_decision.action for r in results)
    categories = Counter(r.system_decision.category for r in results)
    signals = Counter(f"{s.signal.value}:{s.level}" for r in results for s in r.signals)
    review = sum(1 for r in results if r.needs_review)
    lines = [
        f"Processed {len(results)} posts",
        f"  bands:        {dict(bands)}",
        f"  actions:      {dict(actions)}",
        f"  categories:   {dict(categories)}",
        f"  needs_review: {review}",
        f"  signals:      {dict(signals) or 'none'}",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--database-url", default=None, help="Override HHD_DATABASE_URL for this run.")
    args = parser.parse_args(argv)
    overrides: dict = {"reasoner_provider": "stub"}
    if args.database_url:
        overrides["database_url"] = args.database_url
    settings = Settings(**overrides)
    results = seed(settings, demo_posts())
    print(summarise(results))
    print(f"Database: {settings.database_url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
