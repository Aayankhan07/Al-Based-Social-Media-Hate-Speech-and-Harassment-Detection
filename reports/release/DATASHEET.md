# Datasheet

Following Gebru et al., *Datasheets for Datasets*. Covers the fast-tier training mix and the project's own de-identified Bluesky thread corpus.

## Motivation

Built to train and evaluate an explainable, human-in-the-loop moderation system for hate speech and harassment, and to measure whether a cascade matches an LLM alone at lower cost.

## Composition: training mix

| Source | Rows |
|---|---|
| civil_comments | 150000 |
| measuring_hate_speech | 35524 |
| sbic | 32842 |
| dynahate | 32777 |
| dynahate+eda | 15416 |
| hatexplain | 15349 |
| olid | 11859 |
| sbic+eda | 9571 |
| hatexplain+eda | 4375 |
| civil_comments+homoglyph | 2532 |
| civil_comments+spacing | 2517 |
| civil_comments+leet | 2480 |
| dynahate+homoglyph | 596 |
| dynahate+spacing | 596 |
| sbic+leet | 593 |
| sbic+homoglyph | 582 |
| dynahate+leet | 579 |
| sbic+spacing | 545 |
| hatexplain+homoglyph | 327 |
| hatexplain+leet | 307 |
| hatexplain+spacing | 285 |
| olid+homoglyph | 143 |
| olid+leet | 134 |
| olid+spacing | 118 |

Rows with `+eda`, `+homoglyph`, `+leet` or `+spacing` are augmented copies (ADR-027). Heads a source cannot inform are null and masked out of the loss.

## Composition: own corpus

- Status: not yet collected (needs ethics approval; Phase 4)
- Threads: _pending_; sampling: stratified on flagged traffic.
- Labels: soft labels from at least three annotators; disagreement kept.
- Agreement: _pending_

## Collection and preprocessing

Public posts from the Bluesky Jetstream firehose; only text, timestamps, URIs/CIDs, reply references and language tag are kept. Authors are pseudonymised with HMAC-SHA256; mentions are replaced. Text is normalised (Unicode, homoglyphs, leetspeak, spacing).

## Uses and distribution

Released under CC BY 4.0 for research on content moderation. Never released: raw text with identifiers, the pseudonym key, the identifier map. Text from tweet_eval is never redistributed.

## Maintenance

Deletions published on Bluesky and requests through the labeler account are applied within 7 days. The pseudonym key is destroyed on 30 November 2027.
