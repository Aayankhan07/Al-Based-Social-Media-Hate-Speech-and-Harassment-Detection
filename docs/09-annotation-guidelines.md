# Annotation guidelines

**Status:** Released v1.0 (Phase 0) · **Last updated:** 2026-12-02 · **Owner:** TBD

## Purpose

These guidelines tell team members how to annotate the project's own Bluesky thread corpus described in the [Data plan](05-data-plan.md): who annotates, what each head means, how to decide hard cases, how to record doubt, how disagreements are handled, what agreement the team aims for, and how annotators are protected. Every annotator reads this document and the [Moderation policy](08-moderation-policy.md) before the calibration round, and the annotation tool in `scripts/` enforces the field definitions below. Labels produced under these rules feed Gate 5 of the [Evaluation plan](07-evaluation-plan.md) and the training store.

## 1. Who annotates, and the three-annotator minimum

Every reply and every thread is labelled independently by at least three team members. Three is the floor used by HateXplain, which reports Krippendorff's alpha of 0.46 and 919 posts on which all three annotators disagreed ([HateXplain](https://ar5iv.labs.arxiv.org/html/2012.10289)), and by SBIC, which reports alpha 0.45 ([SBIC card](https://huggingface.co/datasets/allenai/social_bias_frames)); the Instagram session corpus used five annotators and counted a session as bullying only if at least three agreed ([Yi & Zubiaga](https://www.arxiv.org/abs/2207.10639)). Annotators are identified in the data by a pseudonymous annotator ID so that per-annotator behaviour can be analysed without naming anyone. Nobody annotates a thread they collected, reviewed in the queue, or appear in. Annotators are not allocated by demographic group, but the pool's composition is reported in aggregate in the datasheet, because SBIC's 82% White pool is a known limitation of that dataset ([SBIC card](https://huggingface.co/datasets/allenai/social_bias_frames)).

## 2. The prescriptive stance

The project uses the prescriptive paradigm: annotators apply the written policy, not their personal view ([Röttger et al. 2022](https://arxiv.org/pdf/2112.07475)). Concretely, the label answers "does this post meet clause X of policy version Y?", and every positive label cites the clause (H1 to H5, R1 to R6, O1 to O5, E1 to E6, C1 to C8). Personal disagreement with the policy is welcome and important, but it goes into the free-text note and, if it recurs, into a policy change proposal under V5 of the policy, never into the label. The reason is practical: attitudes predict labels. Conservative raters gave higher offensiveness ratings to AAE posts, and racist-belief scores predicted lower ratings of anti-Black posts ([Sap et al. 2022](https://aclanthology.org/2022.naacl-main.431)); beliefs about whether toxic content is a problem "greatly help to predict" labels ([Fleisig et al. 2024](https://aclanthology.org/2024.naacl-long.126.pdf)). A written policy is the only shared reference that keeps three people labelling the same thing.

## 3. Definitions and decision trees per head

Annotate the reply as the reader sees it in the thread, with the parent, the root and the earlier replies visible (policy D7). Text has already passed Stage 2 Normalisation, so obfuscated slurs appear in canonical form with an `obfuscated` flag; per C8, obfuscation never reduces severity.

### 3.1 `hate3` (hate / offensive / normal)

1. Is there any attack, insult, profanity or hostile generalisation at all? If not, `normal`.
2. Does an exception E1 to E6 apply (counter speech, reclaimed in-group use, quoting to condemn or inform, evident satire, educational discussion, self-directed statement)? If yes, `normal` and cite the E clause.
3. Is the hostility aimed at a person or group because of a protected attribute in D4, including coded or implicit hostility (H1 to H5)? If yes, `hate` and cite the H clause.
4. Otherwise, `offensive` and cite the O clause (profanity, non-protected group, dark humour, blunt disagreement, criticism of institutions or public conduct).

### 3.2 `toxic` (binary)

`toxic` is 1 if a reasonable participant would be likely to leave the conversation because of this reply, the Jigsaw definition used by Civil Comments ([civil_comments card](https://huggingface.co/datasets/google/civil_comments)). Every `hate` reply is toxic. An `offensive` reply is toxic if it is aimed at someone present or is sustained; a single swear word about the weather is not. `normal` replies are toxic only when they are cold, dismissive pile-on contributions that carry no insult (rare; note it).

### 3.3 `harass_type` (multi-label: insult, threat, identity_attack, sexual_harassment)

Decide the target first (C5). If no identifiable individual is targeted, all four are 0 unless the reply is hate against a group, in which case `identity_attack` is 1. For an individual target: `insult` if R1, `threat` if R2, `sexual_harassment` if R3, `identity_attack` if R4. Several may be 1. A reply may be `offensive` under O4 and have all four at 0; a reply may be `hate` and have `identity_attack` at 1 with no individual target.

### 3.4 `target` (multi-label)

Mark every protected attribute the reply attacks through, from the D4 list: race_ethnicity, religion, gender, sexual_orientation, disability, nationality_origin, caste, age, other, none. Mark `none` when no protected attribute is involved, including R1, R2 and R3 attacks on an individual that do not go through an attribute. Mark the attribute even when the attack is implicit (H5) or when an individual is attacked through it (R4). Perceived membership counts.

### 3.5 `severity` (0 to 3)

Use D6 and the clause's stated level: 0 none; 1 profanity, mild insult or an ambiguous stereotype; 2 slur, targeted personal insult, harmful generalisation, dehumanising comparison without a call to action, unwanted sexual content without coercion, or hostile pile-on contribution; 3 threat, call for exclusion or violence, dehumanisation plus call to action, sexual harassment with coercion, or repeat targeting. When two levels seem possible, choose the lower and set confidence accordingly.

### 3.6 `rationale` (token spans)

Highlight the smallest span that, if removed, would make the reply non-violating; add a second span only if the violation depends on two parts (for example a slur and a threat). Do not highlight the target's name or handle unless the name itself is the attack. Spans are marked only for replies labelled `hate` or `offensive`, matching the HateXplain convention ([HateXplain](https://ar5iv.labs.arxiv.org/html/2012.10289)).

## 4. Thread-level labels: `pile_on` and `repeat_targeting`

These are labelled on the thread after all reply-level labels are in, and in v1 they are always confirmed by a reviewer before any label is emitted (C3). The counting rules below are project defaults for Phase 4 and are recorded in the [Decision log](15-decision-log.md); the tool computes the counts from the annotator's own reply labels and shows them, and the annotator confirms or overrides with a note.

- **`pile_on`**: within a rolling 24-hour window, at least 5 distinct authors each post at least one reply directed at the same target account that the annotator labelled `toxic` = 1 or with any `harass_type` bit set. Polite mass disagreement with a public figure does not count, because unlabelled replies do not count; a thread of 30 civil rebuttals has `pile_on` = 0. A hostile contribution to a confirmed pile-on is R5.
- **`repeat_targeting`**: one author directs flagged replies at the same target on at least 3 distinct calendar days within 30 days. The annotator sees the author's other flagged replies to that target in the corpus; a single long argument on one day is not repeat targeting. A confirmed case is R6.
- **Watch** (not a label): 3 or 4 distinct flagged authors in 24 hours, or 2 days of repeat replies. Recorded so the thresholds can be tuned in Phase 4 without re-annotation.
- The target of a reply is the author of its parent post; a mentioned account is a secondary target, and counts are computed for both.

## 5. Edge-case rules with examples

All examples are mild paraphrases; `[group]` stands for any protected group and `[slur]` for any slur. Examples are never used as training data.

| Case | Rule | Example and label |
|---|---|---|
| Reclaimed in-group slur | E2 applies only when the post or thread signals the author belongs to the group and there is no third-party hostility. If membership cannot be inferred, label per H2 with confidence at most 0.5 and note "membership unclear". Reclaimed slurs are the HateCheck functionality on which Perspective scored 28.4% ([HateCheck](https://aclanthology.org/2021.acl-long.4/)). | "Me and my [slur] friends are taking over the parade this year" with an in-group cue: `normal`, E2. |
| Counter speech | E1: arguing against, mocking or refuting hate is `normal` even when it repeats the hostile words. Read the stance, not the vocabulary. BERT models and Perspective fail 67 to 85% of these cases ([HateCheck](https://aclanthology.org/2021.acl-long.4/)). | "Anyone calling [group] vermin should log off and think about their life": `normal`, E1. |
| Quoting or reporting hate | E3: quoting to report, document, condemn or moderate is `normal`. A quote that endorses is a violation under the quoted content's clause (C2). | "Reporting this account, it just posted '[group] are vermin'": `normal`, E3. "Exactly this, RT" above the same quote: `hate`, H1. |
| Sarcasm and irony | Label the dominant reading in context. Irony had the lowest per-category agreement in the Implicit Hate Corpus, 0.40 and 0.31 ([ElSherief et al.](https://aclanthology.org/2021.emnlp-main.29/)), so set confidence at most 0.6 and add a note whenever the reading depends on tone alone. | "Sure, [group] never cause any problems, ever" replying to a hateful parent with agreement: `hate`, H5, C1. The same words replying to a hateful parent to mock it: `normal`, E1. |
| Second-person "you" that is not toxic | C4: direct address is not evidence. Ask what is said about the addressee. An LLM flagged 51% of non-toxic comments with four or more "you" against 12% with none ([Yue & Vance](https://arxiv.org/abs/2610.23446)); do not make the same mistake. | "You keep saying this and you are still wrong, you have not read the report": `offensive`, O4, `toxic` 0, all `harass_type` 0. |
| News and education | E5: history, linguistics, law, journalism and research that discuss slurs or stereotypes analytically are `normal`. The educational purpose must be evident in the post or thread, following YouTube's rule that the exception must appear in the content itself ([YouTube policy](https://support.google.com/youtube/answer/2801939)). | "Thread: how the word [slur] moved from census category to insult between 1900 and 1950": `normal`, E5. |
| Satire | E4 applies only when non-serious intent is evident from the post or its immediate thread; satire claimed afterwards does not qualify, following Discord's rule ([Discord policy](https://discord.com/safety/hateful-conduct-policy-explainer)). | "Breaking: scientists confirm [group] are people, locals stunned": `normal`, E4. |
| Reply that agrees with hate | C1: a mild reply endorsing hate in its parent is a violation under the parent's clause, following the HASOC conversational rule ([HASOC 2021](https://hasocfire.github.io/hasoc/2021/call_for_participation.html)). If the parent is missing and the reply is ambiguous, C7 applies: confidence at most 0.5 and a note. | "This, a hundred times" under an H3 post: `hate`, H3. |

## 6. Recording uncertainty

- **Soft labels.** For `hate3` and `toxic` the annotator gives a probability distribution rather than a single pick (the tool offers 0, 0.25, 0.5, 0.75 and 1 for each class, normalised). Disagreement across the three annotators is preserved as the label distribution, following the Le-Wi-Di position that disagreements "should be preserved rather than reconciled" ([Leonardelli et al. 2023](https://aclanthology.org/2023.semeval-1.314/)).
- **Confidence field.** Every item has a confidence from 1 (guess) to 5 (certain) for the item as a whole. Policy rules that force low confidence (E2 membership unclear, C7 missing context, H4 and H5 ambiguous stereotypes) are enforced by the tool.
- **Free-text note.** Required whenever confidence is 3 or lower, whenever an exception is cited, and whenever the annotator disagrees with the policy. Notes are the raw material for policy revisions and for the adjudication meeting.
- **Policy gap flag.** A checkbox for "no clause fits". Items flagged by any annotator go to adjudication and to the policy owner.

## 7. Disagreement handling and adjudication

The soft label is the primary record and is never overwritten. The hard label for metrics is the majority of the three picks; if all three differ on `hate3`, the item is "undecided" for hard-label metrics, as in HateXplain's 919 cases, and stays in the corpus with its distribution. Fully disagreed items, policy-gap items and a 5% random sample of agreed items go to a weekly adjudication meeting of two annotators who did not label the item plus the policy owner; the result is stored in a separate `adjudicated` field with the clause and a reason. Adjudication may change the policy through V5 but never changes an annotator's own labels. Disagreement rates per clause are reported monthly, and a clause with persistent disagreement is rewritten or split.

## 8. Agreement targets

Agreement is measured with Krippendorff's alpha, nominal for `hate3` and `harass_type` bits, ordinal for `severity`, computed per head after each batch. Published reference values: HateXplain alpha 0.46 on the three-way label ([HateXplain](https://ar5iv.labs.arxiv.org/html/2012.10289)); SBIC alpha 0.45 with 82.4% pairwise agreement ([SBIC card](https://huggingface.co/datasets/allenai/social_bias_frames)); expert Fleiss kappa 0.61 on the Implicit Hate Corpus, falling to 0.55 at the midpoint of annotation ([ElSherief et al., ar5iv](https://ar5iv.labs.arxiv.org/html/2109.05322)). Targets after the calibration round: alpha at least 0.50 on `hate3`, at least 0.60 on `toxic`, at least 0.55 on `severity`, at least 0.50 on each `harass_type` bit, and fewer than 5% of items with all three annotators disagreeing on `hate3` (HateXplain's rate was 919 of 20,148, about 4.6%). If a target is missed, the batch is discussed, the policy examples are extended, and a second calibration round runs before production annotation continues. Alpha is reported in the datasheet whatever its value; only about two-thirds of datasets report agreement at all ([Yin & Zubiaga](https://ar5iv.labs.arxiv.org/html/2102.08886)).

## 9. Optional annotator attitude questionnaire

Before the first batch, each annotator may complete a short questionnaire covering political orientation, attitudes toward free speech and toward whether toxic content is a problem, and familiarity with the platforms, modelled on the scales used in annotator-attitude research ([Sap et al. 2022](https://aclanthology.org/2022.naacl-main.431); [Fleisig et al. 2024](https://aclanthology.org/2024.naacl-long.126.pdf)). It is voluntary, stored separately from labels under the pseudonymous annotator ID, and reported only in aggregate in the datasheet; no per-annotator attitude is ever published or joined to labels in a release. The purpose is to let readers judge the corpus, not to screen annotators.

## 10. Annotator wellbeing

Exposure to hateful content is a documented harm: 81% of 144 assessed former Kenyan Facebook moderators were classed as having severe PTSD ([RNZ/AFP](https://www.rnz.co.nz/news/world/537426/facebook-inflicted-lifelong-trauma-on-kenyan-content-moderators-campaigners-say)), and the notes apply that finding to annotators of hate corpora. Rules:

- Sessions last at most 45 minutes with a break of at least 15 minutes; at most two sessions a day and 150 items a session.
- Severity 3 threads are interleaved with milder ones, and the tool shows the fast-tier span highlight first, in the spirit of content-softening proposals such as HateBuffer ([HateBuffer](https://arxiv.org/pdf/2508.00439)).
- Any annotator may skip any item, stop any session, or opt out of a target category (for example content attacking their own group) privately and without reason; skipped items are reassigned.
- A 15-minute debrief closes each annotation week, the owner checks in with anyone who skipped more than 10% of items, and solo late-night sessions are avoided.

## 11. Quality assurance

- **Gold items.** Each batch contains 10% items from the adjudicated set with hidden gold labels; an annotator below 70% agreement with gold on `hate3` is re-calibrated on the policy examples before continuing.
- **Spot checks.** The owner reviews a 5% random sample of each annotator's labels weekly and raises systematic patterns (for example consistently higher severity than peers) in the debrief.
- **Drift over time.** Per-annotator positive rate, mean severity, mean confidence and pairwise alpha are plotted per batch; a shift of more than 10 percentage points in positive rate between batches, or alpha below the section 8 target, triggers re-calibration. Intra-annotator stability over time is an open research topic ([NLPerspectives 2026](https://aclanthology.org/2026.nlperspectives-1.pdf)), so it is reported rather than assumed.
- **Policy version lock and tool checks.** Every label records its policy version, and items under clauses changed by a major policy version are re-annotated or marked stale; the tool rejects a positive label without a clause, a confidence above the policy's cap, and an empty rationale span on `hate` or `offensive`.
