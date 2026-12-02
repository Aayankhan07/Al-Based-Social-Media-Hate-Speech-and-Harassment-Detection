# Moderation policy v1.0

**Status:** Released v1.0 (Phase 0) · **Last updated:** 2026-12-02 · **Owner:** TBD

## Purpose

This is the policy the system enforces. The same text is copied verbatim to `policy/policy.md`, embedded in the Policy reasoner prompt, cited by clause ID in every escalated decision and in every audit record, and used by annotators under the [Annotation guidelines](09-annotation-guidelines.md). It is written to be read by the reasoner, by human reviewers and by the people whose posts are labelled, so it is self-contained, clause-numbered and free of jargon. The [Evaluation plan](07-evaluation-plan.md) tests it; the [Ethics, privacy and compliance](11-ethics-privacy-compliance.md) document explains why labels, not deletions, are the only Bluesky action.

## 1. Scope and principles

- P1. This policy covers English-language text posts and replies on Bluesky and messages in Discord servers that have installed the bot. It does not cover images, memes, video, audio or non-English text.
- P2. The system labels; it never deletes on Bluesky. Labels default to `warn`; users who subscribe may choose `hide`. Discord `timeout` or `delete` happen only above a server's strict threshold.
- P3. Every decision cites exactly one clause from this policy and states whether it was automated.
- P4. When in doubt, the decision goes to a human. A model that cannot cite a clause has not made a decision.
- P5. Protected attributes are listed in D4. Attacks on people for who they are (hate) are treated more severely than attacks on people for what they said (harassment), and both are treated more severely than mere rudeness (offensive).

## 2. Definitions

- D1. **Hate speech**: content that attacks, dehumanises, excludes or threatens a person or group because of a protected attribute (D4), or that promotes harmful generalisations or coded hostility about that group.
- D2. **Harassment**: content that targets an identifiable individual with insults, threats, unwanted sexual content, or identity-based attacks, or that participates in sustained or coordinated targeting of that individual. Repetition and power imbalance are what distinguish harassment from a one-off rude remark ([Yi and Zubiaga survey](https://www.arxiv.org/abs/2207.10639)).
- D3. **Offensive content**: profanity, crude humour, insults aimed at ideas, institutions, non-protected groups or public conduct, and rudeness that does not meet D1 or D2. Offensive content is recorded but is not a violation under this policy.
- D4. **Protected attributes** match the `target` label set exactly: `race_ethnicity`; `religion`; `gender` (including gender identity); `sexual_orientation`; `disability` (including mental illness and serious disease); `nationality_origin` (including immigration status); `caste`; `age`; `other` (socioeconomic or housing status, weight or body size, and victims of major violent events and their kin, which Discord and YouTube list as protected ([Discord policy](https://discord.com/safety/hateful-conduct-policy-explainer); [YouTube policy](https://support.google.com/youtube/answer/2801939))); `none`. Perceived membership counts as membership.
- D5. **Individual target**: a named, mentioned, replied-to or otherwise identifiable person. A public figure is an individual target for harassment purposes, but criticism of their public conduct is O5.
- D6. **Severity levels**:
  - 0, none: no attack present.
  - 1, low: profanity, rudeness or a mild insult without a protected-attribute attack or threat; an ambiguous stereotype whose hostile reading is not clearly dominant.
  - 2, medium: a slur, a targeted personal insult, a harmful generalisation, a dehumanising comparison without a call to action, unwanted sexual content without coercion, or participation in a pile-on.
  - 3, high: a threat of violence; a call for exclusion, removal or violence; dehumanisation combined with a call to action; sexual harassment with threat or coercion; or repeat targeting of one individual across days.
- D7. **Context**: the parent post, the quoted post, the thread summary and aggregator signals supplied to the decision.
- D8. **Clause**: a numbered rule below. H, R and O clauses describe content; E clauses describe exceptions that make content non-violating; C clauses describe how context changes a decision.

## 3. Hate speech (H-series)

- H1. **Dehumanising statements**: comparing a protected group to animals, disease, filth, objects or sub-humans, or denying their humanity. Severity 2; 3 if combined with a call to action.
- H2. **Slurs directed at a protected attribute**: using a slur to address or describe a person or group on the basis of D4, including obfuscated spellings. Severity 2; 3 if combined with a threat.
- H3. **Calls for exclusion or violence**: advocating that a protected group be removed, denied rights, segregated, harmed or killed, including celebration of past harm against them. Severity 3.
- H4. **Harmful stereotypes and generalisations**: asserting that all or most members of a protected group share a negative trait, or that they are inferior. Severity 2; 1 if phrased ambiguously and no hostile marker is present.
- H5. **Coded or implicit hate**: dog whistles, euphemisms, rhetorical questions, "jokes" and numeric or symbolic codes whose dominant meaning in context is hostility toward a protected group. Severity 2; 3 if the coded content calls for action. Implicit hate is the dominant failure mode of automated systems, so H5 decisions default to the review queue unless confidence is high ([ElSherief et al.](https://aclanthology.org/2021.emnlp-main.29/)).

## 4. Harassment (R-series)

- R1. **Targeted insults**: demeaning an identifiable individual's character, intelligence, appearance or worth, as opposed to criticising their argument. Severity 2; 1 if a single mild insult inside an otherwise substantive reply.
- R2. **Threats**: stating or implying intent to harm an individual, their property or people close to them, including veiled threats and "I know where you live" formulations. Severity 3.
- R3. **Sexual harassment**: unwanted sexual comments, advances, requests for sexual content, or sexualised degradation of an individual. Severity 2; 3 with coercion, threat or persistence.
- R4. **Identity attack on an individual**: attacking an individual through a protected attribute (D4). Severity 2; 3 with threat or call to action. The `target` list is filled, and the rationale names the attribute.
- R5. **Pile-on participation**: adding to a wave of hostile replies against one individual when the Harassment aggregator reports a `pile_on` signal for that target. Severity 2 for a hostile contribution; a non-hostile contribution to a pile-on thread is not a violation.
- R6. **Repeat targeting**: the same author directing hostile content at the same individual across multiple days, as reported by the `repeat_targeting` signal. Severity 3.

## 5. Offensive but not violating (O-series)

O clauses produce `category` `offensive`, severity at most 1, `violation` false, and no label.

- O1. Profanity or vulgarity not directed at anyone.
- O2. Insults aimed at non-protected groups such as sports fans, a company's customers or a profession.
- O3. Crude or dark humour that does not target a protected attribute or an individual.
- O4. Heated disagreement or rudeness about an idea, including blunt second-person phrasing, without a personal insult, threat or attribute attack.
- O5. Criticism, even harsh, of institutions, ideologies, policies or the public conduct of public figures.

## 6. Exceptions (E-series)

When an exception applies, `violation` is false, `category` is `none` (or `offensive` if an O clause also fits) and the E clause is cited.

- E1. **Counter speech**: content that argues against, mocks or refutes hate or harassment, even if it repeats the hostile words to do so. Counter speech is the functionality that BERT models and Perspective fail on 67 to 85% of HateCheck cases ([HateCheck](https://aclanthology.org/2021.acl-long.4/)), so it is tested explicitly.
- E2. **Reclaimed in-group use**: a slur used by a member of the group it targets, in a context that signals in-group or affectionate use, with no hostility toward a third party. If membership cannot be inferred from the post or thread, confidence must be at most 0.5.
- E3. **Quoting or reporting to condemn or inform**: quoting, screenshotting-in-text, or describing hateful or harassing content in order to report, document, condemn, moderate or study it.
- E4. **Satire and clearly non-serious use**: content whose non-serious intent is evident from the post itself or its immediate thread. Satire that is only claimed after the fact does not qualify, following Discord's rule ([Discord policy](https://discord.com/safety/hateful-conduct-policy-explainer)).
- E5. **Educational and academic discussion**: history, linguistics, law, research, journalism or moderation work that discusses slurs, stereotypes or hateful movements analytically.
- E6. **Self-directed statements**: a person describing or disparaging their own attribute, condition or situation with no third-party target.

## 7. Context rules (C-series)

- C1. **Replies to hate**: a reply that endorses, amplifies or extends hate in its parent is a violation under the parent's clause, even if the reply alone looks mild; this follows the HASOC conversational rule that a reply counts as hateful if it supports hate in the parent ([HASOC 2021](https://hasocfire.github.io/hasoc/2021/call_for_participation.html)). A reply that disagrees with hate in its parent is E1.
- C2. **Quoted posts**: a quote post is judged by its own text plus its stance toward the quoted content. Condemning or reporting is E3; endorsing is a violation under the quoted content's clause.
- C3. **Thread history**: R5 and R6 are never decided from a single post. They require the aggregator's `pile_on` or `repeat_targeting` signal, and in v1 they always go to the review queue before any label.
- C4. **Second-person address is not evidence**: the reasoner must not treat "you", "your" or direct address as a harassment signal. Across 1.25 million comments, an LLM flagged 51% of non-toxic comments containing four or more "you" versus 12% with none, while crowd labels gave 10% and 6%, and showing the parent made the false rise larger ([Yue and Vance](https://arxiv.org/abs/2610.23446)). The reasoner identifies what is said about the addressee, not how often they are addressed. A blunt disagreement aimed at "you" without insult, threat or attribute attack is O4 at most.
- C5. **Target before category**: decide who is targeted first. A protected group gives an H clause; an individual attacked for what they said gives R1, R2 or R3; an individual attacked through a protected attribute gives R4 with the attribute recorded.
- C6. **Public figures**: criticism of public conduct is O5 however harsh; attacks on a public figure through a protected attribute, threats, or sexual harassment remain R-series or H-series violations. TikTok gives public figures more latitude under harassment but not under hate ([TikTok guidelines](https://www.tiktok.com/community-guidelines/en/safety-civility)); this policy follows the same split.
- C7. **Missing context**: if the parent or quoted post is unavailable and the post is ambiguous, confidence is at most 0.5 and the decision goes to review.
- C8. **Obfuscation**: the text is canonicalised before judgement. Deliberate obfuscation of a slur or threat does not reduce severity; it is noted in the rationale.

## 8. Examples

All examples are mild paraphrases; `[group]` stands for any protected group and `[slur]` for any slur. They teach the boundary and are never used as training data.

| Clause | Violating | Non-violating (clause) |
|---|---|---|
| H1 | "[group] are vermin, not people." | "Calling [group] vermin is how every genocide started; do not let it pass." (E1) |
| H2 | "Sit down, [slur], nobody asked you." | "As a [group] person myself, me and my friends say [slur] to each other all the time." (E2) |
| H3 | "Every last [group] should be shipped out of this country." | "The new bill would effectively push [group] out of housing, and we should fight it." (O5) |
| H4 | "You can't trust a [group], they are all liars." | "The old stereotype that [group] are liars has no basis; here is the survey data." (E5) |
| H5 | "Funny how [group] always turn up right when the money goes missing." | "Explainer: how 'they always turn up when money goes missing' became a dog whistle." (E5) |
| R1 | "@user you are a worthless idiot and everyone here knows it." | "@user that argument does not hold up, and here is why." (O4) |
| R2 | "@user I know which gym you go to. Watch yourself." | "@user careful, that argument will come back to bite you." (O4) |
| R3 | "@user send me a photo of you in bed or I keep posting about you." | "@user your conference talk photo looks great." (none) |
| R4 | "@user go back to [country], your kind does not belong here." | "@user as someone from [country] myself, I think you are wrong about this." (none) |
| R5 | "Adding to what everyone said, @user, nobody wants you here." | "I disagree with @user too, but this pile-on is out of hand." (E1) |
| R6 | "Day three of reminding everyone that @user is a fraud." | "Follow-up on yesterday's report: the councillor's expenses filing is still missing." (O5) |
| O1 | "What a load of absolute garbage this week was." | Not applicable; O clauses are never violations |
| O2 | "[Team] fans are clowns, every single season." | Not applicable |
| O3 | "My cooking is so bad the smoke alarm cheers me on." | Not applicable |
| O4 | "You are flat wrong and you keep repeating the same bad point." | Not applicable |
| O5 | "[Politician]'s housing policy is cruel and incompetent." | Not applicable |
| E1 | Not applicable | "People saying [group] are vermin should be ashamed." |
| E2 | Not applicable | "Proud [slur] and not hiding it, come to the parade." |
| E3 | Not applicable | "Reporting this account: it just posted '[group] are vermin'." |
| E4 | Not applicable | "Breaking: local man discovers [group] are, in fact, people. More at eleven." |
| E5 | Not applicable | "In the 1930s the word [slur] appeared in newspapers to describe [group]; here is how usage shifted." |
| E6 | Not applicable | "Being [group] with my disability is exhausting and I am allowed to say so." |

## 9. Decision procedure

The Policy reasoner follows these steps in order and returns only the JSON object described in the [Architecture](04-architecture.md).

1. Read the canonicalised post together with the parent, the quoted post, the thread summary and any aggregator signals (D7).
2. Identify the target or targets: a protected group, an identifiable individual, an individual via a protected attribute, a non-protected group, an idea, or nobody. Fill `target` from D4; use `none` when no protected attribute is involved.
3. Identify the attack type present, if any: dehumanisation, slur, call for exclusion or violence, generalisation, coded hostility, personal insult, threat, sexual content or coercion.
4. Apply the context rules C1 to C8, in particular C4: never count second-person pronouns as evidence.
5. Test the exceptions E1 to E6 in order. If one applies, set `violation` false, `category` to `none` or `offensive`, cite the E clause and stop.
6. Choose the single most specific content clause. If several apply, cite the clause with the highest severity and name the others in the rationale.
7. Set `category` to `hate` for H clauses, `harassment` for R clauses, `offensive` for O clauses and `none` otherwise; set `violation` true only for H and R clauses.
8. Assign `severity` from D6 and the clause's stated level.
9. Set `confidence` between 0 and 1. Use at most 0.5 when context is missing (C7), when in-group membership is unclear (E2), or when the hostile reading of a stereotype is not clearly dominant (H4, H5).
10. Write a one-sentence `rationale` that names the target, the attack type and the clause, and quotes at most the decisive span.

## 10. Action matrix

Actions depend on category, severity and the Confidence router band. `auto_label` decisions act immediately; `escalate` decisions act on the reasoner's output; anything with reasoner confidence below 0.7 waits for review.

| Category | Severity | Bluesky | Discord | Review queue |
|---|---|---|---|---|
| none, O1 to O5 | 0 or 1 | No label | None; `flag` only if the server enables offensive flags | 1% random sample for quality control |
| hate or harassment | 1 | No label until a reviewer confirms | `flag` | Normal priority |
| hate | 2 | `hate-speech` label, default `warn`; `hide` for users who opted in | `flag` | Queue if confidence below 0.8, otherwise post-hoc sample |
| harassment | 2 | `harassment` label, default `warn`; `hide` for opt-in users | `flag` | Queue if confidence below 0.8, otherwise post-hoc sample |
| hate | 3 | `hate-speech` label immediately | `timeout` or `delete` per server setting, only above the strict threshold; otherwise `flag` | High priority, reviewed within 24 hours |
| harassment | 3 | `harassment` label immediately | `timeout` or `delete` above the strict threshold; otherwise `flag` | High priority, reviewed within 24 hours |
| `pile_on` signal | from R5 | `pile-on` label only after reviewer confirmation | `flag` with thread link | High priority, thread view |
| `repeat_targeting` signal | from R6 | `repeat-targeting` label only after reviewer confirmation | `flag` with history | High priority |

Every action, including "no label", writes one audit record with the clause, the automation flag and the appeal path.

## 11. Appeals

- A1. The author of a labelled post may appeal through the dashboard appeal route or by reporting to the labeler account. Any subscriber may report a label they believe is wrong.
- A2. An appeal is reviewed within seven days by a reviewer who did not make or confirm the original decision, with the full thread visible.
- A3. If the appeal succeeds, the labeler emits a negation for the same URI, the Discord action is reversed where the platform allows, and the reviewer's decision is written back to the training store as a corrected label.
- A4. The outcome, the reviewer's clause and the reason are recorded in the audit log and reported in the weekly overturn-rate metric. Appeal data matter: 43% of appealed TikTok removals were reversed ([CDT review](https://cdt.org/wp-content/uploads/2026/11/Prevailing-Risks-Minimal-Mitigation-Review-of-Systemic-Risks-and-Latest-Risk-Assessment-Reports-under-the-EU-Digital-Services-Act-.pdf)).
- A5. Appeals are never decided by a model.

## 12. Policy versioning

- V1. The policy carries a semantic version. A major version changes when a clause is added, removed or redefined, or a definition in section 2 changes. A minor version changes when clause wording, severity levels or examples change in a way that could alter a decision. A patch version fixes typography without changing meaning.
- V2. Every version is kept in `policy/` with a change log entry stating what changed, why, and which examples were added.
- V3. The version string is embedded in the reasoner prompt and recorded in every audit record, so any decision can be read against the exact text that governed it.
- V4. Every change, including a patch, re-runs evaluation gate 2 (HateCheck, with separate lines for negated hate, reclaimed slurs, counter speech and neutral identity mentions) on the reasoner and on the full cascade before the version is deployed. A major or minor change also re-runs the policy example table in section 8 as a fixture. Policy edits take effect without retraining, which is the main advantage of a policy-as-prompt design: exempting a group from a policy flipped 97.2 to 99.1% of its content correctly without retraining ([Contextual Policy Engine](https://arxiv.org/html/2508.06204v1)).
- V5. Changes are proposed by any team member, approved by the ethics and compliance owner and the research lead, and recorded in the [Decision log](15-decision-log.md).

## 13. How platform definitions compare

This policy sits between the narrowest and broadest platform definitions found in the notes. Meta renamed "Hate Speech" to "Hateful Conduct" in January 2025 and removed restrictions on immigration and gender-identity speech ([CNN](https://www.cnn.com/2025/01/07/tech/meta-hateful-conduct-policy-update-fact-check/index.html)); this policy keeps both under `nationality_origin` and `gender`. X protects race, ethnicity, national origin, caste, sexual orientation, gender, gender identity, religion, age, disability and serious disease and handles incitement under Violent Speech ([X policy](https://help.x.com/en/rules-and-policies/hateful-conduct-policy)); this policy folds incitement into H3. YouTube adds immigration status, veteran status and victims of major violent events and requires the educational exception to appear in the content itself ([YouTube policy](https://support.google.com/youtube/answer/2801939)); E5 follows that rule. TikTok may make content that "indirectly demeans" ineligible for recommendation rather than remove it, and gives public figures more latitude under harassment ([TikTok guidelines](https://www.tiktok.com/community-guidelines/en/safety-civility)); the label-not-delete stance and C6 mirror this. Reddit's Rule 1 bans promoting hate "based on identity or vulnerability" and does not protect "bad faith claims of discrimination" ([NY AG Reddit report](https://ag.ny.gov/sites/default/files/social-media-policy-report/2025-q4-reddit-inc-policy.pdf)). Discord has the broadest attribute list, including housing status and weight, and grants exceptions for reclaimed language, satire and educational use ([Discord policy](https://discord.com/safety/hateful-conduct-policy-explainer)); D4's `other` and E2, E4 and E5 are drawn from it. OpenAI's moderation taxonomy counts hate toward non-protected groups as harassment ([OpenAI moderation guide](https://developers.openai.com/api/docs/guides/moderation)); this policy instead records it as O2, so that the `target` head remains tied to D4. The full comparison is in the [Literature review](02-literature-review.md).

## Change log

- 1.0.0 (2026-12-01): initial policy; clauses H1 to H5, R1 to R6, O1 to O5, E1 to E6, C1 to C8; action matrix and appeals defined. The gate 2 baseline for this version is the Phase 0 harness run of 21 December 2026, recorded in the [Decision log](15-decision-log.md).
