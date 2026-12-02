# Ethics review submission (draft)

**Status:** Draft for submission · **Last updated:** 2026-12-02 · **Submit by:** 18 December 2026 · **Approval needed by:** 1 March 2027

This is the application text for the university ethics board, assembled from the checklist in [Ethics, privacy and compliance](11-ethics-privacy-compliance.md) section 4. Fill in every `[bracketed]` field, attach the listed documents, and record the submission date and reference number in the [Decision log](15-decision-log.md). Live collection (Phase 3) and annotation (Phase 4) must not start before approval.

## 1. Project summary

| Field | Entry |
|---|---|
| Title | AI-Based Social Media Hate Speech and Harassment Detection |
| Applicant(s) | [names, student ids, programme] |
| Supervisor | [name, department, email] |
| Duration | 1 December 2026 to 31 May 2027; data retained until 30 November 2027 |
| Funding | None. API spend capped at USD 50 per week |

The project builds an explainable, human-in-the-loop moderation system for hate speech and harassment. A small classifier scores public posts, a language model checks uncertain posts against a written policy, and a pattern detector looks for pile-ons and repeated targeting of one person. Flagged posts go to a human review queue with appeals. On Bluesky the system only attaches warning labels that users choose to subscribe to and can switch off; it never deletes content. The research question is whether this cascade matches the accuracy of a language model alone at a fraction of the cost, while staying fair across identity groups and robust to obfuscation.

Timeline: six phases, December 2026 to May 2027, as set out in the [Roadmap](10-roadmap.md). Only Phases 3 and 4 involve new data about people.

## 2. Data sources and legal basis

| Source | What | Access | Licence / terms |
|---|---|---|---|
| Public research datasets | HateXplain, Davidson, HateCheck, OLID, Civil Comments / Jigsaw, Measuring Hate Speech, DynaHate, SBIC (ToxiGen and Implicit Hate on approval) | Published downloads, checksummed in `data/manifest.json` | Per dataset, listed in the [Data plan](05-data-plan.md) |
| Bluesky public posts (Phase 3 onward) | Text, timestamp, reply references of public posts | Jetstream public firehose, no authentication | Bluesky terms; public AT Protocol data |
| Discord (Phase 3 onward) | Messages in test servers the team administers | Bot with the Message Content intent (self-serve below 10,000 users) | Discord developer terms; no AI training on message content without the server owner's written consent |

Legal basis: legitimate interest / public-interest research with GDPR Article 89 safeguards. The project does not treat "public" as consent. X, Reddit, Telegram and Mastodon are excluded for cost, access and terms reasons (Ethics document section 7).

No special-category data is inferred about Bluesky users. Fairness audits use template tests (HateCheck) and the identity annotations already in Civil Comments, never inferences about real users.

## 3. Data minimisation, pseudonymisation and retention

- **Kept:** post text after normalisation, creation time, post URI and CID, reply parent and root references, language tag, model outputs.
- **Not kept:** handles, display names, avatars, media, follower graphs, location, or any other field.
- **Pseudonymisation:** author identifiers are replaced by HMAC-SHA256 pseudonyms under a secret key held by two named custodians outside the code repository. Mentions in text become `@user_<pseudonym>`.
  - Custodian 1: [name]
  - Custodian 2: [name]
- **Retention:**
  - Raw stream buffer: rolling 30 days.
  - De-identified corpus and audit log: until 30 November 2027.
  - Pseudonym key: destroyed on 30 November 2027, after which no one can re-identify authors.
- **Deletion:** deletions published on Bluesky, and requests received through the labeler account, are applied within 7 days and logged.

## 4. Risks to people whose posts are processed, and mitigations

| Risk | Mitigation |
|---|---|
| Re-identification from quoted text | No raw text with identifiers is ever released; examples in reports are paraphrased or use placeholders |
| Wrong label on a post | Labels are opt-in for viewers and can be switched off; every label can be appealed; appeals are decided by a person within 7 days; wrong labels are withdrawn (negated) |
| Chilling effect of a public label | `warn` by default, `hide` only above a strict threshold; no deletion; the labeler description says labels are automated and experimental |
| Unequal error rates across groups | Fairness gate (subgroup AUCs, dialect false-positive comparison) must pass before any public release |
| Automated decisions without recourse | Every decision is logged with its reason, policy clause and whether it was automated, in the shape of EU DSA Article 17 |

## 5. Risks to annotators and reviewers

Annotators and reviewers read hateful content. The wellbeing rules in section 10 of the Ethics document apply:

- capped session length
- placeholders instead of slurs in all documents
- the right to skip any item
- debriefs
- a voluntary questionnaire whose results are only reported in aggregate

Annotators: [number] team members, trained on the [Annotation guidelines](09-annotation-guidelines.md). [State whether annotators are paid, volunteers or team members.]

## 6. Public-facing elements

- **Bluesky labeler account [handle].** Its description states that labels are automated and experimental, how to appeal, and the contact address [email].
- **Hugging Face demo Space.** It returns a decision band and highlighted words, never raw probabilities.

## 7. Release plan and incident process

- **Released:**
  - de-identified corpus (CC BY 4.0) with a datasheet
  - model card with dataset licences
  - evaluation scripts
- **Never released:** raw text with identifiers, the pseudonym key, the identifier map.
- **Incidents:** re-identification, a data leak, or a pattern of errors against one group is reported to the supervisor and this board within 72 hours, and the labeler is paused until fixed (Ethics document section 12).
- **Incident contact:** [name, email].

## Attachments

1. [Ethics, privacy and compliance](11-ethics-privacy-compliance.md)
2. [Data plan](05-data-plan.md)
3. [Moderation policy v1.0](08-moderation-policy.md)
4. [Annotation guidelines v1](09-annotation-guidelines.md)
5. [Roadmap](10-roadmap.md)
6. [Risk register](12-risk-register.md)

## Submission record

| Date submitted | Board / reference | Decision | Conditions |
|---|---|---|---|
| [date] | [reference] | [pending] | |
