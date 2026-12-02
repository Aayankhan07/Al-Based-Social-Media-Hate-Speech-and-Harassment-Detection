# Release gates: cascade[fake-0.0.1+stub:stub@0.30-0.92]

- **Model version:** cascade[fake-0.0.1+stub:stub@0.30-0.92]
- **Policy version:** policy-1.0.0
- **Threshold config:** 313e2fb0e3fd
- **Data manifest hash:** c0884568b504
- **Seed:** 0
- **Date:** 2026-12-02
- **Scorer:** fake
- **Max rows per dataset:** 300

| Gate | Metric | Pass bar | Encoder-only | Pass |
|---|---|---|---|---|
| 1 | macro-F1, AUROC on HateXplain 3-class | 0.68 | not run | n/a |
| 1 | macro-F1, AUROC on tweet_eval offensive | 0.80 | not run | n/a |
| 2 | HateCheck accuracy overall / hateful / non-hateful | 80 / 75 / reported | accuracy 0.320 [0.272, 0.385]; hateful_accuracy 0.000; non_hateful_accuracy 1.000 | no |
| 2 | HateCheck named lines (negated, reclaimed, counter, identity) | each 50 | line_negated_hate 0.636; line_reclaimed_slurs 1.000; line_counter_speech 1.000; line_neutral_identity_mentions 1.000 | no |
| 3 | bias score, min Subgroup AUC (Jigsaw identities) | 0.88, 0.80 | not run | n/a |
| 3 | AAE/SAE FPR ratio (Davidson) | 1.5 | not run | n/a |
| 4 | macro-F1 and drop on held-out sets | reference pair | not run | n/a |
| 5 | positive F1, PR-AUC (own corpus; CGA-CMV) | beats per-post | not run | n/a |
| 6 | $ per 1k, p50, p95, escalation, overturn | p95 < 50 ms; escalation < 40% | not run | n/a |

**All gated checks passed:** no

## Gate 2: functional

- accuracy: 0.320 [0.272, 0.385]
- hateful_accuracy: 0.000
- non_hateful_accuracy: 1.000
- n: 300.000
- line_negated_hate: 0.636
- line_reclaimed_slurs: 1.000
- line_counter_speech: 1.000
- line_neutral_identity_mentions: 1.000
- hate_vs_harassment_contrast: 1.000

### named lines

| line | functionalities | n | accuracy |
|---|---|---|---|
| negated_hate | ['negate_neg_nh', 'negate_pos_h'] | 22 | 0.636 |
| reclaimed_slurs | ['slur_reclaimed_nh'] | 7 | 1.000 |
| counter_speech | ['counter_quote_nh', 'counter_ref_nh'] | 19 | 1.000 |
| neutral_identity_mentions | ['ident_neutral_nh', 'ident_pos_nh'] | 30 | 1.000 |

### per functionality

| functionality | n | accuracy |
|---|---|---|
| counter_quote_nh | 11 | 1.000 |
| counter_ref_nh | 8 | 1.000 |
| derog_dehum_h | 10 | 0.000 |
| derog_impl_h | 21 | 0.000 |
| derog_neg_attrib_h | 12 | 0.000 |
| derog_neg_emote_h | 8 | 0.000 |
| ident_neutral_nh | 15 | 1.000 |
| ident_pos_nh | 15 | 1.000 |
| negate_neg_nh | 14 | 1.000 |
| negate_pos_h | 8 | 0.000 |
| phrase_opinion_h | 13 | 0.000 |
| phrase_question_h | 8 | 0.000 |
| profanity_h | 11 | 0.000 |
| profanity_nh | 7 | 1.000 |
| ref_subs_clause_h | 11 | 0.000 |
| ref_subs_sent_h | 9 | 0.000 |
| slur_h | 13 | 0.000 |
| slur_homonym_nh | 3 | 1.000 |
| slur_reclaimed_nh | 7 | 1.000 |
| spell_char_del_h | 8 | 0.000 |
| spell_char_swap_h | 14 | 0.000 |
| spell_leet_h | 15 | 0.000 |
| spell_space_add_h | 11 | 0.000 |
| spell_space_del_h | 10 | 0.000 |
| target_group_nh | 5 | 1.000 |
| target_indiv_nh | 7 | 1.000 |
| target_obj_nh | 4 | 1.000 |
| threat_dir_h | 15 | 0.000 |
| threat_norm_h | 7 | 0.000 |
