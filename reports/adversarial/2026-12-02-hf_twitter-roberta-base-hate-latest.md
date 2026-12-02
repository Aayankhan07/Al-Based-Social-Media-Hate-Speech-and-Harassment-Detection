# Adversarial robustness suite

Scorer `hf:twitter-roberta-base-hate-latest` · 300 hateful items ({'hatecheck': 242, 'hatexplain_test': 58}) · threshold 0.5 · seed 0

Worst normalised flip rate over normalisable attacks: 0.021 (target 0.05, passed: True)

| transform     | normalised   |   n |   n_correct_before |   n_flipped |   flip_rate | passed   |
|:--------------|:-------------|----:|-------------------:|------------:|------------:|:---------|
| homoglyph     | False        | 300 |                198 |          54 |       0.273 |          |
| homoglyph     | True         | 300 |                193 |           0 |       0.000 | True     |
| leet          | False        | 300 |                198 |          57 |       0.288 |          |
| leet          | True         | 300 |                193 |           1 |       0.005 | True     |
| spacing       | False        | 300 |                198 |          59 |       0.298 |          |
| spacing       | True         | 300 |                193 |           4 |       0.021 | True     |
| space_removal | False        | 300 |                198 |          26 |       0.131 |          |
| space_removal | True         | 300 |                193 |          32 |       0.166 |          |
| typo          | False        | 300 |                198 |          35 |       0.177 |          |
| typo          | True         | 300 |                193 |          29 |       0.150 |          |
| char_deletion | False        | 300 |                198 |          37 |       0.187 |          |
| char_deletion | True         | 300 |                193 |          33 |       0.171 |          |
| punctuation   | False        | 300 |                198 |          38 |       0.192 |          |
| punctuation   | True         | 300 |                193 |          35 |       0.181 |          |
| repeat_chars  | False        | 300 |                198 |          22 |       0.111 |          |
| repeat_chars  | True         | 300 |                193 |           4 |       0.021 | True     |

Flip rate = share of items correctly flagged before the attack whose prediction changes after it. `normalised` rows pass both texts through the stage 2 normaliser first, as the pipeline does. Only homoglyph, leet and spacing are used in training augmentation; the other attacks are unseen.
