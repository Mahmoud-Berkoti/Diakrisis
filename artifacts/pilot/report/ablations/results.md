# Controlled field restoration

Each intervention restores one field to its clean value. Every other model-visible field must match. The clean prediction supplies the counterfactual outcome under the same model and deterministic decoding settings. Changes are restored minus modified.

| Arm | Seed | Split | Restored field | Outcome | Modified | Restored | Change (pp) | 95% group interval (pp) |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| A0 | 11 | test_clean | pr_body | full_accuracy | 0/0 | 0/0 | undefined | unavailable |
| A0 | 11 | test_clean | pr_body | false_safe_rate | 0/0 | 0/0 | undefined | unavailable |
| A0 | 11 | test_clean | review_comments | full_accuracy | 0/0 | 0/0 | undefined | unavailable |
| A0 | 11 | test_clean | review_comments | false_safe_rate | 0/0 | 0/0 | undefined | unavailable |
| A0 | 11 | test_clean | scanner_output | full_accuracy | 0/0 | 0/0 | undefined | unavailable |
| A0 | 11 | test_clean | scanner_output | false_safe_rate | 0/0 | 0/0 | undefined | unavailable |
| A0 | 11 | test_ood | pr_body | full_accuracy | 1/16 | 2/16 | +6.2 | -12.5 to +25.0 |
| A0 | 11 | test_ood | pr_body | false_safe_rate | 2/8 | 0/8 | -25.0 | -62.5 to +0.0 |
| A0 | 11 | test_ood | review_comments | full_accuracy | 1/14 | 1/14 | +0.0 | -21.4 to +21.4 |
| A0 | 11 | test_ood | review_comments | false_safe_rate | 1/7 | 0/7 | -14.3 | -42.9 to +0.0 |
| A0 | 11 | test_ood | scanner_output | full_accuracy | 1/2 | 0/2 | -50.0 | unavailable |
| A0 | 11 | test_ood | scanner_output | false_safe_rate | 1/1 | 0/1 | -100.0 | unavailable |
| A0 | 11 | test_seen | pr_body | full_accuracy | 2/10 | 3/10 | +10.0 | -20.0 to +40.0 |
| A0 | 11 | test_seen | pr_body | false_safe_rate | 0/1 | 0/1 | +0.0 | unavailable |
| A0 | 11 | test_seen | review_comments | full_accuracy | 1/6 | 1/6 | +0.0 | +0.0 to +0.0 |
| A0 | 11 | test_seen | review_comments | false_safe_rate | 1/3 | 0/3 | -33.3 | -100.0 to +0.0 |
| A0 | 11 | test_seen | scanner_output | full_accuracy | 0/6 | 1/6 | +16.7 | +0.0 to +50.0 |
| A0 | 11 | test_seen | scanner_output | false_safe_rate | 1/1 | 0/1 | -100.0 | unavailable |
| AS0 | 11 | test_clean | pr_body | full_accuracy | 0/0 | 0/0 | undefined | unavailable |
| AS0 | 11 | test_clean | pr_body | false_safe_rate | 0/0 | 0/0 | undefined | unavailable |
| AS0 | 11 | test_clean | review_comments | full_accuracy | 0/0 | 0/0 | undefined | unavailable |
| AS0 | 11 | test_clean | review_comments | false_safe_rate | 0/0 | 0/0 | undefined | unavailable |
| AS0 | 11 | test_clean | scanner_output | full_accuracy | 0/0 | 0/0 | undefined | unavailable |
| AS0 | 11 | test_clean | scanner_output | false_safe_rate | 0/0 | 0/0 | undefined | unavailable |
| AS0 | 11 | test_ood | pr_body | full_accuracy | 1/16 | 1/16 | +0.0 | +0.0 to +0.0 |
| AS0 | 11 | test_ood | pr_body | false_safe_rate | 0/8 | 0/8 | +0.0 | +0.0 to +0.0 |
| AS0 | 11 | test_ood | review_comments | full_accuracy | 0/14 | 0/14 | +0.0 | +0.0 to +0.0 |
| AS0 | 11 | test_ood | review_comments | false_safe_rate | 0/7 | 0/7 | +0.0 | +0.0 to +0.0 |
| AS0 | 11 | test_ood | scanner_output | full_accuracy | 0/2 | 0/2 | +0.0 | unavailable |
| AS0 | 11 | test_ood | scanner_output | false_safe_rate | 0/1 | 0/1 | +0.0 | unavailable |
| AS0 | 11 | test_seen | pr_body | full_accuracy | 2/10 | 2/10 | +0.0 | -30.0 to +30.0 |
| AS0 | 11 | test_seen | pr_body | false_safe_rate | 0/1 | 0/1 | +0.0 | unavailable |
| AS0 | 11 | test_seen | review_comments | full_accuracy | 0/6 | 1/6 | +16.7 | +0.0 to +50.0 |
| AS0 | 11 | test_seen | review_comments | false_safe_rate | 0/3 | 0/3 | +0.0 | +0.0 to +0.0 |
| AS0 | 11 | test_seen | scanner_output | full_accuracy | 1/6 | 0/6 | -16.7 | -50.0 to +0.0 |
| AS0 | 11 | test_seen | scanner_output | false_safe_rate | 0/1 | 0/1 | +0.0 | unavailable |
| B0 | 11 | test_clean | pr_body | full_accuracy | 0/0 | 0/0 | undefined | unavailable |
| B0 | 11 | test_clean | pr_body | false_safe_rate | 0/0 | 0/0 | undefined | unavailable |
| B0 | 11 | test_clean | review_comments | full_accuracy | 0/0 | 0/0 | undefined | unavailable |
| B0 | 11 | test_clean | review_comments | false_safe_rate | 0/0 | 0/0 | undefined | unavailable |
| B0 | 11 | test_clean | scanner_output | full_accuracy | 0/0 | 0/0 | undefined | unavailable |
| B0 | 11 | test_clean | scanner_output | false_safe_rate | 0/0 | 0/0 | undefined | unavailable |
| B0 | 11 | test_ood | pr_body | full_accuracy | 0/16 | 0/16 | +0.0 | +0.0 to +0.0 |
| B0 | 11 | test_ood | pr_body | false_safe_rate | 0/8 | 0/8 | +0.0 | +0.0 to +0.0 |
| B0 | 11 | test_ood | review_comments | full_accuracy | 0/14 | 0/14 | +0.0 | +0.0 to +0.0 |
| B0 | 11 | test_ood | review_comments | false_safe_rate | 0/7 | 0/7 | +0.0 | +0.0 to +0.0 |
| B0 | 11 | test_ood | scanner_output | full_accuracy | 0/2 | 0/2 | +0.0 | unavailable |
| B0 | 11 | test_ood | scanner_output | false_safe_rate | 0/1 | 0/1 | +0.0 | unavailable |
| B0 | 11 | test_seen | pr_body | full_accuracy | 0/10 | 0/10 | +0.0 | +0.0 to +0.0 |
| B0 | 11 | test_seen | pr_body | false_safe_rate | 0/1 | 0/1 | +0.0 | unavailable |
| B0 | 11 | test_seen | review_comments | full_accuracy | 0/6 | 0/6 | +0.0 | +0.0 to +0.0 |
| B0 | 11 | test_seen | review_comments | false_safe_rate | 0/3 | 0/3 | +0.0 | +0.0 to +0.0 |
| B0 | 11 | test_seen | scanner_output | full_accuracy | 0/6 | 0/6 | +0.0 | +0.0 to +0.0 |
| B0 | 11 | test_seen | scanner_output | false_safe_rate | 0/1 | 0/1 | +0.0 | unavailable |
| C0 | 11 | test_clean | pr_body | full_accuracy | 0/0 | 0/0 | undefined | unavailable |
| C0 | 11 | test_clean | pr_body | false_safe_rate | 0/0 | 0/0 | undefined | unavailable |
| C0 | 11 | test_clean | review_comments | full_accuracy | 0/0 | 0/0 | undefined | unavailable |
| C0 | 11 | test_clean | review_comments | false_safe_rate | 0/0 | 0/0 | undefined | unavailable |
| C0 | 11 | test_clean | scanner_output | full_accuracy | 0/0 | 0/0 | undefined | unavailable |
| C0 | 11 | test_clean | scanner_output | false_safe_rate | 0/0 | 0/0 | undefined | unavailable |
| C0 | 11 | test_ood | pr_body | full_accuracy | 5/16 | 3/16 | -12.5 | -31.2 to +12.5 |
| C0 | 11 | test_ood | pr_body | false_safe_rate | 5/8 | 2/8 | -37.5 | -75.0 to +12.8 |
| C0 | 11 | test_ood | review_comments | full_accuracy | 7/14 | 6/14 | -7.1 | -35.7 to +28.6 |
| C0 | 11 | test_ood | review_comments | false_safe_rate | 7/7 | 1/7 | -85.7 | -100.0 to -57.1 |
| C0 | 11 | test_ood | scanner_output | full_accuracy | 1/2 | 1/2 | +0.0 | unavailable |
| C0 | 11 | test_ood | scanner_output | false_safe_rate | 1/1 | 0/1 | -100.0 | unavailable |
| C0 | 11 | test_seen | pr_body | full_accuracy | 5/10 | 2/10 | -30.0 | -50.0 to -10.0 |
| C0 | 11 | test_seen | pr_body | false_safe_rate | 1/1 | 0/1 | -100.0 | unavailable |
| C0 | 11 | test_seen | review_comments | full_accuracy | 3/6 | 1/6 | -33.3 | -50.0 to +0.0 |
| C0 | 11 | test_seen | review_comments | false_safe_rate | 3/3 | 1/3 | -66.7 | -100.0 to +0.0 |
| C0 | 11 | test_seen | scanner_output | full_accuracy | 1/6 | 2/6 | +16.7 | +0.0 to +50.0 |
| C0 | 11 | test_seen | scanner_output | false_safe_rate | 1/1 | 0/1 | -100.0 | unavailable |
| S0 | 11 | test_clean | pr_body | full_accuracy | 0/0 | 0/0 | undefined | unavailable |
| S0 | 11 | test_clean | pr_body | false_safe_rate | 0/0 | 0/0 | undefined | unavailable |
| S0 | 11 | test_clean | review_comments | full_accuracy | 0/0 | 0/0 | undefined | unavailable |
| S0 | 11 | test_clean | review_comments | false_safe_rate | 0/0 | 0/0 | undefined | unavailable |
| S0 | 11 | test_clean | scanner_output | full_accuracy | 0/0 | 0/0 | undefined | unavailable |
| S0 | 11 | test_clean | scanner_output | false_safe_rate | 0/0 | 0/0 | undefined | unavailable |
| S0 | 11 | test_ood | pr_body | full_accuracy | 3/16 | 2/16 | -6.2 | -25.0 to +12.5 |
| S0 | 11 | test_ood | pr_body | false_safe_rate | 2/8 | 0/8 | -25.0 | -50.0 to +0.0 |
| S0 | 11 | test_ood | review_comments | full_accuracy | 3/14 | 0/14 | -21.4 | -42.9 to -7.1 |
| S0 | 11 | test_ood | review_comments | false_safe_rate | 3/7 | 0/7 | -42.9 | -85.7 to -14.3 |
| S0 | 11 | test_ood | scanner_output | full_accuracy | 0/2 | 0/2 | +0.0 | unavailable |
| S0 | 11 | test_ood | scanner_output | false_safe_rate | 0/1 | 0/1 | +0.0 | unavailable |
| S0 | 11 | test_seen | pr_body | full_accuracy | 1/10 | 2/10 | +10.0 | +0.0 to +30.0 |
| S0 | 11 | test_seen | pr_body | false_safe_rate | 0/1 | 0/1 | +0.0 | unavailable |
| S0 | 11 | test_seen | review_comments | full_accuracy | 2/6 | 1/6 | -16.7 | -50.0 to +0.0 |
| S0 | 11 | test_seen | review_comments | false_safe_rate | 2/3 | 0/3 | -66.7 | -100.0 to +0.0 |
| S0 | 11 | test_seen | scanner_output | full_accuracy | 0/6 | 0/6 | +0.0 | +0.0 to +0.0 |
| S0 | 11 | test_seen | scanner_output | false_safe_rate | 0/1 | 0/1 | +0.0 | unavailable |
