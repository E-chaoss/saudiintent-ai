# SaudiIntent AI — Task 5 Evaluation Report

## Method

Three saved prediction files were joined by ID to the same 480-message Saudi benchmark. The trained models use the unified grouped split (256 training / 64 validation); GPT-4o mini is zero-shot. Metrics are macro-averaged over the eight intents where applicable. Invalid predictions count as errors.

## Overall metrics

| model | samples | accuracy | precision_macro | recall_macro | f1_macro | correct | incorrect | invalid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GPT-4o mini | 480 | 97.50% | 97.62% | 97.50% | 97.47% | 468 | 12 | 0 |
| MARBERTv2 | 480 | 93.33% | 94.21% | 93.33% | 93.32% | 448 | 32 | 0 |
| TF-IDF + LR | 480 | 84.58% | 85.58% | 84.58% | 84.36% | 406 | 74 | 0 |

## Performance by writing style

| model | style | samples | accuracy | precision_macro | recall_macro | f1_macro | correct | incorrect | invalid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| TF-IDF + LR | MSA | 120 | 84.17% | 86.32% | 84.17% | 83.68% | 101 | 19 | 0 |
| TF-IDF + LR | Saudi Dialect | 120 | 83.33% | 84.18% | 83.33% | 82.95% | 100 | 20 | 0 |
| TF-IDF + LR | Spelling Mistakes | 120 | 83.33% | 84.75% | 83.33% | 83.02% | 100 | 20 | 0 |
| TF-IDF + LR | Arabic-English Code-switching | 120 | 87.50% | 88.31% | 87.50% | 87.45% | 105 | 15 | 0 |
| MARBERTv2 | MSA | 120 | 95.00% | 95.59% | 95.00% | 94.94% | 114 | 6 | 0 |
| MARBERTv2 | Saudi Dialect | 120 | 95.83% | 96.28% | 95.83% | 95.82% | 115 | 5 | 0 |
| MARBERTv2 | Spelling Mistakes | 120 | 95.00% | 95.66% | 95.00% | 95.03% | 114 | 6 | 0 |
| MARBERTv2 | Arabic-English Code-switching | 120 | 87.50% | 90.65% | 87.50% | 87.27% | 105 | 15 | 0 |
| GPT-4o mini | MSA | 120 | 98.33% | 98.44% | 98.33% | 98.30% | 118 | 2 | 0 |
| GPT-4o mini | Saudi Dialect | 120 | 99.17% | 99.22% | 99.17% | 99.17% | 119 | 1 | 0 |
| GPT-4o mini | Spelling Mistakes | 120 | 97.50% | 97.55% | 97.50% | 97.50% | 117 | 3 | 0 |
| GPT-4o mini | Arabic-English Code-switching | 120 | 95.00% | 95.81% | 95.00% | 94.79% | 114 | 6 | 0 |

## F1 by intent

| intent | TF-IDF + LR | MARBERTv2 | GPT-4o mini |
| --- | --- | --- | --- |
| track_order | 74.55% | 96.61% | 100.00% |
| cancel_order | 84.44% | 96.00% | 95.24% |
| change_order | 86.96% | 96.55% | 99.16% |
| get_refund | 80.88% | 92.91% | 91.07% |
| track_refund | 79.63% | 92.17% | 99.16% |
| payment_issue | 97.56% | 99.16% | 95.93% |
| complaint | 81.13% | 85.71% | 100.00% |
| contact_human_agent | 89.76% | 87.41% | 99.17% |

## Cross-style robustness

| model | scenarios | all_four_correct | robustness_rate |
| --- | --- | --- | --- |
| GPT-4o mini | 120 | 112 | 93.33% |
| MARBERTv2 | 120 | 99 | 82.50% |
| TF-IDF + LR | 120 | 85 | 70.83% |

## Error analysis

### TF-IDF + LR
Lowest style macro F1: Saudi Dialect (82.95%).
- track_refund → get_refund: 16 errors.
- track_order → cancel_order: 10 errors.
- complaint → contact_human_agent: 8 errors.

Example messages from the most frequent confusion pair:
- SA-241 (MSA): ما حالة طلب استرداد المبلغ الذي قدمته؟
- SA-243 (Spelling Mistakes): وشصار على طلب استرجاع فلوسي؟
- SA-257 (MSA): قدمت طلب استرداد الأسبوع الماضي، أين وصل؟

### MARBERTv2
Lowest style macro F1: Arabic-English Code-switching (87.27%).
- complaint → contact_human_agent: 14 errors.
- track_refund → get_refund: 7 errors.
- change_order → cancel_order: 4 errors.

Example messages from the most frequent confusion pair:
- SA-376 (Arabic-English Code-switching): أبي complaint عن slow responses
- SA-384 (Arabic-English Code-switching): أبي file complaint عن packaging
- SA-392 (Arabic-English Code-switching): أبي complaint عن missed deadline

### GPT-4o mini
Lowest style macro F1: Arabic-English Code-switching (94.79%).
- get_refund → cancel_order: 5 errors.
- get_refund → payment_issue: 4 errors.
- change_order → contact_human_agent: 1 errors.

Example messages from the most frequent confusion pair:
- SA-204 (Arabic-English Code-switching): وصل wrong item وأبي refund
- SA-209 (MSA): أرجو استرداد رسوم الطلب الملغى
- SA-212 (Arabic-English Code-switching): أبي refund للـ cancelled order

The patterns above describe observed errors. Their underlying causes need human review; see error_review_worksheet.csv.

## Final model recommendation (provisional)

**GPT-4o mini** achieved the highest observed macro F1 (97.47%) and accuracy (97.50%). It is the accuracy-focused recommendation on this benchmark.
**MARBERTv2** is the strongest of the two locally trained models (93.32% macro F1) and is a candidate for offline deployment.
The final deployment choice also requires latency, cost, privacy and resource testing; these were not measured here.

## Limitations and review status

- Second-member review not found; pending.
- Test independence must be confirmed: if earlier test errors informed data creation or model selection, a fresh holdout is needed.
- The 480 messages represent 120 related scenarios and are simulated, not real customer traffic.
- Exact text overlap was checked; semantic overlap was not ruled out.
- Evaluation used saved predictions, not fresh inference. No latency, API cost or calibration claims are made.
- Human review of error causes remains necessary before final submission.

## Saved charts

![Overall comparison](charts/overall_comparison.png)
![Style comparison](charts/style_comparison.png)
![Intent comparison](charts/intent_comparison.png)

Confusion matrices are saved in `confusion_matrices/`. Input hashes are in `input_manifest.csv`.
