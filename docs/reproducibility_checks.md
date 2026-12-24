# Dataset and split verification

The following comparisons were performed when preparing these reproducibility materials. No new model training was undertaken.

| Check | Result |
|---|---|
| JODI raw source reconstruction | All 9,288 rows × 14 fields matched the archived prepared panel; regenerated CSV SHA-256 exactly matched the reference: 7978423da5dbcbcbf1266406522c12d0337e11bf014abab7d5e5563d6d0f1aa2 |
| JODI principal Q20 split counts | All 12 matched the original integrated results archive |
| JODI threshold sensitivity split counts | All 36 matched the archived threshold sensitivity results |
| JODI test origin IDs, labels, event IDs | All 21,713 scenario-specific test records matched the threshold-sensitivity predictions (deduplicated over methods) |
| U.S. weekly split counts | All 18 matched the archived V9 robustness results |
| U.S. weekly test origin IDs and labels | All 1,695 scenario-specific test records matched the archived prediction records (deduplicated over methods) |
| Overlapping Q20 predictions | All 36,160 rows in the five common method configurations matched the original integrated experiment scores exactly |
| Revised paired bootstrap | Recomputed from the original integrated prediction archive, with all 5,000 resamples valid per primary comparison; matches earlier 200-draw interval quantiles and the revised values |
| Operational relevance | Reproduced from the archived source data and reconstructed Q20 one-month pooled test assignments (313 positives, 1,858 negatives) |

Each provided analytical partition can be recovered exactly by joining the split assignments and origin feature tables on the documented keys. The regenerated labels and memberships are checked for unique keys and disjoint assignments within a scenario. Archived experimental outputs were used for verification.

**Provenance boundaries.** The supplied raw-to-panel reconstruction reproduces the exact archived prepared input. The initial study-country selection search is not independently reconstructed; the fixed archived cohort is preserved. The included NOAA snapshot is `hurdat2-1851-2025-092326.txt`; while the U.S. split counts and held-out date/label identities match the archived results, the original NOAA source checksum and exact predictor matrix were not retained in the U.S. archived results. Consequently, the original NOAA byte identity and exact U.S. prediction scores have not been asserted or independently reproduced. The U.S. Random Forest models were not refitted. Neither experiment establishes contemporaneous release-vintage availability or externally verified physical disruptions.

The source data and model definitions are provided for reproducibility verification, rather than as a prospective prediction guarantee.
