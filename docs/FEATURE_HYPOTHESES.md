# Feature hypotheses (written before modelling)

For each family: why an AI video should differ from a real one, and the expected
direction. The evidence tables at the bottom are generated from the data; this file
is the contract we test the data against, not a description fitted after the fact.

| Family | Why an AI video should differ | Expected direction (AI vs real) | Evidence (univariate AUC, ablation, SHAP) |
|---|---|---|---|
| temporal | Generators often synthesise frames with weak long-range coherence: motion is too smooth, or jitters; luminance can flicker between frames. | Lower or oddly uniform frame differences and flow; higher flicker or flow irregularity in some generators. Direction unknown, so we test both. | see generated table |
| frequency | Up-sampling and decoder layers leave a different spectrum: less true high-frequency detail, sometimes periodic peaks. | Lower high-frequency share and a steeper radial spectrum slope. | see generated table |
| noise and texture | Real cameras add sensor noise with spatial structure; generated frames are often cleaner or have over-smooth skin and surfaces. | Lower noise residual std, lower Laplacian variance, different LBP entropy. | see generated table |
| colour | Generated footage can be over-saturated or have unusual tone ranges and histogram shapes. | Higher or less varied saturation; different histogram entropy. | see generated table |
| compression | Real uploads carry one encoder history; generated clips may be encoded once from clean frames, showing different block and quantisation traces. | Different blockiness and DCT sparsity. Weakened by resizing, so we expect a small effect. | see generated table |
| metadata (ablation only) | Source platforms and encoders differ by class, which is a shortcut rather than evidence of synthesis. | Strong separation expected if scraped; therefore excluded from the primary model. | metadata-only baseline in EVALUATION.md |

Rules: at most two follow-up feature rounds, each tied to a hypothesis added here
with a date, before looking at test-fold results.

<!-- BEGIN:evidence -->
Not generated yet. Run the **extract** job from the Train and validate page.
<!-- END:evidence -->
