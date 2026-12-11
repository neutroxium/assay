"""Falsification-first analyses over a ModelHandle, one module per method.

``audit`` (4-axis recipe audit), ``causal`` (ablation vs random controls, dose steering), ``phase`` (dose-response
curves and pair landscapes), ``interactions`` (weight coupling, pair synergy, persona-vector decomposition),
``oscilloscope`` (SwiGLU gate/up traces and the unembedding meter), ``verify`` (single- and multi-layer procedures
compiled into weights), ``transplant`` (Base -> Target weight diffs; causal transplants of components, depth quartiles
and neurons), ``procrustes`` (held-out orthogonal Procrustes geometry), ``scan`` (weight-space, contrastive and
activation-outlier neuron discovery), ``erasure`` (directional concept erasure with orthogonal nulls and reversible
weight compilation), ``trajectory`` (chunked layerwise logit-lens profiler), ``report`` (Markdown & standalone HTML
report renderer), and ``compare`` (side-by-side run comparator and reproducibility auditor).
"""
