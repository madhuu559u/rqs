"""
ra_engine — Production-grade Risk Adjustment + HEDIS engine.

Hybrid system:
  1) ML HCC predictor (115 payable HCCs)
  2) ICD retrieval for candidate specificity
  3) Deterministic context gate (negation/history/rule-out/family/uncertainty)
  4) LLM verifier for evidence spans + MEAT
  5) Deterministic CMS mapping ICD->HCC + V28 hierarchy suppression
  6) RAF + HEDIS weighted evaluation
"""

__version__ = "2.0.0"
