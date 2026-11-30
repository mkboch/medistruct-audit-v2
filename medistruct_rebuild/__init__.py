"""medistruct_rebuild: modern-model rebuild of the MediStruct study with Bidirectional Clinical
Semantic Verification (BCSV).

Sub-modules
-----------
schema        clinical assertion representation, enums, JSON schemas for model outputs
textproc      normalisation, sections and sentences with character offsets
lexicon       clinical abbreviations, symptom lexicon, context cues, medication normalisation
rules         deterministic context classifier (negation, temporality, certainty, experiencer,
              medication status) used by baseline B and by the selective router
alignment     lightweight candidate retrieval between assertions and source passages
inventory     independent source-finding inventory used for completeness checking
llm           local-only OpenAI-compatible client for vLLM (structured outputs, accounting)
serving       sequential vLLM server management on a single GPU
verifier      forward (faithfulness) and reverse (completeness) verification, routing
extraction    model-agnostic attribute-aware extraction with per-attempt view provenance
synthetic     fictional clinical notes with ground truth and controlled error injection
metrics       semantic precision/recall/F1, detection metrics, clustered bootstrap
privacy       allowlist sanitiser for anything leaving the restricted environment
"""
__version__ = "0.1.0"
