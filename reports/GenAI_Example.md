# Generative AI: fraud-investigation memo prototype

The implemented helper `src/genai_explainer.py` converts risk scores and local SHAP drivers to an investigator prompt. It does not call an LLM or authorize a decision.

## Example (illustrative, not measured)
Input: simulated application DEMO-01; model score 0.78; two hypothetical SHAP drivers: name-email similarity +0.35 and 6-hour velocity +0.22. These numbers are examples, not empirical findings.

Prompt: Explain the flagged application in three short bullets, qualify the evidence, and suggest manual verification. Do not infer guilt or protected characteristics.

Illustrative response drafted with ChatGPT:
- The risk score exceeds the example review level; this identifies a case for investigation, not confirmed fraud.
- The similarity and recent-activity signals raised the model score in this illustrative example; their contributions are not causal proof.
- Verify identity and application details using approved procedures before taking any decision.

## Reproducible workflow
Run `python -m src.explain_audit` to generate `reports/local_shap_example.json` from the actual model. Pass the score and drivers into `build_investigator_prompt` in `src/genai_explainer.py`, using a fictitious applicant identifier. Record the generated prompt and an actual LLM result if using an external tool. Review the output manually; do not send personal data, automate rejection or interpret the score as a calibrated probability. This illustrates a human-in-the-loop extension; no live LLM integration or demo video is claimed.
