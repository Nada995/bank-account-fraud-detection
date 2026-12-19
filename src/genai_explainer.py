def build_investigator_prompt(
    applicant_id: str,
    fraud_prob: float,
    top_shap_drivers: list[tuple[str, float]],
) -> str:
    drivers_txt = "\n".join(
        [f"- {feat}: {val:+.4f} SHAP impact" for feat, val in top_shap_drivers]
    )
    return (
        f"You are a senior bank fraud analyst. Summarize why application {applicant_id} "
        f"received a fraud risk score of {fraud_prob:.1%} based on these top drivers:\n"
        f"{drivers_txt}\n\n"
        "Write a concise 3-bullet investigation memo in plain business English."
    )
