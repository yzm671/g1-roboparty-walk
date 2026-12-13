"""Development-only stop rules, run after a durable 25-update checkpoint."""

import json


def reason(row, walk, arm, out):
    if not all(r["success"] for r in walk.values()) or row["turns"]["complete"] != 3:
        return "development_termination"
    entry = row["entry"]
    if entry["invalid"]:
        return "invalid_contact_signal"
    if arm == "B":
        history = json.loads((out.parent / "A/reviews/state.json").read_text())["history"]
        ref = next(x["entry"] for x in history if x["iteration"] == row["iteration"])
        if entry["short_or_pending_fraction"] > ref["short_or_pending_fraction"] + 0.10:
            return "more_short_contacts"
        if entry["mean_support_ms"] < 0.8 * ref["mean_support_ms"]:
            return "shorter_support"
        outside = entry["ankle_outside"] / entry["foot_samples"]
        control = ref["ankle_outside"] / ref["foot_samples"]
        if outside > max(1.5 * control, control + 0.01):
            return "more_ankle_excursions"
    return None
