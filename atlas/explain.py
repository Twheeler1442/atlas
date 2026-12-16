"""Plain-English explanations of investigation findings.

Each explanation says what was found, why it matters for the model, what ATLAS recommends, and what each
decision would do. Templates are filled from the finding's own evidence and columns, so the text always
matches the numbers in the finding.
"""

from __future__ import annotations

from typing import Any

_ACTION = {
    "exclude_feature": "accepting drops {col} from the features in the next mission version",
    "deduplicate_rows": "accepting builds a deduplicated copy of the dataset (the original stays untouched) for the next mission version",
    "change_split_strategy": "accepting switches the next mission version to a group split, so each ID stays on one side",
    "review": "there is no automatic fix; read the evidence and record a decision",
    "no_action": "nothing to fix; this is a note",
}

_TEXT: dict[str, dict[str, str]] = {
    "post_outcome_feature": {
        "what": "{col} is filled in after the moment you'd make the prediction.",
        "why": "A model trained with it learns from the answer itself, so it looks brilliant in testing and fails "
        "in real use, where that value doesn't exist yet. This is the most common way models get fooled.",
        "recommend": "Exclude {col}.",
    },
    "target_proxy": {
        "what": "{col} on its own almost perfectly predicts the outcome.",
        "why": "Variables that good are usually a side effect of the outcome (a cancellation call logged because "
        "the customer was leaving), not a cause you can use ahead of time.",
        "recommend": "Exclude {col}, unless you're sure it is known before the prediction date; then keep it "
        "with a reason that says how you know.",
    },
    "identifier_as_feature": {
        "what": "{col} looks like a row or record ID.",
        "why": "IDs carry no real signal. A model can memorize them or pick up how rows were numbered over time, "
        "which won't hold for new rows.",
        "recommend": "Exclude {col}.",
    },
    "exact_duplicate_rows": {
        "what": "Some rows are exact copies of other rows.",
        "why": "Copies can land on both sides of the train/test split, so the model is tested on rows it already "
        "saw. That inflates scores. They also over-count whatever they describe.",
        "recommend": "Remove duplicates, unless repeated identical rows are real events in your data.",
    },
    "timestamp_after_prediction_time": {
        "what": "Some values of {col} are dates after the prediction date.",
        "why": "A date from the future can't be known when the prediction is made. If {col} becomes a feature, "
        "those rows leak information.",
        "recommend": "Keep with a reason: raw dates are never features, and the days-since variable treats dates "
        "after the prediction date as missing. Exclude {col} if you don't want it used at all.",
    },
    "missing_values": {
        "what": "{col} is blank in some rows.",
        "why": "Models need a value in every cell. ATLAS fills numeric gaps with the training median and adds a "
        "0/1 'was missing' flag, so the gap itself can be used as a signal.",
        "recommend": "Nothing to do unless the blanks mean something specific; then fix them at the source.",
    },
    "rare_positive_class": {
        "what": "Only a small share of rows have the outcome you're predicting.",
        "why": "Accuracy is misleading here: predicting 'no' for everyone scores high. ATLAS ranks models by "
        "average precision, which rewards finding the rare positives.",
        "recommend": "Nothing to do. Keep the default metric.",
    },
    "repeated_entities": {
        "what": "The same {col} appears in many rows (for example one row per customer per month).",
        "why": "That's normal for snapshot data. The temporal split trains on earlier dates and tests on later "
        "ones, so the same customer at the same time never sits on both sides.",
        "recommend": "Nothing to do with a temporal or group split.",
    },
    "repeated_entities_random_split": {
        "what": "The same {col} appears in many rows, and the split is random.",
        "why": "A random split puts some of a customer's rows in training and others in testing. The model "
        "recognizes the customer instead of learning patterns, and the scores come out too high.",
        "recommend": "Group by ID.",
    },
    "conflicting_entity_timestamp_rows": {
        "what": "Some {col} values have more than one row for the same date, with different values.",
        "why": "Two different versions of the same customer on the same day means one is wrong or the data was "
        "joined twice. The model can't tell which to believe.",
        "recommend": "Review the source. Keep with a reason if both rows are real (two accounts, say).",
    },
    "split_infeasible": {
        "what": "ATLAS can't divide this data into training, validation and final-test rows the way the mission asks.",
        "why": "Without separate rows to test on, any score would be measured on data the model already learned from, "
        "so it would tell you nothing about new data. Training is blocked rather than allowed to fail halfway.",
        "recommend": "Pick a date column with more distinct dates, or switch the split to group (by ID) or stratified "
        "random. The evidence says exactly what was missing.",
    },
    "constant_column": {
        "what": "{col} has the same value in every row.",
        "why": "A column that never changes can't help tell rows apart.",
        "recommend": "Nothing to do; ATLAS already ignores it.",
    },
    "target_missing": {
        "what": "The outcome is blank in some rows.",
        "why": "Rows without an outcome can't be used to train or test, so ATLAS leaves them out.",
        "recommend": "Nothing to do unless blank means 'no'; then fill it in at the source.",
    },
    "single_class_target": {
        "what": "The outcome has only one value.",
        "why": "With no examples of the other outcome, there's nothing to learn.",
        "recommend": "Check the target column and the --positive-label value.",
    },
}

_GENERIC = {
    "what": "ATLAS flagged {col}.",
    "why": "See the evidence for details.",
    "recommend": "Review and record a decision.",
}

_CHOICES = {
    "accepted": "apply ATLAS's fix",
    "justified": "keep things as they are and record why it's fine",
    "dismissed": "say the finding is wrong",
}


def explain(finding: dict[str, Any]) -> dict[str, Any]:
    cols = finding.get("affected_columns") or []
    col = ", ".join(cols) if cols else "the data"
    t = _TEXT.get(finding["check"], _GENERIC)
    kind = (finding.get("proposed_action") or {}).get("kind") or "review"
    blocking = finding["severity"] in ("critical", "high")
    return {
        "what": t["what"].format(col=col),
        "why": t["why"].format(col=col),
        "recommend": t["recommend"].format(col=col),
        "fix": _ACTION.get(kind, _ACTION["review"]).format(col=col),
        "blocks_training": blocking,
        "severity_meaning": {
            "critical": "will fool the model; training is blocked until you decide",
            "high": "likely to fool the model; training is blocked until you decide",
            "medium": "worth a decision, but training can go ahead",
            "low": "minor",
            "info": "a note, no decision needed",
        }.get(finding["severity"], ""),
        "choices": _CHOICES,
        "evidence": finding.get("summary", ""),
    }
