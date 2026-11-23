"""Answer the participant questions from one saved text with the joint judge's budget."""
import json

from .bayesian import JOINT_THINKING_BUDGET, thinking_json, _number

INSTRUCTION = (
    "\n\nAnswer the following participant questions from this reading. In your thinking, "
    "consider what the reported observations imply and where they leave the answer uncertain. "
    "For each question give one number on its indicated scale. Return a single JSON object "
    "mapping each question tag to its numeric answer.\n"
)


def question_scales(queries, displayed=None):
    fields = ("tag", "prompt", "min", "max", "low_label", "mid_label", "high_label")
    scales = [{key: q[key] for key in fields if key in q} for q in queries]
    for scale in scales:
        if displayed and displayed["tag"] == scale["tag"]:
            scale["prompt"] = displayed["prompt"]
            for key, label in zip(("low_label", "mid_label", "high_label"), displayed["labels"], strict=True):
                scale[key] = label
    return scales


def rate(client, prefix, text, scales):
    prompt = prefix + text + INSTRUCTION + json.dumps(scales, ensure_ascii=False)

    def validate(obj):
        for scale in scales:
            tag = scale["tag"]
            if not scale["min"] <= _number(obj[tag]) <= scale["max"]:
                raise ValueError(f"{tag} is outside its scale")
        return obj

    return thinking_json(client, prompt, None, [s["tag"] for s in scales], JOINT_THINKING_BUDGET, validate)
