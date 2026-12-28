"""Optional exact-match reward for the short text answers in grpo.jsonl."""


def exact_answer(row, prediction):
    accepted = [row["answer"], *row.get("aliases", [])]
    return float(prediction.strip().casefold() in {answer.strip().casefold() for answer in accepted})
