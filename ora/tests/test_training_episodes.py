"""Offline checks for temporal alignment, loss boundaries and mixed turn routing."""

import json
from itertools import groupby
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from ora.inference.trtllm.turn_protocol import TurnKind, TurnRoutingCfg
from ora.training.data import TEMPLATE, Encoder, Prompts, SupervisedCollator, read_rows
from ora.training.episodes import Episode, messages

pytest.importorskip("trl")
from ora.training.objectives import EpisodeWindow, decode_turn, default_reward, reward_adapter

pytestmark = pytest.mark.cpu


@pytest.fixture()
def encoder(tmp_path):
    vocab = [
        "UNK",
        "user",
        "assistant",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
        "<|image_pad|>",
        "<|video_pad|>",
        "start",
        "change",
        "observed",
        "later",
        "new",
        "<|action_0|>",
        "<|action_1|>",
        "<|robot_task_done|>",
    ]
    raw = Tokenizer(models.WordLevel(dict(zip(vocab, range(len(vocab)), strict=True)), unk_token="UNK"))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, eos_token="<|im_end|>")
    tok.add_tokens([word for word in vocab if word.startswith("<")])

    class Processor:
        tokenizer = tok
        chat_template = TEMPLATE

        def __call__(self, text, **kwargs):
            return tok(text, return_tensors="pt")

    (tmp_path / "config.json").write_text(json.dumps({"ora_action_config": {"path": "side.json"}}))
    (tmp_path / "side.json").write_text(
        json.dumps(
            {
                "token_layout": {
                    "action_token_count": 2,
                    "action_token_offset": 14,
                    "control_tokens": ["<|robot_task_done|>"],
                },
                "action_tokenizer": {"expected_n_tokens": 5},
            }
        )
    )
    return Encoder(Processor(), tmp_path, tmp_path)


@pytest.fixture()
def episode():
    return Episode.model_validate(
        {
            "task": "start",
            "steps": [
                {"observation": "observed", "reasoning": "start", "actions": [0, 1, 0, 1, 0]},
                {"state_bins": [1] * 20, "actions": [0, 1, 0, 1, 0], "loss": False},
                {"observation": "observed", "actions": [1, 1, 0, 1, 1]},
                {"instruction": "change", "reasoning": "new", "answer": "later"},
                {"observation": "later", "done": True},
            ],
        }
    ).model_dump(exclude_none=True)


def test_sft_and_grpo_use_identical_causal_prefixes(episode, encoder):
    batch = SupervisedCollator(encoder, 1024)([episode])
    ids = batch["input_ids"][0]
    labels = batch["labels"][0]
    ds = Prompts([episode], encoder)
    assert len(ds) == 5
    tok = encoder.tokenizer
    assert tok.convert_ids_to_tokens(labels[labels != -100].tolist()) == [
        "<think>",
        "start",
        "</think>",
        "<|im_end|>",
        "<|action_0|>",
        "<|action_1|>",
        "<|action_0|>",
        "<|action_1|>",
        "<|action_0|>",
        "<|action_1|>",
        "<|action_1|>",
        "<|action_0|>",
        "<|action_1|>",
        "<|action_1|>",
        "<think>",
        "new",
        "</think>",
        "later",
        "<|im_end|>",
        "<|robot_task_done|>",
    ]
    for i in range(len(ds)):
        prompt = ds[i]["prompt"]
        rendered = tok.apply_chat_template(
            prompt,
            chat_template=TEMPLATE,
            tokenize=False,
            add_generation_prompt=True,
            is_action_generation=True,
            enable_thinking=True,
        )
        prefix = tok.encode(rendered)
        assert ids[: len(prefix)].tolist() == prefix
        assert labels[len(prefix)] != -100
        assert rendered.count("<think>") == sum("reasoning_content" in turn for turn in prompt)
        assert prompt[-1]["role"] == "user"
    assert "State: 001" in ds[2]["prompt"][4]["content"][0]["text"]
    assert ds[2]["prompt"][5]["content"].startswith("<|action_0|>")
    assert "change" not in str(ds[1])
    assert "later" not in str(ds.reward_row(1))
    assert ds[3]["prompt"][-1]["content"][-1]["text"] == "change"
    with pytest.raises(ValueError, match="max-length"):
        SupervisedCollator(encoder, 10)([episode])


def test_only_open_images_through_current_step(episode, encoder):
    episode["steps"][-1]["images"] = {"top": "missing.jpg"}
    ds = Prompts([episode], encoder)
    assert ds[3]["images"] == []
    with pytest.raises(FileNotFoundError):
        ds[4]


def test_turn_routing_matches_sampling_and_scoring(encoder):
    window = EpisodeWindow(encoder)
    # Each row gets exactly the same choice before the first token.
    ids = torch.tensor([[2, 5, 9, 6, 12, 4, 4], [2, 14, 15, 14, 15, 14, 4], [2, 16, 4, 4, 4, 4, 4]])
    scored = SimpleNamespace(logits=torch.zeros(3, 7, 17))
    window(None, (), dict(input_ids=ids, logits_to_keep=7), scored)
    assert (scored.logits[:, 0] == 0).nonzero()[:, 1].tolist() == [5, 14, 15, 16] * 3
    assert (scored.logits[1, 1:5] == 0).nonzero()[:, 1].tolist() == [14, 15] * 4
    assert (scored.logits[2, 1] == 0).nonzero().flatten().tolist() == [4]
    assert (scored.logits[1, 5] == 0).nonzero().flatten().tolist() == [4]
    assert scored.logits[0, 1, 14] < -100
    assert scored.logits[0, 3, 14] < -100 and scored.logits[0, 3, 12] == 0
    assert scored.logits[0, 3, 4] == 0
    assert scored.logits[0, 4, 14] < -100
    window.step = 0
    for j in range(6):
        out = SimpleNamespace(logits=torch.zeros(3, 1, 17))
        window(None, (), dict(input_ids=ids[:, j : j + 1]), out)
        torch.testing.assert_close(scored.logits[:, j], out.logits[:, 0])


def test_episode_rewards_are_decision_specific(episode, encoder):
    ds = Prompts([episode], encoder)
    reward = reward_adapter(encoder, ds, default_reward)
    combined = [5, 9, 6, 14, 15, 14, 15, 14, 4]
    assert (
        reward([[5, 9, 6, 4], combined[3:], [15, 15, 14, 15, 15, 4], [5, 13, 6, 12, 4], [16, 4]], list(range(5)))
        == [1.0] * 5
    )
    assert reward([[5, 9, 6, 12, 4], combined[3:], combined], [0, 0, 0]) == [0.0] * 3
    assert reward([[16, 4], [5, 9, 6, 4], [14] * 5 + [4]], [0, 1, 4]) == [0.0] * 3
    assert decode_turn(encoder, combined) == {}
    assert decode_turn(encoder, [5, 9]) == {}


def test_text_mask_with_template_spacing(encoder):
    # WordLevel removes whitespace. Use an existing token to simulate the newline token.
    combined = [5, 9, 6, 11, 12, 4]
    window = EpisodeWindow(encoder)
    window.separator = [11]
    ids = torch.tensor([[2, *combined]])
    scored = SimpleNamespace(logits=torch.zeros(1, ids.size(1), 17))
    window(None, (), dict(input_ids=ids, logits_to_keep=ids.size(1)), scored)
    assert (scored.logits[0, 3] == 0).nonzero().flatten().tolist() == [11]
    assert scored.logits[0, 4, 14] < -100 and scored.logits[0, 4, 12] == 0
    window.step = 0
    for j, target in enumerate(combined):
        out = SimpleNamespace(logits=torch.zeros(1, 1, 17))
        window(None, (), dict(input_ids=ids[:, j : j + 1]), out)
        assert out.logits[0, 0, target] == 0
        torch.testing.assert_close(scored.logits[:, j], out.logits[:, 0])


@pytest.mark.parametrize(
    "step",
    [
        {"actions": [1], "reasoning": "two outputs", "answer": "ambiguous"},
        {"reasoning": "invalid", "enable_thinking": False},
        {"reasoning": "invalid", "done": True},
        {"done": True, "loss": False},
        {"state_bins": [256] * 20, "reasoning": "invalid"},
        {"reasoning": "<think>injected", "actions": [1]},
        {"answer": "ambiguous", "actions": [1] * 5},
    ],
)
def test_invalid_steps(step):
    with pytest.raises(ValueError):
        Episode.model_validate({"task": "a", "steps": [{"observation": "x", **step}]})


def test_done_is_terminal():
    with pytest.raises(ValueError, match="last step"):
        Episode.model_validate({"task": "a", "steps": [{"observation": "x", "done": True}] * 2})


EXAMPLES = Path(__file__).resolve().parents[2] / "examples/training/episodes.jsonl"


def test_bundled_episodes():
    rows = read_rows(EXAMPLES)
    assert {"synthetic-interruption", "synthetic-recovery", "synthetic-gripper-close"} <= {
        row["episode_id"] for row in rows
    }
    for row in rows:
        assert row["steps"][-1]["done"]
        for step in row["steps"]:
            for image in step["images"].values():
                assert (EXAMPLES.parent / image).is_file()


def test_gripper_closure_reasoning_is_observation_aligned():
    row = next(row for row in read_rows(EXAMPLES) if row["episode_id"] == "synthetic-gripper-close")
    steps = row["steps"]
    turns, _ = messages(row, EXAMPLES.parent)
    for i in (3, 7):
        before, contact, replay, hold = steps[i - 1 : i + 3]
        assert before["actions"] and before["state_bins"][19] < contact["state_bins"][19]
        assert not contact["instruction"] and contact["loss"]
        assert hold["state_bins"][19] == contact["state_bins"][19] and hold["actions"]
        prompt, frames = messages(row, EXAMPLES.parent, predict=i)
        assert len(frames) == i + 1
        assert prompt == turns[: 2 * i + 1]
        assert prompt[-2]["is_action_turn"]
        assert contact["observation"] in prompt[-1]["content"][-1]["text"]
        assert contact["reasoning"] not in str(prompt)
        assert turns[len(prompt)]["reasoning_content"] == contact["reasoning"]
        prefix = {**row, "steps": steps[: i + 1]}
        assert turns[len(prompt)]["content"] == ""
        assert turns[len(prompt) + 2]["is_action_turn"]
        assert replay["state_bins"] == contact["state_bins"]
        assert default_reward(prefix, {"reasoning": contact["reasoning"]}) == 1.0
        assert default_reward(prefix, {"actions": replay["actions"]}) == 0.0


def test_direct_reply_prefill_and_mixed_mask(encoder):
    row = Episode.model_validate(
        dict(task="start", steps=[dict(instruction="change", enable_thinking=False, answer="later")])
    ).model_dump(exclude_none=True)
    batch = SupervisedCollator(encoder, 128)([row])
    entry = Prompts([row], encoder)[0]
    prompt = encoder.tokenizer.apply_chat_template(
        entry["prompt"], chat_template=TEMPLATE, tokenize=False, add_generation_prompt=True, is_action_generation=True
    )
    assert prompt.endswith("<think>\n\n</think>\n\n")
    assert batch["labels"][0].tolist() == [-100] * len(encoder.tokenizer.encode(prompt)) + [12, 4]
    window = EpisodeWindow(encoder)
    ids = torch.tensor([[2, 5, 6, 12, 4], [2, 1, 2, 16, 4]])
    scored = SimpleNamespace(logits=torch.zeros(2, 3, 17))
    window(None, (), dict(input_ids=ids, logits_to_keep=3), scored)
    assert scored.logits[0, 0, 12] == 0 and scored.logits[0, 0, 14] < -100 and scored.logits[0, 0, 5] < -100
    assert scored.logits[1, 0, 12] < -100 and scored.logits[1, 0, 14] == 0
    window.step = 0
    for j in range(2):
        out = SimpleNamespace(logits=torch.zeros(2, 1, 17))
        window(None, (), dict(input_ids=ids[:, : 3 + j]), out)
        torch.testing.assert_close(scored.logits[:, j], out.logits[:, 0])
    assert reward_adapter(encoder, Prompts([row], encoder), default_reward)([[12, 4]], [0]) == [1.0]
    assert decode_turn(encoder, [12, 4]) == {}
    assert decode_turn(encoder, [5, 6, 12, 4]) == {"answer": "later"}


def test_supervised_spans_match_deployment_router(episode, encoder):
    router = TurnRoutingCfg(5, 4, ((14, 15),) * 5, task_done_token_id=16)
    labels = SupervisedCollator(encoder, 1024)([episode])["labels"][0].tolist()

    spans = [list(group) for enabled, group in groupby(labels, key=lambda x: x != -100) if enabled]
    assert [router.validate_generated_turn(span) for span in spans] == [
        TurnKind.TEXT,
        TurnKind.ACTION,
        TurnKind.ACTION,
        TurnKind.TEXT,
        TurnKind.TEXT,
    ]
    assert spans[0] == [5, 9, 6, 4] and spans[-1] == [16]


@pytest.mark.parametrize("reasoning", ["<think>start</think>", "<think>\n\n</think>", None])
def test_narrated_action_replays_in_separate_turn(encoder, reasoning):
    row = Episode.model_validate(
        dict(
            task="start",
            steps=[
                dict(
                    frame_index=7,
                    observation="observed",
                    reasoning=reasoning,
                    answer="later",
                    replay_action=True,
                    actions=[0, 1, 0, 1, 0],
                )
            ],
        )
    ).model_dump(exclude_none=True)
    ds = Prompts([row], encoder)
    assert len(ds) == 2
    assert "later" not in str(ds[0]["prompt"])
    assert ds[1]["prompt"][1]["content"] == "later"
    assert ds[1]["prompt"][2]["content"][-1]["text"] == "observed"
    assert [s["frame_index"] for s in row["steps"]] == [7, 7]
    tokens = [5] + ([9] if reasoning == "<think>start</think>" else []) + [6, 12, 4]
    action = [14, 15, 14, 15, 14]
    labels = SupervisedCollator(encoder, 128)([row])["labels"][0]
    assert labels[labels != -100].tolist() == tokens + action
    reward = reward_adapter(encoder, ds, default_reward)
    assert reward([tokens, action + [4]], [0, 1]) == [1.0, 1.0]
    assert reward([tokens, action + [4]], [1, 0]) == [0.0, 0.0]


def test_weighted_sft_labels_and_gradients(encoder, episode):
    from ora.training.weighted import ACCURACIES, GROUPS, Metrics, OraSFTTrainer

    batch = SupervisedCollator(encoder, 1024)([episode])
    groups = batch["loss_groups"]
    assert groups[groups != 0].tolist() == [1] * 4 + [3] * 10 + [1] * 3 + [2] * 2 + [4]
    assert torch.equal(groups.eq(0), batch["labels"].eq(-100))
    labels = batch["labels"][:, 1:]
    scores = torch.randn(1, groups.shape[1], 20, requires_grad=True)

    def model(logits_to_keep, **kwargs):
        assert "labels" not in kwargs and "loss_groups" not in kwargs
        return SimpleNamespace(logits=scores[:, logits_to_keep])

    accelerator = SimpleNamespace(device="cpu", num_processes=1, reduce=lambda x, reduction: x)
    trainer = SimpleNamespace(
        weights=torch.tensor([0.0, 1.0, 0.0, 3.0, 2.0]),
        data_collator=SimpleNamespace(encoder=encoder),
        accelerator=accelerator,
        ora_metrics=Metrics([k + "_loss" for k in GROUPS] + list(ACCURACIES)),
    )
    ce = torch.nn.functional.cross_entropy(scores[0, :-1], labels[0], reduction="none")
    weights = trainer.weights[groups[0, 1:]]
    denominator = OraSFTTrainer._get_num_items_in_batch(trainer, [batch, batch], "cpu")
    loss = OraSFTTrainer.compute_loss(trainer, model, batch, num_items_in_batch=denominator)
    torch.testing.assert_close(loss, (ce * weights).sum() / weights.sum() / 2)
    loss.backward()
    assert not scores.grad[0, :-1][weights == 0].any()
    assert scores.grad[0, :-1][weights > 0].abs().sum() > 0
    log = trainer.ora_metrics.flush(accelerator)
    assert log["action_loss"] == pytest.approx(ce[groups[0, 1:] == 3].mean().item())
    assert set(ACCURACIES) <= log.keys()
    assert trainer.ora_metrics.flush(accelerator) == {}


def test_planned_prompt_lengths_match_real_prefixes(encoder, episode):
    from ora.training.batching import measure

    ds = Prompts([episode], encoder)
    sizes = measure(episode, encoder, True, 1024)
    for i, (_, j) in enumerate(ds.targets):
        prefix = encoder.tokenizer.apply_chat_template(
            ds[i]["prompt"],
            chat_template=TEMPLATE,
            tokenize=False,
            add_generation_prompt=True,
            is_action_generation=True,
            enable_thinking=True,
        )
        assert sizes[j].tokens == len(encoder.tokenizer.encode(prefix))
