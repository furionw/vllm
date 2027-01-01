# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from pathlib import Path

from transformers import AutoConfig, AutoTokenizer

from tests.utils import RemoteOpenAIServer


def test_grammar_after_prefilled_reasoning(tmp_path: Path) -> None:
    # Exercise the M3 parser with a small model and a deterministic first token.
    model = "Qwen/Qwen3-0.6B"
    tokenizer = AutoTokenizer.from_pretrained(model)
    tokenizer.add_special_tokens(
        {"additional_special_tokens": ["<mm:think>", "</mm:think>", "]~b]"]}
    )
    tokenizer.chat_template = "{{ messages[0]['content'] }}]~b]ai<mm:think>"
    tokenizer.save_pretrained(tmp_path)
    AutoConfig.from_pretrained(model).save_pretrained(tmp_path)
    close = tokenizer.convert_tokens_to_ids("</mm:think>")

    args = [
        "--tokenizer",
        str(tmp_path),
        "--reasoning-parser",
        "minimax_m3",
        "--enforce-eager",
        "--max-model-len",
        "256",
        "--gpu-memory-utilization",
        "0.4",
    ]
    with RemoteOpenAIServer(model, args) as server, server.get_client() as client:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Say OK."}],
            temperature=0,
            max_tokens=8,
            # Without the grammar this keeps generating the closing marker.
            logit_bias={str(close): 100},
            extra_body={
                "chat_template_kwargs": {"thinking_mode": "enabled"},
                "skip_special_tokens": False,
                "structured_outputs": {"regex": "OK"},
            },
        )
    choice = response.choices[0]
    assert choice.finish_reason == "stop"
    assert choice.message.content == "OK"
