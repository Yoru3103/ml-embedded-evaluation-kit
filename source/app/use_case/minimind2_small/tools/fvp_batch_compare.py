# SPDX-FileCopyrightText: Copyright 2026 Arm Limited and/or its affiliates
# <open-source-office@arm.com>
# SPDX-License-Identifier: Apache-2.0
"""Run frozen MiniMind prompts through the MLEK FVP demo UART."""

import argparse
import codecs
import json
import socket
from pathlib import Path
from typing import BinaryIO, Any

from jinja2.sandbox import SandboxedEnvironment
from tokenizers import Tokenizer


def encode_messages(
    tokenizer: Tokenizer,
    template: str,
    messages: list[dict[str, str]],
    context_length: int,
) -> list[int]:
    """Render role-preserving messages and enforce the firmware prompt limit.

    :param tokenizer:       Tokenizers tokenizer loaded from the local files.
    :param template:        MiniMind chat template source.
    :param messages:        User and assistant message history.
    :param context_length:  Firmware context length in tokens.
    :returns:               Prompt token IDs.
    :raises ValueError:     If the prompt exceeds the firmware limit.
    """
    rendered = SandboxedEnvironment().from_string(template).render(
        messages=messages,
        tools=None,
        add_generation_prompt=True,
    )
    tokens = tokenizer.encode(rendered, add_special_tokens=False).ids
    if len(tokens) >= context_length:
        raise ValueError(
            f"Prompt has {len(tokens)} tokens, context allows at most "
            f"{context_length - 1}"
        )
    return tokens


def read_line(stream: BinaryIO) -> bytes:
    """Read one framed UART line.

    :param stream:      Buffered socket reader.
    :returns:           Line without CR/LF bytes.
    :raises EOFError:   If the FVP UART closes.
    """
    line = stream.readline()
    if not line:
        raise EOFError("FVP UART closed")
    return line.rstrip(b"\r\n")


def read_exact(stream: BinaryIO, length: int) -> bytes:
    """Read a framed raw token-text payload.

    :param stream:      Buffered socket reader.
    :param length:      Number of payload bytes.
    :returns:           Complete payload.
    :raises EOFError:   If FVP closes before the payload is complete.
    """
    payload = bytearray()
    while len(payload) < length:
        block = stream.read(length - len(payload))
        if not block:
            raise EOFError("Incomplete MiniMind token payload")
        payload.extend(block)
    return bytes(payload)


def read_ready(stream: BinaryIO) -> int:
    """Wait for the READY frame and return the configured context length.

    :param stream:      Buffered socket reader.
    :returns:           Context length reported by the firmware.
    :raises ValueError: If the READY frame has no context field.
    """
    while True:
        line = read_line(stream)
        if line.startswith(b"MINIMIND_DEMO READY "):
            fields = dict(part.split(b"=", 1) for part in line.split()[2:])
            return int(fields[b"context"])


def run_prompt(
    connection: socket.socket,
    stream: BinaryIO,
    token_ids: list[int],
) -> dict[str, Any]:
    """Send one prompt and collect its generated text and stop reason.

    :param connection:      Connected FVP UART socket.
    :param stream:          Buffered reader for the socket.
    :param token_ids:       Prompt token IDs.
    :returns:               Generated UTF-8 text, count, and stop reason.
    :raises RuntimeError:   If firmware reports an inference error.
    """
    connection.sendall((" ".join(map(str, token_ids)) + "\n").encode("ascii"))
    output = bytearray()
    token_count = 0
    generated_ids = []
    while True:
        line = read_line(stream)
        if line.startswith(b"MINIMIND_DEMO ERROR "):
            raise RuntimeError(line.decode("ascii", errors="replace"))
        if line.startswith(b"MINIMIND_DEMO TOKEN "):
            fields = line.split()
            token_index = int(fields[2])
            if token_index != len(generated_ids):
                raise RuntimeError(
                    f"Unexpected token index {token_index}, expected {len(generated_ids)}"
                )
            generated_ids.append(int(fields[3]))
        if line.startswith(b"MINIMIND_DEMO CHUNK "):
            fields = line.split()
            output.extend(read_exact(stream, int(fields[3])))
            token_count += 1
        if line.startswith(b"MINIMIND_DEMO DONE "):
            fields = dict(part.split(b"=", 1) for part in line.split()[2:])
            reason = fields[b"reason"].decode("ascii")
            break
    if token_count != len(generated_ids):
        raise RuntimeError(
            f"Received {token_count} text chunks and {len(generated_ids)} token IDs"
        )
    read_ready(stream)
    text = codecs.decode(bytes(output), "utf-8", errors="strict")
    return {
        "text": text,
        "token_ids": generated_ids,
        "token_count": token_count,
        "stop_reason": reason,
    }


def common_prefix_tokens(first: list[int], second: list[int]) -> int:
    """Count identical token IDs at the start of two generated sequences.

    :param first:   Reference token IDs.
    :param second:  FVP token IDs.
    :returns:       Number of identical leading token IDs.
    """
    for index, (left, right) in enumerate(zip(first, second)):
        if left != right:
            return index
    return min(len(first), len(second))


def common_prefix_chars(first: str, second: str) -> int:
    """Count matching Unicode characters at the start of two decoded outputs.

    :param first:   Reference output.
    :param second:  FVP output.
    :returns:       Number of identical leading Unicode code points.
    """
    for index, (left, right) in enumerate(zip(first, second)):
        if left != right:
            return index
    return min(len(first), len(second))


def prepare_prompts(args: argparse.Namespace) -> list[tuple[dict, dict, list[int]]]:
    """Load references and verify the tokenizer IDs for every frozen prompt.

    :param args:    Parsed command-line arguments.
    :returns:       Prompt, generation reference, and verified input ID tuples.
    """
    tokenizer = Tokenizer.from_file(str(args.tokenizer / "tokenizer.json"))
    template = (args.tokenizer / "chat_template.jinja").read_text(encoding="utf-8")
    prompts = [
        json.loads(line)
        for line in args.prompts.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    references = json.loads(args.reference_generation.read_text(encoding="utf-8"))[
        "records"
    ]
    input_references = json.loads(args.reference_logits.read_text(encoding="utf-8"))[
        "records"
    ]
    if len(prompts) != len(references) or len(prompts) != len(input_references):
        raise ValueError("Prompt and reference counts differ")

    encoded = []
    for prompt, reference, input_reference in zip(
        prompts, references, input_references
    ):
        token_ids = encode_messages(
            tokenizer, template, prompt["messages"], args.context_length
        )
        expected_ids = input_reference["tokens"]
        if token_ids != expected_ids:
            mismatch = common_prefix_tokens(token_ids, expected_ids)
            raise ValueError(
                f"{prompt['id']} tokenizer IDs mismatch at token {mismatch}: "
                f"FVP={token_ids[mismatch:mismatch + 1]}, "
                f"frozen={expected_ids[mismatch:mismatch + 1]}"
            )
        if len(token_ids) != prompt["prompt_tokens"]:
            raise ValueError(f"{prompt['id']} frozen token count is inconsistent")
        encoded.append((prompt, reference, token_ids))
    return encoded


def main():
    """Run a frozen prompt set against one FVP firmware instance."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--reference-generation", type=Path, required=True)
    parser.add_argument("--reference-logits", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=15650)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--context-length", type=int, choices=(64, 128), default=128)
    parser.add_argument("--check-tokenizer-only", action="store_true")
    args = parser.parse_args()

    encoded = prepare_prompts(args)
    if args.check_tokenizer_only:
        print(f"Validated exact tokenizer IDs for {len(encoded)} frozen prompts")
        return

    args.output.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with socket.create_connection((args.host, args.port), timeout=10) as connection:
        connection.settimeout(15)
        connection.sendall(b"6400\n")
        with connection.makefile("rb") as stream:
            while read_line(stream) != b"MINIMIND_DEMO ERROR invalid_prompt":
                pass
            context_length = read_ready(stream)
            if context_length != args.context_length:
                raise ValueError(
                    f"FVP context is {context_length}, expected {args.context_length}"
                )
            connection.settimeout(args.timeout)
            for prompt, reference, token_ids in encoded:
                result = run_prompt(connection, stream, token_ids)
                result.update(
                    {
                        "id": prompt["id"],
                        "category": prompt["category"],
                        "prompt_tokens": len(token_ids),
                        "fp32_text": reference["fp32_text"],
                        "fp32_tokens": reference["fp32_tokens"],
                        "fp32_common_prefix_tokens": common_prefix_tokens(
                            reference["fp32_tokens"], result["token_ids"]
                        ),
                        "fp32_exact_token_match": result["token_ids"]
                        == reference["fp32_tokens"],
                        "fp32_common_prefix_chars": common_prefix_chars(
                            reference["fp32_text"], result["text"]
                        ),
                        "fp32_exact_text_match": result["text"]
                        == reference["fp32_text"],
                    }
                )
                records.append(result)
                print(
                    f"{prompt['id']} {prompt['category']} "
                    f"tokens={result['token_count']} "
                    f"fp32_prefix_tokens={result['fp32_common_prefix_tokens']} "
                    f"fp32_prefix_chars={result['fp32_common_prefix_chars']}",
                    flush=True,
                )

    result = {
        "firmware_context_length": args.context_length,
        "prompt_count": len(records),
        "tokenizer_path": str(args.tokenizer),
        "records": records,
    }
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Saved {len(records)} FVP results to {args.output}", flush=True)


if __name__ == "__main__":
    main()
