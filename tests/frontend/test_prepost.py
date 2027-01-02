#  SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#  SPDX-License-Identifier: Apache-2.0

"""Unit test for StreamingPostProcessor with Qwen3 reasoning + Hermes tool calling."""

# mypy seems to be running both sides of the HAS_VLLM if statement
# mypy: ignore-errors

import json
from collections.abc import Sequence

import pytest

from .common import check_module_available

HAS_VLLM = check_module_available("vllm.entrypoints.openai.chat_completion.protocol")
if HAS_VLLM:
    from vllm.entrypoints.generate.base.protocol import DeltaMessage, FunctionDefinition
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
        ChatCompletionToolsParam,
    )
    from vllm.outputs import CompletionOutput
    from vllm.sampling_params import SamplingParams
    from vllm.tool_parsers.hermes_tool_parser import Hermes2ProToolParser

    from dynamo.frontend.prepost import StreamingPostProcessor, _prepare_request
    from dynamo.frontend.token_id_prefix import TokenIdPrefix
else:
    # Fake some types so that `pre-commit` passes
    class CompletionOutput:
        def __init__(*args, **kwargs):
            pass


pytestmark = [
    pytest.mark.vllm,
    pytest.mark.core,
    pytest.mark.gpu_0,  # "Hardware"
    pytest.mark.pre_merge,  # "Lifecyle"
    pytest.mark.unit,  # "Test Type"
    pytest.mark.skipif(not HAS_VLLM, reason="requires vllm"),
]


def _resolve_qwen3_reasoning_parser_class():
    from vllm.reasoning.qwen3_engine_reasoning_parser import Qwen3ParserReasoningAdapter

    return Qwen3ParserReasoningAdapter


def _resolve_qwen3_tool_parser_class():
    from vllm.tool_parsers.qwen3_engine_tool_parser import Qwen3EngineToolParser

    return Qwen3EngineToolParser


def _make_qwen3_tool_parser(tokenizer, tools):
    return _resolve_qwen3_tool_parser_class()(tokenizer, tools)


# ---------------------------------------------------------------------------
# Mock tokenizer mimicking CachedQwen2TokenizerFast for Qwen3-0.6B
# ---------------------------------------------------------------------------
class MockQwen3Tokenizer:
    """Minimal tokenizer mock with the tokens needed for this test."""

    def __init__(self):
        self._vocab = {
            "<|endoftext|>": 151643,
            "<|im_start|>": 151644,
            "<|im_end|>": 151645,
            "<|object_ref_start|>": 151646,
            "<|object_ref_end|>": 151647,
            "<|box_start|>": 151648,
            "<|box_end|>": 151649,
            "<|quad_start|>": 151650,
            "<|quad_end|>": 151651,
            "<|vision_start|>": 151652,
            "<|vision_end|>": 151653,
            "<|vision_pad|>": 151654,
            "<|image_pad|>": 151655,
            "<|video_pad|>": 151656,
            "<tool_call>": 151657,
            "</tool_call>": 151658,
            "<tool_response>": 151665,
            "</tool_response>": 151666,
            "<think>": 151667,
            "</think>": 151668,
        }
        self._id_to_token = {v: k for k, v in self._vocab.items()}
        self.all_special_tokens = [
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<|object_ref_start|>",
            "<|object_ref_end|>",
            "<|box_start|>",
            "<|box_end|>",
            "<|quad_start|>",
            "<|quad_end|>",
            "<|vision_start|>",
            "<|vision_end|>",
            "<|vision_pad|>",
            "<|image_pad|>",
            "<|video_pad|>",
        ]

    def get_vocab(self):
        return dict(self._vocab)

    def encode(self, text, add_special_tokens=False):
        if text in self._vocab:
            return [self._vocab[text]]
        raise ValueError(f"Cannot encode unknown text: {text!r}")

    def decode(self, token_ids):
        return "".join(self._id_to_token.get(tid, f"<unk:{tid}>") for tid in token_ids)


# ---------------------------------------------------------------------------
# Test data: stream_interval=1 (one token per output)
# ---------------------------------------------------------------------------
OUTPUTS_INTERVAL_1 = [
    CompletionOutput(
        index=0,
        text="<think>",
        token_ids=[151667],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text="\n",
        token_ids=[198],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text="Okay",
        token_ids=[32313],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=",",
        token_ids=[11],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=" the",
        token_ids=[279],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=" user",
        token_ids=[1196],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=" is",
        token_ids=[374],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=" asking",
        token_ids=[10161],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=" for",
        token_ids=[369],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=" the",
        token_ids=[279],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=" titles",
        token_ids=[15311],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=" of",
        token_ids=[315],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=" some",
        token_ids=[1045],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=" James",
        token_ids=[7801],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=" Joyce",
        token_ids=[53626],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=" books",
        token_ids=[6467],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=" and",
        token_ids=[323],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=" wants",
        token_ids=[6801],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=" me",
        token_ids=[752],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=" to",
        token_ids=[311],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=" use",
        token_ids=[990],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=" the",
        token_ids=[279],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=" provided",
        token_ids=[3897],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=" tool",
        token_ids=[5392],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=".\n",
        token_ids=[624],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text="</think>",
        token_ids=[151668],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text="\n\n",
        token_ids=[271],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text="<tool_call>",
        token_ids=[151657],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text="\n",
        token_ids=[198],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text='{"',
        token_ids=[4913],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text="name",
        token_ids=[606],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text='":',
        token_ids=[788],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=' "',
        token_ids=[330],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text="search",
        token_ids=[1836],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text="_g",
        token_ids=[1889],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text="utenberg",
        token_ids=[44433],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text="_books",
        token_ids=[73084],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text='",',
        token_ids=[497],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=' "',
        token_ids=[330],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text="arguments",
        token_ids=[16370],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text='":',
        token_ids=[788],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=' {"',
        token_ids=[5212],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text="search",
        token_ids=[1836],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text="_terms",
        token_ids=[37498],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text='":',
        token_ids=[788],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=' ["',
        token_ids=[4383],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text="James",
        token_ids=[28084],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=" Joyce",
        token_ids=[53626],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text='",',
        token_ids=[497],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=' "',
        token_ids=[330],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text="Project",
        token_ids=[7849],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=" Gutenberg",
        token_ids=[51586],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text='"]',
        token_ids=[1341],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text="}}\n",
        token_ids=[11248],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text="</tool_call>",
        token_ids=[151658],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text="",
        token_ids=[151645],
        cumulative_logprob=None,
        logprobs=None,
        finish_reason="stop",
    ),
]

# ---------------------------------------------------------------------------
# Test data: stream_interval=20 (multiple tokens per output)
# The critical difference: </think>, \n\n, <tool_call>, and the start of the
# JSON tool-call body can all arrive in a single CompletionOutput chunk.
# ---------------------------------------------------------------------------
OUTPUTS_INTERVAL_20 = [
    CompletionOutput(
        index=0,
        text="<think>",
        token_ids=[151667],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text="\nOkay, the user is asking for the titles of some James Joyce books and wants me to use",
        token_ids=[
            198,
            32313,
            11,
            279,
            1196,
            374,
            10161,
            369,
            279,
            15311,
            315,
            1045,
            7801,
            53626,
            6467,
            323,
            6801,
            752,
            311,
            990,
        ],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=" the provided tool. Let me check the available functions. There's a search_gutenberg_books function that",
        token_ids=[
            279,
            3897,
            5392,
            13,
            6771,
            752,
            1779,
            279,
            2500,
            5746,
            13,
            2619,
            594,
            264,
            2711,
            1889,
            44433,
            73084,
            729,
            429,
        ],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=' takes an array of search terms. The user mentioned "James Joyce books," so I need to use',
        token_ids=[
            4990,
            458,
            1334,
            315,
            2711,
            3793,
            13,
            576,
            1196,
            9733,
            330,
            28084,
            53626,
            6467,
            1335,
            773,
            358,
            1184,
            311,
            990,
        ],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=" the search terms related to that. I should make sure to list the relevant terms. Let me think",
        token_ids=[
            279,
            2711,
            3793,
            5435,
            311,
            429,
            13,
            358,
            1265,
            1281,
            2704,
            311,
            1140,
            279,
            9760,
            3793,
            13,
            6771,
            752,
            1744,
        ],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text='... "James Joyce" and "Project Gutenberg" might be the keywords here. So I\'ll structure',
        token_ids=[
            1112,
            330,
            28084,
            53626,
            1,
            323,
            330,
            7849,
            51586,
            1,
            2578,
            387,
            279,
            20844,
            1588,
            13,
            2055,
            358,
            3278,
            5944,
        ],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=' the search terms as ["James Joyce", "Project Gutenberg"] to find the books. That should cover',
        token_ids=[
            279,
            2711,
            3793,
            438,
            4383,
            28084,
            53626,
            497,
            330,
            7849,
            51586,
            1341,
            311,
            1477,
            279,
            6467,
            13,
            2938,
            1265,
            3421,
        ],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=' the user\'s request.\n</think>\n\n<tool_call>\n{"name": "search_gutenberg_books", "arguments',
        token_ids=[
            279,
            1196,
            594,
            1681,
            624,
            151668,
            271,
            151657,
            198,
            4913,
            606,
            788,
            330,
            1836,
            1889,
            44433,
            73084,
            497,
            330,
            16370,
        ],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text='": {"search_terms": ["James Joyce", "Project Gutenberg"]}}\n</tool_call>',
        token_ids=[
            788,
            5212,
            1836,
            37498,
            788,
            4383,
            28084,
            53626,
            497,
            330,
            7849,
            51586,
            1341,
            11248,
            151658,
            151645,
        ],
        cumulative_logprob=None,
        logprobs=None,
        finish_reason="stop",
    ),
]

# ---------------------------------------------------------------------------
# Test data: stream_interval=20, reasoning + plain content (no tool calls).
# The critical difference from OUTPUTS_INTERVAL_20: the last chunk contains
# </think>, the response content, AND finish_reason=stop all in one
# CompletionOutput.  There is no <tool_call> markup at all.
# ---------------------------------------------------------------------------
OUTPUTS_NO_TOOL_CALL = [
    CompletionOutput(
        index=0,
        text="<think>",
        token_ids=[151667],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text="\nOkay, I need to find out the capital of Tuvalu. Let me start by recalling what",
        token_ids=[
            198,
            32313,
            11,
            358,
            1184,
            311,
            1477,
            700,
            279,
            6722,
            315,
            28649,
            25510,
            13,
            6771,
            752,
            1191,
            553,
            88646,
            1128,
        ],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=" I know. Tuvalu is a small island nation in the Pacific Ocean. I remember studying geography in",
        token_ids=[
            358,
            1414,
            13,
            28649,
            25510,
            374,
            264,
            2613,
            12922,
            6995,
            304,
            279,
            16462,
            21575,
            13,
            358,
            6099,
            20956,
            53142,
            304,
        ],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=" school, so probably there's some information there.\n\nWait, Tuvalu's capital is probably called H",
        token_ids=[
            2906,
            11,
            773,
            4658,
            1052,
            594,
            1045,
            1995,
            1052,
            382,
            14190,
            11,
            28649,
            25510,
            594,
            6722,
            374,
            4658,
            2598,
            472,
        ],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text="aka at the bottom of the list. But let me think again. When I was learning about islands",
        token_ids=[
            13334,
            518,
            279,
            5622,
            315,
            279,
            1140,
            13,
            1988,
            1077,
            752,
            1744,
            1549,
            13,
            3197,
            358,
            572,
            6832,
            911,
            29000,
        ],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=", I remember that some countries have capital cities named after animals or other things. Haka sounds familiar",
        token_ids=[
            11,
            358,
            6099,
            429,
            1045,
            5837,
            614,
            6722,
            9720,
            6941,
            1283,
            9898,
            476,
            1008,
            2513,
            13,
            472,
            13334,
            10362,
            11285,
        ],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=' from some pictures or maybe the name "Haka" relates to the island. \n\nI should check',
        token_ids=[
            504,
            1045,
            9185,
            476,
            7196,
            279,
            829,
            330,
            39,
            13334,
            1,
            35616,
            311,
            279,
            12922,
            13,
            4710,
            40,
            1265,
            1779,
        ],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=" if there's another name for the capital. Maybe there's another city too. But looking at the",
        token_ids=[
            421,
            1052,
            594,
            2441,
            829,
            369,
            279,
            6722,
            13,
            10696,
            1052,
            594,
            2441,
            3283,
            2238,
            13,
            1988,
            3330,
            518,
            279,
        ],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=" options, the capital is definitely Haka. I don't think there's another one like that.",
        token_ids=[
            2606,
            11,
            279,
            6722,
            374,
            8491,
            472,
            13334,
            13,
            358,
            1513,
            944,
            1744,
            1052,
            594,
            2441,
            825,
            1075,
            429,
            13,
        ],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=" Let me make sure there's no other possible answer in the list that I'm missing. The user",
        token_ids=[
            6771,
            752,
            1281,
            2704,
            1052,
            594,
            902,
            1008,
            3204,
            4226,
            304,
            279,
            1140,
            429,
            358,
            2776,
            7402,
            13,
            576,
            1196,
        ],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=" provided the options, and the correct one is Haka. So I'm confident that's it.\n",
        token_ids=[
            3897,
            279,
            2606,
            11,
            323,
            279,
            4396,
            825,
            374,
            472,
            13334,
            13,
            2055,
            358,
            2776,
            16506,
            429,
            594,
            432,
            624,
        ],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text="</think>\n\nThe capital of Tuvalu is **Haka**.",
        token_ids=[
            151668,
            271,
            785,
            6722,
            315,
            28649,
            25510,
            374,
            3070,
            39,
            13334,
            334,
            13,
            151645,
        ],
        cumulative_logprob=None,
        logprobs=None,
        finish_reason="stop",
    ),
]

PROMPT_TOKEN_IDS = [
    151644,
    8948,
    198,
    2,
    13852,
    271,
    2610,
    1231,
    1618,
    825,
    476,
    803,
    5746,
    311,
    7789,
    448,
    279,
    1196,
    3239,
    382,
    2610,
    525,
    3897,
    448,
    729,
    32628,
    2878,
    366,
    15918,
    1472,
    15918,
    29,
    11874,
    9492,
    510,
    27,
    15918,
    397,
    4913,
    1313,
    788,
    330,
    1688,
    497,
    330,
    1688,
    788,
    5212,
    606,
    788,
    330,
    1836,
    1889,
    44433,
    73084,
    497,
    330,
    4684,
    788,
    330,
    5890,
    369,
    6467,
    304,
    279,
    5787,
    51586,
    6733,
    497,
    330,
    13786,
    788,
    5212,
    1313,
    788,
    330,
    1700,
    497,
    330,
    13193,
    788,
    5212,
    1836,
    37498,
    788,
    5212,
    1313,
    788,
    330,
    1653,
    497,
    330,
    3615,
    788,
    5212,
    1313,
    788,
    330,
    917,
    14345,
    330,
    4684,
    788,
    330,
    852,
    315,
    2711,
    3793,
    311,
    1477,
    6467,
    9207,
    2137,
    330,
    6279,
    788,
    4383,
    1836,
    37498,
    1341,
    3417,
    532,
    522,
    15918,
    1339,
    2461,
    1817,
    729,
    1618,
    11,
    470,
    264,
    2951,
    1633,
    448,
    729,
    829,
    323,
    5977,
    2878,
    220,
    151657,
    151658,
    11874,
    9492,
    510,
    151657,
    198,
    4913,
    606,
    788,
    366,
    1688,
    11494,
    8066,
    330,
    16370,
    788,
    366,
    2116,
    56080,
    40432,
    31296,
    151658,
    151645,
    198,
    151644,
    872,
    198,
    3838,
    525,
    279,
    15311,
    315,
    1045,
    7801,
    53626,
    6467,
    30,
    5443,
    279,
    5392,
    311,
    2711,
    13,
    151645,
    198,
    151644,
    77091,
    198,
]


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def tokenizer():
    return MockQwen3Tokenizer()


@pytest.fixture
def request_for_sampling():
    """Construct a ChatCompletionRequest matching the test spec."""
    return ChatCompletionRequest.model_construct(
        messages=[
            {
                "content": "What are the titles of some James Joyce books? "
                "Use the tool to search.",
                "role": "user",
            }
        ],
        model="Qwen/Qwen3-0.6B",
        tools=[
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="search_gutenberg_books",
                    description="Search for books in the Project Gutenberg library",
                    parameters={
                        "type": "object",
                        "properties": {
                            "search_terms": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "List of search terms to find books",
                            }
                        },
                        "required": ["search_terms"],
                    },
                ),
            )
        ],
        tool_choice="auto",
        include_reasoning=True,
        stream=False,
        n=1,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        temperature=None,
        top_p=None,
        skip_special_tokens=False,
        chat_template_kwargs=None,
        reasoning_effort=None,
        parallel_tool_calls=True,
    )


@pytest.fixture
def qwen3_coder_request_for_sampling():
    return ChatCompletionRequest.model_construct(
        messages=[{"content": "What is the weather in NYC?", "role": "user"}],
        model="Qwen/Qwen3-Coder",
        tools=[
            ChatCompletionToolsParam(
                type="function",
                function=FunctionDefinition(
                    name="get_weather",
                    description="Get weather for a location",
                    parameters={
                        "type": "object",
                        "properties": {
                            "location": {
                                "type": "string",
                                "description": "City name",
                            }
                        },
                        "required": ["location"],
                    },
                ),
            )
        ],
        tool_choice="auto",
        include_reasoning=True,
        stream=False,
        n=1,
        frequency_penalty=0.0,
        presence_penalty=0.0,
        temperature=None,
        top_p=None,
        skip_special_tokens=False,
        chat_template_kwargs=None,
        reasoning_effort=None,
        parallel_tool_calls=True,
    )


@pytest.fixture
def sampling_params():
    return SamplingParams(
        n=1,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        repetition_penalty=1.0,
        temperature=0.6,
        top_p=0.95,
        top_k=20,
        min_p=0.0,
        seed=None,
        stop=[],
        stop_token_ids=[],
        include_stop_str_in_output=False,
        ignore_eos=False,
        max_tokens=100000,
        min_tokens=0,
        logprobs=None,
        prompt_logprobs=None,
        skip_special_tokens=False,
        spaces_between_special_tokens=True,
    )


@pytest.fixture
def processor(tokenizer, request_for_sampling, sampling_params):
    tool_parser = Hermes2ProToolParser(tokenizer)
    return StreamingPostProcessor(
        tokenizer=tokenizer,
        request_for_sampling=request_for_sampling,
        sampling_params=sampling_params,
        prompt_token_ids=PROMPT_TOKEN_IDS,
        tool_parser=tool_parser,
        reasoning_parser_class=_resolve_qwen3_reasoning_parser_class(),
        chat_template_kwargs={"reasoning_effort": None},
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _collect_results(processor, outputs):
    """Run all outputs through process_output and collect non-None results."""
    results = []
    for output in outputs:
        result = processor.process_output(output)
        if result is not None:
            results.append(result)
    return results


def _collect_reasoning(results):
    """Extract and join all reasoning_content from results."""
    parts = []
    for r in results:
        rc = r.get("delta", {}).get("reasoning_content")
        if rc is not None:
            parts.append(rc)
    return "".join(parts)


def _collect_tool_calls(results):
    """Merge all streamed tool_call deltas into complete tool calls.

    Returns a list of dicts, each with 'id', 'type', 'function' (with 'name'
    and 'arguments').
    """
    merged: dict[int, dict] = {}
    for r in results:
        tc_list = r.get("delta", {}).get("tool_calls")
        if not tc_list:
            continue
        for tc in tc_list:
            idx = tc["index"]
            if idx not in merged:
                merged[idx] = {
                    "id": tc.get("id"),
                    "type": tc.get("type"),
                    "function": {
                        "name": tc.get("function", {}).get("name"),
                        "arguments": tc.get("function", {}).get("arguments", ""),
                    },
                }
            else:
                existing = merged[idx]
                if tc.get("id") and not existing["id"]:
                    existing["id"] = tc["id"]
                if tc.get("type") and not existing["type"]:
                    existing["type"] = tc["type"]
                fn = tc.get("function", {})
                if fn.get("name") and not existing["function"]["name"]:
                    existing["function"]["name"] = fn["name"]
                if fn.get("arguments"):
                    existing["function"]["arguments"] += fn["arguments"]
    return [merged[k] for k in sorted(merged)]


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------
@pytest.mark.vllm
def test_qwen3_coder_non_streaming_uses_batch_tool_parse(
    tokenizer, qwen3_coder_request_for_sampling, sampling_params
):
    """Dynamo internally streams, but non-streaming clients should match vLLM batch parsing."""
    outputs = [
        CompletionOutput(
            index=0,
            text=(
                "<function=get_weather>\n"
                "<parameter=location>\n"
                "NYC\n"
                "</parameter>\n"
            ),
            token_ids=[1001],
            cumulative_logprob=None,
            logprobs=None,
        ),
        CompletionOutput(
            index=0,
            text="</function>\n</function>\n</function>",
            token_ids=[1002],
            cumulative_logprob=None,
            logprobs=None,
            finish_reason="length",
        ),
    ]

    streaming_proc = StreamingPostProcessor(
        tokenizer=tokenizer,
        request_for_sampling=qwen3_coder_request_for_sampling,
        sampling_params=sampling_params,
        prompt_token_ids=PROMPT_TOKEN_IDS,
        tool_parser=_make_qwen3_tool_parser(
            tokenizer, qwen3_coder_request_for_sampling.tools
        ),
        reasoning_parser_class=None,
        chat_template_kwargs={"reasoning_effort": None},
        stream_response=True,
    )
    streaming_results = _collect_results(streaming_proc, outputs)
    streaming_content = "".join(
        r.get("delta", {}).get("content", "") for r in streaming_results
    )
    assert "<function=get_weather>" not in streaming_content
    streaming_tool_calls = _collect_tool_calls(streaming_results)
    assert len(streaming_tool_calls) == 1
    assert streaming_tool_calls[0]["function"]["name"] == "get_weather"
    assert json.loads(streaming_tool_calls[0]["function"]["arguments"]) == {
        "location": "NYC"
    }

    non_streaming_proc = StreamingPostProcessor(
        tokenizer=tokenizer,
        request_for_sampling=qwen3_coder_request_for_sampling,
        sampling_params=sampling_params,
        prompt_token_ids=PROMPT_TOKEN_IDS,
        tool_parser=_make_qwen3_tool_parser(
            tokenizer, qwen3_coder_request_for_sampling.tools
        ),
        reasoning_parser_class=None,
        chat_template_kwargs={"reasoning_effort": None},
        stream_response=False,
    )
    non_streaming_results = _collect_results(non_streaming_proc, outputs)
    assert len(non_streaming_results) == 1

    all_content = "".join(
        r.get("delta", {}).get("content", "") for r in non_streaming_results
    )
    assert "<function=get_weather>" not in all_content
    assert "</function>" not in all_content

    tool_calls = _collect_tool_calls(non_streaming_results)
    assert len(tool_calls) == 1
    assert tool_calls[0]["function"]["name"] == "get_weather"
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {"location": "NYC"}
    assert non_streaming_results[0]["finish_reason"] == "length"


@pytest.mark.vllm
def test_qwen3_coder_non_streaming_preserves_content_before_tool_call(
    tokenizer, qwen3_coder_request_for_sampling, sampling_params
):
    outputs = [
        CompletionOutput(
            index=0,
            text=(
                "I can check that.\n"
                "<function=get_weather>\n"
                "<parameter=location>\n"
                "NYC\n"
                "</parameter>\n"
                "</function>"
            ),
            token_ids=[1001],
            cumulative_logprob=None,
            logprobs=None,
            finish_reason="stop",
        )
    ]

    proc = StreamingPostProcessor(
        tokenizer=tokenizer,
        request_for_sampling=qwen3_coder_request_for_sampling,
        sampling_params=sampling_params,
        prompt_token_ids=PROMPT_TOKEN_IDS,
        tool_parser=_make_qwen3_tool_parser(
            tokenizer, qwen3_coder_request_for_sampling.tools
        ),
        reasoning_parser_class=None,
        chat_template_kwargs={"reasoning_effort": None},
        stream_response=False,
    )

    results = _collect_results(proc, outputs)
    assert len(results) == 1
    assert results[0]["delta"]["content"] == "I can check that."

    tool_calls = _collect_tool_calls(results)
    assert len(tool_calls) == 1
    assert tool_calls[0]["function"]["name"] == "get_weather"
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {"location": "NYC"}
    assert results[0]["finish_reason"] == "tool_calls"


@pytest.mark.vllm
def test_qwen3_coder_non_streaming_batches_reasoning_before_tool_parse(
    tokenizer, qwen3_coder_request_for_sampling, sampling_params
):
    # Each chunk's text matches its token IDs, so the reasoning markers arrive
    # as the real <think> / </think> tokens, as they do from the engine.
    chunks = [
        ("<think>", [151667]),
        ("Need the weather.", [1001]),
        ("</think>", [151668]),
        (
            "\n<function=get_weather>\n<parameter=location>\nNYC\n"
            "</parameter>\n</function>",
            [1002],
        ),
    ]
    outputs = [
        CompletionOutput(
            index=0,
            text=text,
            token_ids=token_ids,
            cumulative_logprob=None,
            logprobs=None,
            finish_reason="stop" if i == len(chunks) - 1 else None,
        )
        for i, (text, token_ids) in enumerate(chunks)
    ]

    proc = StreamingPostProcessor(
        tokenizer=tokenizer,
        request_for_sampling=qwen3_coder_request_for_sampling,
        sampling_params=sampling_params,
        prompt_token_ids=PROMPT_TOKEN_IDS,
        tool_parser=_make_qwen3_tool_parser(
            tokenizer, qwen3_coder_request_for_sampling.tools
        ),
        reasoning_parser_class=_resolve_qwen3_reasoning_parser_class(),
        chat_template_kwargs={"reasoning_effort": None},
        stream_response=False,
    )

    results = _collect_results(proc, outputs)
    assert len(results) == 1
    assert results[0]["delta"]["reasoning_content"] == "Need the weather."

    all_content = "".join(r.get("delta", {}).get("content", "") for r in results)
    assert "<function=get_weather>" not in all_content
    assert "</function>" not in all_content

    tool_calls = _collect_tool_calls(results)
    assert len(tool_calls) == 1
    assert tool_calls[0]["function"]["name"] == "get_weather"
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {"location": "NYC"}
    assert results[0]["finish_reason"] == "tool_calls"


@pytest.mark.vllm
def test_qwen3_streaming_buffers_function_marker_after_reasoning_end(
    tokenizer, qwen3_coder_request_for_sampling, sampling_params
):
    outputs = [
        CompletionOutput(
            index=0,
            text=(
                "<think>Need the weather.</think>\n"
                "<function=get_weather>\n"
                "<parameter=location>\n"
                "NYC\n"
                "</parameter>\n"
            ),
            token_ids=[151667, 151668, 1001],
            cumulative_logprob=None,
            logprobs=None,
        ),
        CompletionOutput(
            index=0,
            text="</function>",
            token_ids=[1002],
            cumulative_logprob=None,
            logprobs=None,
            finish_reason="stop",
        ),
    ]

    proc = StreamingPostProcessor(
        tokenizer=tokenizer,
        request_for_sampling=qwen3_coder_request_for_sampling,
        sampling_params=sampling_params,
        prompt_token_ids=PROMPT_TOKEN_IDS,
        tool_parser=_make_qwen3_tool_parser(
            tokenizer, qwen3_coder_request_for_sampling.tools
        ),
        reasoning_parser_class=_resolve_qwen3_reasoning_parser_class(),
        chat_template_kwargs={"reasoning_effort": None},
        stream_response=True,
    )

    first = proc.process_output(outputs[0])
    assert proc.previous_token_ids._tokens == []
    results = ([first] if first is not None else []) + _collect_results(
        proc, outputs[1:]
    )
    assert _collect_reasoning(results) == "Need the weather."
    all_content = "".join(r.get("delta", {}).get("content", "") for r in results)
    assert "<function=get_weather>" not in all_content
    assert "</function>" not in all_content

    tool_calls = _collect_tool_calls(results)
    assert len(tool_calls) == 1
    assert tool_calls[0]["function"]["name"] == "get_weather"
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {"location": "NYC"}


@pytest.mark.vllm
def test_stream_interval_1(processor):
    """stream_interval=1: one token per chunk. Baseline that works."""
    results = _collect_results(processor, OUTPUTS_INTERVAL_1)
    reasoning = _collect_reasoning(results)
    tool_calls = _collect_tool_calls(results)

    expected_reasoning = (
        "\nOkay, the user is asking for the titles of some James Joyce"
        " books and wants me to use the provided tool.\n"
    )
    assert reasoning == expected_reasoning

    assert len(tool_calls) == 1
    tc = tool_calls[0]
    assert tc["function"]["name"] == "search_gutenberg_books"
    assert json.loads(tc["function"]["arguments"]) == {
        "search_terms": ["James Joyce", "Project Gutenberg"],
    }
    assert tc["id"] is not None and tc["id"].startswith("chatcmpl-tool-")
    assert tc["type"] == "function"

    # finish_reason remapped "stop" → "tool_calls" per openai-openapi
    # ChatCompletion finish_reason enum.
    # See https://github.com/ai-dynamo/dynamo/issues/8636
    finish_reasons = [r["finish_reason"] for r in results if r.get("finish_reason")]
    assert finish_reasons == ["tool_calls"]

    seen_content = False
    for r in results:
        delta = r.get("delta", {})
        if delta.get("content") is not None:
            seen_content = True
        if seen_content:
            assert (
                delta.get("reasoning_content") is None
            ), "reasoning_content appeared after regular content started"

    for r in results:
        delta = r.get("delta", {})
        if delta:
            assert delta.get("role") == "assistant"


@pytest.mark.vllm
def test_stream_interval_20(tokenizer, request_for_sampling, sampling_params):
    """stream_interval=20: multiple tokens per chunk.

    When </think>, <tool_call>, and the start of the JSON body arrive in a
    single CompletionOutput, the tool parser must still extract the tool call
    correctly instead of leaking raw tool-call markup into ``content``.
    """
    # Fresh processor — the tool parser is stateful.
    tool_parser = Hermes2ProToolParser(tokenizer)
    proc = StreamingPostProcessor(
        tokenizer=tokenizer,
        request_for_sampling=request_for_sampling,
        sampling_params=sampling_params,
        prompt_token_ids=PROMPT_TOKEN_IDS,
        tool_parser=tool_parser,
        reasoning_parser_class=_resolve_qwen3_reasoning_parser_class(),
        chat_template_kwargs={"reasoning_effort": None},
    )

    results = _collect_results(proc, OUTPUTS_INTERVAL_20)
    reasoning = _collect_reasoning(results)
    tool_calls = _collect_tool_calls(results)

    # -- reasoning_content should contain the full think block ---------------
    assert "the user is asking for the titles of some James Joyce books" in reasoning
    assert "the user's request.\n" in reasoning

    # -- tool calls must be parsed, not leaked as content -------------------
    assert len(tool_calls) == 1, (
        f"Expected 1 tool call but got {len(tool_calls)}. "
        "Tool-call markup was likely emitted as plain content instead."
    )
    tc = tool_calls[0]
    assert tc["function"]["name"] == "search_gutenberg_books"
    assert json.loads(tc["function"]["arguments"]) == {
        "search_terms": ["James Joyce", "Project Gutenberg"],
    }
    assert tc["id"] is not None and tc["id"].startswith("chatcmpl-tool-")
    assert tc["type"] == "function"

    # -- no <tool_call> markup should appear in content ---------------------
    all_content = "".join(r.get("delta", {}).get("content", "") for r in results)
    assert (
        "<tool_call>" not in all_content
    ), f"Raw <tool_call> markup leaked into content: {all_content!r}"
    assert "</tool_call>" not in all_content

    # -- finish reason: remaps "stop" → "tool_calls" per openai-openapi
    finish_reasons = [r["finish_reason"] for r in results if r.get("finish_reason")]
    assert finish_reasons == ["tool_calls"]


@pytest.mark.vllm
def test_stream_interval_20_reasoning_and_tool_finish_same_chunk(
    tokenizer, request_for_sampling, sampling_params
):
    """Regression: final chunk contains reasoning end + tool call + finish.

    When </think>, <tool_call>... </tool_call>, and finish_reason=stop arrive
    in one CompletionOutput, the tool call must still be emitted.
    """
    tool_parser = Hermes2ProToolParser(tokenizer)
    proc = StreamingPostProcessor(
        tokenizer=tokenizer,
        request_for_sampling=request_for_sampling,
        sampling_params=sampling_params,
        prompt_token_ids=PROMPT_TOKEN_IDS,
        tool_parser=tool_parser,
        reasoning_parser_class=_resolve_qwen3_reasoning_parser_class(),
        chat_template_kwargs={"reasoning_effort": None},
    )

    penultimate = OUTPUTS_INTERVAL_20[-2]
    final = OUTPUTS_INTERVAL_20[-1]
    merged_final = CompletionOutput(
        index=0,
        text=(penultimate.text or "") + (final.text or ""),
        token_ids=list(penultimate.token_ids) + list(final.token_ids),
        cumulative_logprob=None,
        logprobs=None,
        finish_reason="stop",
    )
    outputs = [*OUTPUTS_INTERVAL_20[:-2], merged_final]

    results = _collect_results(proc, outputs)
    reasoning = _collect_reasoning(results)
    tool_calls = _collect_tool_calls(results)

    assert "the user's request.\n" in reasoning
    assert len(tool_calls) == 1
    tc = tool_calls[0]
    assert tc["function"]["name"] == "search_gutenberg_books"
    assert json.loads(tc["function"]["arguments"]) == {
        "search_terms": ["James Joyce", "Project Gutenberg"],
    }

    all_content = "".join(r.get("delta", {}).get("content", "") for r in results)
    assert "<tool_call>" not in all_content
    assert "</tool_call>" not in all_content

    # finish_reason remapped "stop" → "tool_calls" per OpenAI spec.
    # See https://github.com/ai-dynamo/dynamo/issues/8636
    finish_reasons = [r["finish_reason"] for r in results if r.get("finish_reason")]
    assert finish_reasons == ["tool_calls"]


@pytest.mark.vllm
def test_stream_terminal_single_chunk(tokenizer, request_for_sampling, sampling_params):
    """Regression: everything arrives in a single CompletionOutput.

    The closing </think>, the full <tool_call>…</tool_call>, and
    finish_reason="stop" are all packed into one chunk.  This exercises
    the terminal single-chunk buffer-drain path in the post-processor.
    """
    tool_parser = Hermes2ProToolParser(tokenizer)
    proc = StreamingPostProcessor(
        tokenizer=tokenizer,
        request_for_sampling=request_for_sampling,
        sampling_params=sampling_params,
        prompt_token_ids=PROMPT_TOKEN_IDS,
        tool_parser=tool_parser,
        reasoning_parser_class=_resolve_qwen3_reasoning_parser_class(),
        chat_template_kwargs={"reasoning_effort": None},
    )

    # Build a single chunk that contains *all* text and token IDs from the
    # OUTPUTS_INTERVAL_20 sequence, with finish_reason="stop".
    all_text = "".join(o.text or "" for o in OUTPUTS_INTERVAL_20)
    all_token_ids = [tid for o in OUTPUTS_INTERVAL_20 for tid in o.token_ids]
    single_chunk = CompletionOutput(
        index=0,
        text=all_text,
        token_ids=all_token_ids,
        cumulative_logprob=None,
        logprobs=None,
        finish_reason="stop",
    )

    results = _collect_results(proc, [single_chunk])
    reasoning = _collect_reasoning(results)
    tool_calls = _collect_tool_calls(results)

    # -- reasoning_content should contain the full think block ---------------
    assert "the user is asking for the titles of some James Joyce books" in reasoning
    assert "the user's request.\n" in reasoning

    # -- tool calls must be parsed, not leaked as content -------------------
    assert len(tool_calls) == 1, (
        f"Expected 1 tool call but got {len(tool_calls)}. "
        "Tool-call markup was likely emitted as plain content instead."
    )
    tc = tool_calls[0]
    assert tc["function"]["name"] == "search_gutenberg_books"
    assert json.loads(tc["function"]["arguments"]) == {
        "search_terms": ["James Joyce", "Project Gutenberg"],
    }

    # -- no <tool_call> markup should appear in content ---------------------
    all_content = "".join(r.get("delta", {}).get("content", "") for r in results)
    assert (
        "<tool_call>" not in all_content
    ), f"Raw <tool_call> markup leaked into content: {all_content!r}"
    assert "</tool_call>" not in all_content

    # -- finish reason: remaps "stop" → "tool_calls" per openai-openapi
    finish_reasons = [r["finish_reason"] for r in results if r.get("finish_reason")]
    assert finish_reasons == ["tool_calls"]


@pytest.mark.vllm
def test_no_tool_call(tokenizer, request_for_sampling, sampling_params):
    """Reasoning + plain content, no tool calls.

    When </think> and the actual response content arrive in the same chunk
    (with finish_reason=stop), the content must still be emitted.  This
    reproduces a regression where the post-reasoning content was
    unconditionally buffered for tool-call extraction and never emitted
    when no tool call was present.
    """
    tool_parser = Hermes2ProToolParser(tokenizer)
    proc = StreamingPostProcessor(
        tokenizer=tokenizer,
        request_for_sampling=request_for_sampling,
        sampling_params=sampling_params,
        prompt_token_ids=PROMPT_TOKEN_IDS,
        tool_parser=tool_parser,
        reasoning_parser_class=_resolve_qwen3_reasoning_parser_class(),
        chat_template_kwargs={"reasoning_effort": None},
    )

    results = _collect_results(proc, OUTPUTS_NO_TOOL_CALL)
    reasoning = _collect_reasoning(results)

    # -- reasoning should contain the think block ----------------------------
    assert "I need to find out the capital of Tuvalu" in reasoning
    assert "confident that's it.\n" in reasoning

    # -- content must include the actual response ----------------------------
    all_content = "".join(r.get("delta", {}).get("content", "") for r in results)
    assert (
        "The capital of Tuvalu is **Haka**." in all_content
    ), f"Post-reasoning content was lost. Got content: {all_content!r}"

    # -- no tool calls should be present ------------------------------------
    tool_calls = _collect_tool_calls(results)
    assert len(tool_calls) == 0, f"Expected 0 tool calls but got {len(tool_calls)}"

    # -- finish reason: no tool calls ⇒ "stop" is passed through unchanged.
    finish_reasons = [r["finish_reason"] for r in results if r.get("finish_reason")]
    assert finish_reasons == ["stop"]


# ---------------------------------------------------------------------------
# vllm chat processor + hermes tool parser + Qwen3 reasoning drops the second
# tool call in streaming mode on parallel-tool prompts. Observed symptom: 0
# tool_calls reach the client, tool-call markup is routed into
# reasoning_content, finish_reason="stop".
# See https://github.com/ai-dynamo/dynamo/issues/8636
#
# Token IDs for the tool-call JSON bodies are arbitrary non-special ints
# — the hermes parser operates on the text attribute, not decoded tokens.
# ---------------------------------------------------------------------------
_FAKE_TC_BODY_1 = tuple(range(1000, 1020))
_FAKE_TC_BODY_2 = tuple(range(2000, 2020))
_FAKE_TC_BODY_3 = tuple(range(3000, 3020))

OUTPUTS_PARALLEL_NO_THINK = [
    CompletionOutput(
        index=0,
        text=(
            '<tool_call>\n{"name": "search_gutenberg_books", "arguments":'
            ' {"search_terms": ["James Joyce"]}}\n</tool_call>\n'
            '<tool_call>\n{"name": "search_gutenberg_books", "arguments"'
        ),
        token_ids=[
            151657,
            198,
            *_FAKE_TC_BODY_1,
            198,
            151658,
            198,
            151657,
            198,
            *_FAKE_TC_BODY_2,
        ],
        cumulative_logprob=None,
        logprobs=None,
    ),
    CompletionOutput(
        index=0,
        text=': {"search_terms": ["Charles Dickens"]}}\n</tool_call>',
        token_ids=[
            *_FAKE_TC_BODY_3,
            198,
            151658,
            151645,
        ],
        cumulative_logprob=None,
        logprobs=None,
        finish_reason="stop",
    ),
]


@pytest.mark.vllm
def test_streaming_parallel_tool_calls_no_think(
    tokenizer, request_for_sampling, sampling_params
):
    """Regression: parallel tools with thinking disabled.

    See https://github.com/ai-dynamo/dynamo/issues/8636

    Shape: `enable_thinking=False` ⇒ <think>…</think> lives in the
    prompt, the generated output has neither. In streaming mode the
    reasoning parser stays engaged for every chunk (is_reasoning_end_streaming
    never fires because </think> never arrives), so the tool-call markup is
    mis-classified as reasoning_content and 0 tool_calls reach the client.

    Pre-fix: this test FAILS — 0 tool_calls extracted, all tool-call markup
    routed into reasoning_content, finish_reason="stop".
    """
    tool_parser = Hermes2ProToolParser(tokenizer)
    proc = StreamingPostProcessor(
        tokenizer=tokenizer,
        request_for_sampling=request_for_sampling,
        sampling_params=sampling_params,
        prompt_token_ids=PROMPT_TOKEN_IDS,
        tool_parser=tool_parser,
        reasoning_parser_class=_resolve_qwen3_reasoning_parser_class(),
        chat_template_kwargs={"enable_thinking": False},
    )

    results = _collect_results(proc, OUTPUTS_PARALLEL_NO_THINK)
    tool_calls = _collect_tool_calls(results)

    # -- both tool calls reach the client -----------------------------------
    assert len(tool_calls) == 2, (
        f"Expected 2 tool calls (parallel-tool regression, see #8636); got "
        f"{len(tool_calls)}. Results: {results!r}"
    )
    args = [json.loads(tc["function"]["arguments"]) for tc in tool_calls]
    assert args[0] == {"search_terms": ["James Joyce"]}
    assert args[1] == {"search_terms": ["Charles Dickens"]}
    assert tool_calls[0]["id"] != tool_calls[1]["id"]

    # -- no tool-call markup leaks into content or reasoning_content --------
    all_content = "".join(r.get("delta", {}).get("content", "") for r in results)
    assert "<tool_call>" not in all_content
    assert "</tool_call>" not in all_content
    all_reasoning = _collect_reasoning(results)
    assert (
        "search_gutenberg_books" not in all_reasoning
    ), f"Tool-call content leaked into reasoning_content: {all_reasoning!r}"

    # -- finish_reason must be remapped to "tool_calls" (acc #1 of #8636).
    # openai-openapi ChatCompletion finish_reason enum is {stop, length,
    # tool_calls, content_filter, function_call}; vLLM emits "stop" at
    # <|im_end|>, so the frontend remaps when tool calls were produced.
    finish_reasons = [r["finish_reason"] for r in results if r.get("finish_reason")]
    assert finish_reasons == [
        "tool_calls"
    ], f"Expected finish_reason=['tool_calls']; got {finish_reasons}"


_LONG_ARGUMENT_FRAGMENTS = (
    "James",
    " Joyce",
    " Dubliners",
    " Ulysses",
    " Finnegans",
    " Wake",
    " Portrait",
    " of",
    " the",
    " Artist",
)

_LONG_ARGUMENT_CHUNK_TEXTS = (
    '<tool_call>\n{"name": "search_gutenberg_books", '
    '"arguments": {"search_terms": ["',
    *_LONG_ARGUMENT_FRAGMENTS,
    '"]}}\n</tool_call>',
)


def _long_string_argument_outputs():
    return [
        CompletionOutput(
            index=0,
            text=text,
            token_ids=list(range(1000 + i * 4, 1000 + i * 4 + 4)),
            cumulative_logprob=None,
            logprobs=None,
            finish_reason=(
                "stop" if i == len(_LONG_ARGUMENT_CHUNK_TEXTS) - 1 else None
            ),
        )
        for i, text in enumerate(_LONG_ARGUMENT_CHUNK_TEXTS)
    ]


def test_streaming_tool_call_arguments_are_not_withheld(
    tokenizer, request_for_sampling, sampling_params
):
    """Stream every tool-call argument delta in its own frame."""
    tool_parser = Hermes2ProToolParser(tokenizer)
    proc = StreamingPostProcessor(
        tokenizer=tokenizer,
        request_for_sampling=request_for_sampling,
        sampling_params=sampling_params,
        prompt_token_ids=PROMPT_TOKEN_IDS,
        tool_parser=tool_parser,
        reasoning_parser_class=_resolve_qwen3_reasoning_parser_class(),
        chat_template_kwargs={"enable_thinking": False},
    )

    outputs = _long_string_argument_outputs()
    results = [proc.process_output(output) for output in outputs]

    def _tool_calls_of(result):
        if result is None:
            return None
        return result.get("delta", {}).get("tool_calls")

    withheld = [
        i
        for i, (output, result) in enumerate(zip(outputs, results))
        if output.finish_reason is None and not _tool_calls_of(result)
    ]
    assert not withheld, (
        f"process_output withheld a tool_call delta on chunk(s) {withheld} of "
        f"{len(outputs)}. The parser produced an argument delta for each, so "
        "each must be published immediately rather than held until the parser "
        "falls silent or finish_reason arrives."
    )

    frames = [r for r in results if _tool_calls_of(r)]
    assert len(frames) > 1, (
        "The whole argument arrived in a single frame; argument deltas must "
        "stream the way plain content does."
    )
    assert len(frames) == len(outputs), (
        f"Expected one tool_call frame per parser delta ({len(outputs)}); got "
        f"{len(frames)}."
    )

    tool_calls = _collect_tool_calls([r for r in results if r is not None])
    assert len(tool_calls) == 1
    assert json.loads(tool_calls[0]["function"]["arguments"]) == {
        "search_terms": ["".join(_LONG_ARGUMENT_FRAGMENTS)]
    }

    id_frames = [
        i for i, r in enumerate(frames) if r["delta"]["tool_calls"][0].get("id")
    ]
    type_frames = [
        i for i, r in enumerate(frames) if r["delta"]["tool_calls"][0].get("type")
    ]
    name_frames = [
        i
        for i, r in enumerate(frames)
        if r["delta"]["tool_calls"][0].get("function", {}).get("name")
    ]
    assert id_frames == [0], f"'id' must appear on exactly one frame; got {id_frames}"
    assert type_frames == [
        0
    ], f"'type' must appear on exactly one frame; got {type_frames}"
    assert name_frames == [
        0
    ], f"'function.name' must appear on exactly one frame; got {name_frames}"

    finish_reasons = [
        r["finish_reason"] for r in results if r and r.get("finish_reason")
    ]
    assert finish_reasons == [
        "tool_calls"
    ], f"Expected finish_reason=['tool_calls']; got {finish_reasons}"


# ---------------------------------------------------------------------------
# Reasoning-parser adjust_request wiring
# ---------------------------------------------------------------------------
@pytest.fixture
def recording_reasoning_parser():
    """A reasoning-parser class plus the per-test list of instances it created.

    Returns ``(cls, instances)``. The list is owned by the fixture rather than
    living on the class, so each test starts clean without depending on a shared
    registry being cleared (see .ai/pytest-guidelines.md, "Hermetic Testing").
    """
    instances = []

    class _RecordingReasoningParser:
        """Stands in for a parser whose adjust_request mutates the request.

        Real example: a parser that splits thinking from the answer on text markers
        needs skip_special_tokens=False so those markers survive detokenisation.
        """

        def __init__(self, tokenizer, chat_template_kwargs=None, model_config=None):
            self.tokenizer = tokenizer
            self.chat_template_kwargs = chat_template_kwargs
            self.called = False
            instances.append(self)

        def adjust_request(self, request):
            self.called = True
            request.skip_special_tokens = False
            return request

    return _RecordingReasoningParser, instances


def _prep(tokenizer, *, reasoning_parser_class=None, chat_template_kwargs=None):
    request = ChatCompletionRequest.model_construct(
        messages=[{"role": "user", "content": "hi"}],
        model="test",
        tools=None,
        tool_choice=None,
        chat_template=None,
        chat_template_kwargs=chat_template_kwargs,
        add_generation_prompt=True,
        continue_final_message=False,
        documents=None,
        reasoning_effort=None,
        skip_special_tokens=True,
    )
    return _prepare_request(
        request,
        tokenizer=tokenizer,
        tool_parser_class=None,
        reasoning_parser_class=reasoning_parser_class,
    )


class TestReasoningParserAdjustRequest:
    """The reasoning parser's adjust_request must run during request preparation.

    Without it the reasoning channel only works when the *client* sends
    skip_special_tokens=false, which ordinary OpenAI-compatible clients do not.
    """

    def test_adjust_request_is_called(self, tokenizer, recording_reasoning_parser):
        parser_cls, instances = recording_reasoning_parser
        req, _, _, _, _ = _prep(tokenizer, reasoning_parser_class=parser_cls)
        assert len(instances) == 1
        assert instances[0].called
        assert req.skip_special_tokens is False

    def test_not_called_when_thinking_disabled(
        self, tokenizer, recording_reasoning_parser
    ):
        """Gating must match StreamingPostProcessor: no parser => no adjustment.

        If the sampling params were adjusted for a parser that then does not exist,
        the model's control markers reach the client as visible text.
        """
        parser_cls, instances = recording_reasoning_parser
        req, _, _, _, _ = _prep(
            tokenizer,
            reasoning_parser_class=parser_cls,
            chat_template_kwargs={"enable_thinking": False},
        )
        assert instances == []
        assert req.skip_special_tokens is True

    def test_enable_thinking_true_still_calls(
        self, tokenizer, recording_reasoning_parser
    ):
        parser_cls, instances = recording_reasoning_parser
        req, _, _, _, _ = _prep(
            tokenizer,
            reasoning_parser_class=parser_cls,
            chat_template_kwargs={"enable_thinking": True},
        )
        assert instances[0].called
        assert req.skip_special_tokens is False

    def test_no_parser_class_leaves_request_untouched(self, tokenizer):
        req, _, _, _, _ = _prep(tokenizer, reasoning_parser_class=None)
        assert req.skip_special_tokens is True

    def test_default_adjust_request_is_a_no_op(
        self, tokenizer, recording_reasoning_parser
    ):
        """ReasoningParser.adjust_request returns the request unchanged by default,
        so parsers that do not need the override are unaffected."""
        parser_cls, _ = recording_reasoning_parser

        class _PassThrough(parser_cls):
            def adjust_request(self, request):
                self.called = True
                return request

        req, _, _, _, _ = _prep(tokenizer, reasoning_parser_class=_PassThrough)
        assert req.skip_special_tokens is True


class TestStreamingTokenIdPrefix:
    """Verify StreamingPostProcessor shares an append-only token-id prefix."""

    def test_streaming_reasoning_prefix_membership_and_reset(
        self, tokenizer, sampling_params
    ):
        think_start = 151667
        think_end = 151668
        seen_calls: list[tuple[TokenIdPrefix, TokenIdPrefix, list[int]]] = []

        class _TrackingReasoningParser:
            engine_based_streaming = False

            def __init__(self, tok, **kwargs):
                self.tokenizer = tok

            def is_reasoning_end(self, input_ids):
                return False

            def adjust_initial_state_from_prompt(self, prompt_token_ids):
                pass

            def extract_reasoning_streaming(
                self,
                previous_text,
                current_text,
                delta_text,
                previous_token_ids,
                current_token_ids,
                delta_token_ids,
            ):
                assert isinstance(previous_token_ids, TokenIdPrefix)
                assert isinstance(current_token_ids, TokenIdPrefix)
                seen_calls.append(
                    (previous_token_ids, current_token_ids, list(delta_token_ids))
                )
                if think_end in delta_token_ids:
                    return DeltaMessage(content="after")
                if think_start in previous_token_ids:
                    return DeltaMessage(reasoning=delta_text)
                return DeltaMessage(reasoning=delta_text)

            def is_reasoning_end_streaming(self, current_token_ids, delta_token_ids):
                return think_end in delta_token_ids

            def extract_content_ids(self, delta_token_ids):
                return [tid for tid in delta_token_ids if tid != think_end]

            def count_reasoning_tokens(self, token_ids):
                return len(token_ids)

        request = ChatCompletionRequest.model_construct(
            messages=[{"role": "user", "content": "hi"}],
            model="test",
            tools=None,
            tool_choice=None,
            chat_template=None,
            chat_template_kwargs=None,
            add_generation_prompt=True,
            continue_final_message=False,
            documents=None,
            reasoning_effort=None,
            skip_special_tokens=False,
            include_reasoning=True,
        )
        post = StreamingPostProcessor(
            tokenizer=tokenizer,
            request_id="req-prefix",
            request_for_sampling=request,
            sampling_params=sampling_params,
            prompt_token_ids=PROMPT_TOKEN_IDS,
            tool_parser=None,
            reasoning_parser_class=_TrackingReasoningParser,
            chat_template_kwargs={"reasoning_effort": None},
        )

        chunks = [
            CompletionOutput(
                index=0,
                text="<think>",
                token_ids=[think_start],
                cumulative_logprob=None,
                logprobs=None,
            ),
            CompletionOutput(
                index=0,
                text="step1",
                token_ids=[42],
                cumulative_logprob=None,
                logprobs=None,
            ),
            CompletionOutput(
                index=0,
                text="</think>after",
                token_ids=[think_end, 99],
                cumulative_logprob=None,
                logprobs=None,
            ),
            CompletionOutput(
                index=0,
                text=" more",
                token_ids=[100, 101],
                cumulative_logprob=None,
                logprobs=None,
            ),
            CompletionOutput(
                index=0,
                text="!",
                token_ids=[102],
                cumulative_logprob=None,
                logprobs=None,
                finish_reason="stop",
            ),
        ]
        for chunk in chunks[:3]:
            post.process_output(chunk)
        empty_prefix = post.previous_token_ids
        assert empty_prefix._tokens == []
        assert empty_prefix._first_index == {}
        assert empty_prefix._counts == {}
        for chunk in chunks[3:]:
            post.process_output(chunk)
            assert post.previous_token_ids is empty_prefix

        assert len(seen_calls) == 3
        prev0, curr0, _ = seen_calls[0]
        prev1, curr1, _ = seen_calls[1]
        prev2, curr2, _ = seen_calls[2]

        # All pre-reset snapshots share the same backing buffer without mutating
        # earlier views or leaking post-reset state.
        assert (
            prev0._tokens
            is curr0._tokens
            is prev1._tokens
            is curr1._tokens
            is prev2._tokens
            is curr2._tokens
        )
        assert list(prev0) == []
        assert think_start not in prev0
        assert think_start in curr0
        assert list(prev1) == [think_start]
        assert 42 not in prev1
        assert 42 in curr1
        assert list(prev2) == [think_start, 42]
        assert think_end not in prev2
        assert list(curr2) == [think_start, 42, think_end, 99]

        assert isinstance(post.previous_token_ids, TokenIdPrefix)
        assert post.previous_token_ids == []

        post.previous_token_ids = [7, 8]
        assert isinstance(post.previous_token_ids, TokenIdPrefix)
        assert list(post.previous_token_ids) == [7, 8]

    def test_token_id_prefix_skipped_without_streaming_consumer_and_released_on_finish(
        self, tokenizer, qwen3_coder_request_for_sampling, sampling_params
    ):
        """Token-ID indexes advance only while a streaming parser needs them."""
        # 1. Non-streaming tool request with reasoning disabled never indexes token IDs.
        non_streaming = StreamingPostProcessor(
            tokenizer=tokenizer,
            request_id="req-non-streaming-no-reasoning",
            request_for_sampling=qwen3_coder_request_for_sampling,
            sampling_params=sampling_params,
            prompt_token_ids=PROMPT_TOKEN_IDS,
            tool_parser=_make_qwen3_tool_parser(
                tokenizer, qwen3_coder_request_for_sampling.tools
            ),
            reasoning_parser_class=None,
            chat_template_kwargs={"reasoning_effort": None},
            stream_response=False,
        )
        non_streaming_chunks = [
            CompletionOutput(
                index=0,
                text="<function=get_weather>\n<parameter=location>\nNYC\n</parameter>\n",
                token_ids=[1001, 1002],
                cumulative_logprob=None,
                logprobs=None,
            ),
            CompletionOutput(
                index=0,
                text="</function>",
                token_ids=[1003],
                cumulative_logprob=None,
                logprobs=None,
                finish_reason="stop",
            ),
        ]
        results = []
        for chunk in non_streaming_chunks:
            res = non_streaming.process_output(chunk)
            assert non_streaming.previous_text == ""
            assert non_streaming.previous_token_ids == []
            assert non_streaming.previous_token_ids._tokens == []
            assert non_streaming.previous_token_ids._first_index == {}
            assert non_streaming.previous_token_ids._counts == {}
            if res is not None:
                results.append(res)
        tool_calls = _collect_tool_calls(results)
        assert len(tool_calls) == 1
        assert tool_calls[0]["function"]["name"] == "get_weather"

        # 2. Non-streaming tool request with reasoning indexes during reasoning,
        # releases on reasoning end, and skips post-reasoning chunks.
        think_end = 9001

        class _SimpleReasoningParser:
            engine_based_streaming = False

            def __init__(self, tok, **kwargs):
                self.tokenizer = tok

            def is_reasoning_end(self, input_ids):
                return False

            def adjust_initial_state_from_prompt(self, prompt_token_ids):
                pass

            def extract_reasoning_streaming(
                self,
                previous_text,
                current_text,
                delta_text,
                previous_token_ids,
                current_token_ids,
                delta_token_ids,
            ):
                if think_end in delta_token_ids:
                    return DeltaMessage(content="")
                return DeltaMessage(reasoning=delta_text)

            def extract_reasoning(self, model_output, request=None):
                reasoning, _, content = model_output.partition("</think>")
                return reasoning, content

            def is_reasoning_end_streaming(self, current_token_ids, delta_token_ids):
                return think_end in delta_token_ids

            def count_reasoning_tokens(self, token_ids):
                return len(token_ids)

        non_streaming_reasoning = StreamingPostProcessor(
            tokenizer=tokenizer,
            request_id="req-non-streaming-with-reasoning",
            request_for_sampling=qwen3_coder_request_for_sampling,
            sampling_params=sampling_params,
            prompt_token_ids=PROMPT_TOKEN_IDS,
            tool_parser=_make_qwen3_tool_parser(
                tokenizer, qwen3_coder_request_for_sampling.tools
            ),
            reasoning_parser_class=_SimpleReasoningParser,
            chat_template_kwargs={"reasoning_effort": None},
            stream_response=False,
        )
        non_streaming_reasoning.process_output(
            CompletionOutput(
                index=0,
                text="plan",
                token_ids=[50],
                cumulative_logprob=None,
                logprobs=None,
            )
        )
        assert list(non_streaming_reasoning.previous_token_ids) == [50]

        non_streaming_reasoning.process_output(
            CompletionOutput(
                index=0,
                text="</think>",
                token_ids=[think_end],
                cumulative_logprob=None,
                logprobs=None,
            )
        )
        assert non_streaming_reasoning.previous_text == ""
        assert non_streaming_reasoning.previous_token_ids._tokens == []
        assert non_streaming_reasoning.previous_token_ids._first_index == {}
        assert non_streaming_reasoning.previous_token_ids._counts == {}

        non_streaming_reasoning.process_output(
            CompletionOutput(
                index=0,
                text="<function=get_weather><parameter=location>NYC</parameter></function>",
                token_ids=[60, 61],
                cumulative_logprob=None,
                logprobs=None,
                finish_reason="stop",
            )
        )
        assert non_streaming_reasoning.previous_text == ""
        assert non_streaming_reasoning.previous_token_ids._tokens == []
        assert non_streaming_reasoning.previous_token_ids._first_index == {}
        assert non_streaming_reasoning.previous_token_ids._counts == {}

        # 3. Non-streaming multi-token fallback (_buffered_text_split) releases
        # the prefix immediately.
        non_streaming_mtp = StreamingPostProcessor(
            tokenizer=tokenizer,
            request_id="req-non-streaming-mtp",
            request_for_sampling=qwen3_coder_request_for_sampling,
            sampling_params=sampling_params,
            prompt_token_ids=PROMPT_TOKEN_IDS,
            tool_parser=_make_qwen3_tool_parser(
                tokenizer, qwen3_coder_request_for_sampling.tools
            ),
            reasoning_parser_class=_SimpleReasoningParser,
            chat_template_kwargs={"reasoning_effort": None},
            stream_response=False,
        )
        non_streaming_mtp.process_output(
            CompletionOutput(
                index=0,
                text="step",
                token_ids=[70],
                cumulative_logprob=None,
                logprobs=None,
            )
        )
        assert list(non_streaming_mtp.previous_token_ids) == [70]
        non_streaming_mtp.process_output(
            CompletionOutput(
                index=0,
                text="</think>done",
                token_ids=[71, 72],
                cumulative_logprob=None,
                logprobs=None,
            )
        )
        assert non_streaming_mtp.previous_text == ""
        assert non_streaming_mtp.previous_token_ids._tokens == []
        assert non_streaming_mtp.previous_token_ids._first_index == {}
        assert non_streaming_mtp.previous_token_ids._counts == {}
        empty_prefix = non_streaming_mtp.previous_token_ids
        non_streaming_mtp.process_output(
            CompletionOutput(
                index=0,
                text=" more",
                token_ids=[73, 74],
                cumulative_logprob=None,
                logprobs=None,
            )
        )
        assert non_streaming_mtp.previous_text == ""
        assert non_streaming_mtp.previous_token_ids is empty_prefix

        # 4. Qwen3 streams the tool call without needing accumulated token IDs.
        streaming_tools = StreamingPostProcessor(
            tokenizer=tokenizer,
            request_id="req-streaming-tools",
            request_for_sampling=qwen3_coder_request_for_sampling,
            sampling_params=sampling_params,
            prompt_token_ids=PROMPT_TOKEN_IDS,
            tool_parser=_make_qwen3_tool_parser(
                tokenizer, qwen3_coder_request_for_sampling.tools
            ),
            reasoning_parser_class=None,
            chat_template_kwargs={"reasoning_effort": None},
            stream_response=True,
        )
        empty_prefix = streaming_tools.previous_token_ids
        results = []
        for chunk in non_streaming_chunks:
            result = streaming_tools.process_output(chunk)
            assert streaming_tools.previous_text == ""
            assert streaming_tools.previous_token_ids is empty_prefix
            assert empty_prefix._tokens == []
            if result is not None:
                results.append(result)
        tool_calls = _collect_tool_calls(results)
        assert len(tool_calls) == 1
        assert tool_calls[0]["function"]["name"] == "get_weather"
        assert json.loads(tool_calls[0]["function"]["arguments"]) == {"location": "NYC"}

    @pytest.mark.parametrize("override_engine", [False, True])
    def test_tool_streaming_overrides_still_receive_token_history(
        self,
        tokenizer,
        qwen3_coder_request_for_sampling,
        sampling_params,
        monkeypatch,
        override_engine,
    ):
        tool = _make_qwen3_tool_parser(
            tokenizer, qwen3_coder_request_for_sampling.tools
        )
        target = tool._parser_engine if override_engine else tool
        extract = target.extract_tool_calls_streaming
        seen = []
        seen_text = []

        def extract_with_history(
            previous_text,
            current_text,
            delta_text,
            previous_token_ids,
            current_token_ids,
            delta_token_ids,
            request,
        ):
            seen.append((list(previous_token_ids), list(current_token_ids)))
            seen_text.append((previous_text, current_text))
            return extract(
                previous_text,
                current_text,
                delta_text,
                previous_token_ids,
                current_token_ids,
                delta_token_ids,
                request,
            )

        monkeypatch.setattr(
            target, "extract_tool_calls_streaming", extract_with_history
        )
        post = StreamingPostProcessor(
            tokenizer=tokenizer,
            request_for_sampling=qwen3_coder_request_for_sampling,
            sampling_params=sampling_params,
            prompt_token_ids=PROMPT_TOKEN_IDS,
            tool_parser=tool,
            reasoning_parser_class=None,
            chat_template_kwargs={},
        )
        for i, text in enumerate(("hello ", "world")):
            post.process_output(
                CompletionOutput(
                    index=0,
                    text=text,
                    token_ids=[2001 + i],
                    cumulative_logprob=None,
                    logprobs=None,
                    finish_reason="stop" if i else None,
                )
            )
        assert seen == [([], [2001]), ([2001], [2001, 2002])]
        assert seen_text == [("", "hello "), ("hello ", "hello world")]
        assert post.previous_text == ""
        assert post.previous_token_ids._tokens == []

    @pytest.mark.parametrize("override_engine", [False, True])
    def test_reasoning_streaming_overrides_still_receive_history(
        self,
        tokenizer,
        qwen3_coder_request_for_sampling,
        sampling_params,
        override_engine,
    ):
        reasoning_cls = _resolve_qwen3_reasoning_parser_class()
        seen = []

        if override_engine:
            base_engine_cls = reasoning_cls._parser_engine_cls

            class _CustomEngine(base_engine_cls):
                def extract_reasoning_streaming(
                    self,
                    previous_text,
                    current_text,
                    delta_text,
                    previous_token_ids,
                    current_token_ids,
                    delta_token_ids,
                ):
                    seen.append(
                        (
                            previous_text,
                            current_text,
                            list(previous_token_ids),
                            list(current_token_ids),
                        )
                    )
                    return super().extract_reasoning_streaming(
                        previous_text,
                        current_text,
                        delta_text,
                        previous_token_ids,
                        current_token_ids,
                        delta_token_ids,
                    )

            class _CustomReasoningAdapter(reasoning_cls):
                _parser_engine_cls = _CustomEngine

        else:

            class _CustomReasoningAdapter(reasoning_cls):
                def extract_reasoning_streaming(
                    self,
                    previous_text,
                    current_text,
                    delta_text,
                    previous_token_ids,
                    current_token_ids,
                    delta_token_ids,
                ):
                    seen.append(
                        (
                            previous_text,
                            current_text,
                            list(previous_token_ids),
                            list(current_token_ids),
                        )
                    )
                    return super().extract_reasoning_streaming(
                        previous_text,
                        current_text,
                        delta_text,
                        previous_token_ids,
                        current_token_ids,
                        delta_token_ids,
                    )

        post = StreamingPostProcessor(
            tokenizer=tokenizer,
            request_for_sampling=qwen3_coder_request_for_sampling,
            sampling_params=sampling_params,
            prompt_token_ids=PROMPT_TOKEN_IDS,
            tool_parser=None,
            reasoning_parser_class=_CustomReasoningAdapter,
            chat_template_kwargs={"reasoning_effort": None},
        )
        for chunk in (
            CompletionOutput(
                index=0,
                text="<think>step ",
                token_ids=[151667, 2001],
                cumulative_logprob=None,
                logprobs=None,
            ),
            CompletionOutput(
                index=0,
                text="one</think>ok",
                token_ids=[2002, 151668, 2003],
                cumulative_logprob=None,
                logprobs=None,
                finish_reason="stop",
            ),
        ):
            post.process_output(chunk)

        assert seen == [
            ("", "<think>step ", [], [151667, 2001]),
            (
                "<think>step ",
                "<think>step one</think>ok",
                [151667, 2001],
                [151667, 2001, 2002, 151668, 2003],
            ),
        ]
        assert post.previous_text == ""
        assert post.previous_token_ids._tokens == []

    def test_previous_text_skipped_without_streaming_consumer(
        self,
        tokenizer,
        qwen3_coder_request_for_sampling,
        sampling_params,
    ):
        """Accumulated text/token history stays empty when parsers only consume deltas."""
        # 1. Stock ParserEngine reasoning + tool parsers skip both text and token history.
        streaming_engine = StreamingPostProcessor(
            tokenizer=tokenizer,
            request_id="req-streaming-engine-pair",
            request_for_sampling=qwen3_coder_request_for_sampling,
            sampling_params=sampling_params,
            prompt_token_ids=PROMPT_TOKEN_IDS,
            tool_parser=_make_qwen3_tool_parser(
                tokenizer, qwen3_coder_request_for_sampling.tools
            ),
            reasoning_parser_class=_resolve_qwen3_reasoning_parser_class(),
            chat_template_kwargs={"reasoning_effort": None},
            stream_response=True,
        )
        engine_chunks = [
            CompletionOutput(
                index=0,
                text="<think>Need ",
                token_ids=[151667, 1001],
                cumulative_logprob=None,
                logprobs=None,
            ),
            CompletionOutput(
                index=0,
                text="the weather.</think>\n<function=get_weather>\n<parameter=location>\nNYC\n</parameter>\n",
                token_ids=[1002, 151668, 1003],
                cumulative_logprob=None,
                logprobs=None,
            ),
            CompletionOutput(
                index=0,
                text="</function>",
                token_ids=[1004],
                cumulative_logprob=None,
                logprobs=None,
                finish_reason="stop",
            ),
        ]
        results = []
        for chunk in engine_chunks:
            res = streaming_engine.process_output(chunk)
            assert streaming_engine.previous_text == ""
            assert streaming_engine.previous_token_ids._tokens == []
            if res is not None:
                results.append(res)
        assert _collect_reasoning(results) == "Need the weather."
        tool_calls = _collect_tool_calls(results)
        assert len(tool_calls) == 1
        assert tool_calls[0]["function"]["name"] == "get_weather"
        assert json.loads(tool_calls[0]["function"]["arguments"]) == {"location": "NYC"}

        # 2. Non-streaming tool request with stock ParserEngine reasoning skips both histories.
        non_streaming_engine = StreamingPostProcessor(
            tokenizer=tokenizer,
            request_id="req-non-streaming-engine-pair",
            request_for_sampling=qwen3_coder_request_for_sampling,
            sampling_params=sampling_params,
            prompt_token_ids=PROMPT_TOKEN_IDS,
            tool_parser=_make_qwen3_tool_parser(
                tokenizer, qwen3_coder_request_for_sampling.tools
            ),
            reasoning_parser_class=_resolve_qwen3_reasoning_parser_class(),
            chat_template_kwargs={"reasoning_effort": None},
            stream_response=False,
        )
        results = []
        for chunk in engine_chunks:
            res = non_streaming_engine.process_output(chunk)
            assert non_streaming_engine.previous_text == ""
            assert non_streaming_engine.previous_token_ids._tokens == []
            if res is not None:
                results.append(res)
        assert _collect_reasoning(results) == "Need the weather."
        tool_calls = _collect_tool_calls(results)
        assert len(tool_calls) == 1
        assert tool_calls[0]["function"]["name"] == "get_weather"
        assert json.loads(tool_calls[0]["function"]["arguments"]) == {"location": "NYC"}

        # 3. Buffered _tool_text_buffer (</think> + <tool_call> in one chunk) does not
        # accumulate previous_text while collecting chunks.
        buffered_hermes = StreamingPostProcessor(
            tokenizer=tokenizer,
            request_id="req-buffered-tool-text",
            request_for_sampling=qwen3_coder_request_for_sampling,
            sampling_params=sampling_params,
            prompt_token_ids=PROMPT_TOKEN_IDS,
            tool_parser=Hermes2ProToolParser(tokenizer),
            reasoning_parser_class=_resolve_qwen3_reasoning_parser_class(),
            chat_template_kwargs={"reasoning_effort": None},
            stream_response=True,
        )
        buffered_chunks = [
            CompletionOutput(
                index=0,
                text='<think>check</think><tool_call>{"name": "get_weather", ',
                token_ids=[151667, 1001, 151668, 151657, 1002],
                cumulative_logprob=None,
                logprobs=None,
            ),
            CompletionOutput(
                index=0,
                text='"arguments": {"location": "NYC"}}',
                token_ids=[1003],
                cumulative_logprob=None,
                logprobs=None,
            ),
            CompletionOutput(
                index=0,
                text="</tool_call>",
                token_ids=[151658],
                cumulative_logprob=None,
                logprobs=None,
                finish_reason="stop",
            ),
        ]
        results = []
        for chunk in buffered_chunks:
            res = buffered_hermes.process_output(chunk)
            assert buffered_hermes.previous_text == ""
            assert buffered_hermes.previous_token_ids._tokens == []
            if res is not None:
                results.append(res)
        assert _collect_reasoning(results) == "check"
        tool_calls = _collect_tool_calls(results)
        assert len(tool_calls) == 1
        assert tool_calls[0]["function"]["name"] == "get_weather"
        assert json.loads(tool_calls[0]["function"]["arguments"]) == {"location": "NYC"}

    def test_qwen3_streaming_tool_parser_reads_only_delta(
        self, tokenizer, qwen3_coder_request_for_sampling
    ):
        class UnreadableHistory(Sequence[int]):
            def __len__(self):
                raise AssertionError("The parser read the history length")

            def __getitem__(self, index):
                raise AssertionError("The parser read a history token")

        class UnreadableText:
            def __len__(self):
                raise AssertionError("The parser read the text history length")

            def __getitem__(self, index):
                raise AssertionError("The parser read the text history")

            def __bool__(self):
                raise AssertionError("The parser inspected the text history")

            def __getattr__(self, name):
                raise AssertionError(f"The parser accessed text history.{name}")

        tool = _make_qwen3_tool_parser(
            tokenizer, qwen3_coder_request_for_sampling.tools
        )
        history = UnreadableHistory()
        text_history = UnreadableText()
        results = []
        chunks = (
            "<function=get_weather>\n<parameter=location>\nNYC\n</parameter>\n",
            "</function>",
        )
        for i, text in enumerate(chunks):
            delta = tool.extract_tool_calls_streaming(
                previous_text=text_history,
                current_text=text_history,
                delta_text=text,
                previous_token_ids=history,
                current_token_ids=history,
                delta_token_ids=[1001 + i],
                request=qwen3_coder_request_for_sampling,
            )
            if delta is not None:
                results.append({"delta": delta.model_dump(exclude_none=True)})
        final = tool.finish_streaming()
        if final is not None:
            results.append({"delta": final.model_dump(exclude_none=True)})
        tool_calls = _collect_tool_calls(results)
        assert len(tool_calls) == 1
        assert tool_calls[0]["function"]["name"] == "get_weather"
        assert json.loads(tool_calls[0]["function"]["arguments"]) == {"location": "NYC"}

        reasoning = _resolve_qwen3_reasoning_parser_class()(tokenizer)
        reasoning.adjust_initial_state_from_prompt(PROMPT_TOKEN_IDS)
        reasoning_results = []
        for text, token_ids in (
            ("<think>step ", [151667, 1001]),
            ("one</think>ok", [1002, 151668, 1003]),
        ):
            delta = reasoning.extract_reasoning_streaming(
                previous_text=text_history,
                current_text=text_history,
                delta_text=text,
                previous_token_ids=history,
                current_token_ids=history,
                delta_token_ids=token_ids,
            )
            if delta is not None:
                reasoning_results.append({"delta": delta.model_dump(exclude_none=True)})
        final_reasoning = reasoning.finish_streaming()
        if final_reasoning is not None:
            reasoning_results.append(
                {"delta": final_reasoning.model_dump(exclude_none=True)}
            )
        assert _collect_reasoning(reasoning_results) == "step one"
        assert "".join(r["delta"].get("content", "") for r in reasoning_results) == "ok"
