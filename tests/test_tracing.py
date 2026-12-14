import json
import re

from langfuse.types import MaskOtelSpansParams, OtelSpanData, OtelSpanIdentifier

from aml_agent.tracing import customer_id_mask, span_mask

mask = customer_id_mask(b"test-key")


def test_ids_are_masked_at_any_depth_and_the_rest_is_kept():
    data = {
        "messages": [{"content": "C-1042 and C-3402 paid Meridian", "amount": 9400.0}],
        "C-1042": {"nested": ["see C-3402", None, True, 3]},
    }
    masked = mask(data=data)

    assert not re.search(r"C-\d{4}", json.dumps(masked))
    content = masked["messages"][0]["content"]
    assert content.endswith(" paid Meridian")
    assert masked["messages"][0]["amount"] == 9400.0
    assert list(masked.values())[1]["nested"][1:] == [None, True, 3]


def test_prompt_messages_given_as_tuples_are_masked():
    masked = mask(data=[("system", "Be brief."), ("human", "Customer: C-3315")])

    assert masked[0] == ["system", "Be brief."]
    assert masked[1][1].startswith("Customer: CUST-")


def test_the_same_id_gets_the_same_token_and_different_ids_differ():
    a1, b, a2 = mask(data="C-1042 C-3402 C-1042").split()

    assert a1 == a2
    assert a1 != b
    assert a1.startswith("CUST-")


def test_tokens_depend_on_the_key():
    assert customer_id_mask(b"other-key")(data="C-1042") != mask(data="C-1042")


def test_values_that_are_not_strings_pass_through():
    for value in (None, 42, 3.5, False):
        assert mask(data=value) == value


def test_span_mask_patches_only_text_attributes_with_an_id():
    span_id = OtelSpanIdentifier(trace_id="0" * 32, span_id="0" * 16)
    attributes = {
        "langfuse.observation.status_message": "Interrupt(... for C-3315 ...)",
        "langfuse.observation.level": "DEFAULT",
        "count": 3,
    }
    span = OtelSpanData(
        span_id.trace_id, span_id.span_id, None, "review", None, None, attributes, {}
    )

    patches = span_mask(mask)(params=MaskOtelSpansParams(spans={span_id: span})).span_patches

    assert dict(patches[span_id].set_attributes) == {
        "langfuse.observation.status_message": mask(data="Interrupt(... for C-3315 ...)")
    }
