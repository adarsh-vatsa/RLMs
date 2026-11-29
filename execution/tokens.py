from collections.abc import Mapping


def token_ids(value):
    if isinstance(value, Mapping):
        if "input_ids" not in value:
            raise ValueError("Tokenizer result does not contain input_ids")
        value = value["input_ids"]
    elif hasattr(value, "input_ids"):
        value = value.input_ids
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value and isinstance(value[0], list):
        value = value[0]
    return list(value)


def chat_token_count(tokenizer, messages):
    return len(token_ids(tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=True, enable_thinking=False,
    )))


# DeepSeek-V4 ships no chat template: vLLM renders its prompts in Python (--tokenizer-mode deepseek_v4). This renders
# the same text for the prompts sent here, a user message after an optional system message, with thinking off, which
# is how every model's prompts are counted. With thinking on, vLLM writes <think> for </think>, one token each, and at
# its "max" effort an instruction after the first token.
DEEPSEEK_V4_CHAT_TEMPLATE = (
    "{{ bos_token }}{% for message in messages %}"
    "{% if message['role'] == 'system' %}{{ message['content'] }}"
    "{% elif message['role'] == 'user' %}{{ '<｜User｜>' + message['content'] }}"
    "{% else %}{{ raise_exception('Only system and user messages can be counted') }}{% endif %}"
    "{% endfor %}{% if add_generation_prompt %}{{ '<｜Assistant｜></think>' }}{% endif %}"
)


def load_tokenizer(model, revision=None):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, revision=revision, trust_remote_code=True)
    if model.startswith("deepseek-ai/DeepSeek-V4"):
        tokenizer.chat_template = DEEPSEEK_V4_CHAT_TEMPLATE
    return tokenizer


TRUNCATION_ROUTES = {"middle": "middle_truncated", "middle-marked": "middle_marked_truncated", "head": "head_truncated"}
TRUNCATION_MARKER = "\n\n[... omitted ...]\n\n"


def route(mode, full_tokens, budget, overflow="unsupported"):
    if full_tokens <= budget:
        return "direct_fit"
    if mode == "hybrid":
        return "dense_child_packed"
    if overflow == "error":
        raise ValueError(f"Rendered prompt uses {full_tokens} tokens, exceeding the {budget}-token input budget")
    return TRUNCATION_ROUTES.get(overflow, "unsupported_context")


def truncate_prompt(tokenizer, messages, budget, policy="middle", ending=""):
    """Truncate the final user message before `ending`, which is kept whole; other roles are preserved.

    `middle` joins an equal head and tail silently (the LongBench protocol),
    `middle-marked` puts TRUNCATION_MARKER at the cut, and `head` keeps only the start.
    """
    result = [dict(message) for message in messages]
    content = result[-1]["content"]
    ids = token_ids(tokenizer.encode(content[:len(content) - len(ending)], add_special_tokens=False))
    marker = TRUNCATION_MARKER if policy == "middle-marked" else ""
    result[-1]["content"] = marker + ending
    keep = max(0, min(len(ids), budget - chat_token_count(tokenizer, result)))
    while True:
        head = keep if policy == "head" else keep // 2
        tail = ids[len(ids) - (keep - head):] if keep > head else []
        if marker:
            text = (tokenizer.decode(ids[:head], skip_special_tokens=True) + marker
                    + tokenizer.decode(tail, skip_special_tokens=True))
        else:
            text = tokenizer.decode(ids[:head] + tail, skip_special_tokens=True)
        result[-1]["content"] = text + ending
        count = chat_token_count(tokenizer, result)
        if count <= budget:
            return result
        if keep == 0:
            raise ValueError("Fixed instructions and chat template exceed the input budget")
        keep = max(0, keep - max(1, count - budget))
