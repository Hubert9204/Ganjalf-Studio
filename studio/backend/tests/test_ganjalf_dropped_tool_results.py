"""Ganjalf (QA B-023): the window's cut reports how many tool results it took."""

from core.inference.context_window import fit_rolling_context


def _count(messages):
    return sum(len(str(m.get("content") or "")) // 4 + 4 for m in messages)


def _tool_turns(n):
    msgs = [
        {"role": "system", "content": "You are a coding agent."},
        {"role": "user", "content": "Fix the parser."},
    ]
    for i in range(n):
        msgs.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"c{i}",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": "{}"},
                    }
                ],
            }
        )
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"line {i} " * 400})
    return msgs


def test_a_cut_through_tool_work_counts_the_lost_results():
    msgs = _tool_turns(27)
    fitted, truncation = fit_rolling_context(
        msgs, context_length = 16384, max_tokens = 2048, count_tokens = _count
    )
    assert truncation and truncation["fits"]
    lost = sum(1 for m in msgs if m["role"] == "tool") - sum(
        1 for m in fitted if m["role"] == "tool"
    )
    assert lost > 0
    assert truncation["dropped_tool_results"] == lost


def test_a_cut_of_plain_chat_reports_no_tool_loss():
    msgs = [{"role": "system", "content": "Hi."}]
    for i in range(80):
        msgs.append({"role": "user" if i % 2 == 0 else "assistant", "content": f"word {i} " * 300})
    _, truncation = fit_rolling_context(
        msgs, context_length = 8192, max_tokens = 1024, count_tokens = _count
    )
    assert truncation and truncation["dropped_messages"] > 0
    assert "dropped_tool_results" not in truncation
