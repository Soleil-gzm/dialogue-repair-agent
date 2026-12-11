"""rewrite_segment 工具

让模型只重写指定的一轮 user 或 assistant 内容，而不是复述整段对话。
重写任何一轮时，prompt 都包含该轮之前的全部 user/assistant 历史；
策略层负责定位，模型只负责局部改写。
"""

import copy
import json
from typing import Any, Dict, Optional

from agent.runtime.registry import FunctionTool

REWRITE_SEGMENT = "rewrite_segment"

SCHEMA = {
    "type": "object",
    "properties": {
        "dialogue": {
            "type": "object",
            "description": "待修复的对话，形如 {\"messages\": [...]}",
        },
        "turn": {
            "type": "integer",
            "description": "要重写的消息下标；目标可以是 user 或 assistant",
        },
        "role": {
            "type": "string",
            "enum": ["user", "assistant"],
            "description": "可选；不提供时根据目标轮次角色自动判断",
        },
        "issues": {
            "type": "array",
            "items": {"type": "object"},
            "description": "该轮需要修复的违规明细（rule / detail / turn）",
        },
    },
    "required": ["dialogue", "turn", "issues"],
}

SYSTEM_PROMPT = (
    "你是对话数据修复器，只改写指定的一轮 user 或 assistant 内容。\n"
    "要求：\n"
    "1. 优先保持原意、已确认事实、实体和角色，只修复给定的问题。\n"
    "2. 修改 user 时，必须参考该轮之前的全部 user/assistant 历史，保持用户诉求连续；不得引用该轮之后的任何回复。\n"
    "3. 修改 assistant 时，可以参考该轮之前的全部历史，不新增承诺、不改变实体。\n"
    "4. 不改变其它轮次，只输出 json，格式为 {\"content\": \"改写后的内容\"}，不要输出其它字段或解释。"
)


def _violation(rule: str, detail: str, turn: Any) -> Dict[str, Any]:
    return {"rule": rule, "detail": detail, "turn": turn}


def _fail(rule: str, detail: str, turn: Any, tokens: int = 0) -> Dict[str, Any]:
    return {
        "ok": False,
        "violation_count": 1,
        "violations": [_violation(rule, detail, turn)],
        "tokens": tokens,
    }


def _strip_fences(text: str) -> str:
    raw = (text or "").strip()
    if not raw.startswith("```"):
        return raw
    lines = raw.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _parse_content(text: str) -> Optional[str]:
    try:
        data = json.loads(_strip_fences(text))
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    content = data.get("content")
    if not isinstance(content, str):
        return None
    return content.strip()


def _system_text(dialogue: Dict[str, Any]) -> str:
    for msg in dialogue.get("messages") or []:
        if msg.get("role") == "system":
            return str(msg.get("content") or "")
    return ""


def _build_messages(dialogue: Dict[str, Any], turn: int,
                    issues: Any, rag_context: str = "") -> list:
    msgs = dialogue.get("messages") or []
    target = msgs[turn]
    target_role = str(target.get("role") or "")
    lines = []

    system_text = _system_text(dialogue)
    if system_text:
        lines.append("系统设定（只读，不要复述）：\n" + system_text[:800])

    if turn == 0:
        lines.append("历史信息：无（这是第一轮）")
    else:
        lines.append("当前轮之前的完整历史（按消息下标和先后顺序）：")
        for i in range(turn):
            msg = msgs[i]
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            if role in ("user", "assistant"):
                label = "user" if role == "user" else "assistant"
                lines.append(
                    f"第 {i} 轮 {label}: "
                    + str(msg.get("content") or "")
                )

    lines.append(
        f"待改写的当前轮（第 {turn} 轮，角色={target_role}）：\n"
        + str(target.get("content") or "")
    )
    lines.append("约束：只能使用上述历史和当前轮；不能参考当前轮之后的任何消息。")

    if issues:
        lines.append("需要修复的问题：")
        for issue in list(issues)[:8]:
            if not isinstance(issue, dict):
                continue
            lines.append(f"- {issue.get('rule')}: {issue.get('detail')}")
    if rag_context:
        lines.append(
            "参考：历史上相似问题的修复示例（仅作风格参考，不要照抄内容，"
            "尤其不要引入示例里的实体）：\n" + rag_context[:2000]
        )
    lines.append("请输出 json：{\"content\": \"改写后的内容\"}")
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "\n\n".join(lines)},
    ]


def make_rewrite_segment(client: Any, *, temperature: float = 0.3,
                         max_tokens: int = 512,
                         run_id: str = "adhoc",
                         rag_augmenter: Any = None) -> FunctionTool:
    """构造带模型客户端的 rewrite_segment 工具。

    rag_augmenter：可选，实现 query()/render_for_prompt() 的检索组件。
    提供时会把历史相似修复案例拼进改写 prompt；检索失败会静默降级为无增强，
    绝不让检索故障阻断改写。
    """

    def _run(state: Any, args: Dict) -> Dict:
        dialogue = args.get("dialogue")
        turn = args.get("turn")
        issues = args.get("issues") or []

        if not isinstance(dialogue, dict) or not isinstance(dialogue.get("messages"), list):
            return _fail("W0_invalid_turn", "dialogue 必须是含 messages 的对话对象", turn)
        msgs = dialogue["messages"]
        if isinstance(turn, bool) or not isinstance(turn, int) or not (0 <= turn < len(msgs)):
            return _fail("W0_invalid_turn", f"非法轮次下标: {turn!r}", turn)
        target = msgs[turn] if isinstance(msgs[turn], dict) else {}
        target_role = target.get("role")
        if target_role not in ("user", "assistant"):
            return _fail("W0_invalid_turn", f"第 {turn} 轮不是 user 或 assistant", turn)

        requested_role = args.get("role")
        if requested_role is not None:
            if requested_role not in ("user", "assistant"):
                return _fail("W0_invalid_role", f"非法目标角色: {requested_role!r}", turn)
            if requested_role != target_role:
                return _fail(
                    "W0_invalid_role",
                    f"第 {turn} 轮实际角色为 {target_role}，不是 {requested_role}",
                    turn,
                )

        original = str(target.get("content") or "")
        dialogue_key = getattr(state, "key", "") or ""

        # 检索增强：取历史相似案例拼进 prompt；任何异常都降级为无增强
        rag_context = ""
        if rag_augmenter is not None:
            try:
                prev_user = ""
                if turn > 0 and msgs[turn - 1].get("role") == "user":
                    prev_user = str(msgs[turn - 1].get("content") or "")
                hits = rag_augmenter.query(prev_user, original, top_k=3)
                rag_context = rag_augmenter.render_for_prompt(hits) or ""
            except Exception:
                rag_context = ""

        try:
            resp = client.chat(
                _build_messages(dialogue, turn, issues, rag_context),
                temperature=temperature,
                max_tokens=max_tokens,
                stage="generate",
                run_id=run_id,
                dialogue_key=dialogue_key,
            )
        except Exception as e:  # 模型失败不应让循环直接 failed
            return _fail("W4_llm_error", f"模型调用失败: {type(e).__name__}", turn)

        tokens = int(getattr(resp, "total_tokens", 0) or 0)
        content = _parse_content(getattr(resp, "text", ""))
        if content is None:
            return _fail("W1_parse_error", "模型输出不是合法的 json 对象", turn, tokens)
        if not content:
            return _fail("W2_empty_content", "重写结果为空", turn, tokens)
        if content == original.strip():
            return _fail("W3_unchanged", "重写结果与原回复相同", turn, tokens)

        rewritten = copy.deepcopy(dialogue)
        rewritten["messages"][turn]["content"] = content
        return {
            "ok": True,
            "status": "rewritten",
            "dialogue": rewritten,
            "rewritten_turn": turn,
            "rewritten_role": target_role,
            "rag_used": bool(rag_context),
            "violation_count": 0,
            "violations": [],
            "tokens": tokens,
        }

    return FunctionTool(
        name=REWRITE_SEGMENT,
        description=(
            "重写指定 user 或 assistant 轮次以修复已定位的问题。"
            "只改该轮内容；改写时可读取该轮之前的全部 user/assistant 历史，不能修改其它轮次。"
        ),
        schema=SCHEMA,
        fn=_run,
    )


__all__ = ["REWRITE_SEGMENT", "SCHEMA", "make_rewrite_segment"]
