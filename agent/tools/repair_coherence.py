"""repair_coherence 工具

检测并修复对话中的连贯性问题，包括：
1. 用户内容与历史上下文不匹配
2. 对话历史连接不连贯
3. 仅改写user内容以保持对话自然流畅

该工具基于现有的check_coherence和rewrite_segment工具实现，将检测和修复功能整合在一起。
"""

import copy
import json
from typing import Any, Dict, List, Optional

from agent.eval.coherence import check_coherence, Judge
from agent.runtime.registry import FunctionTool
from agent.tools.rewrite_segment import make_rewrite_segment

REPAIR_COHERENCE = "repair_coherence"

# 定义连贯性检查相关规则
C0_INPUT_CONTRACT = "C0_input_contract"
C1_REPETITION = "C1_assistant_repetition"
C2_DEGENERATE_TURN = "C2_degenerate_turn"
C3_OFF_TOPIC = "C3_off_topic"

SCHEMA = {
    "type": "object",
    "properties": {
        "dialogue": {
            "type": "object",
            "description": "待检查和修复的对话，形如 {\"messages\": [...]}",
        },
        "judge": {
            "type": "object",
            "description": "可选的语义判官（LLM），用于检测答非所问问题",
        },
        "max_repair_attempts": {
            "type": "integer",
            "description": "最大修复尝试次数，默认为3",
            "default": 3
        }
    },
    "required": ["dialogue"],
}

SYSTEM_PROMPT = (
    "你是对话连贯性修复专家，专注于保持对话场景的自然和连贯。\n"
    "你的任务是检测对话中的连贯性问题并修复它们，但必须遵循以下严格规则：\n"
    "1. 只能改写user轮次的内容，不能修改assistant的回复\n"
    "2. 修复时必须参考该轮之前的完整历史，保持用户诉求的连续性\n"
    "3. 不能引入新的承诺或改变已确认的事实\n"
    "4. 保持对话场景的一致性和自然流畅性\n"
    "5. 不改变其他轮次的内容，只输出json，格式为 {\"content\": \"改写后的内容\"}，不要输出其它字段或解释"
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
def make_repair_coherence(client: Any, *, temperature: float = 0.3,
                         max_tokens: int = 512,
                         run_id: str = "adhoc",
                         rag_augmenter: Any = None) -> FunctionTool:
    """构造带模型客户端的 repair_coherence 工具"""
    
    # 创建一个rewrite_segment工具用于修复单轮内容
    rewrite_tool = make_rewrite_segment(client, temperature=temperature, 
                                       max_tokens=max_tokens, run_id=run_id,
                                       rag_augmenter=rag_augmenter)

    def _run(state: Any, args: Dict) -> Dict:
        dialogue = args.get("dialogue")
        judge = args.get("judge")
        max_attempts = args.get("max_repair_attempts", 3)
        
        if not isinstance(dialogue, dict) or not isinstance(dialogue.get("messages"), list):
            return _fail("R0_invalid_dialogue", "dialogue 必须是含 messages 的对话对象", None)
        
        # 保存原始对话用于比较
        original_dialogue = copy.deepcopy(dialogue)
        current_dialogue = copy.deepcopy(dialogue)
        total_tokens = 0
        total_violations = []
        repaired_turns = []
        
        # 最多进行max_attempts次修复循环
        for attempt in range(max_attempts):
            # 检查当前对话的连贯性
            violations = check_coherence(current_dialogue, judge=judge)
            
            # 筛选出需要修复的user轮次
            user_violations = []
            for violation in violations:
                turn = violation.get("turn")
                if turn is not None:
                    msgs = current_dialogue.get("messages", [])
                    if turn < len(msgs):
                        msg = msgs[turn]
                        if msg.get("role") == "user":
                            user_violations.append(violation)
            
            # 如果没有需要修复的user轮次，退出循环
            if not user_violations:
                break
                
            # 选择第一个需要修复的user轮次
            first_violation = user_violations[0]
            turn = first_violation.get("turn")
            
            # 构建修复prompt
            try:
                # 使用已有的rewrite_segment工具修复
                repair_args = {
                    "dialogue": current_dialogue,
                    "turn": turn,
                    "issues": [first_violation],
                    "role": "user"  # 明确指定修复user内容
                }
                
                # 调用rewrite_segment工具执行修复
                result = rewrite_tool(state, repair_args)
                
                if result.get("ok") and result.get("status") == "rewritten":
                    # 成功修复，更新对话
                    current_dialogue = result.get("dialogue")
                    total_tokens += result.get("tokens", 0)
                    repaired_turns.append(turn)
                    
                    # 更新违规信息
                    if "violations" in result:
                        total_violations.extend(result["violations"])
                    
                else:
                    # 修复失败，记录错误但不终止整个流程
                    if "violations" in result:
                        total_violations.extend(result["violations"])
                        
            except Exception as e:
                # 修复过程出错，记录错误但继续
                error_violation = _violation(
                    "R4_repair_error", 
                    f"修复过程中发生错误: {str(e)}", 
                    turn
                )
                total_violations.append(error_violation)
                break
        
        # 最终检查连贯性
        final_violations = check_coherence(current_dialogue, judge=judge)
        
        # 构建返回结果
        result = {
            "ok": len(final_violations) == 0,
            "violation_count": len(final_violations),
            "violations": final_violations,
            "tokens": total_tokens,
            "repaired_turns": repaired_turns,
            "dialogue": current_dialogue,
        }
        
        # 如果有修复，添加修复信息
        if repaired_turns:
            result["status"] = "repaired"
        else:
            result["status"] = "no_repair_needed"
            
        return result

    return FunctionTool(
        name=REPAIR_COHERENCE,
        description=(
            "检测并修复对话中的连贯性问题。"
            "自动识别不符合上下文语境的user内容和历史连接不连贯的问题，"
            "仅改写user内容以保持对话自然流畅。"
        ),
        schema=SCHEMA,
        fn=_run,
    )

__all__ = ["REPAIR_COHERENCE", "SCHEMA", "make_repair_coherence"]
