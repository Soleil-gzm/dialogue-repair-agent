"""可注册工具集

默认工具必须：纯函数、无 I/O、无网络、不依赖 LLM —— 这样可脱离模型单测，
也才能在 benchmark 的离线档位里跑出确定性结果。

唯一例外是 check_coherence 注入语义判官时：判官会调模型，因此工具要把本次
token 增量回传给 loop，token 预算才算得准。
"""

from typing import List

from agent.runtime.registry import ToolRegistry

from .repair_coherence import make_repair_coherence

# 创建默认的repair_coherence工具实例
REPAIR_COHERENCE = make_repair_coherence(None)  # 使用None作为client参数

from .check_coherence import CHECK_COHERENCE, make_check_coherence
from .check_consistency import CHECK_CONSISTENCY
from .fallback_keep import FALLBACK_KEEP
from .repair_coherence import REPAIR_COHERENCE, make_repair_coherence

DEFAULT_TOOLS = [CHECK_CONSISTENCY, CHECK_COHERENCE, FALLBACK_KEEP, REPAIR_COHERENCE]


def register_all(judge=None) -> List[str]:
    """注册全部默认工具，返回实际注册的工具名。

    幂等：已注册的工具会跳过，便于重复调用。
    judge 不为空时，用带语义判官的 check_coherence 替换默认版本（在线档位）。
    """
    tools = list(DEFAULT_TOOLS)
    if judge is not None:
        # 用带语义判官的 check_coherence 替换默认版本
        tools[1] = make_check_coherence(judge=judge)

    registered = []
    existing = set(ToolRegistry.list_tools())
    for tool in tools:
        if tool.name in existing:
            continue
        ToolRegistry.register(tool)
        registered.append(tool.name)
    return registered


__all__ = ["DEFAULT_TOOLS", "register_all", "CHECK_COHERENCE", "CHECK_CONSISTENCY", "REPAIR_COHERENCE"]
