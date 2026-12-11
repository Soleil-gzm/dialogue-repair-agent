"""agent.agent — 显式 ReAct / Planning&Executor 架构化。

当前 runtime 里的 AgentRuntime 本质上就是一个 ReAct loop：
  observe (state) → think (policy.decide) → act (tool call) → observe (state 更新)
但没有在类名/命名空间里显式体现 ReAct 模式，也没有 Planning 层。

本包做两件事：
  1. 把现有 AgentRuntime 包装成显式的 ReActAgent 子类。
  2. 加 Planner 子类——先让 judge 粗扫一遍标出候选 turn 列表，再对候选 turn 做精细检查。

当前架构：
  - ReAct：observe → think (LLM policy) → act (registry.invoke) → update state，循环约束包括预算、重复调用和 trace。
  - Planning&Executor：plan 阶段粗粒度扫一遍生成候选 turn 列表，executor 对每个候选执行精细检查。
"""

from .react import ReActAgent, PlanningExecutorAgent, build_agent

__all__ = ["ReActAgent", "PlanningExecutorAgent", "build_agent"]
