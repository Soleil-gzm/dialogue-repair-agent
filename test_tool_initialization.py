#!/usr/bin/env python3
"""
测试工具初始化和对话重写执行
"""
import sys
import os

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agent.tools import register_all
from agent.tools.rewrite_segment import make_rewrite_segment
from agent.runtime.registry import ToolRegistry
from agent.runtime.loop import AgentRuntime
from agent.runtime.policy import Policy
from agent.runtime.budget import Budget
from agent.runtime.state import AgentState
import json

# 创建一个简单的Policy实现用于测试
class SimplePolicy(Policy):
    def __init__(self):
        pass
    
    def decide(self, state):
        # 简单决策：如果对话中有需要修复的问题，则调用rewrite_segment工具
        if state.issues:
            return self.Action(
                action="call_tool",
                tool="rewrite_segment",
                args={
                    "dialogue": state.dialogue,
                    "turn": 0,
                    "issues": state.issues
                },
                reason="修复第一个对话轮次的问题"
            )
        else:
            return self.Action(
                action="stop",
                reason="没有需要修复的问题"
            )

def test_tool_initialization():
    """测试工具初始化"""
    print("测试工具初始化...")
    
    # 清空工具注册表以确保干净的测试环境
    ToolRegistry.clear()
    
    # 注册默认工具
    registered = register_all()
    print(f"默认注册工具: {registered}")
    
    # 检查工具是否注册
    tools = ToolRegistry.list_tools()
    print(f"当前注册的工具: {tools}")
    
    # 尝试注册rewrite_segment工具
    try:
        # 创建一个模拟的LLM客户端
        class MockClient:
            def chat(self, messages, **kwargs):
                class MockResponse:
                    def __init__(self):
                        self.text = '{"content": "这是重写后的内容"}'
                        self.total_tokens = 10
                return MockResponse()
        
        rewrite_tool = make_rewrite_segment(MockClient())
        ToolRegistry.register(rewrite_tool)
        print("rewrite_segment 工具注册成功")
        
        tools_after = ToolRegistry.list_tools()
        print(f"注册rewrite_segment后工具列表: {tools_after}")
        
        # 检查是否能获取到rewrite_segment工具
        tool = ToolRegistry.get("rewrite_segment")
        print(f"成功获取rewrite_segment工具: {tool}")
        return True
        
    except Exception as e:
        print(f"注册rewrite_segment工具失败: {e}")
        return False

def test_tool_execution():
    """测试工具执行"""
    print("\n测试工具执行...")
    
    # 清空工具注册表
    ToolRegistry.clear()
    
    # 准备测试数据
    test_dialogue = {
        "messages": [
            {"role": "user", "content": "你好，请帮我修改一下这个句子。"},
            {"role": "assistant", "content": "好的，请提供需要修改的句子。"}
        ]
    }
    
    # 创建一个模拟的LLM客户端
    class MockClient:
        def chat(self, messages, **kwargs):
            class MockResponse:
                def __init__(self):
                    self.text = '{"content": "这是重写后的内容"}'
                    self.total_tokens = 10
            return MockResponse()
    
    # 注册工具
    register_all()
    rewrite_tool = make_rewrite_segment(MockClient())
    ToolRegistry.register(rewrite_tool)
    
    # 准备测试状态
    state = AgentState(
        dialogue=test_dialogue,
        original=test_dialogue,
        budget=Budget(max_iterations=10, max_tool_calls=10, max_tokens=1000)
    )
    
    # 创建测试参数
    args = {
        "dialogue": test_dialogue,
        "turn": 0,
        "issues": [
            {
                "rule": "语法错误",
                "detail": "句子结构不清晰",
                "turn": 0
            }
        ]
    }
    
    try:
        # 执行工具
        result = ToolRegistry.invoke("rewrite_segment", state, args)
        print(f"工具执行结果: {result}")
        return True
    except Exception as e:
        print(f"工具执行失败: {e}")
        return False

def test_runtime_loop():
    """测试运行时循环"""
    print("\n测试运行时循环...")
    
    # 清空工具注册表
    ToolRegistry.clear()
    
    # 创建模拟的LLM客户端
    class MockClient:
        def chat(self, messages, **kwargs):
            class MockResponse:
                def __init__(self):
                    self.text = '{"content": "这是重写后的内容"}'
                    self.total_tokens = 10
            return MockResponse()
    
    # 注册工具
    register_all()
    rewrite_tool = make_rewrite_segment(MockClient())
    ToolRegistry.register(rewrite_tool)
    
    # 创建测试对话
    test_dialogue = {
        "messages": [
            {"role": "user", "content": "你好，请帮我修改一下这个句子。"},
            {"role": "assistant", "content": "好的，请提供需要修改的句子。"}
        ]
    }
    
    # 创建运行时
    policy = SimplePolicy()
    runtime = AgentRuntime(policy)
    
    try:
        # 执行运行时循环
        result = runtime.run(test_dialogue)
        print(f"运行时循环结果: {result.status}")
        print(f"终止原因: {result.termination}")
        print(f"工具调用次数: {result.tool_calls}")
        return True
    except Exception as e:
        print(f"运行时循环失败: {e}")
        return False

if __name__ == "__main__":
    print("开始测试工具初始化和执行...")
    
    success1 = test_tool_initialization()
    success2 = test_tool_execution()
    success3 = test_runtime_loop()
    
    if success1 and success2 and success3:
        print("\n✅ 所有测试通过！")
        sys.exit(0)
    else:
        print("\n❌ 部分测试失败！")
        sys.exit(1)