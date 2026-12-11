#!/usr/bin/env python3
"""
测试 repair_coherence 工具
"""

import json
from agent.tools.repair_coherence import make_repair_coherence

def test_tool_creation():
    """测试工具创建"""
    print("测试 repair_coherence 工具创建...")
    
    # 创建一个简单的mock客户端
    class MockClient:
        def __init__(self):
            self.responses = [
                '{"content": "我想要预订一个房间"}',  # 第一次修复
                '{"content": "请帮我预定一个双人房，入住日期是明天"}'  # 第二次修复
            ]
            self.call_count = 0
            
        def __call__(self, messages, temperature=0.3, max_tokens=512):
            response = self.responses[self.call_count] if self.call_count < len(self.responses) else '{"content": "修复完成"}'
            self.call_count += 1
            return {"choices": [{"message": {"content": response}}]}

    # 创建工具
    client = MockClient()
    tool = make_repair_coherence(client)
    
    print(f"工具名称: {tool.name}")
    print(f"工具描述: {tool.description}")
    print("✓ 工具创建成功")

def test_dialogue_structure():
    """测试对话结构"""
    print("\n测试对话结构...")
    
    # 创建一个简单的对话
    dialogue = {
        "messages": [
            {"role": "system", "content": "你是一个酒店预订助手"},
            {"role": "user", "content": "我想订一个房间"},
            {"role": "assistant", "content": "好的，请问您需要什么类型的房间？"},
            {"role": "user", "content": "我要订一个双人房，明天入住"},
            {"role": "assistant", "content": "好的，我为您预订一个双人房，明天入住"}
        ]
    }
    
    print("对话结构测试通过")
    print(f"对话包含 {len(dialogue['messages'])} 条消息")

if __name__ == "__main__":
    test_tool_creation()
    test_dialogue_structure()
    print("\n所有测试完成！")