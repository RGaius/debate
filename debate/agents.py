# -*- coding: utf-8 -*-
from typing import Optional, List

from agentscope.agent import AgentBase
from agentscope.message import Msg
from agentscope.model import DashScopeChatModel
from agentscope.memory import InMemoryMemory


class DebaterAgent(AgentBase):
    """一个辩手 Agent，负责在辩论中发言。"""

    def __init__(
            self,
            name: str,
            model_config: DashScopeChatModel,
            sys_prompt: str,
    ) -> None:
        super().__init__()
        self.name = name
        self.model = model_config
        self.sys_prompt = sys_prompt
        self.memory = InMemoryMemory()

    async def reply(self, x: Optional[Msg] = None) -> Msg:
        if x:
            await self.memory.add(x)

        # 准备 Prompt
        # 获取当前所有的历史记录
        memory_msgs = self.memory.get_memory()
        if hasattr(memory_msgs, "__await__"):  # Check if awaitable just in case
            memory_msgs = await memory_msgs

        # 将历史记录格式化为文本
        history_text = "\n".join([f"[{m.name}]: {m.content}" for m in memory_msgs])

        # 构造完整提示词
        full_content = (
            f"{self.sys_prompt}\n\n已有的辩论记录：\n{history_text}\n\n请开始你的发言："
        )

        # 构造单一 User 消息 (DashScope requires dicts, not Msg objects)
        prompt_payload = {"role": "user", "content": full_content}

        # 调用模型 (Wrapped in list)
        response = await self.model([prompt_payload])

        print(f"DEBUG: response type: {type(response)}")
        print(f"DEBUG: response content: {response}")

        # 从 ChatResponse 中提取文本内容
        # response.content 是一个列表，每个元素是包含 'type' 和 'text' 的字典
        text_content = ""
        if hasattr(response, 'content') and response.content:
            for item in response.content:
                if isinstance(item, dict) and 'text' in item:
                    text_content += item['text']
        else:
            # 如果结构不同，尝试直接访问 text 属性
            text_content = getattr(response, 'text', str(response))

        # 构造返回消息
        msg = Msg(name=self.name, role="assistant", content=text_content)

        # 将自己的回答加入记忆
        await self.memory.add(msg)

        return msg


class JudgeAgent(AgentBase):
    """裁判 Agent，负责判定辩论胜负。"""

    def __init__(
            self,
            name: str,
            model_config: DashScopeChatModel,
            sys_prompt: str,
    ) -> None:
        super().__init__()
        self.name = name
        self.model = model_config
        self.sys_prompt = sys_prompt
        self.memory = InMemoryMemory()

    async def reply(self, x: Optional[Msg] = None) -> Msg:
        if x:
            await self.memory.add(x)

        memory_msgs = self.memory.get_memory()
        if hasattr(memory_msgs, "__await__"):
            memory_msgs = await memory_msgs

        history_text = "\n".join([f"[{m.name}]: {m.content}" for m in memory_msgs])
        full_content = (
            f"{self.sys_prompt}\n\n完整的辩论记录：\n{history_text}\n\n请进行判决："
        )

        prompt_payload = {"role": "user", "content": full_content}

        response = await self.model([prompt_payload])
        print(f"DEBUG: response type: {type(response)}")
        print(f"DEBUG: response content: {response}")

        # 从 ChatResponse 中提取文本内容
        text_content = ""
        if hasattr(response, 'content') and response.content:
            for item in response.content:
                if isinstance(item, dict) and 'text' in item:
                    text_content += item['text']
        else:
            # 如果结构不同，尝试直接访问 text 属性
            text_content = getattr(response, 'text', str(response))

        msg = Msg(name=self.name, role="assistant", content=text_content)
        await self.memory.add(msg)  # Optional for judge

        return msg
