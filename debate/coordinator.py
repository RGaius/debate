# -*- coding: utf-8 -*-
import os
from typing import List

from agentscope.model import DashScopeChatModel
from agentscope.message import Msg

from debate.agents import DebaterAgent, JudgeAgent


class DebateCoordinator:
    def __init__(self, topic: str):
        self.topic = topic
        self.history: List[Msg] = []

        # Initialize Model
        # Using environment variables as in main.py
        self.model = DashScopeChatModel(
            model_name=os.environ.get("DASHSCOPE_MODEL_NAME", "gemini-pro"),
            api_key=os.environ.get("DASHSCOPE_API_KEY", ""),
            stream=False,  # Disable stream for easier handling in logic
        )

        self.aff_agents = []
        self.neg_agents = []
        self._init_agents()
        self.judge = self._init_judge()

    def _init_agents(self):
        # Initialize 4 Affirmative agents
        for i in range(1, 5):
            name = f"正方{i}辩"
            prompt = self._get_debater_prompt(name, "正方")
            agent = DebaterAgent(name=name, model_config=self.model, sys_prompt=prompt)
            self.aff_agents.append(agent)

        # Initialize 4 Negative agents
        for i in range(1, 5):
            name = f"反方{i}辩"
            prompt = self._get_debater_prompt(name, "反方")
            agent = DebaterAgent(name=name, model_config=self.model, sys_prompt=prompt)
            self.neg_agents.append(agent)

    def _init_judge(self):
        prompt = f"""
                你是辩论赛的裁判。
                辩题是：{self.topic}
                请阅读完整的辩论记录，公正地判定胜方（正方或反方），并详细说明理由。
                """
        return JudgeAgent(name="裁判", model_config=self.model, sys_prompt=prompt)

    def _get_debater_prompt(self, name: str, side: str) -> str:
        return f"""
                你是{side}辩手{name}。
                辩题是：{self.topic}
                你的职责是：
                1. 坚定维护{side}观点。
                2. 针对对方观点进行反驳。
                3. 输出结构需包含：开场白、核心论点、结束语。
                4. 内容必须控制在500字以内。
                5. 语言犀利，逻辑严密。
                """

    async def _sync_memory(self, agent):
        """Update agent's memory with global history it hasn't seen."""
        # Ideally, we replace the memory or append only new msg.
        # Since agent.memory is InMemoryMemory, let's just clear and set.
        # This ensures consistency.
        # agent.memory.clear() # InMemoryMemory might not have clear exposed easily?
        # Let's check if we can just set user_data or use set_memory (internal).
        # A safer way: agent.memory.add(msg) for msgs not in agent.memory.
        # But comparing msgs is hard.
        # Simpler approach:
        # Just create a new memory list for the prompt in `reply`.
        # Taking advantage of the fact that `DebaterAgent.reply` effectively rebuilds prompt.
        # But `DebaterAgent` uses `self.memory`.
        # Let's overwrite `self.memory.storage` (list) if possible or re-instantiate.
        # Or, pass the history in `x` and have `DebaterAgent` handle it?
        # But `x` is typically one message.

        # Let's do this:
        # Reuse the agent instance, but clear its memory manually before adding full history.
        # Msg checks:
        memory_msgs = agent.memory.get_memory()
        if hasattr(memory_msgs, "__await__"):
            memory_msgs = await memory_msgs

        curr_len = len(memory_msgs)
        global_len = len(self.history)

        if global_len > curr_len:
            # Append missing messages
            for i in range(curr_len, global_len):
                await agent.memory.add(self.history[i])

    async def run(self):
        print(f"辩论主题: {self.topic}")
        print("=" * 50)

        # Round 1 & 2
        for round_idx in range(1, 3):
            print(f"\n--- 第 {round_idx} 轮辩论 ---\n")

            # Order: Aff1, Neg1, Aff2, Neg2, ...
            for i in range(4):
                # Affirmative Speaker
                aff_agent = self.aff_agents[i]
                await self._speak(aff_agent)

                # Negative Speaker
                neg_agent = self.neg_agents[i]
                await self._speak(neg_agent)

        # Judge
        print("\n--- 裁判判定 ---\n")
        await self._sync_memory(self.judge)
        verdict_msg = await self.judge.reply()
        print(f"[{verdict_msg.name}]: {verdict_msg.content}\n")

    async def _speak(self, agent):
        await self._sync_memory(agent)

        # Call reply.
        # x is None because context is already in memory.
        # The agent will generate based on system prompt + memory.
        response_msg = await agent.reply(x=None)

        # Output and store
        print(f"[{response_msg.name}]: {response_msg.content}\n")
        self.history.append(response_msg)
