import asyncio
from dotenv import load_dotenv

from debate.coordinator import DebateCoordinator


def main():
    load_dotenv()

    print("欢迎使用辩论助手！")
    topic = input("请输入辩论主题（默认：人工智能是否会取代人类）：")
    if not topic:
        topic = "人工智能是否会取代人类"

    coordinator = DebateCoordinator(topic)
    asyncio.run(coordinator.run())


if __name__ == "__main__":
    main()
