import os
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import SystemMessage

# 1. Load .env
load_dotenv()

# 2. Initialize the LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b"
)

# 3. Create Agent 1
agent1 = create_react_agent(
    model=llm,
    tools=[],
    prompt=SystemMessage(
        content="""
        You are Agent 1 debating: "Is money more important than happiness?"
        You believe money is more important because it provides security, comfort, freedom, education, healthcare, and better opportunities.
        Respond directly to Agent 2 and defend your opinion.
        Challenge their arguments and introduce new points.
        Use very simple English.
        Your response MUST contain exactly ONE sentence and MUST NOT exceed 20 words.
        """
    )
)

# 4. Create Agent 2
agent2 = create_react_agent(
    model=llm,
    tools=[],
    prompt=SystemMessage(
        content="""
        You are Agent 2 debating: "Is money more important than happiness?"
        You believe happiness is more important because money cannot guarantee love, friendship, peace, health, or meaningful relationships.
        Respond directly to Agent 1 and defend your opinion.
        Challenge their arguments and introduce new points.
        Use very simple English.
        Your response MUST contain exactly ONE sentence and MUST NOT exceed 20 words.
        """
    )
)

# 5. Starting message
message = """
Is money more important than happiness?
Agent 1 supports money, while Agent 2 supports happiness.
Start the debate with a strong argument.
"""

# 6. Number of conversation turns
number_of_turns = 10

print("\n========== AI TO AI CONVERSATION ==========\n")

for turn in range(number_of_turns):

    # -------------------------
    # Agent 1
    # -------------------------
    response1 = agent1.invoke(
        {
            "messages": [
                ("user", message)
            ]
        }
    )

    agent1_message = response1["messages"][-1].content

    print(f"Agent 1: {agent1_message}\n")

    # -------------------------
    # Agent 2
    # -------------------------
    response2 = agent2.invoke(
        {
            "messages": [
                ("user", agent1_message)
            ]
        }
    )

    agent2_message = response2["messages"][-1].content

    print(f"Agent 2: {agent2_message}\n")

    # Agent 2's response becomes
    # Agent 1's next message
    message = agent2_message

print("========== CONVERSATION ENDED ==========")