from agents import Agent, Runner, OpenAIChatCompletionsModel, RunConfig, set_tracing_disabled, AsyncOpenAI
import os
from dotenv import load_dotenv
import asyncio

# Load environment and set up
load_dotenv()
set_tracing_disabled(disabled=True)

gemini_api_key = os.getenv("GEMINI_API_KEY")
client = AsyncOpenAI(
    api_key=gemini_api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
)

model = OpenAIChatCompletionsModel("gemini-2.0-flash", openai_client=client)

agent = Agent(
    name="Assistant",
    instructions="You are the assistant and you give the user answers",
    model=model
)

config = RunConfig(model, client)

# Async message handler
async def handle_message(user_input):
    result = await Runner.run(agent, input=user_input, run_config=config)
    print("\n🧠 Assistant:", result.final_output)

# Async main loop
async def main():
    print("💬 Chat started! Type 'exit' or 'quit' to stop.")
    while True:
        user_input = input("🧑 You: ")
        if user_input.lower() in ("exit", "quit"):
            print("👋 Exiting chat.")
            break
        await handle_message(user_input)

# Start the loop
asyncio.run(main())
