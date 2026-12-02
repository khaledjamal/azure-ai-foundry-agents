# src/4-frameworks/2-agent-framework-multi-agent-rag.py
"""Microsoft Agent Framework multi-agent RAG: the AutoGen multi-agent RAG lab's two
agents written again the way Microsoft now recommends, as a sequential workflow.

Workshop notebook it started from (through 2-autogen-multi-agent-rag.py):
https://github.com/Azure/ai-foundry-workshop/blob/273c24c/2-notebooks/4-frameworks/2-autogen-multi-agent-rag.ipynb

Microsoft calls Agent Framework the direct successor of AutoGen (and of Semantic
Kernel). This script keeps everything of 2-autogen-multi-agent-rag.py that isn't
AutoGen itself, so the two read side by side.

What it does (a sequential workflow runs the two agents in order):
1. RetrieverAgent calls a local retrieve_tips tool to find the most relevant health
   tips.
2. ResponderAgent writes the answer from the conversation so far, instructed to use
   only those tips.

Same as 2-autogen-multi-agent-rag.py:
- The question, the five health tips, the agents' names and instructions.
- retrieve_tips searches by meaning (embeddings + cosine similarity, top 3) with the
  same Azure OpenAI embedding deployment.
- The script exits 1 if the responder never answered.

What Agent Framework changes:
- SequentialBuilder(participants=[retriever, responder]) from
  agent_framework.orchestrations (package agent-framework-orchestrations) replaces
  RoundRobinGroupChat. A workflow states the path: the retriever, then the responder.
  It ends after the last agent, so neither SourceMatchTermination nor the
  MaxMessageTermination safety limit is needed.
- Each agent gets the whole conversation so far, including the retriever's tool call
  and the tool result, so the responder reads the tips word for word.
- A function middleware on the retriever (stop_after_tool_result) ends its turn with
  the tool result, as AutoGen's reflect_on_tool_use=False did. Without it, the
  retriever's model writes the answer itself from the tips, and the responder has
  little left to do.
- Both agents run on one FoundryChatClient: the Responses API of the Foundry project,
  as in 1-rag-agent-framework-aisearch.py, not Azure OpenAI chat completions.
- retrieve_tips is a plain function: its name becomes the tool name and its docstring
  the description.
- workflow.run() returns the run's events: the responder's AgentResponse is the
  workflow's output, and the retriever's is an intermediate output
  (intermediate_output_from), so both can be printed after the run.
- The Responses API stores each response in the Foundry project by default; this
  script doesn't delete them.

Connection method:
- Chat: AIProjectClient (async) from azure-ai-projects 2.x with the Foundry project
  endpoint and an Entra ID token from the Azure CLI login; FoundryChatClient uses the
  same client and opens its own OpenAI client, closed by `async with`.
- Embeddings: an AzureOpenAI client on OPENAI_ENDPOINT with an Entra ID token, as in
  2-autogen-multi-agent-rag.py.

Uses its own environment (requirements-agent-framework.txt). Run from the project
root:
    .venv-agent-framework/bin/python
        src/4-frameworks/2-agent-framework-multi-agent-rag.py
"""

import asyncio
import math
import os
import sys

from agent_framework import Agent, MiddlewareTermination, function_middleware
from agent_framework.foundry import FoundryChatClient
from agent_framework.orchestrations import SequentialBuilder
from azure.ai.projects.aio import AIProjectClient
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from azure.identity.aio import DefaultAzureCredential as AsyncDefaultAzureCredential
from openai import AzureOpenAI

from workshop_utils import http_log
from workshop_utils.settings import load_env

COGNITIVE_SERVICES_SCOPE = "https://cognitiveservices.azure.com/.default"
USER_QUERY = "I'm very busy but want to stay fit. What quick exercises can I do?"
TOP_TIPS = 3
RETRIEVER_AGENT_NAME = "RetrieverAgent"
RESPONDER_AGENT_NAME = "ResponderAgent"
RETRIEVER_INSTRUCTIONS = (
    "You are a smart retrieval agent. Your task is to fetch relevant fitness "
    "and health tips for the user's question. Call the tool 'retrieve_tips' "
    "once with the user's question."
)
RESPONDER_INSTRUCTIONS = (
    "You are a friendly fitness coach. Craft a fun and engaging response to "
    "the user's question using only the health tips the RetrieverAgent "
    "provided, and name each tip's source. Do not add exercises, tips or facts "
    "that are not in those tips. Say briefly that this is not medical advice."
)

HEALTH_TIPS = [
    {"id": "tip1", "content": "Do a 10-minute HIIT workout to boost your metabolism.", "source": "Fitness Guru"},
    {
        "id": "tip2",
        "content": "Take a brisk 15-minute walk to clear your mind and improve circulation.",
        "source": "Health Coach",
    },
    {
        "id": "tip3",
        "content": "Stretch for 5 minutes every hour if you're sitting at a desk.",
        "source": "Wellness Expert",
    },
    {
        "id": "tip4",
        "content": "Incorporate strength training twice a week for overall fitness.",
        "source": "Personal Trainer",
    },
    {"id": "tip5", "content": "Drink water regularly to stay hydrated during workouts.", "source": "Nutritionist"},
]

# Agent Framework makes these calls inside workflow.run(), so no print can go right
# before them; http_log prints the description before a matching call that it logs
# in full.
CALL_DESCRIPTIONS = {
    "POST */openai/v1/responses*": "workflow.run(): Agent Framework calls the model "
    "through the Responses API of the Foundry project: RetrieverAgent chooses its tool "
    "call, then ResponderAgent writes the answer.",
}


def cosine(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True)) / (
        math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    )


def make_retrieve_tips(embed):
    """Embed the tips once; the returned tool embeds each query and returns the closest
    tips."""
    tip_vectors = embed([tip["content"] for tip in HEALTH_TIPS])
    print(f"Embedded {len(HEALTH_TIPS)} health tips.")

    def retrieve_tips(query: str) -> str:
        """Return the health tips closest in meaning to the user's question."""
        query_vector = embed([query])[0]
        similarities = [cosine(query_vector, tip_vector) for tip_vector in tip_vectors]
        ranked = sorted(
            zip(HEALTH_TIPS, similarities, strict=True),
            key=lambda pair: pair[1],
            reverse=True,
        )
        tip_scores = [f"{tip['id']} {score:.2f}" for tip, score in ranked]
        print(f"  [tool] retrieve_tips(query={query!r}) similarity: " + ", ".join(tip_scores))

        top_tips = ranked[:TOP_TIPS]
        tip_lines = [f"Source: {tip['source']} => {tip['content']}" for tip, _ in top_tips]

        return "\n".join(tip_lines)

    return retrieve_tips


@function_middleware
async def stop_after_tool_result(context, call_next):
    """Run the tool, then end the agent's turn with its result, without another model
    call.

    - The tool result becomes the agent's last message, so the next agent gets the
      tips word for word (AutoGen: reflect_on_tool_use=False).
    - Agent Framework's own handoff orchestration ends the tool loop the same way:
      MiddlewareTermination carrying the result.
    """
    await call_next()
    raise MiddlewareTermination(result=context.result)


def print_section(title):
    print()
    print("=" * 80)
    print(title)
    print("=" * 80)


def load_environment():
    env_path = load_env()
    print(f"Loaded .env from: {env_path}")


def require_env(name):
    value = os.getenv(name)
    if not value:
        raise ValueError(f"Required environment variable is not set: {name}")

    return value


def get_project_endpoint():
    endpoint = os.getenv("AZURE_AI_PROJECT_ENDPOINT")
    if endpoint:
        return endpoint.rstrip("/")

    services_endpoint = os.getenv("AZURE_AI_SERVICES_ENDPOINT")
    if not services_endpoint:
        raise ValueError("Set AZURE_AI_PROJECT_ENDPOINT or AZURE_AI_SERVICES_ENDPOINT in .env")

    project_name = os.environ["AZURE_AI_PROJECT_NAME"]
    return f"{services_endpoint.rstrip('/')}/api/projects/{project_name}"


def load_settings():
    project_endpoint = get_project_endpoint()
    model = require_env("MODEL_DEPLOYMENT_NAME")
    print(f"Foundry project endpoint: {project_endpoint}")
    print(f"Chat model:               {model}")

    return project_endpoint, model


def create_embed():
    """Return embed(texts), which asks the Azure OpenAI embedding deployment for the
    texts' vectors."""
    embedding_deployment = require_env("EMBEDDING_MODEL_DEPLOYMENT_NAME")
    endpoint = require_env("OPENAI_ENDPOINT")
    api_version = require_env("OPENAI_API_VERSION")
    token_provider = get_bearer_token_provider(DefaultAzureCredential(), COGNITIVE_SERVICES_SCOPE)
    print(f"Azure OpenAI endpoint:    {endpoint}")
    print(f"Embedding deployment:     {embedding_deployment} (API version {api_version})")

    embedding_client = AzureOpenAI(
        azure_endpoint=endpoint,
        api_version=api_version,
        azure_ad_token_provider=token_provider,
    )

    def embed(texts):
        print(
            f"\n>>> Ask the Azure OpenAI embedding model {embedding_deployment} for "
            f"the vectors of {len(texts)} text(s), starting with: {texts[0][:60]}"
        )

        response = embedding_client.embeddings.create(model=embedding_deployment, input=texts)
        return [item.embedding for item in response.data]

    return embed


def create_workflow(chat_client, retrieve_tips):
    """Build the two agents and the sequential workflow that runs them in order. Nothing
    is created in Azure: the instructions and tools go with each model call."""
    retriever = Agent(
        client=chat_client,
        name=RETRIEVER_AGENT_NAME,
        instructions=RETRIEVER_INSTRUCTIONS,
        tools=[retrieve_tips],
        middleware=[stop_after_tool_result],
    )

    responder = Agent(
        client=chat_client,
        name=RESPONDER_AGENT_NAME,
        instructions=RESPONDER_INSTRUCTIONS,
    )

    # The responder's reply is the workflow's output by default; listing the retriever
    # here also surfaces its reply, as an intermediate output.
    return SequentialBuilder(
        participants=[retriever, responder],
        intermediate_output_from=[retriever],
    ).build()


def print_agent_response(agent_response):
    """Print an agent's tool calls, tool results and text, in the order they came."""
    for message in agent_response.messages:
        for content in message.contents:
            if content.type == "function_call":
                print(f"\n{message.author_name} -> tool call: {content.name}({content.arguments})")
            elif content.type == "function_result":
                print(f"{message.author_name} <- tool result:\n{content.result}")
            elif content.type == "text":
                print(f"\n{message.author_name}:\n{content.text}")


def print_token_usage(agent_responses):
    usages = [response.usage_details or {} for response in agent_responses]
    input_tokens = sum(usage.get("input_token_count") or 0 for usage in usages)
    output_tokens = sum(usage.get("output_token_count") or 0 for usage in usages)
    print(f"\n(chat tokens: input {input_tokens}, output {output_tokens})")


async def run_query(workflow):
    """Run the workflow on the question and print each agent's part; return the run
    result (the list of the run's events)."""
    print(f"user: {USER_QUERY}")

    print(
        "\n>>> Run workflow.run(), in which Agent Framework makes the Responses API "
        "calls of both agents, and the retrieve_tips tool makes one embedding call: "
        "each is described just before it in this log."
    )
    run_result = await workflow.run(USER_QUERY)

    agent_responses = [*run_result.get_intermediate_outputs(), *run_result.get_outputs()]
    for agent_response in agent_responses:
        print_agent_response(agent_response)

    print_token_usage(agent_responses)

    return run_result


def responder_answered(run_result):
    """Return whether the ResponderAgent's reply came out of the workflow with text.

    - The workflow's output comes only from its last participant, the ResponderAgent
      (the retriever's reply is an intermediate output).
    - No output, or one without text, means the responder never answered.
    """
    outputs = run_result.get_outputs()
    if not outputs:
        return False

    return bool(outputs[-1].text)


async def main():
    print_section("AGENT FRAMEWORK MULTI-AGENT RAG")
    load_environment()
    project_endpoint, model = load_settings()
    retrieve_tips = make_retrieve_tips(create_embed())

    async with (
        AsyncDefaultAzureCredential() as credential,
        AIProjectClient(endpoint=project_endpoint, credential=credential) as project_client,
        FoundryChatClient(project_client=project_client, model=model) as chat_client,
    ):
        workflow = create_workflow(chat_client, retrieve_tips)

        print_section("Query")
        run_result = await run_query(workflow)

    print_section("Result")

    if not responder_answered(run_result):
        print(f"FINISHED WITH ERRORS: the {RESPONDER_AGENT_NAME} did not answer.")
        sys.exit(1)

    print(f"COMPLETED: the {RESPONDER_AGENT_NAME} answered.")


if __name__ == "__main__":
    http_log.enable(call_descriptions=CALL_DESCRIPTIONS)
    asyncio.run(main())
