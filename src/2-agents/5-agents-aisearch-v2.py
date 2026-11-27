# src/2-agents/5-agents-aisearch-v2.py
"""Foundry agent (new agents API, azure-ai-projects 2.x) with an Azure AI Search tool
and a local price function tool.

Workshop notebook:
https://github.com/Azure/ai-foundry-workshop/blob/273c24c/2-notebooks/2-agent_service/5-agents-aisearch.ipynb

This script moves the shopping assistant of 5-agents-aisearch.py from the classic agents
API, which Microsoft retires on 2027-03-31, to the new one, and compares models on it.
Newer models such as gpt-5.4-mini fail with the search tool on the classic API, so this
is where they can be compared with gpt-4o-mini.

Same as 5-agents-aisearch.py:
- The small fitness catalog, the two questions (each model answers both), the
  instructions and the price logic.
- The same two tools: Azure AI Search, to find products, and a price filter
  (find_items_under) that runs in this script, to answer budget questions exactly.
- The price is also in each product's text, because the search tool passes only text
  fields to the model.

Differences on the new API:
- One versioned prompt agent per model (agents.create_version), called through the
  Responses API with an agent reference; no threads or runs.
- The function tool is declared as a JSON schema. The script runs the price filter
  itself: when a response contains function_call items, it runs find_items_under and
  sends function_call_output items back with previous_response_id, until the model
  answers.
- The search tool reaches the index through the project's Azure AI Search connection
  (project_connection_id).

Checks per model (exits with 1 if any fails):
- both questions answered,
- question 1 used the search tool,
- question 2 called find_items_under(max_price=300).
A table at the end shows the tool calls, tokens (including the model's thinking), time
and cost per model. Each agent version is deleted after its questions, the index at the
end.

Settings from .env: AZURE_AI_SERVICES_ENDPOINT (or AZURE_AI_PROJECT_ENDPOINT),
AZURE_AI_PROJECT_NAME, MODEL_DEPLOYMENT_NAME (default model), AZURE_AI_SEARCH_ENDPOINT,
AZURE_AI_SEARCH_API_KEY, optional AZURE_AI_SEARCH_CONNECTION_NAME. Paid: under $0.01 per
run on gpt-4o-mini; prices per model are in PRICES below.

Needs azure-ai-projects>=2 and azure-search-documents (in the separate agents venv). Run
from the project root:
    source ../../.venv-agents-v2/bin/activate
    python src/2-agents/5-agents-aisearch-v2.py
        [--models gpt-4o-mini,gpt-5.4-mini,gpt-5.4-nano]
"""

import argparse
import json
import os
import time

from azure.ai.projects import AIProjectClient
from azure.ai.projects.models import (
    AISearchIndexResource,
    AzureAISearchQueryType,
    AzureAISearchTool,
    AzureAISearchToolResource,
    ConnectionType,
    FunctionTool,
    PromptAgentDefinition,
)
from azure.core.credentials import AzureKeyCredential
from azure.identity import DefaultAzureCredential
from azure.search.documents import SearchClient
from azure.search.documents.indexes import SearchIndexClient
from azure.search.documents.indexes.models import (
    SearchableField,
    SearchField,
    SearchFieldDataType,
    SearchIndex,
    SimpleField,
)

from workshop_utils import http_log
from workshop_utils.settings import load_env

INDEX_NAME = "myfitnessindex-v2"
AGENT_NAME = "fitness-agent-search-v2"
MAX_FUNCTION_ROUNDS = 4
OUTPUT_EXCERPT = 400

# USD per 1M input / output tokens, Global deployment in East US 2, Azure Retail Prices
# API, checked 2026-10-23. Reasoning tokens are billed as output tokens (and are
# included in the output count).
PRICES = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-5.4-mini": (0.75, 4.50),
    "gpt-5.4-nano": (0.20, 1.25),
}

QUESTIONS = [
    "Which items are good for strength training?",
    "I need something for cardio under $300, any suggestions?",
]

SAMPLE_DOCUMENTS = [
    {
        "FitnessItemID": "1",
        "Name": "Adjustable Dumbbell",
        "Category": "Strength",
        "Price": 59.99,
        "Description": "A compact, adjustable weight for targeted muscle workouts.",
    },
    {
        "FitnessItemID": "2",
        "Name": "Exercise Mat",
        "Category": "Flexibility",
        "Price": 25.0,
        "Description": "Non-slip mat for stretching, core workouts and floor exercises.",
    },
    {
        "FitnessItemID": "3",
        "Name": "Treadmill",
        "Category": "Cardio",
        "Price": 499.0,
        "Description": "A sturdy treadmill with adjustable speed and incline settings.",
    },
    {
        "FitnessItemID": "4",
        "Name": "Resistance Bands",
        "Category": "Strength",
        "Price": 15.0,
        "Description": "Set of colorful bands for light to moderate resistance workouts.",
    },
]

# The fitness index's fields; the documents in SAMPLE_DOCUMENTS use these names.
FITNESS_INDEX_FIELDS = [
    SimpleField(name="FitnessItemID", type=SearchFieldDataType.String, key=True, filterable=True),
    SearchableField(name="Name", type=SearchFieldDataType.String, filterable=True),
    # The lowercase normalizer makes the Category filter ignore case ("cardio"
    # finds "Cardio"), whatever spelling the model sends. SearchField, not
    # SearchableField: the shortcut drops normalizer_name.
    SearchField(
        name="Category",
        type=SearchFieldDataType.String,
        searchable=True,
        filterable=True,
        facetable=True,
        sortable=False,
        normalizer_name="lowercase",
    ),
    SimpleField(name="Price", type=SearchFieldDataType.Double, filterable=True, sortable=True, facetable=True),
    SearchableField(name="Description", type=SearchFieldDataType.String),
]

AGENT_INSTRUCTIONS = """
You are a Fitness Shopping Assistant. You help users find fitness equipment in the store's catalog.

Always look products up with the Azure AI Search tool before answering.
When the user gives a budget or price limit, call find_items_under to get the exact products within that price;
do not compare prices yourself.
Recommend only products returned by the search or by find_items_under, and state the price of each one.
Do not invent products, prices, categories, or product details that are not in the search index.
If nothing matches, say so clearly and mention the closest option.
Any health or fitness information you provide is for general educational purposes only and is not medical advice.
""".strip()

# A call made inside one SDK line, where no print can go right before it; http_log
# prints the description before a matching call that it logs in full.
CALL_DESCRIPTIONS = {
    "GET */connections/*": "Read the details of that Azure AI Search connection from the Foundry project.",
}

FIND_ITEMS_UNDER_TOOL = FunctionTool(
    name="find_items_under",
    description=(
        "Find fitness products priced at or below max_price, optionally in one "
        "category (Strength, Flexibility or Cardio); use it whenever the user gives a "
        "budget or price limit."
    ),
    parameters={
        "type": "object",
        "properties": {
            "max_price": {"type": "number", "description": "Maximum price in US dollars."},
            "category": {
                "type": ["string", "null"],
                "description": "Product category (Strength, Flexibility or Cardio), or null for all categories.",
            },
        },
        "required": ["max_price", "category"],
        "additionalProperties": False,
    },
    strict=True,
)


def first_env(*names):
    for name in names:
        value = os.getenv(name)
        if value:
            return value

    return None


def get_project_endpoint():
    direct_endpoint = os.getenv("AZURE_AI_PROJECT_ENDPOINT")
    if direct_endpoint:
        return direct_endpoint.rstrip("/")

    services_endpoint = os.environ["AZURE_AI_SERVICES_ENDPOINT"].rstrip("/")
    project_name = os.environ["AZURE_AI_PROJECT_NAME"]

    return f"{services_endpoint}/api/projects/{project_name}"


def print_section(title):
    print()
    print("=" * 80)
    print(title)
    print("=" * 80)


def create_search_clients():
    search_endpoint = os.environ["AZURE_AI_SEARCH_ENDPOINT"]
    credential = AzureKeyCredential(os.environ["AZURE_AI_SEARCH_API_KEY"])
    print(f"Azure AI Search endpoint: {search_endpoint}")

    index_client = SearchIndexClient(endpoint=search_endpoint, credential=credential)
    search_client = SearchClient(endpoint=search_endpoint, index_name=INDEX_NAME, credential=credential)

    return index_client, search_client


def delete_fitness_index_if_exists(index_client):
    print("\n>>> List the indexes in Azure AI Search, to see whether the fitness index already exists.")
    index_names = {index.name for index in index_client.list_indexes()}

    if INDEX_NAME in index_names:
        print("\n>>> Delete the old fitness index from Azure AI Search.")
        index_client.delete_index(INDEX_NAME)
        print(f"Deleted existing index: {INDEX_NAME}")
        time.sleep(1)  # seconds


def recreate_fitness_index(index_client):
    """Delete the fitness index if it exists, then create it again."""
    delete_fitness_index_if_exists(index_client)

    print("\n>>> Create the fitness index in Azure AI Search.")
    index_client.create_index(SearchIndex(name=INDEX_NAME, fields=FITNESS_INDEX_FIELDS))
    print(f"Created index: {INDEX_NAME}")


def with_price_text(document):
    # The Azure AI Search tool only passes text fields to the model (it selects
    # FitnessItemID, Name, Category, Description), so the numeric Price would never
    # reach it. The numeric Price stays for filtering and sorting.
    return {**document, "Description": f"{document['Description']} Price: ${document['Price']:.2f}."}


def upload_fitness_documents(search_client):
    documents_with_price_text = [with_price_text(doc) for doc in SAMPLE_DOCUMENTS]

    print("\n>>> Upload the fitness product documents to the fitness index in Azure AI Search.")
    results = search_client.upload_documents(documents=documents_with_price_text)

    failed = [result.key for result in results if not result.succeeded]
    if failed:
        raise RuntimeError(f"Documents failed to upload: {failed}")

    print(f"Uploaded {len(documents_with_price_text)} products.")


def wait_for_documents(search_client):
    # A new index can take a moment before its documents are searchable; wait instead of
    # letting the agent search an empty index.
    for _ in range(10):
        print(
            "\n>>> Search the fitness index in Azure AI Search for every document: new "
            "documents can take a moment to become searchable, so this repeats until "
            "all of them come back."
        )
        found = list(search_client.search(search_text="*", top=10))

        if len(found) == len(SAMPLE_DOCUMENTS):
            print("Index is searchable.")
            return

        time.sleep(2)  # seconds

    raise RuntimeError("The index did not return all products after 20 seconds.")


def escape_quotes_for_search_filter(value):
    """Double each single quote in value, for a quoted Azure AI Search filter value.

    - Azure AI Search filters use the OData query language (a web standard); in it,
      a single quote inside a quoted value is written twice: O'Brien -> O''Brien.
    - Only the single quote needs this: the SDK sends the filter in a JSON body,
      which takes care of other characters.
    - Why: the category comes from the model, so a stray quote must not end the
      value early and change the filter.
    """
    return value.replace("'", "''")


def make_find_items_under(search_client):
    # Same logic as find_items_under in 5-agents-aisearch.py and the Semantic Kernel
    # plugin.
    def search_products(filter_expression, top=10):
        """Search the fitness index with an OData filter; "Name (Category): $price"
        lines, cheapest first."""
        print("\n>>> Search the fitness index in Azure AI Search for products, for the find_items_under function.")
        results = search_client.search(
            search_text="*",
            filter=filter_expression,
            order_by=["Price asc"],
            select=["Name", "Category", "Price"],
            top=top,
        )

        return [f"{document['Name']} ({document['Category']}): ${document['Price']:.2f}" for document in results]

    def find_items_under(max_price, category=None):
        price_filter = f"Price le {max_price}"
        category_filter = f"Category eq '{escape_quotes_for_search_filter(category)}'" if category else None
        filter_expression = f"{price_filter} and {category_filter}" if category else price_filter

        matches = search_products(filter_expression)

        if matches:
            return "\n".join(matches)

        answer = f"No products cost ${max_price:.2f} or less" + (f" in category {category}." if category else ".")

        if category:
            cheapest = search_products(category_filter, top=1)
            if cheapest:
                answer += f" Cheapest product in {category}: {cheapest[0]}"

        return answer

    return find_items_under


def find_search_connection(project_client):
    name = first_env("AZURE_AI_SEARCH_CONNECTION_NAME", "AI_SEARCH_CONNECTION_NAME")

    print("\n>>> Find the Azure AI Search connection of the Foundry project.")
    connection = (
        project_client.connections.get(name)
        if name
        else project_client.connections.get_default(ConnectionType.AZURE_AI_SEARCH)
    )
    print(f"Azure AI Search connection: {connection.name}")

    return connection


def excerpt(value):
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text if len(text) <= OUTPUT_EXCERPT else text[:OUTPUT_EXCERPT] + " ..."


def show_output(response, stats):
    """Print one response's output items and add its tool calls and token usage to
    stats."""
    for item in response.output:
        if item.type == "function_call":
            print(f"  function_call  {item.name}({item.arguments})")
            stats["functions"].append((item.name, json.loads(item.arguments or "{}")))
        elif item.type == "message":
            print("  message (answer, printed below)")
        elif item.type == "reasoning":
            print("  reasoning (the model's thinking; its tokens are counted below)")
        else:
            # azure_ai_search_call is the search; its result comes back as a separate
            # azure_ai_search_call_output.
            if item.type.endswith("search_call"):
                stats["searches"] += 1
            print(f"  {item.type}  status={getattr(item, 'status', None)}")

            for field in ("arguments", "output", "error"):
                value = getattr(item, field, None)
                if value:
                    print(f"    {field}: {excerpt(value)}")

    usage = response.usage
    if usage:
        details = getattr(usage, "output_tokens_details", None)
        reasoning = getattr(details, "reasoning_tokens", 0) or 0

        stats["input"] += usage.input_tokens
        stats["output"] += usage.output_tokens
        stats["reasoning"] += reasoning

        print(f"  (tokens: input {usage.input_tokens}, output {usage.output_tokens}, of which reasoning {reasoning})")


def ask(openai_client, agent_reference, question, find_items_under):
    """One question: send it, run every function call the model asks for, and return the
    final answer and stats."""
    stats = {"searches": 0, "functions": [], "input": 0, "output": 0, "reasoning": 0}

    print(f"\nUser: {question}")
    started = time.monotonic()

    print("\n>>> Send the question to the fitness search agent through the Foundry project's Responses API.")
    response = openai_client.responses.create(input=question, extra_body=agent_reference)
    print(f"Response (status {response.status}):")
    show_output(response, stats)

    for _ in range(MAX_FUNCTION_ROUNDS):
        calls = [item for item in response.output if item.type == "function_call"]
        if not calls:
            break

        outputs = []
        for call in calls:
            if call.name == "find_items_under":
                output = find_items_under(**json.loads(call.arguments or "{}"))
            else:
                output = f"Unknown function: {call.name}"

            print(f"  -> ran {call.name} here: {output!r}")
            outputs.append({"type": "function_call_output", "call_id": call.call_id, "output": output})

        print("\n>>> Send the find_items_under function's result back through the Foundry project's Responses API.")
        response = openai_client.responses.create(
            input=outputs, previous_response_id=response.id, extra_body=agent_reference
        )
        print(f"Response (status {response.status}):")
        show_output(response, stats)

    stats["seconds"] = time.monotonic() - started
    stats["status"] = response.status
    stats["answer"] = response.output_text or ""

    print(f"\nAgent: {stats['answer']}")

    return stats


def run_model(project_client, openai_client, model, search_tool, find_items_under):
    """Create an agent version on this model, ask every question, delete the version;
    return one stats per question."""
    print(f"\n>>> Create a version of the fitness search agent on the model {model} in Foundry Agent Service.")
    agent = project_client.agents.create_version(
        agent_name=AGENT_NAME,
        definition=PromptAgentDefinition(
            model=model,
            instructions=AGENT_INSTRUCTIONS,
            tools=[search_tool, FIND_ITEMS_UNDER_TOOL],
        ),
    )
    print(f"Agent created: name={agent.name} version={agent.version} model={model}")

    agent_reference = {"agent_reference": {"name": agent.name, "type": "agent_reference"}}

    try:
        return [ask(openai_client, agent_reference, question, find_items_under) for question in QUESTIONS]
    finally:
        print("\n>>> Delete this version of the fitness search agent from Foundry Agent Service.")
        project_client.agents.delete_version(agent_name=agent.name, agent_version=agent.version)
        print(f"\nAgent version deleted: {agent.name} v{agent.version}")


def model_checks(results):
    if len(results) != len(QUESTIONS):
        return [("all questions asked", False)]

    question_1, question_2 = results
    both_answered = all(result["status"] == "completed" and result["answer"].strip() for result in results)
    price_tool_calls = [args for name, args in question_2["functions"] if name == "find_items_under"]
    price_tool_called = any(args.get("max_price") == 300 for args in price_tool_calls)

    return [
        ("both questions answered", both_answered),
        ("question 1 used the search tool", question_1["searches"] > 0),
        ("question 2 called find_items_under(max_price=300)", price_tool_called),
    ]


def cost(model, input_tokens, output_tokens):
    if model not in PRICES:
        return None

    input_price, output_price = PRICES[model]
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000


def print_summary(all_results):
    print_section("COMPARISON (both questions per model)")
    header = (
        f"{'model':<14} {'searches':>8} {'functions':>9} {'input':>7} {'output':>7} "
        f"{'reasoning':>9} {'time':>7} {'cost':>9}"
    )
    print(header)
    print("-" * len(header))

    # The per-question counts the comparison table adds up for each model.
    summed_keys = ("searches", "input", "output", "reasoning", "seconds")
    for model, results in all_results.items():
        totals = {key: sum(result[key] for result in results) for key in summed_keys}
        functions = sum(len(result["functions"]) for result in results)
        price = cost(model, totals["input"], totals["output"])
        price_text = f"${price:.4f}" if price is not None else "no price"

        print(
            f"{model:<14} {totals['searches']:>8} {functions:>9} {totals['input']:>7} "
            f"{totals['output']:>7} {totals['reasoning']:>9} "
            f"{totals['seconds']:>6.1f}s {price_text:>9}"
        )

    print("Prices: list prices per 1M tokens (see PRICES), Global deployment in East US 2, checked 2026-10-23.")


def model_list(value):
    """--models value: comma-separated names, blanks dropped."""
    return [model.strip() for model in value.split(",") if model.strip()]


def parse_args():
    parser = argparse.ArgumentParser(description="Foundry agent (new agents API) with Azure AI Search and a price tool")
    parser.add_argument(
        "--models",
        type=model_list,
        default=os.getenv("MODEL_DEPLOYMENT_NAME") or "gpt-4o-mini",
        help="comma-separated model deployment names; each gets its own agent version and the same questions",
    )

    return parser.parse_args()


def load_settings(models):
    project_endpoint = get_project_endpoint()
    print(f"Project endpoint: {project_endpoint}")
    print(f"Models: {', '.join(models)}")
    print("Disclaimer: This program is a technical demonstration and does not provide professional medical advice.")

    return project_endpoint


def make_search_tool(connection):
    """The Azure AI Search tool on the index, reached through the project's Azure AI
    Search connection.

    - The new agents API wraps the index settings in two layers (tool, tool resource);
      the classic API in 5-agents-aisearch.py takes the same four settings directly.
    """
    index_resource = AISearchIndexResource(
        project_connection_id=connection.id,
        index_name=INDEX_NAME,
        query_type=AzureAISearchQueryType.SIMPLE,
        top_k=5,  # results the tool passes to the model per search
    )
    tool_resource = AzureAISearchToolResource(indexes=[index_resource])

    return AzureAISearchTool(azure_ai_search=tool_resource)


def run_models(project_client, openai_client, models, search_tool, find_items_under):
    """Step 2: run the questions on an agent version per model; return {model: stats per
    question}."""
    all_results = {}

    for model in models:
        print_section(f"STEP 2: AGENT ON {model}")

        # One model failing (for example a deployment that doesn't exist) shouldn't hide
        # the others' results.
        try:
            all_results[model] = run_model(project_client, openai_client, model, search_tool, find_items_under)
        except Exception as exc:
            print(f"Model {model} failed: {exc!r}")
            all_results[model] = []

    return all_results


def cleanup(index_client):
    try:
        print("\n>>> List the indexes in Azure AI Search, to see whether the fitness index is there to delete.")
        index_names = {index.name for index in index_client.list_indexes()}

        if INDEX_NAME in index_names:
            print("\n>>> Delete the fitness index from Azure AI Search.")
            index_client.delete_index(INDEX_NAME)
            print(f"Deleted index: {INDEX_NAME}")
    except Exception as exc:
        print(f"Could not delete index {INDEX_NAME}: {exc}")


def check_results(all_results, models):
    """Every model must have run and passed model_checks()."""
    print("Checks:")
    passed_all = len(all_results) == len(models)

    for model, results in all_results.items():
        for name, passed in model_checks(results):
            print(f"  {'PASS' if passed else 'FAIL'}  {model}: {name}")
            passed_all = passed_all and passed

    return passed_all


def main():
    load_env()
    args = parse_args()
    project_endpoint = load_settings(args.models)

    print_section("STEP 1: CREATE AND FILL THE AZURE AI SEARCH INDEX")
    index_client, search_client = create_search_clients()

    all_results = {}

    try:
        recreate_fitness_index(index_client)
        upload_fitness_documents(search_client)
        wait_for_documents(search_client)

        find_items_under = make_find_items_under(search_client)

        with (
            DefaultAzureCredential() as credential,
            AIProjectClient(
                endpoint=project_endpoint,
                credential=credential,
            ) as project_client,
            project_client.get_openai_client() as openai_client,
        ):
            connection = find_search_connection(project_client)
            search_tool = make_search_tool(connection)

            all_results = run_models(project_client, openai_client, args.models, search_tool, find_items_under)
    finally:
        print_section("CLEANUP")
        cleanup(index_client)

    print_summary(all_results)
    passed = check_results(all_results, args.models)

    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    http_log.enable(call_descriptions=CALL_DESCRIPTIONS)
    main()
