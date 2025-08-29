from textwrap import dedent

import weave
from agents import Agent, Runner, set_trace_processors
from agents.extensions.models.litellm_model import LitellmModel
from weave.integrations.openai_agents.openai_agents import WeaveTracingProcessor

# from phoenix.otel import register
from src.prompts import system_prompt
from src.settings import settings
from src.tools import tools

# tracer_provider = register(
#     endpoint="http://fsi-phoenix.customer.pharia.com/v1/traces",
#     project_name="openai-agents-test",
#     auto_instrument=True,
# )

weave.init("openai-agents-test")
set_trace_processors([WeaveTracingProcessor()])

model = LitellmModel(
    model=settings.model,
    base_url=settings.openai_base_url,
    api_key=settings.openai_api_key,
)

search_agent = Agent(
    name="search_agent",
    model=model,
    instructions=system_prompt,
    tools=tools,
)


def main() -> None:
    input = dedent(
        """
        Visit the website https://huggingface.co/papers/week/2025-W34 and get the arxiv ids of the top 6 papers. \
        The arxiv identifiers are in links of the form `/papers/2508.12345` and are always four integers between 0 and 9 \
        followed by a dot . followed by another five integers between 0 and 9. Once you have the arxiv ids, get the abstract \
        of the paper using the `get_arxiv_abstract` tool.

        I'm an AI researcher, so I'm interested in the details. I want to understand what's new, what is the particular innovation \
        of each paper, and what is the main idea. I'm also interested in the applications of the papers.

        Return the summary in markdown format in the following format:
        # Title
        ## Abstract
        ## Main Idea
        ## Innovation
    """
    )

    result = Runner.run_sync(
        starting_agent=search_agent,
        input=input,
    )

    print(result.final_output)


if __name__ == "__main__":
    main()
