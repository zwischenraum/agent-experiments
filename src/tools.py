import re

import requests
from agents import function_tool
from bs4 import BeautifulSoup
from ddgs import DDGS
from pydantic import BaseModel, Field, TypeAdapter


class DuckDuckGoResult(BaseModel):
    """A DuckDuckGo search result."""

    title: str = Field(description="The title of the search result.")
    href: str = Field(description="The URL of the search result.")
    body: str = Field(description="The body of the search result.")


duckduckgo_ta = TypeAdapter(list[DuckDuckGoResult])


@function_tool
async def duckduckgo_search_tool(
    query: str, max_results: int | None = 1
) -> list[DuckDuckGoResult]:
    """Searches DuckDuckGo for the given query and returns the results.

    Args:
        query: The query to search for.
        max_results: The maximum number of results. If None, returns results
        only from the first response.

    Returns:
        A list of search results.
    """
    return duckduckgo_ta.validate_python(
        DDGS().text(query, max_results=max_results, backend="google")
    )


@function_tool
async def visit_website_tool(url: str) -> str:
    """Visits a website and returns the text content.

    Args:
        url: The URL of the website to visit.

    Returns:
        The text content of the website.
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,image/apng,*/*;q=0.8,application/signed-exchange;v=b3;q=0.7",
        "Accept-Language": "en-US,en;q=0.9",
        "Accept-Encoding": "gzip, deflate, br",
        "Connection": "keep-alive",
        "Upgrade-Insecure-Requests": "1",
        "Sec-Fetch-Dest": "document",
        "Sec-Fetch-Mode": "navigate",
        "Sec-Fetch-Site": "none",
        "Sec-Fetch-User": "?1",
        "Cache-Control": "max-age=0",
    }

    session = requests.Session()
    session.headers.update(headers)

    try:
        response = session.get(url, timeout=15, allow_redirects=True)
        response.raise_for_status()
    except requests.exceptions.HTTPError:
        if response.status_code == 403:
            fallback_headers = {
                "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
                "Accept": "*/*",
                "Accept-Language": "en-US,en;q=0.5",
                "Connection": "keep-alive",
            }
            response = requests.get(url, headers=fallback_headers, timeout=15)
            response.raise_for_status()
        else:
            raise

    soup = BeautifulSoup(response.text, "html.parser")

    for script in soup(["script", "style"]):
        script.decompose()

    # Extract all links
    links = []
    for link in soup.find_all("a", href=True):
        href = link["href"]
        text = link.get_text(strip=True)
        if text and href:
            links.append(f"[{text}]({href})")

    text = soup.get_text()
    cleaned_text = re.sub(r"\s+", " ", text).strip()

    # Add links section if any links were found
    if links:
        links_section = "\n\n--- LINKS FOUND ---\n" + "\n".join(links)
        return cleaned_text + links_section

    return cleaned_text


@function_tool
def get_arxiv_ids(url: str) -> list[str]:
    """Get the arxiv ids from a website."""
    response = requests.get(url)
    soup = BeautifulSoup(response.text, "html.parser")
    arxiv_links = []
    for link in soup.find_all("a", href=True):
        href = link.get("href")
        if href and re.match(r"^/papers/\d{4}\.\d{5}$", href):
            arxiv_links.append(f"https://arxiv.org/abs/{href.split('/')[-1]}")
    return set(arxiv_links)


@function_tool
def get_arxiv_abstract(arxiv_id: str) -> str:
    """Get the abstract of an arxiv paper.

    Args:
        arxiv_id: The arxiv id of the paper.

    Returns:
        The abstract of the paper.
    """
    response = requests.get(f"https://arxiv.org/abs/{arxiv_id}")
    soup = BeautifulSoup(response.text, "html.parser")
    abstract_element = soup.find("blockquote", class_="abstract mathjax")
    if abstract_element:
        return abstract_element.get_text(strip=True)
    return "Abstract not found"


tools = [duckduckgo_search_tool, visit_website_tool, get_arxiv_ids, get_arxiv_abstract]
