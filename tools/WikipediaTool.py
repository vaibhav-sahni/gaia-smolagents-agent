import wikipedia as wiki
from markdownify import markdownify as to_markdown
from smolagents import Tool


class WikiTitleFinder(Tool):
    name = "wiki_titles"
    description = "Search English Wikipedia and return matching page titles."
    inputs = {"query": {"type": "string", "description": "Search query."}}
    output_type = "string"

    def forward(self, query: str) -> str:
        results = wiki.search(query)
        return ", ".join(results) if results else "No results."


class WikiContentFetcher(Tool):
    name = "wiki_page"
    description = (
        "Fetch the full content of an English Wikipedia page (tables included) as markdown. "
        "Use an exact title from wiki_titles."
    )
    inputs = {"page_title": {"type": "string", "description": "Exact Wikipedia page title."}}
    output_type = "string"

    def forward(self, page_title: str) -> str:
        try:
            page = wiki.page(page_title, auto_suggest=False)
            text = to_markdown(page.html())
            return text[:60000]
        except wiki.exceptions.DisambiguationError as e:
            return f"Disambiguation page. Options: {', '.join(e.options[:20])}"
        except wiki.exceptions.PageError:
            return f"'{page_title}' not found."
