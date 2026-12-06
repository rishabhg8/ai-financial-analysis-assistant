"""Free, zero-API-key Finance MCP Server for live stock prices, returns, fundamentals, and ticker search.

Run over stdio (for Claude Desktop, Cursor, Antigravity, or Agno MCPTools):
    uv run python -m backend.mcp_server
"""

from mcp.server.mcpserver import MCPServer

from backend.services.market_data import compare_stocks, get_stock_snapshot, search_ticker

mcp = MCPServer(
    "finai-market-data",
    instructions="Free financial market data server providing live stock prices, 1M/3M/1Y returns, fundamentals, news, and NSE/global ticker resolution.",
)


@mcp.tool()
def stock_snapshot(ticker: str) -> str:
    """Get live price, 52W range, 1M/3M/1Y returns, valuation ratios, analyst target, and top 3 news for a ticker (e.g. TCS.NS, AAPL)."""
    return get_stock_snapshot(ticker)


@mcp.tool()
def stock_compare(tickers: list[str]) -> str:
    """Compare up to 6 stock tickers side-by-side in parallel (e.g. ['TCS.NS', 'INFY.NS', 'DIXON.NS'])."""
    return compare_stocks(tickers)


@mcp.tool()
def ticker_search(query: str) -> str:
    """Resolve a company name (e.g. 'Eternal', 'Reliance', 'Nvidia') into NSE/BSE/Global ticker symbols."""
    return search_ticker(query)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
