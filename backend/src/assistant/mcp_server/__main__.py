"""`python -m assistant.mcp_server`: serve the tools over stdio."""

from assistant.mcp_server.server import mcp

if __name__ == "__main__":
    mcp.run(show_banner=False)
