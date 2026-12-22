# SPDX-License-Identifier: AGPL-3.0-only
"""The discovery documents of a stand-in MCP server.

fastmcp 4.2.11 and newer look these up again before refreshing a token loaded from storage, and
refresh only at the server that issued it. Earlier versions never ask.
"""

from mcp.client.auth import oauth2

from core.inference import mcp_client

http = getattr(oauth2, "httpx2", None) or oauth2.httpx


def serve_discovery(monkeypatch, *, issuer: str, token_endpoint: str) -> None:
    """Every provider built from now on finds ``issuer`` behind https://mcp.example.com/mcp."""

    def answer(request):
        path = request.url.path
        if path.startswith("/.well-known/oauth-protected-resource"):
            body = {
                "resource": "https://mcp.example.com/mcp",
                "authorization_servers": [issuer],
            }
        elif path.startswith(
            ("/.well-known/oauth-authorization-server", "/.well-known/openid-configuration")
        ):
            body = {
                "issuer": issuer,
                "authorization_endpoint": issuer + "/authorize",
                "token_endpoint": token_endpoint,
                "response_types_supported": ["code"],
            }
        else:
            return http.Response(404, request = request)
        return http.Response(200, json = body, request = request)

    build = mcp_client._oauth

    def with_discovery(*args, **kwargs):
        auth = build(*args, **kwargs)
        auth.httpx_client_factory = lambda **_: http.AsyncClient(
            transport = http.MockTransport(answer)
        )
        return auth

    monkeypatch.setattr(mcp_client, "_oauth", with_discovery)
