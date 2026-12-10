# 7. MCP over stdio and Streamable HTTP with a bearer token

- Status: accepted
- Date: 2026-12-05

## Decision outcome
Same tools on both transports. stdio for local clients (Cursor, Claude Desktop, Claude Code).
Streamable HTTP is mounted at `/mcp` only when `RISKDESK_MCP_TOKEN` is set; the SDK's
`TokenVerifier` checks it in constant time, and the SDK's transport security rejects unknown
Host headers (DNS-rebinding protection). All tools are annotated read-only.

### Consequences
- Good: fail-closed; remote access needs a secret; no write tools exist.
- Bad: one shared token, no per-client scopes. Next step: OAuth via the SDK's auth server
  support when there is more than one team.
