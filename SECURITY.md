# Security policy

## Reporting a vulnerability
Please use GitHub's **Report a vulnerability** (Security tab → Advisories) for this repository.
Do not open a public issue. You will get a reply within 7 days.

## Scope
In scope: prompt injection that changes answers or memos, bypassing reviewer approval, MCP or
API authentication bypass, XSS, secret exposure, cost-exhaustion bypasses of the rate limit or
budget. See `docs/threat-model.md` for the controls and their tests.

## Supported versions
Only the latest release receives fixes.
