# 9. Deploy the Docker image to a Render free web service

- Status: accepted
- Date: 2026-12-21

## Context and problem statement
Hosting on Hugging Face Spaces was not available at no cost for this account.

## Decision outcome
Render free web service built from the same Dockerfile (Render injects PORT; health check
/healthz). Auto-deploy is off; the release workflow calls the Render deploy hook after the
GHCR image is built, then waits for /healthz.

### Consequences
- Good: free, no credit card, same image and health check as local Docker.
- Bad: the free instance spins down after 15 minutes idle (about a minute to wake) and the
  filesystem is ephemeral, so approved memo runs are lost on restart.