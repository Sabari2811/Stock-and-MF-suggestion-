# INDstocks / INDmoney market-data setup

Never put a token in GitHub, source files, screenshots or chat. The app reads
`INDSTOCKS_TOKEN` from your environment or from a local `.env` file, which is
git-ignored.

1. Revoke any token that was ever pasted into a chat, and generate a new one.
2. `copy .env.example .env` and set `INDSTOCKS_TOKEN=<new token>` in `.env`.
   Or, for one PowerShell session only: `$env:INDSTOCKS_TOKEN = "<new token>"`.
3. `streamlit run streamlit_app.py`

If the token is wrong or expired, the dashboard shows "INDstocks rejected the
token" instead of empty tables. Generate a new one and restart.

The token goes in the `Authorization` header. Endpoints used (all read-only):
`/market/instruments`, `/market/quotes/full`, `/market/historical/{interval}`.
Index codes use the `NIDX_` (NSE) and `BIDX_` (BSE) prefixes.
