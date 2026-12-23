# Seedance 2.0 Mini

The development model list in `dev_config.yaml` uses the same `BYTEPLUS_API_KEY` variable as
Seedance 2.0 Fast. The [database registration payload](seedance-2-0-mini.json) references the
existing `Byteplus_video` credential by name. The gateway does not automatically apply this file.

## Release checks

The ledger applies to all gateway BytePlus video models. Each replica needs
`WALLET_BASE_URL`, `WALLET_SERVICE_TOKEN`, a positive `KWH_MARKUP` and the migrated writer.
Check that user keys carry a wallet-backed `user_id`. An end-user label supplied on a request
cannot change the payer. Shared service integrations that previously relied on that label
need a wallet-backed user key for video generation

1. Apply the [ledger migration](../../litellm-proxy-extras/litellm_proxy_extras/migrations/20261221000000_byteplus_video_billing/migration.sql)
   followed by the [reconciliation migration](../../litellm-proxy-extras/litellm_proxy_extras/migrations/20261221010000_byteplus_video_reconciliation/migration.sql)
   before serving traffic with the new gateway. All replicas must use the same database writer,
   wallet, markup and packaged price map (`LITELLM_LOCAL_MODEL_COST_MAP=True`). Finish in-flight
   BytePlus jobs on the old workers, then switch creates and polls together. Avoid mixing old and
   new workers. Historical tasks without a ledger record remain readable and are never charged
   retroactively. Pending tasks from old workers have no recoverable input flag.
2. Check for a duplicate public alias and verify the named credential exists. After release
   approval, register the payload once through the administrator's `POST /model/new` endpoint
   on a database-backed gateway. Do not add a fixed price override or expose the credential.
3. The database payload starts without access groups. Stage it behind a traffic gate since
   wildcard keys can still address ungrouped deployments. Check the administrator-only
   `/model/info?healthy_only=false&xct_preflight=true` inventory against the live router.
   The wallet checks the shared markup, four price tiers, named credential and ledger readiness.
   This check does not prove the upstream credential can generate. After explicit approval,
   publish the route via the wallet publication command and verify the public group.
   Check `/v1/models` with a user key that follows the public group. Keys with explicit
   historical allowlists need the separate group migration.
4. Make the Studio selection available after the route and prices have been verified.
   To withdraw it, hide the selection and let pending jobs finish before removing this
   deployment. Keep the shared BytePlus credential.

## Billing

[ModelArk online rates](https://docs.byteplus.com/en/docs/ModelArk/model-pricing?redirect=1)
are USD 3.50 per million completion tokens without video input and USD 2.10 with video
input, for both 480p and 720p. The seconds fallback assumes a 16:9 output at 24 fps for
non-reference jobs. Reference jobs need a positive completion token count. A poll missing
that count remains in progress until another poll supplies it. The content route returns
409 while waiting. Wallet conversion stays in `xcity_wallet`

An Ark endpoint ID must map to one priced video alias in the router. The submission retains
both names for reconciliation. Missing or ambiguous prices stop the request before generation.
A subsequent routing change cannot select a different rate for that task.

## Durable settlement

After submission the gateway records the Ark task ID, authenticated owner, virtual key hash
when available, model, resolution and reference flag. It stores no bearer tokens, prompts or
media URLs. Only new submissions are scheduled for reconciliation. The schema migration
leaves historical tasks untouched. Downloads that complete first record usage in the same
transaction as the wallet outbox because the download callback receives only bytes.

Every gateway replica checks for due work every five seconds. The first status check is due
60 seconds after submission. A worker leases up to eight tasks for 60 seconds using
`FOR UPDATE SKIP LOCKED`, then releases the transaction before making any HTTP requests.
It only reads task status. The existing deployments share the server-side `Byteplus_video`
credential. Development uses `BYTEPLUS_API_KEY` when the named credential is absent.
Keep this account and its HTTPS endpoint consistent across all replicas and routes

Running jobs, temporary failures and incomplete reference usage retry after 30 seconds,
doubling up to 15 minutes. Failed, cancelled and expired generations stop without a debit.
When an unresolved task reaches seven days the worker stops after its final check and
retains the record for review. Inspect `poll_status`, `poll_attempts` and `poll_at`.
Investigate rows with no `claimed_at` and no `poll_at` unless the status is a terminal failure.
Check credentials for `configuration_error`, `http_401` or `http_403`

The owner can read `settled_usage` on subsequent polls, including after a restart. This field
records the upstream cost calculation. Check `wallet_status` for the wallet result. Browser
polls, downloads and the background worker compete for one conditional update that also
queues a debit. A stale worker cannot claim after another worker takes its lease.
When the worker wins it writes user and key spend and the spend log in that same transaction,
respecting `disable_spend_updates` and `disable_spend_logs`. Later polls emit empty billable
usage. Wallet delivery uses a stable request ID per Ark task, and the regular callback skips it

Each worker checks for pending debits every five seconds. An atomic lease with `SKIP LOCKED`
keeps delivery outside database transactions. Retries use the same payload and ID even when
the previous worker stopped after the wallet committed. Retries start at 30 seconds and
back off to 64 minutes. HTTP 200 (including duplicate receipts) and 402 are terminal. Check
`wallet_status`, `retry_at` and `attempts` on `LiteLLM_BytePlusVideoTask` for outstanding work.
Settled and confirmed failed records expire after 14 days. Pending debits and unresolved
generations are retained

The standalone SDK retains local deduplication. The gateway requires the database writer for
BytePlus submissions and successful status checks. A missing writer never enables local billing.

Run offline checks with
`LITELLM_LOCAL_MODEL_COST_MAP=True .venv/bin/python -m pytest -q tests/test_litellm/llms/byteplus/test_seedance_mini.py tests/test_litellm/proxy/video_endpoints/test_byteplus_billing.py`.
Set `BYTEPLUS_TEST_DSN` to an isolated PostgreSQL instance at `127.0.0.1` for the additional
concurrency, migration, unattended generation and lost-receipt tests. Each uses a temporary schema
