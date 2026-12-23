ALTER TABLE "LiteLLM_BytePlusVideoTask"
    ADD COLUMN "key_hash" TEXT,
    ADD COLUMN "provider_model" TEXT,
    ADD COLUMN "poll_at" TIMESTAMPTZ(6),
    ADD COLUMN "poll_attempts" INTEGER NOT NULL DEFAULT 0,
    ADD COLUMN "poll_status" TEXT;

-- Only new submissions opt into background reconciliation.
CREATE INDEX "LiteLLM_BytePlusVideoTask_poll_at_idx" ON "LiteLLM_BytePlusVideoTask" ("poll_at");
