CREATE TABLE "LiteLLM_BytePlusVideoTask" (
    "task_id" TEXT NOT NULL PRIMARY KEY,
    "owner_id" TEXT,
    "model" TEXT NOT NULL,
    "has_video_input" BOOLEAN NOT NULL,
    "resolution" TEXT,
    "created_at" TIMESTAMPTZ(6) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "claimed_at" TIMESTAMPTZ(6),
    "settled_usage" JSONB,
    "debit" JSONB,
    "retry_at" TIMESTAMPTZ(6),
    "attempts" INTEGER NOT NULL DEFAULT 0,
    "wallet_status" INTEGER
);

CREATE INDEX "LiteLLM_BytePlusVideoTask_retry_at_idx" ON "LiteLLM_BytePlusVideoTask" ("retry_at");
CREATE INDEX "LiteLLM_BytePlusVideoTask_created_at_idx" ON "LiteLLM_BytePlusVideoTask" ("created_at");
