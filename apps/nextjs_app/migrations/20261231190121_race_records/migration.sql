-- Reset races once. The old histories cannot prove which clicks were legal
-- or which Collide side moved first when two timestamps match. Keep players
-- and all dictionary data. Every new race starts with a recorded position.
TRUNCATE TABLE "game_player_link", "games";
--> statement-breakpoint
ALTER TYPE "game_mode" RENAME VALUE 'normal' TO 'regular';
--> statement-breakpoint
CREATE TABLE "challenge_evaluations" (
	"id" uuid PRIMARY KEY DEFAULT gen_random_uuid(),
	"definition" jsonb NOT NULL,
	"expected_graph_id" text NOT NULL,
	"graph_id" text,
	"status" text DEFAULT 'pending' NOT NULL,
	"distance" integer,
	"stop_reason" text,
	"attempts" integer DEFAULT 0 NOT NULL,
	"next_attempt_at" timestamp with time zone DEFAULT now() NOT NULL,
	"lease_until" timestamp with time zone,
	"created_at" timestamp with time zone DEFAULT now() NOT NULL,
	"evaluated_at" timestamp with time zone,
	CONSTRAINT "evaluation_challenge_unique" UNIQUE("expected_graph_id","definition"),
	CONSTRAINT "evaluation_distance_nonnegative" CHECK ("distance" IS NULL OR "distance" >= 0),
	CONSTRAINT "evaluation_status_valid" CHECK ("status" IN ('pending', 'exact', 'route_found', 'unreachable', 'incomplete', 'offline'))
);
--> statement-breakpoint
CREATE TABLE "race_positions" (
	"game_id" uuid,
	"player_id" uuid,
	"start_index" integer NOT NULL,
	"target_index" integer NOT NULL,
	"move_number" integer GENERATED ALWAYS AS (start_index + target_index) STORED,
	"evaluation_id" uuid,
	CONSTRAINT "race_positions_pkey" PRIMARY KEY("game_id","player_id","move_number"),
	CONSTRAINT "position_indices_nonnegative" CHECK ("start_index" >= 0 AND "target_index" >= 0)
);
--> statement-breakpoint
ALTER TABLE "game_player_link" ADD COLUMN "dictionary_unchanged" boolean DEFAULT true NOT NULL;--> statement-breakpoint
ALTER TABLE "game_player_link" ADD COLUMN "deleted_at" timestamp with time zone;--> statement-breakpoint
ALTER TABLE "game_player_link" ADD COLUMN "deletion_token" uuid;--> statement-breakpoint
ALTER TABLE "games" ADD COLUMN "evaluation_id" uuid NOT NULL;--> statement-breakpoint
CREATE INDEX "evaluation_jobs_index" ON "challenge_evaluations" ("next_attempt_at") WHERE "status" NOT IN ('exact', 'unreachable');--> statement-breakpoint
CREATE INDEX "player_history_index" ON "game_player_link" ("player_id","game_id");--> statement-breakpoint
CREATE INDEX "game_evaluation_index" ON "games" ("evaluation_id");--> statement-breakpoint
CREATE INDEX "unassigned_race_positions_index" ON "race_positions" ("game_id","player_id") WHERE "evaluation_id" IS NULL;--> statement-breakpoint
ALTER TABLE "games" ADD CONSTRAINT "games_evaluation_id_challenge_evaluations_id_fkey" FOREIGN KEY ("evaluation_id") REFERENCES "challenge_evaluations"("id");--> statement-breakpoint
ALTER TABLE "race_positions" ADD CONSTRAINT "race_positions_evaluation_id_challenge_evaluations_id_fkey" FOREIGN KEY ("evaluation_id") REFERENCES "challenge_evaluations"("id");--> statement-breakpoint
ALTER TABLE "race_positions" ADD CONSTRAINT "race_positions_kiac359AWCjC_fkey" FOREIGN KEY ("game_id","player_id") REFERENCES "game_player_link"("game_id","player_id");