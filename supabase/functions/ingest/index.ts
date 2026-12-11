// Ingest endpoint for the scheduled loader. No shared secret: the caller must present a GitHub Actions OIDC
// token minted for this repository's main branch, verified against GitHub's public keys.
import { createClient } from "npm:@supabase/supabase-js@2";
import { createRemoteJWKSet, jwtVerify } from "npm:jose@5";

const ISSUER = "https://token.actions.githubusercontent.com";
const AUDIENCE = "ba-property-radar-ingest";
const REPOSITORY = "franciscorzamarripa-svg/ba-property-radar";
const JWKS = createRemoteJWKSet(new URL(`${ISSUER}/.well-known/jwks`));
const MAX_ROWS = 500;
const PRUNE_MARGIN_MS = 10 * 60 * 1000; // tolerate clock skew between the runner and the database

const json = (body: unknown, status = 200) =>
  new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });

Deno.serve(async (req: Request) => {
  if (req.method !== "POST") return json({ error: "method not allowed" }, 405);

  const token = (req.headers.get("authorization") ?? "").replace(/^Bearer\s+/i, "");
  try {
    const { payload } = await jwtVerify(token, JWKS, { issuer: ISSUER, audience: AUDIENCE });
    if (payload.repository !== REPOSITORY || payload.ref !== "refs/heads/main") {
      return json({ error: "token not issued for this repository's main branch" }, 403);
    }
  } catch (_e) {
    return json({ error: "invalid or missing GitHub OIDC token" }, 401);
  }

  let body: { rows?: Record<string, unknown>[]; prune_source?: string; run_started_at?: string };
  try {
    body = await req.json();
  } catch (_e) {
    return json({ error: "invalid JSON" }, 400);
  }
  const rows = body.rows ?? [];
  if (!Array.isArray(rows) || rows.length > MAX_ROWS) return json({ error: `rows must be an array of <= ${MAX_ROWS}` }, 400);

  const db = createClient(Deno.env.get("SUPABASE_URL")!, Deno.env.get("SUPABASE_SERVICE_ROLE_KEY")!, {
    auth: { persistSession: false },
  });

  const now = new Date().toISOString();
  if (rows.length) {
    const { error } = await db.from("listings").upsert(rows.map((r) => ({ ...r, loaded_at: now })), { onConflict: "id" });
    if (error) return json({ error: error.message }, 500);
  }

  let pruned = 0;
  if (body.prune_source && body.run_started_at) {
    const cutoff = new Date(Date.parse(body.run_started_at) - PRUNE_MARGIN_MS).toISOString();
    const { count, error } = await db.from("listings").delete({ count: "exact" })
      .eq("source", body.prune_source).lt("loaded_at", cutoff);
    if (error) return json({ error: error.message }, 500);
    pruned = count ?? 0;
  }
  return json({ upserted: rows.length, pruned });
});
