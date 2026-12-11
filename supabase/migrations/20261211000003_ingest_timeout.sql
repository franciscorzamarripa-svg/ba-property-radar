-- Batch upserts from the ingest edge function update the HNSW and full-text indexes and can take longer than
-- the API's default 8 s. Only the service role (used server-side by the edge function) gets a longer limit.
alter role service_role set statement_timeout = '120s';
notify pgrst, 'reload config';
