-- Broad searches (no filters, long conversational queries) can take 1-3 s on the free tier when the cache is cold,
-- right at the anon role's default 3 s statement timeout. This project only serves read-only demo traffic, so the
-- public role gets the same 8 s ceiling as the authenticator.
alter role anon set statement_timeout = '8s';
notify pgrst, 'reload config';
