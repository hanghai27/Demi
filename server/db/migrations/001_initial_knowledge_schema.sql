-- Demi generic knowledge schema, PostgreSQL 15+
-- Apply through a versioned migration runner. Do not expose database credentials
-- or direct database access to the browser.

BEGIN;

CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TYPE knowledge_entry_kind AS ENUM ('faq', 'fact', 'guide', 'dialogue');
CREATE TYPE knowledge_entry_status AS ENUM (
  'draft',
  'pending_review',
  'published',
  'rejected',
  'archived'
);
CREATE TYPE knowledge_trust_level AS ENUM (
  'user_provided',
  'curated',
  'source_verified'
);

CREATE TABLE knowledge_categories (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  parent_id uuid REFERENCES knowledge_categories(id) ON DELETE RESTRICT,
  slug text NOT NULL UNIQUE,
  name text NOT NULL CHECK (length(btrim(name)) BETWEEN 1 AND 160),
  description text NOT NULL DEFAULT '',
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now(),
  CHECK (parent_id IS NULL OR parent_id <> id)
);

CREATE INDEX knowledge_categories_parent_idx
  ON knowledge_categories(parent_id);

CREATE TABLE knowledge_sources (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  source_type text NOT NULL CHECK (
    source_type IN ('official', 'book', 'article', 'documentation', 'user_submission', 'other')
  ),
  title text NOT NULL CHECK (length(btrim(title)) BETWEEN 1 AND 500),
  url text,
  publisher text,
  published_at date,
  retrieved_at timestamptz,
  license text,
  checksum text,
  metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
  created_at timestamptz NOT NULL DEFAULT now(),
  CHECK (url IS NULL OR url ~* '^https?://')
);

CREATE TABLE knowledge_entries (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  kind knowledge_entry_kind NOT NULL,
  locale varchar(35) NOT NULL DEFAULT 'vi',
  category_id uuid REFERENCES knowledge_categories(id) ON DELETE RESTRICT,
  title text NOT NULL CHECK (length(btrim(title)) BETWEEN 1 AND 500),
  question text,
  answer text,
  content text,
  normalized_question text,
  aliases text[] NOT NULL DEFAULT ARRAY[]::text[],
  tags text[] NOT NULL DEFAULT ARRAY[]::text[],
  status knowledge_entry_status NOT NULL DEFAULT 'draft',
  trust_level knowledge_trust_level NOT NULL DEFAULT 'user_provided',
  revision integer NOT NULL DEFAULT 1 CHECK (revision > 0),
  search_document tsvector GENERATED ALWAYS AS (
    setweight(to_tsvector('simple', coalesce(title, '')), 'A') ||
    setweight(to_tsvector('simple', coalesce(question, '')), 'A') ||
    setweight(to_tsvector('simple', coalesce(array_to_string(aliases, ' '), '')), 'B') ||
    setweight(to_tsvector('simple', coalesce(answer, '')), 'C') ||
    setweight(to_tsvector('simple', coalesce(content, '')), 'C') ||
    setweight(to_tsvector('simple', coalesce(array_to_string(tags, ' '), '')), 'D')
  ) STORED,
  created_by text,
  updated_by text,
  created_at timestamptz NOT NULL DEFAULT now(),
  updated_at timestamptz NOT NULL DEFAULT now(),
  CHECK (
    (kind IN ('faq', 'dialogue') AND question IS NOT NULL AND length(btrim(question)) > 0
      AND answer IS NOT NULL AND length(btrim(answer)) > 0)
    OR
    (kind IN ('fact', 'guide') AND content IS NOT NULL AND length(btrim(content)) > 0)
  ),
  CHECK (question IS NULL OR length(question) <= 2000),
  CHECK (answer IS NULL OR length(answer) <= 50000),
  CHECK (content IS NULL OR length(content) <= 100000),
  CHECK (cardinality(aliases) <= 100),
  CHECK (cardinality(tags) <= 100)
);

-- Exact lookup. Not UNIQUE: conflicting duplicates must be detected and reviewed,
-- not silently rejected or selected by row order.
CREATE INDEX knowledge_entries_exact_question_idx
  ON knowledge_entries(locale, normalized_question)
  WHERE status = 'published' AND normalized_question IS NOT NULL;

CREATE INDEX knowledge_entries_search_document_idx
  ON knowledge_entries USING gin(search_document);

CREATE INDEX knowledge_entries_question_trgm_idx
  ON knowledge_entries USING gin(normalized_question gin_trgm_ops)
  WHERE status = 'published' AND normalized_question IS NOT NULL;

CREATE INDEX knowledge_entries_aliases_idx
  ON knowledge_entries USING gin(aliases);

CREATE INDEX knowledge_entries_tags_idx
  ON knowledge_entries USING gin(tags);

CREATE INDEX knowledge_entries_filter_idx
  ON knowledge_entries(status, locale, category_id, updated_at DESC);

CREATE TABLE knowledge_entry_sources (
  entry_id uuid NOT NULL REFERENCES knowledge_entries(id) ON DELETE CASCADE,
  source_id uuid NOT NULL REFERENCES knowledge_sources(id) ON DELETE RESTRICT,
  locator text,
  note text,
  PRIMARY KEY (entry_id, source_id)
);

CREATE INDEX knowledge_entry_sources_source_idx
  ON knowledge_entry_sources(source_id, entry_id);

CREATE TABLE knowledge_entry_revisions (
  id bigserial PRIMARY KEY,
  entry_id uuid NOT NULL REFERENCES knowledge_entries(id) ON DELETE CASCADE,
  revision integer NOT NULL CHECK (revision > 0),
  snapshot jsonb NOT NULL,
  changed_by text,
  change_reason text,
  created_at timestamptz NOT NULL DEFAULT now(),
  UNIQUE (entry_id, revision)
);

CREATE INDEX knowledge_entry_revisions_entry_created_idx
  ON knowledge_entry_revisions(entry_id, created_at DESC);

COMMIT;
