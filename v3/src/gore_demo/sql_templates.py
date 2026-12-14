"""Parameterized BigQuery SQL builders for Stages 1-5 (zero untrusted interpolation)."""

from __future__ import annotations

import re
from typing import Any

from google.cloud import bigquery

from gore_demo.config import DemoConfig
from gore_demo.models import SearchBrief, TechnicalElement


def _escape_re2_term(term: str) -> str:
    """Escape a validated term for RE2 and allow prefix stem matching on single words."""
    escaped = re.escape(term.strip().lower())
    if " " not in term.strip() and len(term.strip()) >= 4:
        return rf"\b{escaped}[a-z0-9]*"
    return rf"\b{escaped}\b"


def build_element_regexes(elements: list[TechnicalElement]) -> tuple[list[int], list[str], list[str], list[str]]:
    """Build safe RE2 keyword, proximity, and embedding prompt arrays per element."""
    elem_ids: list[int] = []
    kw_regexes: list[str] = []
    prox_regexes: list[str] = []
    embed_texts: list[str] = []

    for el in elements:
        elem_ids.append(el.id)
        terms = list(dict.fromkeys([*el.distinctive_keywords, *el.synonyms]))
        kw_pattern = "(?i)(?:" + "|".join(_escape_re2_term(t) for t in terms) + ")"
        kw_regexes.append(kw_pattern)

        if el.proximity_pairs:
            pair_parts: list[str] = []
            for left, right in el.proximity_pairs:
                l_esc = re.escape(left.strip().lower())
                r_esc = re.escape(right.strip().lower())
                pair_parts.append(
                    rf"(?:\b{l_esc}[a-z0-9]*\W+(?:\w+\W+){{0,8}}?\b{r_esc}[a-z0-9]*)"
                    rf"|(?:\b{r_esc}[a-z0-9]*\W+(?:\w+\W+){{0,8}}?\b{l_esc}[a-z0-9]*)"
                )
            prox_regexes.append("(?i)(?:" + "|".join(pair_parts) + ")")
        else:
            prox_regexes.append(r"a^")  # RE2-valid pattern that never matches

        embed_texts.append(
            f"Technical Element {el.id}: {el.name}. {el.description} "
            f"Keywords: {', '.join(terms)}."
        )
    return elem_ids, kw_regexes, prox_regexes, embed_texts


def build_stage1_query(
    brief: SearchBrief,
    config: DemoConfig,
    dest_table: str | None = None,
) -> tuple[str, list[Any]]:
    """Build Stage 1 multi-route recall + US-first family deduplication query."""
    sp = brief.search_parameters
    top_k_lit = int(sp.embedding_seed_top_k)
    if not (50 <= top_k_lit <= 10000):
        raise ValueError("embedding_seed_top_k out of bounds")

    core = config.fq_table(config.core_table)
    research = config.fq_table(config.research_table)
    emb_v1 = config.fq_table(config.embeddings_v1_table)

    has_seeds = bool(brief.seed_patents)
    has_cpcs = bool(sp.cpc_prefixes)
    has_assignees = bool(sp.assignees)
    use_keyword_route = (not has_cpcs) and (bool(sp.broad_keywords) or bool(brief.technical_elements))

    _, elem_kw_regexes, _, _ = build_element_regexes(brief.technical_elements)
    broad_terms = list(sp.broad_keywords)
    if not broad_terms:
        broad_terms = [
            kw for el in brief.technical_elements for kw in el.distinctive_keywords
        ][:20]
    broad_regex = "(?i)(?:" + "|".join(_escape_re2_term(t) for t in broad_terms) + ")"
    all_elem_terms = list(
        dict.fromkeys(
            t
            for el in brief.technical_elements
            for t in (*el.distinctive_keywords, *el.synonyms)
        )
    )
    any_elem_regex = (
        "(?i)(?:" + "|".join(_escape_re2_term(t) for t in all_elem_terms) + ")"
        if all_elem_terms
        else r"a^"
    )
    prefix_clause = f"CREATE OR REPLACE TABLE {dest_table} AS\n" if dest_table else ""

    ctes: list[str] = []
    union_branches: list[str] = []

    if has_seeds:
        ctes.append(
            """seed_list AS (
  SELECT pub AS publication_number FROM UNNEST(@seed_patents) AS pub
)"""
        )
        ctes.append(
            """route_seed AS (
  SELECT publication_number, 'seed' AS route, 10.0 AS v1_score, 0 AS kw_elem_hits
  FROM seed_list
)"""
        )
        union_branches.append("SELECT * FROM route_seed")

    if has_cpcs:
        ctes.append(
            f"""route_cpc AS (
  SELECT DISTINCT
    r.publication_number,
    'cpc' AS route,
    CAST(NULL AS FLOAT64) AS v1_score,
    0 AS kw_elem_hits
  FROM {research} AS r
  INNER JOIN {core} AS c
    ON r.publication_number = c.publication_number
  WHERE c.pub_year BETWEEN @min_pub_year AND @max_pub_year
    AND EXISTS (
      SELECT 1
      FROM UNNEST(r.cpc_low) AS cpc_code
      CROSS JOIN UNNEST(@cpc_prefixes) AS pref
      WHERE STARTS_WITH(cpc_code, pref)
    )
)"""
        )
        union_branches.append("SELECT * FROM route_cpc")

    if has_assignees:
        ctes.append(
            f"""route_assignee AS (
  SELECT DISTINCT
    c.publication_number,
    'assignee' AS route,
    CAST(NULL AS FLOAT64) AS v1_score,
    0 AS kw_elem_hits
  FROM {core} AS c
  INNER JOIN {research} AS r
    ON c.publication_number = r.publication_number
  WHERE c.pub_year BETWEEN @min_pub_year AND @max_pub_year
    AND EXISTS (
      SELECT 1
      FROM UNNEST(c.assignees) AS a
      CROSS JOIN UNNEST(@assignees) AS target_a
      WHERE STRPOS(UPPER(a), UPPER(target_a)) > 0
    )
    AND REGEXP_CONTAINS(
      CONCAT(IFNULL(c.en_title, ''), ' ', IFNULL(r.title, ''), ' ', IFNULL(c.en_abstract, ''), ' ', IFNULL(r.abstract, '')),
      @broad_regex
    )
)"""
        )
        union_branches.append("SELECT * FROM route_assignee")

    if has_seeds:
        ctes.append(
            f"""route_citations AS (
  SELECT DISTINCT pub AS publication_number, 'citation' AS route, CAST(NULL AS FLOAT64) AS v1_score, 0 AS kw_elem_hits
  FROM (
    SELECT cited AS pub
    FROM {core} AS c, UNNEST(c.cited_pubs) AS cited
    WHERE @include_backward_citations AND c.publication_number IN (SELECT publication_number FROM seed_list)
    UNION ALL
    SELECT citing AS pub
    FROM {research} AS r, UNNEST(r.cited_by_pubs) AS citing
    WHERE @include_forward_citations AND r.publication_number IN (SELECT publication_number FROM seed_list)
  )
)"""
        )
        ctes.append(
            f"""route_similar_precomputed AS (
  SELECT DISTINCT sim AS publication_number, 'similar_v1' AS route, 0.5 AS v1_score, 0 AS kw_elem_hits
  FROM {research} AS r, UNNEST(r.similar_pubs) AS sim
  WHERE r.publication_number IN (SELECT publication_number FROM seed_list)
)"""
        )
        ctes.append(
            f"""route_embedding_v1 AS (
  SELECT
    base.publication_number,
    'embedding_v1_seed' AS route,
    MAX(-distance) AS v1_score,
    0 AS kw_elem_hits
  FROM VECTOR_SEARCH(
    TABLE {emb_v1},
    'embedding_v1',
    (
      SELECT embedding_v1
      FROM {emb_v1}
      WHERE publication_number IN (SELECT publication_number FROM seed_list)
    ),
    top_k => {top_k_lit},
    distance_type => 'DOT_PRODUCT'
  )
  GROUP BY base.publication_number
)"""
        )
        union_branches.extend([
            "SELECT * FROM route_citations",
            "SELECT * FROM route_similar_precomputed",
            "SELECT * FROM route_embedding_v1",
        ])

    if use_keyword_route:
        ctes.append(
            f"""route_keyword AS (
  SELECT
    c.publication_number,
    'keyword_text' AS route,
    CAST(NULL AS FLOAT64) AS v1_score,
    (
      SELECT COUNTIF(REGEXP_CONTAINS(c.txt, re))
      FROM UNNEST(@elem_kw_regexes) AS re
    ) + IF(REGEXP_CONTAINS(c.txt, @broad_regex), 1, 0) AS kw_elem_hits
  FROM (
    SELECT
      c.publication_number,
      CONCAT(
        IFNULL(c.en_title, ''), ' ',
        IFNULL(r.title, ''), ' ',
        IFNULL(c.en_abstract, ''), ' ',
        IFNULL(r.abstract, '')
      ) AS txt
    FROM {core} AS c
    LEFT JOIN {research} AS r
      ON c.publication_number = r.publication_number
    WHERE c.pub_year BETWEEN @min_pub_year AND @max_pub_year
  ) AS c
  WHERE REGEXP_CONTAINS(c.txt, @broad_regex)
     OR REGEXP_CONTAINS(c.txt, @any_elem_regex)
)"""
        )
        union_branches.append("SELECT * FROM route_keyword")

    all_hits_sql = "\n  UNION ALL ".join(union_branches)
    ctes_sql = ",\n".join(ctes)

    sql = f"""{prefix_clause}WITH
{ctes_sql},
all_hits AS (
  {all_hits_sql}
),
merged_hits AS (
  SELECT
    publication_number,
    ARRAY_AGG(DISTINCT route ORDER BY route) AS retrieval_routes,
    COUNT(DISTINCT route) AS route_count,
    LOGICAL_OR(route = 'seed') AS is_seed,
    LOGICAL_OR(route = 'citation') AS has_citation_link,
    MAX(IF(route IN ('embedding_v1_seed', 'similar_v1'), v1_score, NULL)) AS seed_v1_score,
    MAX(kw_elem_hits) AS kw_elem_hits
  FROM all_hits
  GROUP BY publication_number
),
joined_candidates AS (
  SELECT
    c.publication_number,
    COALESCE(NULLIF(c.family_id, ''), c.publication_number) AS family_key,
    c.family_id,
    c.country_code,
    c.grant_date,
    c.pub_year,
    c.priority_year,
    c.has_claims,
    COALESCE(NULLIF(c.en_title, ''), r.title, '') AS title,
    COALESCE(NULLIF(c.en_abstract, ''), r.abstract, '') AS abstract,
    IFNULL(c.en_claims, '') AS en_claims,
    SUBSTR(
      COALESCE(
        REGEXP_EXTRACT(c.en_claims, r'(?s)^\\s*(1[\\.\\)]\\s*.*?)(?:\\n\\s*2[\\.\\)]|$)'),
        c.en_claims,
        ''
      ),
      1,
      2500
    ) AS first_claim,
    c.assignees,
    r.cpc_low,
    r.top_terms,
    r.url AS google_patents_url,
    m.retrieval_routes,
    m.route_count,
    m.is_seed,
    m.has_citation_link,
    COALESCE(m.seed_v1_score, 0.0) AS seed_v1_score,
    COALESCE(m.kw_elem_hits, 0) AS kw_elem_hits,
    COUNT(*) OVER (PARTITION BY COALESCE(NULLIF(c.family_id, ''), c.publication_number)) AS family_size
  FROM merged_hits AS m
  INNER JOIN {core} AS c
    ON m.publication_number = c.publication_number
  LEFT JOIN {research} AS r
    ON c.publication_number = r.publication_number
),
family_deduped AS (
  SELECT *
  FROM joined_candidates
  QUALIFY ROW_NUMBER() OVER (
    PARTITION BY family_key
    ORDER BY
      is_seed DESC,
      kw_elem_hits DESC,
      (country_code = 'US' AND grant_date > 0 AND has_claims) DESC,
      (country_code = 'US' AND has_claims) DESC,
      has_claims DESC,
      (title != '') DESC,
      priority_year ASC,
      publication_number ASC
  ) = 1
)
SELECT *
FROM family_deduped
ORDER BY
  is_seed DESC,
  kw_elem_hits DESC,
  route_count DESC,
  seed_v1_score DESC,
  has_claims DESC,
  publication_number ASC
LIMIT @stage1_max_docs
"""
    params = [
        bigquery.ArrayQueryParameter("seed_patents", "STRING", brief.seed_patents),
        bigquery.ArrayQueryParameter("cpc_prefixes", "STRING", sp.cpc_prefixes),
        bigquery.ArrayQueryParameter("assignees", "STRING", sp.assignees),
        bigquery.ScalarQueryParameter("broad_regex", "STRING", broad_regex),
        bigquery.ScalarQueryParameter("any_elem_regex", "STRING", any_elem_regex),
        bigquery.ArrayQueryParameter("elem_kw_regexes", "STRING", elem_kw_regexes),
        bigquery.ScalarQueryParameter("min_pub_year", "INT64", sp.min_pub_year),
        bigquery.ScalarQueryParameter("max_pub_year", "INT64", sp.max_pub_year),
        bigquery.ScalarQueryParameter(
            "include_backward_citations", "BOOL", sp.include_backward_citations
        ),
        bigquery.ScalarQueryParameter(
            "include_forward_citations", "BOOL", sp.include_forward_citations
        ),
        bigquery.ScalarQueryParameter(
            "stage1_max_docs", "INT64", brief.funnel_targets.stage1_max_docs
        ),
    ]
    return sql, params


def build_stage2_embed_elements_query(
    brief: SearchBrief, config: DemoConfig, dest_table: str
) -> tuple[str, list[Any]]:
    """Embed Gore's 3-5 numbered technical elements separately using gemini-embedding-2."""
    elem_ids, _, _, embed_texts = build_element_regexes(brief.technical_elements)
    emb_model = config.fq_table(config.embedding_model_name)
    sql = f"""CREATE OR REPLACE TABLE {dest_table} AS
SELECT
  elem_id,
  content,
  embedding,
  statistics,
  status
FROM AI.GENERATE_EMBEDDING(
  MODEL {emb_model},
  (
    SELECT
      elem_id,
      elem_text AS content
    FROM UNNEST(@elem_ids) AS elem_id WITH OFFSET pos
    INNER JOIN UNNEST(@elem_texts) AS elem_text WITH OFFSET pos2
      ON pos = pos2
  ),
  STRUCT(
    768 AS output_dimensionality
  )
)
"""
    params = [
        bigquery.ArrayQueryParameter("elem_ids", "INT64", elem_ids),
        bigquery.ArrayQueryParameter("elem_texts", "STRING", embed_texts),
    ]
    return sql, params


def build_stage2_embed_docs_query(
    config: DemoConfig, stage1_table: str, dest_table: str
) -> tuple[str, list[Any]]:
    """Embed Stage 1 working set (title + abstract + Claim 1) via gemini-embedding-2."""
    emb_model = config.fq_table(config.embedding_model_name)
    sql = f"""CREATE OR REPLACE TABLE {dest_table} AS
SELECT
  publication_number,
  embedding,
  statistics,
  status
FROM AI.GENERATE_EMBEDDING(
  MODEL {emb_model},
  (
    SELECT
      publication_number,
      COALESCE(
        NULLIF(
          TRIM(
            SUBSTR(
              CONCAT(
                'Title: ', IFNULL(title, ''),
                '\\nAbstract: ', IFNULL(abstract, ''),
                '\\nClaim 1: ', IFNULL(first_claim, '')
              ),
              1,
              2400
            )
          ),
          ''
        ),
        publication_number
      ) AS content
    FROM {stage1_table}
  ),
  STRUCT(
    768 AS output_dimensionality
  )
)
"""
    return sql, []


def build_stage2_rank_query(
    brief: SearchBrief,
    stage1_table: str,
    stage1_emb_table: str,
    elem_emb_table: str,
    dest_table: str,
) -> tuple[str, list[Any]]:
    """Hybrid lexical + proximity + per-element cosine similarity + deterministic RRF."""
    elem_ids, kw_regexes, prox_regexes, _ = build_element_regexes(brief.technical_elements)

    sql = f"""CREATE OR REPLACE TABLE {dest_table} AS
WITH
elem_specs AS (
  SELECT
    e_id AS elem_id,
    kw_re,
    prox_re
  FROM UNNEST(@elem_ids) AS e_id WITH OFFSET p1
  INNER JOIN UNNEST(@kw_regexes) AS kw_re WITH OFFSET p2 ON p1 = p2
  INNER JOIN UNNEST(@prox_regexes) AS prox_re WITH OFFSET p3 ON p1 = p3
),
per_doc_element AS (
  SELECT
    s.publication_number,
    es.elem_id,
    (
      IF(REGEXP_CONTAINS(s.title, es.kw_re), 3.0, 0.0)
      + IF(REGEXP_CONTAINS(s.first_claim, es.kw_re), 2.5, 0.0)
      + IF(REGEXP_CONTAINS(s.en_claims, es.kw_re), 2.0, 0.0)
      + IF(REGEXP_CONTAINS(s.abstract, es.kw_re), 1.5, 0.0)
      + IF(REGEXP_CONTAINS(CONCAT(s.title, ' ', s.abstract, ' ', s.first_claim), es.prox_re), 2.5, 0.0)
    ) AS elem_lexical_score,
    CASE
      WHEN ARRAY_LENGTH(de.embedding) = 768 AND ARRAY_LENGTH(ee.embedding) = 768
      THEN 1.0 - ML.DISTANCE(de.embedding, ee.embedding, 'COSINE')
      ELSE 0.0
    END AS elem_semantic_sim,
    CASE
      WHEN REGEXP_CONTAINS(s.title, es.kw_re)
        THEN CONCAT('E', CAST(es.elem_id AS STRING), '[Title]: ', SUBSTR(s.title, 1, 160))
      WHEN REGEXP_CONTAINS(s.first_claim, es.kw_re)
        THEN CONCAT('E', CAST(es.elem_id AS STRING), '[Claim 1]: ', IFNULL(REGEXP_EXTRACT(s.first_claim, CONCAT(r'(?i).{{0,60}}', es.kw_re, r'.{{0,100}}')), SUBSTR(s.first_claim, 1, 160)))
      WHEN REGEXP_CONTAINS(s.abstract, es.kw_re)
        THEN CONCAT('E', CAST(es.elem_id AS STRING), '[Abstract]: ', IFNULL(REGEXP_EXTRACT(s.abstract, CONCAT(r'(?i).{{0,60}}', es.kw_re, r'.{{0,100}}')), SUBSTR(s.abstract, 1, 160)))
      WHEN REGEXP_CONTAINS(s.en_claims, es.kw_re)
        THEN CONCAT('E', CAST(es.elem_id AS STRING), '[Claims]: ', IFNULL(REGEXP_EXTRACT(s.en_claims, CONCAT(r'(?i).{{0,60}}', es.kw_re, r'.{{0,100}}')), ''))
      ELSE NULL
    END AS match_snippet
  FROM {stage1_table} AS s
  CROSS JOIN elem_specs AS es
  LEFT JOIN {stage1_emb_table} AS de
    ON s.publication_number = de.publication_number
  LEFT JOIN {elem_emb_table} AS ee
    ON es.elem_id = ee.elem_id
),
doc_scores AS (
  SELECT
    publication_number,
    ROUND(SUM(elem_lexical_score), 4) AS lexical_score,
    COUNTIF(elem_lexical_score > 0) AS lexical_elements_matched,
    ROUND(0.6 * AVG(elem_semantic_sim) + 0.4 * MIN(elem_semantic_sim), 6) AS semantic_score,
    TO_JSON(
      ARRAY_AGG(
        STRUCT(
          elem_id,
          ROUND(elem_lexical_score, 3) AS lexical,
          ROUND(elem_semantic_sim, 4) AS semantic
        )
        ORDER BY elem_id
      )
    ) AS element_scores_json,
    ARRAY_AGG(match_snippet IGNORE NULLS ORDER BY elem_id) AS stage2_snippets
  FROM per_doc_element
  GROUP BY publication_number
),
ranked AS (
  SELECT
    s.*,
    d.lexical_score,
    d.lexical_elements_matched,
    d.semantic_score,
    d.element_scores_json,
    d.stage2_snippets,
    ROW_NUMBER() OVER (ORDER BY d.lexical_elements_matched DESC, d.lexical_score DESC, s.publication_number ASC) AS lex_rank,
    ROW_NUMBER() OVER (ORDER BY d.semantic_score DESC, s.publication_number ASC) AS sem_rank,
    ROW_NUMBER() OVER (ORDER BY s.seed_v1_score DESC, s.publication_number ASC) AS v1_rank,
    ROW_NUMBER() OVER (ORDER BY s.has_citation_link DESC, s.route_count DESC, s.publication_number ASC) AS cit_rank
  FROM {stage1_table} AS s
  INNER JOIN doc_scores AS d
    ON s.publication_number = d.publication_number
),
fused AS (
  SELECT
    * EXCEPT (lex_rank, sem_rank, v1_rank, cit_rank),
    ROUND(
      (1.0 / (60.0 + lex_rank))
      + (1.0 / (60.0 + sem_rank))
      + IF(seed_v1_score > 0, 0.6 / (60.0 + v1_rank), 0.0)
      + IF(has_citation_link, 0.4 / (60.0 + cit_rank), 0.0),
      8
    ) AS rrf_score
  FROM ranked
)
SELECT *
FROM fused
QUALIFY is_seed = TRUE
  OR ROW_NUMBER() OVER (ORDER BY is_seed DESC, rrf_score DESC, publication_number ASC) <= @stage2_top_k
ORDER BY is_seed DESC, rrf_score DESC, publication_number ASC
"""
    params = [
        bigquery.ArrayQueryParameter("elem_ids", "INT64", elem_ids),
        bigquery.ArrayQueryParameter("kw_regexes", "STRING", kw_regexes),
        bigquery.ArrayQueryParameter("prox_regexes", "STRING", prox_regexes),
        bigquery.ScalarQueryParameter("stage2_top_k", "INT64", brief.funnel_targets.stage2_top_k),
    ]
    return sql, params


def build_brief_rank_query_text(brief: SearchBrief, max_chars: int = 800) -> str:
    """Build a bounded natural-language semantic query for BigQuery AI.RANK."""
    if max_chars < 64:
        raise ValueError("max_chars must be at least 64")
    parts = [brief.title.strip(), brief.description.strip()]
    for el in brief.technical_elements:
        el_text = el.name.strip()
        if el.description.strip() and el.description.strip().lower() != el_text.lower():
            el_text = f"{el_text}: {el.description.strip()}"
        parts.append(el_text)
    combined = " | ".join(p for p in parts if p)
    if not combined:
        raise ValueError("Rank query text cannot be empty")
    return combined[:max_chars]


def build_stage2_5_ai_rank_query(
    brief: SearchBrief,
    stage2_table: str,
    dest_table: str,
) -> tuple[str, list[Any]]:
    """Rerank Stage 2 candidates with BigQuery AI.RANK + adaptive seeded/zero-seed RRF fusion."""
    rank_query = build_brief_rank_query_text(brief)
    has_seeds = bool(brief.seed_patents)
    # Empirical weights: equal fusion on seeded briefs; cross-encoder-dominant on zero-seed briefs
    rrf_weight = 1.0 if has_seeds else 0.25
    ai_weight = 1.0
    stage2_5_top_k = brief.funnel_targets.effective_stage2_5_top_k

    sql = f"""CREATE OR REPLACE TABLE {dest_table} AS
WITH
ai_ranked AS (
  SELECT *
  FROM AI.RANK(
    (
      SELECT
        s.*,
        COALESCE(
          NULLIF(
            TRIM(
              CONCAT(
                'Title: ', IFNULL(s.title, ''),
                '\\nAbstract: ', SUBSTR(IFNULL(s.abstract, ''), 1, 1500),
                '\\nClaim 1: ', SUBSTR(IFNULL(s.first_claim, ''), 1, 1500)
              )
            ),
            ''
          ),
          s.publication_number
        ) AS doc_text
      FROM {stage2_table} AS s
    ),
    'doc_text',
    @rank_query
  )
),
with_ranks AS (
  SELECT
    *,
    ROW_NUMBER() OVER (ORDER BY rrf_score DESC, publication_number ASC) AS pure_rrf_rank
  FROM ai_ranked
),
fused AS (
  SELECT
    * EXCEPT (doc_text, rank, score, rrf_score, pure_rrf_rank),
    rrf_score AS pre_rerank_rrf_score,
    rank AS ai_rank_pos,
    ROUND(score, 6) AS ai_rank_score,
    ROUND(
      (@rrf_weight / (60.0 + pure_rrf_rank))
      + (@ai_weight / (60.0 + rank)),
      8
    ) AS rrf_score
  FROM with_ranks
)
SELECT *
FROM fused
QUALIFY is_seed = TRUE
  OR ROW_NUMBER() OVER (ORDER BY is_seed DESC, rrf_score DESC, publication_number ASC) <= @stage2_5_top_k
ORDER BY is_seed DESC, rrf_score DESC, publication_number ASC
"""
    params = [
        bigquery.ScalarQueryParameter("rank_query", "STRING", rank_query),
        bigquery.ScalarQueryParameter("rrf_weight", "FLOAT64", rrf_weight),
        bigquery.ScalarQueryParameter("ai_weight", "FLOAT64", ai_weight),
        bigquery.ScalarQueryParameter("stage2_5_top_k", "INT64", stage2_5_top_k),
    ]
    return sql, params


def build_stage3_rubric(brief: SearchBrief) -> str:
    """Render the brief technical elements into a concise deterministic Stage 3 rubric."""
    lines = [
        "You are a patent prior-art screening analyst.",
        f"Topic: {brief.title}",
        f"Summary: {brief.description}",
        "Technical Elements:",
    ]
    for el in brief.technical_elements:
        lines.append(
            f"- Element {el.id} ({el.name}): {el.description} "
            f"[Keywords: {', '.join(el.distinctive_keywords)}]"
        )
    lines.extend([
        "Instructions:",
        "1. Read ONLY the patent title, abstract, and Claim 1 below.",
        "2. Set verdict to EXACTLY one of: 'relevant' (covers >=2 elements including core material/structure), "
        "'background' (related domain or 1 element), or 'off_topic'.",
        "3. List matched_elements as integer element IDs explicitly supported by the text.",
        "4. Copy one SHORT EXACT verbatim_quote (10-30 words) directly from the provided text without paraphrasing.",
        "5. Return confidence between 0.0 and 1.0 and a 1-sentence rationale.",
        "--- PATENT ---",
    ])
    return "\n".join(lines) + "\n"


def build_stage3_screen_query(
    brief: SearchBrief,
    config: DemoConfig,
    stage2_table: str,
    raw_dest_table: str,
) -> tuple[str, list[Any]]:
    """Run Stage 3 structured screening inside BigQuery via AI.GENERATE (Flash-Lite)."""
    rubric = build_stage3_rubric(brief)
    endpoint = config.stage3_model

    sql = f"""CREATE OR REPLACE TABLE {raw_dest_table} AS
WITH scored AS (
  SELECT
    s.*,
    AI.GENERATE(
      CONCAT(
        @brief_rubric,
        'Publication: ', s.publication_number, '\\n',
        'Title: ', SUBSTR(IFNULL(s.title, ''), 1, 300), '\\n',
        'Abstract: ', SUBSTR(IFNULL(s.abstract, ''), 1, 1800), '\\n',
        'First Claim: ', SUBSTR(IFNULL(s.first_claim, ''), 1, 2000)
      ),
      endpoint => '{endpoint}',
      model_params => JSON '{{"generation_config": {{"temperature": 0, "max_output_tokens": 512}}}}',
      output_schema => 'verdict STRING, matched_elements ARRAY<INT64>, verbatim_quote STRING, confidence FLOAT64, rationale STRING'
    ) AS gen
  FROM {stage2_table} AS s
)
SELECT
  * EXCEPT (gen),
  CASE
    WHEN LOWER(TRIM(IFNULL(gen.verdict, ''))) IN ('relevant', 'background', 'off_topic')
      THEN LOWER(TRIM(gen.verdict))
    ELSE 'background'
  END AS stage3_verdict,
  IFNULL(gen.matched_elements, CAST([] AS ARRAY<INT64>)) AS stage3_elements,
  IFNULL(gen.verbatim_quote, '') AS stage3_quote,
  COALESCE(gen.confidence, 0.0) AS stage3_confidence,
  IFNULL(gen.rationale, '') AS stage3_rationale,
  IFNULL(gen.status, '') AS stage3_status,
  COALESCE(INT64(gen.full_response.usage_metadata.prompt_token_count), 0) AS stage3_prompt_tokens,
  COALESCE(INT64(gen.full_response.usage_metadata.candidates_token_count), 0) AS stage3_output_tokens
FROM scored
"""
    params = [bigquery.ScalarQueryParameter("brief_rubric", "STRING", rubric)]
    return sql, params


def build_stage3_select_query(
    brief: SearchBrief,
    run_id: str,
    raw_stage3_table: str,
    dest_table: str,
) -> tuple[str, list[Any]]:
    """Select top Stage 3 survivors plus deterministic reject sample for Miss-Rate audit."""
    targets = brief.funnel_targets
    audit_mod = max(1, int(round(1.0 / targets.stage3_reject_audit_rate))) if targets.stage3_reject_audit_rate > 0 else 999999

    sql = f"""CREATE OR REPLACE TABLE {dest_table} AS
WITH
survivors AS (
  SELECT
    *,
    FALSE AS is_miss_rate_audit
  FROM {raw_stage3_table}
  WHERE is_seed = TRUE OR stage3_verdict IN ('relevant', 'background')
  QUALIFY is_seed = TRUE
    OR ROW_NUMBER() OVER (
      ORDER BY
        is_seed DESC,
        IF(stage3_verdict = 'relevant', 2, 1) DESC,
        ARRAY_LENGTH(stage3_elements) DESC,
        stage3_confidence DESC,
        rrf_score DESC,
        publication_number ASC
    ) <= @stage3_max_survivors
),
reject_audit AS (
  SELECT
    *,
    TRUE AS is_miss_rate_audit
  FROM {raw_stage3_table}
  WHERE is_seed = FALSE
    AND stage3_verdict = 'off_topic'
    AND MOD(ABS(FARM_FINGERPRINT(CONCAT(@run_id, ':', publication_number))), @audit_mod) = 0
  ORDER BY rrf_score DESC, publication_number ASC
  LIMIT @stage3_reject_audit_cap
)
SELECT * FROM survivors
UNION ALL
SELECT * FROM reject_audit
"""
    params = [
        bigquery.ScalarQueryParameter("run_id", "STRING", run_id),
        bigquery.ScalarQueryParameter(
            "stage3_max_survivors", "INT64", targets.stage3_max_survivors
        ),
        bigquery.ScalarQueryParameter("audit_mod", "INT64", audit_mod),
        bigquery.ScalarQueryParameter(
            "stage3_reject_audit_cap", "INT64", targets.stage3_reject_audit_cap
        ),
    ]
    return sql, params
