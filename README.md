# Grievance Pulse

Grievance Pulse is a synthetic-first Streamlit prototype for exploring repeat public-service issues, reviewing possible contributing factors, and tracking preventive actions. It is decision support, not a government grievance-filing or redressal system.

> **Synthetic-data demonstration.** The bundled 180-row case dataset is generated for demonstration. It is not a collection of real citizen complaints and does not represent official district or department statistics. Never put real citizen information on the public app.

## Prototype pages

- **Overview Dashboard:** counts and trends from the loaded grievance dataset, with date, service, district, and category filters.
- **Explore Grievances:** global text and identifier search with department, category, and status filters. Complaint text is redacted for display.
- **State & District Explorer:** state/UT to district selection with LGD codes and source metadata. Geography is kept separate from synthetic complaint statistics.
- **Submit a Problem:** a local-only contribution and moderation preview. User-submitted reports remain separate from case analytics and carry `user-submitted, unverified` provenance.
- **AI Insights:** inspectable rule-based answers, saved cluster counts, and the selected analysis method. The question helper does not generate or guess facts.
- **Repeat Issue Detection:** Hindi-English similarity clusters, supporting examples, and count-based alerts.
- **Root Cause Analysis:** structured comparisons for review. Association is not proof of cause.
- **Preventive Action Tracker:** officer reviews, intervention status, history, and descriptive follow-up comparisons.
- **Research & Data Sources:** official aggregate CPGRAMS tables and a source registry with retrieval and source dates.
- **About & Settings:** data quality, analysis controls, local import settings, methodology, and limitations.

## Data sources and provenance

### CPGRAMS

The app reads the [public CPGRAMS dashboard](https://pgportal.gov.in/darpgdashboard), which publishes aggregate department and State/UT statistics. The dashboard page is cached for 30 minutes. The app displays its reporting period, page update date when present, and retrieval time. It does not ingest individual CPGRAMS complaint text.

The dashboard's State/UT totals are not district-level Revenue Department statistics. CPGRAMS notes that disposals include carry-forward receipts from previous years. If the page is unavailable or its table structure changes, the app shows an unavailable message and the source link instead of displaying invented or stale figures.

### Local Government Directory

State and district names and codes are fetched from the independently operated [India LGD Index mirror](https://india-lgd-index-api.vercel.app/), which attributes its data to the Ministry of Panchayati Raj's [Local Government Directory](https://lgdirectory.gov.in/) and the [OGD LGD catalogue](https://data.gov.in/catalog/local-government-directory-lgd). Responses include a mirror source date and ingestion time; the app caches them for 24 hours and shows those dates and the mirror attribution.

The app labels this as a **community mirror**, not a direct government API. Confirm the latest codes in the official LGD directory before administrative use. If the mirror is unavailable, the app does not show a partial hand-written list.

### Grievance records

Every grievance case is labelled by provenance. The bundled dataset is synthetic. Local de-identified CSV imports are labelled imported pilot data and do not become official statistics. The public PostgreSQL deployment stays synthetic-only.

## AI, search, and decision support

- Hindi-English embeddings use `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, loaded lazily and cached. If the model cannot download or load, the app falls back to cached TF-IDF character and word features, reports the fallback, and notes its cross-language limits.
- Similarity scores are uncalibrated evidence scores, not probabilities. Officers must review clusters and suggested actions.
- Root-cause views compare observed record fields and label their evidence strength. They do not prove causation.
- The research helper answers a small set of count and ranking questions from the current dataframe and saved clusters. Unknown questions receive an explicit evidence-unavailable response.
- Light and dark themes apply within the current browser session.

## Local setup

Use Python 3.12. From the project root:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The default local database is `data/grievance_pulse.db` (SQLite). The app creates it on first run and loads `data/synthetic_demo.csv`. Local database files, secrets, environment files, model caches, and temporary outputs are excluded by `.gitignore`.

The default mode is synthetic-only. To preview the local research submission queue and de-identified CSV import controls, set `PUBLIC_DEMO_MODE=false` before launching. This mode has no user authentication and is for a local synthetic-only preview; do not use it to collect or store real citizen information.

```powershell
$env:PUBLIC_DEMO_MODE = "false"
python -m streamlit run app.py
```

The local contribution queue screens obvious phone, email, Aadhaar-like numbers, and private-identifier terms. This check is not complete PII detection. Reports stay pending until locally reviewed and are never added to the grievance analytics. File attachments are not enabled because the prototype has no malware scanning or secure document storage.

To force the fallback model during testing:

```powershell
$env:GRIEVANCE_MODEL_MODE = "tfidf"
python -m streamlit run app.py
```

## Tests

Install the pinned dependencies, then run:

```powershell
python -m pytest -q
```

The test suite covers CSV validation and privacy redaction, clustering, model fallback behaviour, missing-Plotly chart fallback, alert thresholds, SQLite persistence, research submission validation and moderation persistence, global search, deterministic answers, and public-source parsing. Live CPGRAMS and LGD fetches are not required by the test suite; the source adapters were also checked against the public endpoints during prototype QA.

## Streamlit Community Cloud deployment

Use a persistent managed PostgreSQL database for hosted officer reviews and interventions. Do not treat Community Cloud's app filesystem as durable storage.

1. Push this repository to GitHub on the `main` branch.
2. Create a PostgreSQL database with SSL and copy its private connection URL. Keep it out of source control.
3. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub and choose **Create app**.
4. Select repository `chetansuryawanshi579/grievance-pulse`, branch `main`, and entrypoint `app.py`.
5. Choose Python 3.12 in **Advanced settings**, matching the tested runtime.
6. Add the following in **Secrets**, replacing the example with the private PostgreSQL URL:

   ```toml
   DATABASE_URL = "your-private-postgresql-connection-url"
   PUBLIC_DEMO_MODE = true
   ```

7. Save and deploy. Keep public demo mode enabled. It disables local contribution review and CSV import on the unauthenticated public app.
8. Test the synthetic banner, run an analysis, review clusters, and save a sample intervention. Restart the hosted app and confirm the intervention remains in PostgreSQL.
9. Share the assigned `streamlit.app` URL only after the live app and persistence check succeed.

See the current [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) and [secrets guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management).

### Missing dependency troubleshooting

Keep `requirements.txt` at the repository root beside `app.py`; it pins `plotly==6.3.1`. If Cloud reports `ModuleNotFoundError` for `plotly`, confirm the deployed repository and branch contain that root-level file, then reboot or redeploy so the dependency install runs again. The app also falls back to Streamlit's built-in charts if Plotly is absent, with a visible notice instead of failing during startup.

## Security and limitations

- The unauthenticated public app is synthetic-only. Public submissions, local moderation, and CSV import are disabled when `PUBLIC_DEMO_MODE=true` or when PostgreSQL is configured.
- This prototype has no authentication or roles. Local moderation is only a demonstration and must not be exposed as a public moderator console.
- Do not use real citizen complaints or sensitive data. Obvious identifier checks cannot guarantee that all personal data is found.
- No attachments are accepted. No rate-limited public submission API exists.
- CPGRAMS source data is aggregate and does not supply district-level case text for Revenue. No CPGRAMS submissions are created by this app.
- The LGD geography feed is an independent mirror and may lag the official directory. Its source date is displayed so users can verify freshness.
- No boundary geometry is bundled, so the state/district explorer does not draw a map or infer geographic statistics.
- Similarity thresholds have not been calibrated on officer-labelled local records. The TF-IDF fallback may miss cross-language matches.
- Before any real pilot, add approved hosting and data-residency review, authentication and access controls, validated data agreements, retention rules, moderation staffing, security review, and locally calibrated evaluation.

## Evaluation checklist

| Criterion | Implemented and tested | Evidence and remaining work |
|---|---|---|
| Code quality | Modular source adapters, search, contribution validation, analytics, and persistence | Python compilation and the full pytest suite pass; production migrations and roles remain future work. |
| Security | Secret and local DB exclusions, synthetic public mode, restricted local submission workflow, obvious-PII and HTTPS checks | Public submission is intentionally disabled; PII checks are not complete detection. |
| Efficiency | Cached sentence model, cached embeddings, 30-minute CPGRAMS cache, 24-hour LGD cache | First model load depends on external model hosting; mirror freshness follows its metadata. |
| Testing | Unit tests, SQLite integration tests, Streamlit AppTest navigation smoke, live source checks | Hosted PostgreSQL restart persistence still requires a real deployment test. |
| Accessibility | Labels, standard Streamlit controls, light/dark contrast styles, responsive layout | Keyboard and screen-reader review across browsers remains future work. |
| Problem alignment | Search, repeat clusters, aggregate signals, root-cause review, and intervention tracking | No direct government case-system integration or causal evaluation. |

## Project structure

```text
app.py                         Streamlit entry point and navigation
src/db.py                      SQLite/PostgreSQL persistence
src/sources.py                 CPGRAMS and LGD public-data adapters
src/contributions.py           Local contribution input validation
src/search.py                  Search over loaded grievance records
src/research_assistant.py      Evidence-only deterministic Q&A
src/ingest.py                  CSV validation and safe preparation
src/nlp/                       Text preprocessing and model fallback
src/analytics/                 Clustering, alerts, rates, factors, and playbook
data/synthetic_demo.csv        Synthetic demonstration records only
.streamlit/config.toml         Theme and upload configuration
.streamlit/secrets.toml.example  Placeholder only; no credentials
tests/                         Unit and SQLite integration tests
```
