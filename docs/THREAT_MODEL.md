# Threat model

| Asset / entry point | Threat | Control |
|---|---|---|
| IRS archive download | Non-IRS or plaintext URL, oversized response | HTTPS + host allow-list (`apps.irs.gov`, `www.irs.gov`); byte ceiling while streaming; `.part` file removed on failure |
| ZIP archives | Path traversal (`../`), absolute paths, symlinks, zip bombs | Member-name checks; symlink detection; declared-size and *actual* streamed-size ceilings; compression-ratio limit |
| XML returns | XXE, entity expansion ("billion laughs") | Any `<!DOCTYPE` / `<!ENTITY` rejected before parsing (IRS returns never contain them); stdlib expat |
| XML returns | Malformed or hostile member aborts a batch | Per-return error isolation; errors reported in `parser_report.json` |
| Public API client | SSRF via `file://` or other schemes; oversized payload | Only `http(s)` URLs; Content-Length and read-size ceilings |
| Person names | Re-identification across studies | HMAC-SHA256 pseudonyms keyed by a private per-study salt (≥ 12 chars); demo salt is opt-in and labeled insecure |
| Model artifacts (`joblib`, `pt`) | Tampering → arbitrary code on unpickle | Adjacent SHA-256 manifest verified **before** loading; load only artifacts you produced or trust |
| Review HTML | Stored XSS via organization names or narratives | Jinja2 autoescaping; only `http(s)` links rendered, with `rel="noopener noreferrer"` |
| Scoring API | Resource exhaustion | Request row limits (5,000 filings); no file-system access from requests |
| Outputs | Misuse as accusations | Interpretation caveat embedded in every score, explanation, bundle and API response |

Out of scope: authentication and authorization for the API (deploy behind your own gateway),
encryption at rest, and long-term storage of reviewer decisions.
