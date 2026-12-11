# Static console demo on Cloudflare Pages

The investigator console without a server: a Worker answers the console's batch endpoints (`/api/summary`,
`/api/rings`, `/api/rings/{id}`) from one saved case file, ported from `console.py`. The live tab reports
"disabled" because the Kafka/Redis stream is not part of the hosted demo.

```bash
cd deploy/cloudflare
mkdir -p public && cp ../../src/ringbreaker/static/console.html public/index.html
cp src/index.js public/_worker.js                                  # Pages runs it in front of the assets
cp ../../reports/rings/HI-Small.cases.json public/cases.json       # written by `ringbreaker rings`
npx wrangler pages deploy public --project-name ringbreaker --branch main
```
