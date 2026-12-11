# Static console demo on Cloudflare

The investigator console without a server: a Worker answers the console's batch endpoints (`/api/summary`,
`/api/rings`, `/api/rings/{id}`) from one saved case file, ported from `console.py`. The live tab reports
"disabled" because the Kafka/Redis stream is not part of the hosted demo.

```bash
cd deploy/cloudflare
mkdir -p public && cp ../../src/ringbreaker/static/console.html public/index.html
cp ../../reports/rings/HI-Small.cases.json src/cases.json      # written by `ringbreaker rings`
npx wrangler deploy
```
