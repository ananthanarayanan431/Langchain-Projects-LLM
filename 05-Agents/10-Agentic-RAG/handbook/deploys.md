# Deploying to Production

All changes reach production through the deploy pipeline; manual changes on servers are forbidden. Deploys run Monday to Thursday between 09:00 and 16:00. Friday deploys need approval from the engineering manager.

Every deploy goes to 5% of traffic first (the canary) for 20 minutes. If the error rate rises above 1%, the pipeline rolls back automatically. You can also roll back manually with the command `lumen rollback <service>`.
