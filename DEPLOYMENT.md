# Hosted deployment (Render + MongoDB Atlas)

The Render Blueprint deploys a free React static site and two free web services for Express and FastAPI. A generated service token authenticates requests from Express to FastAPI. An Atlas M0 cluster stores forecast history and cache records.

## Before creating the Blueprint

1. Push this repository to a Git provider connected to Render.
2. Confirm the committed `ml/models/`, `ml/data/processed/clean.csv`, and `ml/reports/` artifacts are present. They are needed for inference, replay history, and Model Insights. The larger intermediate `ml/data/processed/features.csv` and raw data stay ignored.
3. Check the source dataset license before publishing its cleaned derivative in a repository. Do not commit any `.env` files, database credentials, or API secrets.
4. Create an Atlas database user and database. Add the Render API's outbound access to the Atlas IP access list, then copy the Atlas connection string. Keep Atlas credentials in Render's secret environment variables. Avoid a `0.0.0.0/0` allowlist for a production database.

## Create the services

In Render, choose **New → Blueprint**, connect the repository, and let it read `render.yaml`. Keep the repository root as the root directory for all three services. Confirm both web services show the Free plan. Enter the Atlas URI at the Blueprint prompt and use `https://placeholder.invalid` for each service URL until Render assigns its public addresses.

The Blueprint creates:

- `aqora-ml`: free Python web service in replay mode, with a public health endpoint and token authentication for other routes.
- `aqora-api`: public Node service, health check at `/health`.
- `aqora-client`: public static site served from `client/dist`.

After the first deployment, open each service's **Environment** page and set these values:

| Service | Key | Value |
| --- | --- | --- |
| `aqora-api` | `MONGODB_URI` | Atlas connection string, including the database name |
| `aqora-api` | `ML_SERVICE_URL` | Full public HTTPS URL of `aqora-ml`, e.g. `https://aqora-ml.onrender.com` |
| `aqora-api` | `CLIENT_ORIGIN` | Full public URL of `aqora-client`, e.g. `https://aqora-client.onrender.com` |
| `aqora-client` | `VITE_API_URL` | Full public URL of `aqora-api`, e.g. `https://aqora-api.onrender.com` |

Copy the API's outbound IP ranges from **aqora-api → Connect → Outbound** and add each range to the Atlas project's IP Access List. Then save and deploy the API and choose **Save, rebuild, and deploy** for the client. `VITE_API_URL` is public configuration compiled into the frontend.

Free web services sleep after 15 minutes of inactivity. If the dashboard has trouble loading after it has been idle, open `/health` on both web services in the browser and reload the dashboard once both endpoints respond.

## Verify

Visit the client URL and check that its API and ML indicators become healthy. Then open:

- `https://<api-host>/health` — expect `status: "ok"` and `database: "connected"`.
- `https://<api-host>/api/ml-health` — expect the ML service to report ready models and replay mode.
- `https://<api-host>/api/cities` — expect available city names.
- `https://<api-host>/api/model-info` — expect saved model metrics.
- `https://<api-host>/api/reports/unsupervised/city_clusters_pca.png` — expect the saved report image.

Finally, request a forecast in the browser and check Forecast vs actual to confirm that MongoDB is storing it. If a service fails, use its Render Logs first; configuration values and connection errors are logged there.

## Local pre-deploy check

From the repository root, use the existing development instructions in `README.md`. For a production-like client build, run `npm run build --workspace client`. The hosted services use the commands in `render.yaml`; the root `npm run dev` command is only for local development.
