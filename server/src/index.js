import { createHash } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import path from 'node:path';
import cors from 'cors';
import dotenv from 'dotenv';
import express from 'express';
import mongoose from 'mongoose';
import { fileURLToPath } from 'node:url';
import { Prediction } from './models/Prediction.js';
import { buildHealthAdvice } from './healthAdvice.js';

const SERVER_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
dotenv.config({ path: path.join(SERVER_DIR, '.env') });

const app = express();
const ROOT_DIR = path.resolve(SERVER_DIR, '..');
const ML_URL = (process.env.ML_SERVICE_URL || 'http://127.0.0.1:8000').replace(/\/$/, '');
const ML_TIMEOUT_MS = Number(process.env.ML_TIMEOUT_MS || 15000);
const ML_SERVICE_TOKEN = process.env.ML_SERVICE_TOKEN;
const CLIENT_ORIGIN = process.env.CLIENT_ORIGIN || 'http://127.0.0.1:5173';
const REPORT_ROOT = path.join(ROOT_DIR, 'ml', 'reports');

class ApiError extends Error {
  constructor(status, code, message, details) {
    super(message);
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

app.disable('x-powered-by');
app.use(cors({ origin: CLIENT_ORIGIN, methods: ['GET', 'POST', 'OPTIONS'], allowedHeaders: ['Content-Type'] }));
app.use(express.json({ limit: '1mb' }));
app.use(express.text({ type: ['text/csv', 'application/csv'], limit: '1mb' }));

function createRateLimiter({ limit, windowMs }) {
  const counters = new Map();
  setInterval(() => {
    const now = Date.now();
    for (const [key, bucket] of counters) if (bucket.resetAt <= now) counters.delete(key);
  }, windowMs).unref();
  return (request, response, next) => {
    const now = Date.now();
    const key = request.ip || request.socket.remoteAddress || 'unknown';
    let bucket = counters.get(key);
    if (!bucket || bucket.resetAt <= now) {
      bucket = { count: 0, resetAt: now + windowMs };
      counters.set(key, bucket);
    }
    bucket.count += 1;
    response.set('RateLimit-Limit', String(limit));
    response.set('RateLimit-Remaining', String(Math.max(0, limit - bucket.count)));
    response.set('RateLimit-Reset', String(Math.ceil(bucket.resetAt / 1000)));
    if (bucket.count > limit) {
      return next(new ApiError(429, 'RATE_LIMITED', 'Too many requests. Please wait before trying again.'));
    }
    return next();
  };
}

app.use('/api', createRateLimiter({ limit: Number(process.env.API_RATE_LIMIT || 120), windowMs: 60_000 }));
const forecastLimiter = createRateLimiter({ limit: Number(process.env.FORECAST_RATE_LIMIT || 30), windowMs: 60_000 });

const REPORTS = new Map([
  ['baselines.json', 'baselines.json'],
  ['baselines_table.png', 'baselines_table.png'],
  ['data_summary.json', 'data_summary.json'],
  ['feature_validation.json', 'feature_validation.json'],
  ['experiments.md', 'experiments.md'],
  ['eda/aqi_bucket_balance.png', 'eda/aqi_bucket_balance.png'],
  ['eda/aqi_distribution.png', 'eda/aqi_distribution.png'],
  ['eda/aqi_over_time_top_cities.png', 'eda/aqi_over_time_top_cities.png'],
  ['eda/correlation_heatmap.png', 'eda/correlation_heatmap.png'],
  ['eda/missingness_heatmap.png', 'eda/missingness_heatmap.png'],
  ['eda/monthly_aqi_seasonality.png', 'eda/monthly_aqi_seasonality.png'],
  ['eda/records_per_city.png', 'eda/records_per_city.png'],
  ['regression/regression_report.json', 'regression/regression_report.json'],
  ['regression/model_comparison.json', 'regression/model_comparison.json'],
  ['regression/model_comparison.csv', 'regression/model_comparison.csv'],
  ['regression/model_comparison.png', 'regression/model_comparison.png'],
  ['regression/predicted_vs_actual_test.png', 'regression/predicted_vs_actual_test.png'],
  ['regression/test_time_series_three_cities.png', 'regression/test_time_series_three_cities.png'],
  ['regression/test_residual_diagnostics.png', 'regression/test_residual_diagnostics.png'],
  ['regression/learning_curve.png', 'regression/learning_curve.png'],
  ['regression/feature_importance_gradient_boosting.png', 'regression/feature_importance_gradient_boosting.png'],
  ['regression/feature_importance_random_forest.png', 'regression/feature_importance_random_forest.png'],
  ['regression/feature_importance_xgboost_regressor.png', 'regression/feature_importance_xgboost_regressor.png'],
  ['regression/permutation_importance_validation.png', 'regression/permutation_importance_validation.png'],
  ['regression/tree_feature_importance.csv', 'regression/tree_feature_importance.csv'],
  ['regression/per_city_per_season_errors.csv', 'regression/per_city_per_season_errors.csv'],
  ['classification/classification_report.json', 'classification/classification_report.json'],
  ['classification/model_comparison.json', 'classification/model_comparison.json'],
  ['classification/model_comparison.csv', 'classification/model_comparison.csv'],
  ['classification/model_comparison.png', 'classification/model_comparison.png'],
  ['classification/confusion_best_model.png', 'classification/confusion_best_model.png'],
  ['classification/confusion_persistence_baseline.png', 'classification/confusion_persistence_baseline.png'],
  ['classification/roc_one_vs_rest_test.png', 'classification/roc_one_vs_rest_test.png'],
  ['classification/precision_recall_one_vs_rest_test.png', 'classification/precision_recall_one_vs_rest_test.png'],
  ['classification/learning_curve.png', 'classification/learning_curve.png'],
  ['classification/tree_feature_importance.png', 'classification/tree_feature_importance.png'],
  ['classification/shap_summary_best_tree.png', 'classification/shap_summary_best_tree.png'],
  ['classification/tree_feature_importance.csv', 'classification/tree_feature_importance.csv'],
  ['classification/shap_mean_abs_importance.csv', 'classification/shap_mean_abs_importance.csv'],
  ['classification/per_class_metrics_test.csv', 'classification/per_class_metrics_test.csv'],
  ['experiments/experiments.json', 'experiments/experiments.json'],
  ['experiments/updated_comparison.json', 'experiments/updated_comparison.json'],
  ['experiments/updated_comparison.csv', 'experiments/updated_comparison.csv'],
  ['unsupervised/city_clusters.json', 'unsupervised/city_clusters.json'],
  ['unsupervised/city_clusters_pca.png', 'unsupervised/city_clusters_pca.png'],
  ['unsupervised/anomaly_summary.json', 'unsupervised/anomaly_summary.json'],
  ['unsupervised/anomalies_top_cities.png', 'unsupervised/anomalies_top_cities.png'],
  ['unsupervised/unsupervised_summary.json', 'unsupervised/unsupervised_summary.json'],
]);

function stableStringify(value) {
  if (Array.isArray(value)) return `[${value.map(stableStringify).join(',')}]`;
  if (value && typeof value === 'object') {
    return `{${Object.keys(value).sort().map((key) => `${JSON.stringify(key)}:${stableStringify(value[key])}`).join(',')}}`;
  }
  return JSON.stringify(value);
}

function hashInputs(city, source, input) {
  return createHash('sha256').update(`${city}\n${source}\n${input}`).digest('hex');
}

function validateCity(value) {
  if (typeof value !== 'string' || value.trim().length < 2 || value.trim().length > 80) {
    throw new ApiError(400, 'INVALID_CITY', 'Provide a valid city name.');
  }
  return value.trim();
}

function ensureMongo() {
  if (mongoose.connection.readyState !== 1) {
    throw new ApiError(503, 'DATABASE_UNAVAILABLE', 'MongoDB is not connected. Start MongoDB and check MONGODB_URI.');
  }
}

function mongoIsConnected() {
  return mongoose.connection.readyState === 1;
}

async function mlRequest(route, { method = 'GET', body, contentType = 'application/json' } = {}) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), ML_TIMEOUT_MS);
  const headers = {};
  if (body !== undefined) headers['Content-Type'] = contentType;
  if (ML_SERVICE_TOKEN) headers.Authorization = `Bearer ${ML_SERVICE_TOKEN}`;
  try {
    const response = await fetch(`${ML_URL}${route}`, {
      method,
      headers,
      body,
      signal: controller.signal,
    });
    const text = await response.text();
    let payload;
    try { payload = text ? JSON.parse(text) : {}; } catch { payload = { detail: text }; }
    if (!response.ok) {
      const status = response.status >= 400 && response.status < 500 ? response.status : 502;
      throw new ApiError(status, 'ML_SERVICE_ERROR', payload.detail || `ML service returned ${response.status}.`, payload);
    }
    return payload;
  } catch (error) {
    if (error instanceof ApiError) throw error;
    if (error.name === 'AbortError') {
      throw new ApiError(504, 'ML_SERVICE_TIMEOUT', `ML service did not respond within ${ML_TIMEOUT_MS} ms.`);
    }
    throw new ApiError(502, 'ML_SERVICE_UNAVAILABLE', `Could not reach ML service at ${ML_URL}.`);
  } finally {
    clearTimeout(timeout);
  }
}

function readJsonFile(filePath, label) {
  return readFile(filePath, 'utf8').then((contents) => JSON.parse(contents)).catch((error) => {
    if (error instanceof SyntaxError) throw new ApiError(500, 'INVALID_SAVED_REPORT', `${label} contains invalid JSON.`);
    if (error.code === 'ENOENT') throw new ApiError(503, 'REPORT_NOT_FOUND', `${label} is not available. Generate the ML report first.`);
    throw error;
  });
}

function dayString(value) {
  return new Date(value).toISOString().slice(0, 10);
}

function serializePrediction(record, cacheStatus) {
  const prediction = record.toObject ? record.toObject() : record;
  return {
    id: String(prediction._id),
    city: prediction.city,
    forecast_origin_date: dayString(prediction.forecastOriginDate),
    prediction_date: dayString(prediction.targetDate),
    aqi_prediction: prediction.aqiPrediction,
    aqi_bucket: prediction.aqiBucket,
    class_probabilities: prediction.classProbabilities,
    prediction_interval: prediction.predictionInterval,
    top_features: prediction.topFeatures,
    feature_importance_note: prediction.featureImportanceNote,
    model_version: prediction.modelVersion,
    health_advice: buildHealthAdvice(prediction.aqiBucket),
    inputs_hash: prediction.inputsHash,
    data_source: prediction.source,
    cache: cacheStatus,
    created_at: prediction.createdAt,
    actual: prediction.actual?.aqi === null || prediction.actual?.aqi === undefined ? null : {
      aqi: prediction.actual.aqi,
      bucket: prediction.actual.bucket,
      observed_at: prediction.actual.observedAt,
      aqi_error: prediction.aqiPrediction - prediction.actual.aqi,
    },
  };
}

async function cacheForecast({ city, request, response, forcedReplayDate }) {
  const health = await mlRequest('/health');
  if (health.models !== 'ready') throw new ApiError(503, 'MODELS_UNAVAILABLE', health.detail || 'Trained models are not ready.');
  const source = health.data_source;
  let payload;
  let rawInput;
  let contentType = 'application/json';
  let query = '';

  if (typeof request.body === 'string') {
    if (source !== 'manual') throw new ApiError(422, 'INPUT_MODE_MISMATCH', `CSV input requires manual mode; current mode is '${source}'.`);
    rawInput = request.body.trim();
    if (!rawInput) throw new ApiError(400, 'EMPTY_INPUT', 'Paste or upload CSV readings before forecasting.');
    contentType = 'text/csv';
    query = `?city=${encodeURIComponent(city)}`;
    payload = rawInput;
  } else if (source === 'replay') {
    const requestedCity = request.body?.city;
    if (requestedCity && requestedCity !== city) throw new ApiError(400, 'CITY_MISMATCH', 'The city in the query and request body must match.');
    const replayDate = forcedReplayDate || request.body?.replay_date;
    if (!replayDate || !/^\d{4}-\d{2}-\d{2}$/.test(replayDate) || Number.isNaN(Date.parse(`${replayDate}T00:00:00Z`))) {
      throw new ApiError(400, 'INVALID_REPLAY_DATE', 'Provide replay_date as YYYY-MM-DD.');
    }
    payload = { city, replay_date: replayDate };
    rawInput = stableStringify(payload);
  } else if (source === 'manual') {
    if (!request.body || typeof request.body !== 'object' || !Array.isArray(request.body.readings)
      && !(Array.isArray(request.body.last_14_days) && request.body.current_day)
      && !(Array.isArray(request.body.history) && request.body.current_day)) {
      throw new ApiError(400, 'READINGS_REQUIRED', 'Manual mode requires POST /api/forecast with a city and readings (14 prior days plus current_day), or CSV content.');
    }
    if (request.body.city && request.body.city !== city) throw new ApiError(400, 'CITY_MISMATCH', 'The city in the query and request body must match.');
    payload = { ...request.body, city };
    rawInput = stableStringify(payload);
  } else {
    throw new ApiError(501, 'LIVE_ADAPTER_NOT_CONFIGURED', 'Live air-quality input is not configured.');
  }

  const inputsHash = hashInputs(city, source, rawInput);
  if (mongoIsConnected()) {
    const cached = await Prediction.findOne({ city, modelVersion: health.model_version, inputsHash }).lean();
    if (cached) {
      response.set('X-AQORA-Cache', 'HIT');
      return serializePrediction(cached, 'hit');
    }
  }

  const mlResult = await mlRequest(`/predict${query}`, {
    method: 'POST', body: contentType === 'application/json' ? JSON.stringify(payload) : payload, contentType,
  });
  const targetDate = new Date(`${mlResult.prediction_date}T00:00:00.000Z`);
  const forecastOriginDate = new Date(`${mlResult.forecast_origin_date}T00:00:00.000Z`);
  if (Number.isNaN(targetDate.valueOf()) || Number.isNaN(forecastOriginDate.valueOf())) {
    throw new ApiError(502, 'INVALID_ML_RESPONSE', 'ML service returned an invalid forecast date.');
  }
  const cacheKey = { city, targetDate, modelVersion: mlResult.model_version, inputsHash };
  const document = {
    ...cacheKey,
    forecastOriginDate,
    source,
    aqiPrediction: mlResult.aqi_prediction,
    aqiBucket: mlResult.aqi_bucket,
    classProbabilities: mlResult.class_probabilities,
    predictionInterval: mlResult.prediction_interval,
    topFeatures: mlResult.top_features || [],
    featureImportanceNote: mlResult.feature_importance_note || '',
  };
  if (!mongoIsConnected()) {
    response.set('X-AQORA-Cache', 'BYPASS');
    return serializePrediction({ ...document, _id: `local-${inputsHash}` }, 'unavailable');
  }
  let saved;
  let cacheStatus = 'miss';
  try {
    saved = await Prediction.findOneAndUpdate(cacheKey, { $setOnInsert: document }, { new: true, upsert: true, runValidators: true });
  } catch (error) {
    if (error.code !== 11000) throw error;
    saved = await Prediction.findOne(cacheKey);
    cacheStatus = 'hit';
  }
  response.set('X-AQORA-Cache', cacheStatus.toUpperCase());
  return serializePrediction(saved, cacheStatus);
}

app.get('/health', (_request, response) => {
  response.json({ status: 'ok', service: 'aqora-api', database: mongoose.connection.readyState === 1 ? 'connected' : 'disconnected' });
});

app.get('/api/cities', async (_request, response, next) => {
  try {
    const result = await mlRequest('/cities');
    response.json({ cities: result.cities, data_source: result.data_source });
  } catch (error) { next(error); }
});

app.get('/api/config', async (_request, response, next) => {
  try {
    response.json(await mlRequest('/config'));
  } catch (error) { next(error); }
});

app.get('/api/ml-health', async (_request, response, next) => {
  try {
    response.json(await mlRequest('/health'));
  } catch (error) { next(error); }
});

app.get('/api/forecast', forecastLimiter, async (request, response, next) => {
  try {
    const city = validateCity(request.query.city);
    const config = await mlRequest('/config');
    if (config.data_source === 'manual') {
      throw new ApiError(422, 'READINGS_REQUIRED', 'Manual mode needs readings. Send POST /api/forecast with CSV or JSON; GET is available in replay mode.');
    }
    const replayDate = request.query.replay_date || config.replay_end_date;
    if (config.data_source === 'replay' && !replayDate) throw new ApiError(503, 'REPLAY_UNAVAILABLE', 'No replay dates are available.');
    const result = await cacheForecast({ city, request: { body: {} }, response, forcedReplayDate: replayDate });
    response.json(result);
  } catch (error) { next(error); }
});

// POST complements the requested GET route so manual and uploaded CSV inputs
// can travel through the same cached Express API instead of bypassing it.
app.post('/api/forecast', forecastLimiter, async (request, response, next) => {
  try {
    const city = validateCity(request.query.city || request.body?.city);
    const result = await cacheForecast({ city, request, response });
    response.json(result);
  } catch (error) { next(error); }
});

app.get('/api/history', async (request, response, next) => {
  try {
    const city = validateCity(request.query.city);
    const days = Number(request.query.days ?? 30);
    if (!Number.isInteger(days) || days < 1 || days > 365) throw new ApiError(400, 'INVALID_DAYS', 'days must be an integer from 1 to 365.');
    if (!mongoIsConnected()) {
      return response.json({ city, days, forecasts: [], actuals_updated: 0, database: 'unavailable' });
    }
    const records = await Prediction.find({ city }).sort({ targetDate: -1 }).limit(days).lean();
    if (records.length === 0) return response.json({ city, days, forecasts: [], actuals_updated: 0 });

    let readings = [];
    try {
      const params = new URLSearchParams({ city, days: '365' });
      const history = await mlRequest(`/history?${params.toString()}`);
      readings = history.readings || [];
    } catch (error) {
      console.warn(`Could not refresh actual outcomes for ${city}: ${error.message}`);
    }
    const actualByDate = new Map(readings.map((row) => [row.Date.slice(0, 10), row]));
    let actualsUpdated = 0;
    for (const forecast of records) {
      const actual = actualByDate.get(dayString(forecast.targetDate));
      if (!actual || actual.AQI === null || actual.AQI === undefined) continue;
      const actualDate = new Date(`${actual.Date.slice(0, 10)}T00:00:00.000Z`);
      const update = await Prediction.updateOne({ _id: forecast._id }, {
        $set: { 'actual.aqi': Number(actual.AQI), 'actual.bucket': actual.AQI_Bucket || null, 'actual.observedAt': actualDate },
      });
      if (update.modifiedCount) actualsUpdated += 1;
      forecast.actual = { aqi: Number(actual.AQI), bucket: actual.AQI_Bucket || null, observedAt: actualDate };
    }
    response.json({ city, days, forecasts: records.map((record) => serializePrediction(record, 'stored')), actuals_updated: actualsUpdated });
  } catch (error) { next(error); }
});

app.get('/api/trends', async (request, response, next) => {
  try {
    const city = validateCity(request.query.city);
    const days = Number(request.query.days ?? 30);
    if (![7, 30, 90].includes(days)) throw new ApiError(400, 'INVALID_DAYS', 'days must be 7, 30, or 90.');
    const params = new URLSearchParams({ city, days: '365' });
    if (request.query.end_date) {
      if (!/^\d{4}-\d{2}-\d{2}$/.test(request.query.end_date) || Number.isNaN(Date.parse(`${request.query.end_date}T00:00:00Z`))) {
        throw new ApiError(400, 'INVALID_END_DATE', 'end_date must use YYYY-MM-DD format.');
      }
      params.set('end_date', request.query.end_date);
    }
    const source = await mlRequest(`/history?${params.toString()}`);
    const allReadings = (source.readings || []).filter((reading) => reading && typeof reading.Date === 'string');
    const observations = allReadings.slice(-days);
    const monthMap = new Map();
    for (const reading of allReadings) {
      const month = Number(reading.Date.slice(5, 7));
      if (!Number.isInteger(month) || reading.AQI === null || reading.AQI === undefined || !Number.isFinite(Number(reading.AQI))) continue;
      const item = monthMap.get(month) || { month, total: 0, count: 0 };
      item.total += Number(reading.AQI);
      item.count += 1;
      monthMap.set(month, item);
    }
    const monthlySeasonality = [...monthMap.values()].sort((a, b) => a.month - b.month).map((item) => ({
      month: item.month,
      label: new Date(Date.UTC(2020, item.month - 1, 1)).toLocaleString('en', { month: 'short', timeZone: 'UTC' }),
      mean_aqi: item.total / item.count,
      days: item.count,
    }));
    const pollutantColumns = ['PM2.5', 'PM10', 'NO2', 'SO2', 'CO', 'O3'];
    const pollutants = pollutantColumns.map((name) => {
      const latest = [...allReadings].reverse().find((reading) => Number.isFinite(Number(reading[name])) && reading[name] !== null);
      return { name, value: latest ? Number(latest[name]) : null, date: latest?.Date || null };
    });
    response.json({
      city,
      days,
      end_date: observations.at(-1)?.Date || request.query.end_date || null,
      observations,
      monthly_seasonality: monthlySeasonality,
      pollutant_breakdown: pollutants,
    });
  } catch (error) { next(error); }
});

app.get('/api/model-info', async (_request, response, next) => {
  try {
    const metadata = await readJsonFile(path.join(ROOT_DIR, 'ml', 'models', 'final_models_metadata.json'), 'Final model metadata');
    const [regressionReport, classificationReport, baselines] = await Promise.all([
      readJsonFile(path.join(REPORT_ROOT, 'regression', 'regression_report.json'), 'Regression report'),
      readJsonFile(path.join(REPORT_ROOT, 'classification', 'classification_report.json'), 'Classification report'),
      readJsonFile(path.join(REPORT_ROOT, 'baselines.json'), 'Baseline report'),
    ]);
    response.json({
      model_version: (await mlRequest('/health')).model_version,
      prediction_interval: metadata.prediction_interval,
      regression: { model: metadata.regression.model, feature_count: metadata.regression.feature_columns.length,
        validation_metrics: metadata.regression.validation_metrics, test_metrics: metadata.regression.test_metrics,
        training_dates: regressionReport.training_dates || regressionReport.train_dates || null },
      classification: { model: metadata.classification.model, feature_count: metadata.classification.feature_columns.length,
        validation_metrics: metadata.classification.validation_metrics, test_metrics: metadata.classification.test_metrics,
        training_dates: classificationReport.training_dates || classificationReport.train_dates || null },
      baselines: baselines.results || baselines,
    });
  } catch (error) { next(error); }
});

function serveReport(request, response, next) {
  const relative = request.params.name || request.params[0] || [request.params.section, request.params.file].filter(Boolean).join('/');
  const normalized = String(relative || '').replaceAll('\\', '/');
  const allowed = REPORTS.get(normalized);
  if (!allowed) return next(new ApiError(404, 'REPORT_NOT_FOUND', 'That report is not in the read-only report whitelist.'));
  const filePath = path.join(REPORT_ROOT, allowed);
  response.sendFile(filePath, (error) => {
    if (error && !response.headersSent) {
      if (error.code === 'ENOENT') return next(new ApiError(404, 'REPORT_NOT_FOUND', `Report '${normalized}' has not been generated.`));
      return next(error);
    }
  });
}

app.get('/api/reports/:name', serveReport);
app.get('/api/reports/:section/:file', serveReport);
app.get('/api/reports/*', serveReport);

app.use('/api', (_request, _response, next) => next(new ApiError(404, 'NOT_FOUND', 'API endpoint not found.')));
app.use((error, _request, response, next) => {
  if (response.headersSent) return next(error);
  if (error instanceof SyntaxError && 'body' in error) {
    return response.status(400).json({ error: { code: 'INVALID_JSON', message: 'Request body contains invalid JSON.' } });
  }
  if (error.type === 'entity.too.large') {
    return response.status(413).json({ error: { code: 'REQUEST_TOO_LARGE', message: 'Request body exceeds the 1 MB limit.' } });
  }
  const status = error.status || 500;
  const payload = { error: { code: error.code || 'INTERNAL_ERROR', message: status === 500 ? 'An unexpected server error occurred.' : error.message } };
  if (error.details && status < 500) payload.error.details = error.details;
  if (status >= 500 && status !== 503) console.error(error);
  return response.status(status).json(payload);
});

const port = Number(process.env.PORT || 3001);
const server = app.listen(port, '0.0.0.0', () => console.log(`AQORA API listening on port ${port}`));
server.requestTimeout = Number(process.env.REQUEST_TIMEOUT_MS || 20_000);

const mongoUri = process.env.MONGODB_URI;
if (mongoUri) {
  mongoose.connect(mongoUri).catch((error) => console.error('MongoDB connection failed:', error.message));
}

export { app };
