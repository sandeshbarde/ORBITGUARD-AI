export type NavPageId =
  | 'mission-overview'
  | 'earth-explorer'
  | 'satellite-tracking'
  | 'conjunction-analysis'
  | 'collision-risk'
  | 'bayesian-uncertainty'
  | 'risk-calibration'
  | 'ood-detection'
  | 'maneuver-support'
  | 'dataset-explorer'
  | 'model-intelligence'
  | 'research-analytics'
  | 'system-settings';

export type AvailabilityStatus = 'available' | 'unavailable' | 'degraded' | 'unknown';

export interface HealthResponse {
  status: string;
  version?: string;
  timestamp_utc?: string;
  dataset_available: boolean;
  models_available: boolean;
  details?: Record<string, unknown>;
}

export interface DatasetSummaryResponse {
  available: boolean;
  message?: string;
  total_events?: number;
  total_rows?: number;
  train_rows?: number;
  test_rows?: number;
  feature_count?: number;
  high_risk_count?: number;
  mean_log_risk?: number;
  min_miss_distance_m?: number;
  time_span_days?: number;
  risk_distribution?: Array<{ bin: string; count: number }>;
  trend_series?: Array<{ label: string; mean_risk: number; count: number }>;
}

export interface DatasetValidationResponse {
  available: boolean;
  message?: string;
  passed?: boolean;
  checks?: Array<{
    name: string;
    status: 'pass' | 'warn' | 'fail';
    detail: string;
  }>;
  missingness_top?: Array<{
    column: string;
    missing_pct: number;
  }>;
  schema_columns?: Array<{
    name: string;
    dtype: string;
    non_null_pct?: number;
  }>;
}

export interface ConjunctionEvent {
  event_id: string | number;
  time_to_tca?: number;
  miss_distance?: number;
  relative_speed?: number;
  risk?: number;
  max_risk_estimate?: number;
  c_rcs_estimate?: number;
  t_rcs_estimate?: number;
  c_sigma_r?: number;
  c_sigma_t?: number;
  c_sigma_n?: number;
  t_sigma_r?: number;
  t_sigma_t?: number;
  t_sigma_n?: number;
  geocentric_latitude?: number;
  azimuth?: number;
  elevation?: number;
  [key: string]: unknown;
}

export interface EventsListResponse {
  available: boolean;
  message?: string;
  events: ConjunctionEvent[];
  total: number;
  page: number;
  page_size: number;
}

export interface EventDetailResponse {
  available: boolean;
  message?: string;
  event?: ConjunctionEvent;
  history?: Array<Record<string, unknown>>;
}

export interface PredictRequest {
  event_id?: string | number;
  features?: Record<string, number>;
  model_name?: string;
}

export interface PredictResponse {
  available: boolean;
  message?: string;
  model_name?: string;
  predicted_log_risk?: number;
  risk_category?: 'LOW' | 'MODERATE' | 'HIGH' | 'CRITICAL' | 'UNKNOWN';
  note?: string;
  feature_importance?: Array<{ feature: string; importance: number }>;
  residuals?: Array<{ actual: number; predicted: number; residual: number }>;
}

export interface UncertaintyRequest {
  event_id?: string | number;
  features?: Record<string, number>;
  confidence_level?: number;
}

export interface UncertaintyResponse {
  available: boolean;
  message?: string;
  predicted_log_risk?: number;
  epistemic_std?: number;
  aleatoric_std?: number;
  total_std?: number;
  interval_lower?: number;
  interval_upper?: number;
  confidence_level?: number;
  samples?: number[];
}

export interface OodDetectRequest {
  event_id?: string | number;
  features?: Record<string, number>;
}

export type OodStatus = 'In-distribution' | 'Possible OOD' | 'High OOD' | 'Not evaluated';

export interface OodDetectResponse {
  available: boolean;
  message?: string;
  ood_status: OodStatus;
  mahalanobis_distance?: number;
  isolation_forest_score?: number;
  threshold?: number;
  note?: string;
  top_drifted_features?: Array<{
    feature: string;
    z_score: number;
    value?: number;
  }>;
}

export interface ModelInfo {
  name: string;
  available: boolean;
  type?: string;
  rmse?: number;
  mae?: number;
  r2?: number;
  calibration_slope?: number;
  calibration_intercept?: number;
  interval_coverage?: number;
  trained_at?: string;
}

export interface ModelsResponse {
  available: boolean;
  message?: string;
  models: ModelInfo[];
}

export type ManagedModelLoadStatus = 'loaded' | 'not_loaded' | 'loading' | 'error';

export interface ManagedModelStatus {
  id: string;
  name: string;
  description: string;
  status: ManagedModelLoadStatus;
  artifact_path: string;
  artifact_exists: boolean | null;
  model_version?: string | null;
  last_loaded_utc?: string | null;
  last_load_duration_ms?: number | null;
  last_inference_duration_ms?: number | null;
  inference_count?: number;
  validation_status: string;
  prediction_capability: string;
  training_status: string;
  training_message: string;
  training_run_count: number;
  last_training_utc?: string | null;
  validation_strategy?: string | null;
  reason?: string | null;
}

export interface ModelManagementStatusResponse {
  status: string;
  model_count: number;
  loaded_count: number;
  models: ManagedModelStatus[];
  message?: string | null;
}

export interface ModelHealthResponse {
  status: string;
  backend_status: 'online';
  registry_status: 'available';
  model_count: number;
  loaded_count: number;
  artifact_count: number;
  error_count: number;
  checked_at_utc: string;
}

export interface EndpointPerformance {
  route: string;
  request_count: number;
  average_duration_ms: number;
  max_duration_ms: number;
  failure_rate_percent: number;
  average_response_bytes?: number | null;
}

export interface ModelPerformance {
  id: string;
  name: string;
  status: string;
  last_load_duration_ms?: number | null;
  last_inference_duration_ms?: number | null;
  inference_count: number;
}

export interface PerformanceResponse {
  generated_at_utc: string;
  sample_count: number;
  failed_request_count: number;
  failure_rate_percent?: number | null;
  average_response_ms?: number | null;
  average_response_bytes?: number | null;
  active_requests: number;
  slowest_endpoints: EndpointPerformance[];
  process_cpu_percent?: number | null;
  process_memory_mb?: number | null;
  database_status: string;
  models: ModelPerformance[];
}

export interface ExperimentRun {
  run_id: string;
  model_name: string;
  experiment_type?: string;
  rmse?: number;
  mae?: number;
  r2?: number;
  ece?: number;
  coverage?: number;
  timestamp?: string;
  status?: string;
}

export interface ExperimentsResponse {
  available: boolean;
  message?: string;
  runs: ExperimentRun[];
}

export interface OrbitVector3 {
  x: number;
  y: number;
  z: number;
}

export interface OrbitDataResponse {
  available: boolean;
  synthetic_demo: boolean;
  message?: string;
  event_id?: string | number;
  time_to_tca_hours?: number;
  miss_distance_m?: number;
  relative_speed_mps?: number;
  object_a_orbit?: OrbitVector3[];
  object_b_orbit?: OrbitVector3[];
  object_a_pos?: OrbitVector3;
  object_b_pos?: OrbitVector3;
  closest_approach_a?: OrbitVector3;
  closest_approach_b?: OrbitVector3;
  covariance_radii_a?: OrbitVector3 | null;
  covariance_radii_b?: OrbitVector3 | null;
}

export interface ScenarioCompareRequest {
  event_id?: string | number;
  delta_v_mps?: number;
  lead_time_hours?: number;
  direction?: 'prograde' | 'retrograde' | 'normal' | 'radial';
}

export interface ScenarioCompareResponse {
  available: boolean;
  message?: string;
  baseline_miss_distance_m?: number;
  scenario_miss_distance_m?: number;
  baseline_log_risk?: number;
  scenario_log_risk?: number;
  assumptions?: string[];
  disclaimer?: string;
}

export interface ResearchMetricsResponse {
  available: boolean;
  message?: string;
  metrics?: {
    rmse?: number;
    mae?: number;
    r2?: number;
    calibration_slope?: number;
    calibration_intercept?: number;
    interval_coverage_90?: number;
    ood_auroc?: number;
  };
  calibration_curve?: Array<{
    predicted_bin: number;
    observed_mean: number;
    ideal: number;
  }>;
  summary_notes?: string[];
}
