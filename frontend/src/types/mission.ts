export type MissionDataStatus =
  | 'LIVE'
  | 'CACHED'
  | 'HISTORICAL'
  | 'PROPAGATED'
  | 'SIMULATED'
  | 'UNAVAILABLE';

export type OrbitCategory = 'LEO' | 'MEO' | 'GEO' | 'OTHER';

export interface EarthLayer {
  name: string;
  status: MissionDataStatus;
  url_template: string;
  attribution: string;
}

export interface EarthResponse {
  coordinate_system: 'WGS84';
  imagery_source: string;
  layers: EarthLayer[];
  attribution: string;
}

export interface TemeState {
  coordinate_frame: 'TEME';
  position_km: [number, number, number];
  velocity_km_s: [number, number, number];
  propagated_at_utc: string;
  data_status: 'PROPAGATED';
  tle_age_hours: number;
}

export interface MissionSatellite {
  norad_id: number;
  name: string;
  category: OrbitCategory;
  period_minutes: number;
  epoch_utc: string;
  line1: string;
  line2: string;
}

export interface MissionSatelliteState extends MissionSatellite {
  source_status: 'LIVE' | 'CACHED';
  source_fetched_at_utc: string;
  state: TemeState | null;
  propagation_error: string | null;
}

export interface SatelliteListResponse {
  source: string;
  source_status: 'LIVE' | 'CACHED';
  source_fetched_at_utc: string;
  propagated_at_utc: string;
  total_available: number;
  returned: number;
  invalid_tle_count: number;
  message?: string | null;
  satellites: MissionSatelliteState[];
}

export interface OrbitSample {
  time_utc: string;
  position_km: [number, number, number];
  velocity_km_s: [number, number, number];
  coordinate_frame: 'TEME';
  data_status: 'PROPAGATED';
}

export interface MissionOrbitResponse {
  norad_id: number;
  object_name: string;
  source_status: 'LIVE' | 'CACHED';
  source_fetched_at_utc: string;
  trajectory: OrbitSample[];
}

export interface MissionConjunction {
  event_id: string;
  time_to_tca_days?: number | null;
  miss_distance_m?: number | null;
  relative_speed_m_s?: number | null;
  dataset_risk_score?: number | null;
  relative_position_r_m?: number | null;
  relative_position_t_m?: number | null;
  relative_position_n_m?: number | null;
  relative_velocity_r_m_s?: number | null;
  relative_velocity_t_m_s?: number | null;
  relative_velocity_n_m_s?: number | null;
}

export interface ConjunctionListResponse {
  source: string;
  data_status: 'HISTORICAL' | 'UNAVAILABLE';
  meaning: string;
  absolute_tca_available: boolean;
  object_norad_ids_available: boolean;
  total: number;
  events: MissionConjunction[];
  message?: string | null;
}

export interface MissionTimelineResponse {
  current_time_utc: string;
  time_scale: number;
  available_speeds: Array<1 | 10 | 60 | 100>;
  propagation_method: string;
  source_status: 'LIVE' | 'CACHED' | 'UNAVAILABLE';
}

export interface MissionDataSource {
  name: string;
  status: MissionDataStatus;
  description: string;
  fetched_at_utc?: string | null;
}

export interface MissionDataSourcesResponse {
  sources: MissionDataSource[];
}

export interface MissionLiveUpdate {
  timestamp_utc: string;
  satellite_source_status: 'CACHED' | 'UNAVAILABLE';
  satellite_source_fetched_at_utc?: string | null;
  dataset_available: boolean;
}
