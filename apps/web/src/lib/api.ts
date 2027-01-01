/**
 * OpenFarm API client.
 *
 * Handles JWT token lifecycle (mint / cache / re-mint) and X-Org-Id header injection.
 * All methods return typed responses; throws on HTTP errors.
 */

const API_BASE = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000/v1";

let cachedToken: string | null = null;
let tokenExpiresAt: number = 0;

/** Mint (or re-use) an API JWT via the NextAuth bridge endpoint. */
async function getToken(): Promise<string> {
    const now = Date.now();
    // Re-use if >60s remaining
    if (cachedToken && tokenExpiresAt - now > 60_000) {
        return cachedToken;
    }

    const res = await fetch("/api/auth/token", { method: "POST" });
    if (!res.ok) {
        throw new Error("Failed to mint API token - are you signed in?");
    }
    const data = await res.json();
    cachedToken = data.token;
    tokenExpiresAt = new Date(data.expires_at).getTime();
    return cachedToken!;
}

/** Get the currently selected org ID from localStorage. */
export function getOrgId(): string | null {
    if (typeof window === "undefined") return null;
    return localStorage.getItem("openfarm_org_id");
}

export function setOrgId(orgId: string) {
    if (typeof window !== "undefined") {
        localStorage.setItem("openfarm_org_id", orgId);
    }
}

export class ApiError extends Error {
    status: number;
    detail: string;
    constructor(status: number, detail: string) {
        super(detail);
        this.status = status;
        this.detail = detail;
    }
}

/** Core fetch wrapper - adds Authorization + X-Org-Id headers. */
async function apiFetch<T>(
    path: string,
    opts: RequestInit & { orgId?: string | null; skipOrg?: boolean } = {},
): Promise<T> {
    const { orgId, skipOrg, ...fetchOpts } = opts;
    const token = await getToken();
    const headers: Record<string, string> = {
        Authorization: `Bearer ${token}`,
        ...(fetchOpts.headers as Record<string, string>),
    };

    const org = orgId ?? getOrgId();
    if (org && !skipOrg) {
        headers["X-Org-Id"] = org;
    }

    // Don't set Content-Type for FormData
    if (!(fetchOpts.body instanceof FormData) && !headers["Content-Type"]) {
        headers["Content-Type"] = "application/json";
    }

    const res = await fetch(`${API_BASE}${path}`, { ...fetchOpts, headers });

    if (!res.ok) {
        let detail = res.statusText;
        try {
            const body = await res.json();
            detail = body.detail || JSON.stringify(body);
        } catch { }
        throw new ApiError(res.status, detail);
    }

    if (res.status === 204) return undefined as T;
    return res.json();
}

// ── Types ────────────────────────────────────────────────────────────

export interface Paginated<T> {
    items: T[];
    total: number;
    limit: number;
    offset: number;
}

export interface Org {
    id: string;
    name: string;
    created_by: string;
    created_at: string;
}

export interface OrgDetail extends Org {
    member_count: number;
    farm_count: number;
    field_count: number;
}

/** Blast radius of a workspace deletion, shown before the owner confirms. */
export interface OrgDeletionImpact {
    farm_count: number;
    field_count: number;
    history_months: number;
    scouting_count: number;
}

export interface OrgBrief {
    id: string;
    name: string;
    role: string;
}

export interface UserMe {
    id: string;
    email: string;
    name: string;
    avatar_url: string | null;
    created_at: string;
    orgs: OrgBrief[];
}

export interface Member {
    id: string;
    user_id: string;
    email: string;
    name: string;
    role: string;
    created_at: string;
}

export interface Invite {
    id: string;
    org_id: string;
    email: string;
    role: string;
    status: string;
    invited_by_name: string | null;
    created_at: string;
}

export interface Farm {
    id: string;
    org_id: string;
    name: string;
    country: string | null;
    region: string | null;
    timezone: string | null;
    created_at: string;
    updated_at: string;
}

export interface Field {
    id: string;
    org_id: string;
    farm_id: string;
    name: string;
    geom: GeoJSON.Geometry | null;
    area_ha: number | null;
    crop_type: string | null;
    season: string | null;
    tags: string[] | null;
    created_by: string;
    created_at: string;
    updated_at: string;
}

export interface FieldImportResult {
    imported: number;
    errors: string[];
}

// ── Index Configuration ──────────────────────────────────────────────

export type IndexType = "NDVI" | "EVI" | "SAVI" | "NDWI" | "NDMI";

export interface IndexConfig {
    label: string;
    colormap: string;
    rescaleMin: number;
    rescaleMax: number;
    /** CSS background for legends - references the ramp tokens so the
        legend and the TiTiler colormap can never drift apart. */
    gradient: string;
    threshold: number;
}

export const INDEX_CONFIG: Record<IndexType, IndexConfig> = {
    NDVI: {
        label: "NDVI",
        colormap: "rdylgn",
        rescaleMin: -0.2,
        rescaleMax: 0.9,
        gradient: "var(--ramp-vegetation)",
        threshold: 0.3,
    },
    EVI: {
        label: "EVI",
        colormap: "rdylgn",
        rescaleMin: -0.2,
        rescaleMax: 0.8,
        gradient: "var(--ramp-vegetation)",
        threshold: 0.2,
    },
    SAVI: {
        label: "SAVI",
        colormap: "rdylgn",
        rescaleMin: -0.2,
        rescaleMax: 0.8,
        gradient: "var(--ramp-vegetation)",
        threshold: 0.25,
    },
    NDWI: {
        label: "NDWI",
        colormap: "rdbu",
        rescaleMin: -1.0,
        rescaleMax: 1.0,
        gradient: "var(--ramp-water)",
        threshold: -0.85,
    },
    NDMI: {
        label: "NDMI",
        colormap: "rdbu",
        rescaleMin: -0.6,
        rescaleMax: 0.8,
        gradient: "var(--ramp-water)",
        threshold: -0.1,
    },
};

export const ALL_INDEX_TYPES: IndexType[] = ["NDVI", "EVI", "SAVI", "NDWI", "NDMI"];

// ── Monitoring Types ─────────────────────────────────────────────────

export interface RasterLayer {
    id: string;
    field_id: string;
    layer_type: string;
    satellite: string;
    date: string;
    cog_uri: string;
    tile_url: string | null;
    min: number | null;
    max: number | null;
    params_json: Record<string, any> | null;
    provenance_json: Record<string, any> | null;
    created_at: string;
}

export interface FieldStat {
    id: string;
    field_id: string;
    date: string;
    mean: number | null;
    median: number | null;
    min: number | null;
    max: number | null;
    p10: number | null;
    p90: number | null;
    stddev: number | null;
    quality_score: number | null;
    created_at: string;
}

export interface NdviJob {
    id: string;
    field_id: string;
    type: string;
    status: string;
    progress_json: Record<string, any> | null;
    error: string | null;
    created_at: string;
    started_at: string | null;
    finished_at: string | null;
}

/** Open alert counts across the workspace, independent of paging. */
export interface AlertSummary {
    open_total: number;
    high: number;
    medium: number;
    low: number;
}

export interface Alert {
    id: string;
    field_id: string;
    date: string;
    severity: string;
    rule_name: string;
    rule_params_json: Record<string, any> | null;
    message: string;
    status: string;
    index_type: string | null;
    weather_context: Record<string, any> | null;
    soil_context: Record<string, any> | null;
    created_at: string;
    /** Resolved by the API at query time, not stored on the alert. Null
     *  when the field or farm has been deleted. */
    field_name: string | null;
    farm_id: string | null;
    farm_name: string | null;
}

// ── Scouting Types ───────────────────────────────────────────────

export interface ScoutingObservation {
    id: string;
    field_id: string;
    alert_id: string | null;
    geom_point: GeoJSON.Point | null;
    title: string;
    note: string | null;
    tags: string[] | null;
    photo_uri: string | null;
    weather_snapshot: Record<string, any> | null;
    created_by: string;
    created_at: string;
}

export interface ScoutingCreate {
    geom_point: { type: "Point"; coordinates: [number, number] };
    title: string;
    note?: string;
    tags?: string[];
    photo_uri?: string;
    alert_id?: string;
}

export interface ScoutingUpdate {
    title?: string;
    note?: string;
    tags?: string[];
}

// ── Weather Types ────────────────────────────────────────────────

export interface WeatherDaily {
    date: string;
    temperature_2m_min: number | null;
    temperature_2m_max: number | null;
    temperature_2m_mean: number | null;
    precipitation_sum: number | null;
    et0_fao_mm: number | null;
    soil_temperature_0cm: number | null;
    soil_temperature_6cm: number | null;
    soil_temperature_18cm: number | null;
    soil_temperature_54cm: number | null;
    soil_moisture_0_1cm: number | null;
    soil_moisture_1_3cm: number | null;
    soil_moisture_3_9cm: number | null;
    soil_moisture_9_27cm: number | null;
    soil_moisture_27_81cm: number | null;
    vapor_pressure_deficit: number | null;
    shortwave_radiation_sum: number | null;
    wind_speed_10m_max: number | null;
    cloud_cover_mean: number | null;
    gdd_daily: number | null;
    gdd_cumulative: number | null;
    water_balance_30d_mm: number | null;
    drought_index: number | null;
    heat_stress_flag: boolean | null;
}

export interface WeatherForecastDay {
    date: string;
    temperature_2m_min: number | null;
    temperature_2m_max: number | null;
    temperature_2m_mean: number | null;
    precipitation_sum: number | null;
    et0_fao_mm: number | null;
    wind_speed_10m_max: number | null;
    cloud_cover_mean: number | null;
}

export interface WeatherSummary {
    field_id: string;
    period_start: string;
    period_end: string;
    avg_temperature: number | null;
    min_temperature: number | null;
    max_temperature: number | null;
    total_precipitation: number | null;
    total_et0: number | null;
    water_deficit_mm: number | null;
    gdd_cumulative: number | null;
    frost_days: number;
    heat_stress_days: number;
    avg_soil_moisture_top: number | null;
    drought_index: number | null;
    data_source: string;
    last_updated: string | null;
}

export interface WeatherResponse {
    field_id: string;
    location: { latitude: number; longitude: number };
    data: WeatherDaily[];
    forecast: WeatherForecastDay[];
    summary: WeatherSummary;
}

// ── Detection Types ──────────────────────────────────────────────

export interface DetectedBoundary {
    id: string;
    org_id: string;
    job_id: string;
    geom: GeoJSON.Geometry | null;
    area_ha: number | null;
    confidence: number | null;
    status: string;
    detection_date: string | null;
    created_at: string;
}

export interface DetectionJob {
    job_id: string;
    status: string;
}

// ── Upload Types ─────────────────────────────────────────────────

export interface PresignedUpload {
    upload_url: string;
    object_key: string;
}

// ── Users ────────────────────────────────────────────────────────────

export const usersApi = {
    me: () => apiFetch<UserMe>("/users/me", { skipOrg: true }),
};

// ── Orgs ─────────────────────────────────────────────────────────────

export const orgsApi = {
    list: () => apiFetch<Org[]>("/orgs", { skipOrg: true }),
    get: (orgId: string) => apiFetch<OrgDetail>(`/orgs/${orgId}`, { orgId }),
    create: (name: string) => apiFetch<Org>("/orgs", { method: "POST", body: JSON.stringify({ name }), skipOrg: true }),
    update: (orgId: string, name: string) => apiFetch<Org>(`/orgs/${orgId}`, { method: "PATCH", body: JSON.stringify({ name }), orgId }),
    members: (orgId: string) => apiFetch<Paginated<Member>>(`/orgs/${orgId}/members`, { orgId }),
    changeMemberRole: (orgId: string, userId: string, role: string) =>
        apiFetch(`/orgs/${orgId}/members/${userId}`, { method: "PATCH", body: JSON.stringify({ role }), orgId }),
    removeMember: (orgId: string, userId: string) =>
        apiFetch(`/orgs/${orgId}/members/${userId}`, { method: "DELETE", orgId }),
    invite: (orgId: string, email: string, role: string) =>
        apiFetch<Invite>(`/orgs/${orgId}/invites`, { method: "POST", body: JSON.stringify({ email, role }), orgId }),
    listInvites: (orgId: string, status = "pending") =>
        apiFetch<Invite[]>(`/orgs/${orgId}/invites?status=${status}`, { orgId }),
    cancelInvite: (orgId: string, inviteId: string) =>
        apiFetch(`/orgs/${orgId}/invites/${inviteId}`, { method: "DELETE", orgId }),
    transferOwnership: (orgId: string, newOwnerUserId: string) =>
        apiFetch(`/orgs/${orgId}/transfer-ownership`, { method: "POST", body: JSON.stringify({ new_owner_user_id: newOwnerUserId }), orgId }),
    auditEvents: (orgId: string, limit = 50, offset = 0) =>
        apiFetch<Paginated<any>>(`/orgs/${orgId}/audit-events?limit=${limit}&offset=${offset}`, { orgId }),
    /** What deleting this workspace would take with it. Owner only. */
    deletionImpact: (orgId: string) =>
        apiFetch<OrgDeletionImpact>(`/orgs/${orgId}/deletion-impact`, { orgId }),
    /** Soft-delete the workspace and cascade to its farms and fields. Owner only. */
    delete: (orgId: string) =>
        apiFetch<void>(`/orgs/${orgId}`, { method: "DELETE", orgId }),
};

// ── Farms ────────────────────────────────────────────────────────────

export const farmsApi = {
    list: (limit = 50, offset = 0) =>
        apiFetch<Paginated<Farm>>(`/farms?limit=${limit}&offset=${offset}`),
    get: (farmId: string) => apiFetch<Farm>(`/farms/${farmId}`),
    create: (data: { name: string; country?: string; region?: string; timezone?: string }) =>
        apiFetch<Farm>("/farms", { method: "POST", body: JSON.stringify(data) }),
    update: (farmId: string, data: { name?: string; country?: string; region?: string; timezone?: string }) =>
        apiFetch<Farm>(`/farms/${farmId}`, { method: "PUT", body: JSON.stringify(data) }),
    delete: (farmId: string) =>
        apiFetch(`/farms/${farmId}`, { method: "DELETE" }),
    fields: (farmId: string, limit = 200, offset = 0) =>
        apiFetch<Paginated<Field>>(`/farms/${farmId}/fields?limit=${limit}&offset=${offset}`),
};

// ── Fields ───────────────────────────────────────────────────────────

export const fieldsApi = {
    get: (fieldId: string) => apiFetch<Field>(`/fields/${fieldId}`),
    create: (data: { farm_id: string; name: string; geom: any; crop_type?: string; season?: string; tags?: string[] }) =>
        apiFetch<Field>("/fields", { method: "POST", body: JSON.stringify(data) }),
    update: (fieldId: string, data: { name?: string; geom?: any; crop_type?: string; season?: string; tags?: string[] }) =>
        apiFetch<Field>(`/fields/${fieldId}`, { method: "PUT", body: JSON.stringify(data) }),
    delete: (fieldId: string) =>
        apiFetch(`/fields/${fieldId}`, { method: "DELETE" }),
    import: (farmId: string, file: File) => {
        const formData = new FormData();
        formData.append("file", file);
        return apiFetch<FieldImportResult>(`/fields/import?farm_id=${farmId}`, { method: "POST", body: formData });
    },
    backfillIndices: (fieldId: string, months = 24) =>
        apiFetch<{ field_id: string; status: string; message: string }>(
            `/fields/${fieldId}/backfill-indices`,
            { method: "POST", body: JSON.stringify({ months }) },
        ),
    backfillStatus: (fieldId: string) =>
        apiFetch<{ field_id: string; has_active_backfill: boolean; pending_jobs: number; running_jobs: number; completed_jobs: number }>(
            `/fields/${fieldId}/backfill-status`,
        ),
};

// ── Monitoring ───────────────────────────────────────────────────────

export const monitoringApi = {
    layers: (fieldId: string, type: IndexType = "NDVI", limit = 50) =>
        apiFetch<Paginated<RasterLayer>>(`/fields/${fieldId}/layers?type=${type}&limit=${limit}`),
    stats: (fieldId: string, type: IndexType = "NDVI", limit = 200) =>
        apiFetch<Paginated<FieldStat>>(`/fields/${fieldId}/stats?type=${type}&limit=${limit}`),
    layerTypes: (fieldId: string) =>
        apiFetch<string[]>(`/fields/${fieldId}/layers/types`),
};

// ── Jobs ─────────────────────────────────────────────────────────────

export const jobsApi = {
    createNdvi: (fieldId: string, dateFrom: string, dateTo: string) =>
        apiFetch<NdviJob>(`/fields/${fieldId}/jobs/ndvi`, {
            method: "POST",
            body: JSON.stringify({ date_from: dateFrom, date_to: dateTo }),
        }),
    createIndex: (fieldId: string, indexType: IndexType, dateFrom: string, dateTo: string, params?: { savi_l?: number }) =>
        apiFetch<NdviJob>(`/fields/${fieldId}/jobs/index`, {
            method: "POST",
            body: JSON.stringify({ index_type: indexType.toLowerCase(), date_from: dateFrom, date_to: dateTo, ...params }),
        }),
    get: (jobId: string) => apiFetch<NdviJob>(`/jobs/${jobId}`),
};

// ── Alerts ───────────────────────────────────────────────────────────

export const alertsApi = {
    list: (opts: { status?: string; severity?: string; limit?: number; offset?: number } = {}) => {
        const params = new URLSearchParams();
        if (opts.status) params.set("status", opts.status);
        if (opts.severity) params.set("severity", opts.severity);
        params.set("limit", String(opts.limit ?? 50));
        params.set("offset", String(opts.offset ?? 0));
        return apiFetch<Paginated<Alert>>(`/alerts?${params}`);
    },
    /** Open counts by severity across the workspace, for the summary cards. */
    summary: () => apiFetch<AlertSummary>("/alerts/summary"),
    listForField: (fieldId: string, limit = 50, indexType?: string) => {
        const params = new URLSearchParams({ field_id: fieldId, limit: String(limit) });
        if (indexType) params.set("index_type", indexType);
        return apiFetch<Paginated<Alert>>(`/alerts?${params}`);
    },
    listForFarm: (farmId: string, limit = 50) =>
        apiFetch<Paginated<Alert>>(`/alerts?farm_id=${farmId}&limit=${limit}`),
    update: (alertId: string, data: { status: string }) =>
        apiFetch<Alert>(`/alerts/${alertId}`, { method: "PATCH", body: JSON.stringify(data) }),
};

// ── Scouting ─────────────────────────────────────────────────────

export const scoutingApi = {
    list: (fieldId: string, limit = 50, offset = 0) =>
        apiFetch<Paginated<ScoutingObservation>>(
            `/fields/${fieldId}/scouting?limit=${limit}&offset=${offset}`,
        ),
    create: (fieldId: string, data: ScoutingCreate) =>
        apiFetch<ScoutingObservation>(`/fields/${fieldId}/scouting`, {
            method: "POST",
            body: JSON.stringify(data),
        }),
    update: (fieldId: string, obsId: string, data: ScoutingUpdate) =>
        apiFetch<ScoutingObservation>(`/fields/${fieldId}/scouting/${obsId}`, {
            method: "PATCH",
            body: JSON.stringify(data),
        }),
    delete: (fieldId: string, obsId: string) =>
        apiFetch(`/fields/${fieldId}/scouting/${obsId}`, { method: "DELETE" }),
};

// ── Detection ────────────────────────────────────────────────────

export const detectionApi = {
    trigger: (orgId: string, bbox: number[], farmId: string, windowA?: string, windowB?: string) =>
        apiFetch<DetectionJob>(`/orgs/${orgId}/detect-boundaries`, {
            method: "POST",
            body: JSON.stringify({
                bbox,
                farm_id: farmId,
                ...(windowA && { window_a: windowA }),
                ...(windowB && { window_b: windowB }),
            }),
        }),
    list: (orgId: string, params?: { job_id?: string; status?: string; limit?: number; offset?: number }) => {
        const q = new URLSearchParams();
        if (params?.job_id) q.set("job_id", params.job_id);
        if (params?.status) q.set("status", params.status);
        if (params?.limit) q.set("limit", String(params.limit));
        if (params?.offset) q.set("offset", String(params.offset));
        const qs = q.toString();
        return apiFetch<Paginated<DetectedBoundary>>(
            `/orgs/${orgId}/detected-boundaries${qs ? `?${qs}` : ""}`,
        );
    },
    accept: (orgId: string, boundaryId: string, name: string, farmId: string, geom?: GeoJSON.Geometry) =>
        apiFetch<{ field_id: string; area_ha: number }>(
            `/orgs/${orgId}/detected-boundaries/${boundaryId}/accept`,
            {
                method: "POST",
                body: JSON.stringify({
                    name,
                    farm_id: farmId,
                    ...(geom && { geom }),
                }),
            },
        ),
    discard: (orgId: string, boundaryId: string) =>
        apiFetch(`/orgs/${orgId}/detected-boundaries/${boundaryId}/discard`, {
            method: "POST",
        }),
};

// ── Weather ──────────────────────────────────────────────────────

export interface WeatherWindowMetrics {
    window_days: number;
    period_start: string;
    period_end: string;
    available: boolean;
    coverage_days: number;
    expected_days: number;
    missing_days: number;
    temp_mean_c: number | null;
    temp_min_c: number | null;
    temp_max_c: number | null;
    precip_sum_mm: number | null;
    rain_days: number | null;
    dry_days: number | null;
    rh_mean_pct: number | null;
    wind_speed_max_mean_kmh: number | null;
    solar_radiation_sum_mj_m2: number | null;
    et0_sum_mm: number | null;
    water_balance_mm: number | null;
    vpd_mean_kpa: number | null;
    gdd_sum_c_days: number | null;
    soil_temp_0_7cm_mean_c: number | null;
    soil_moisture_0_7cm_mean: number | null;
    soil_moisture_7_28cm_mean: number | null;
    soil_moisture_28_100cm_mean: number | null;
    heat_stress_days_gt35c: number | null;
    cold_exposure_days_lt10c: number | null;
    frost_days_lt0c: number | null;
}

export interface WeatherWindowsResponse {
    field_id: string;
    reference_date: string;
    source: string;
    source_type: string;
    spatial_resolution_km: number;
    regional_disclaimer: string;
    windows: Record<string, WeatherWindowMetrics>;
}

export interface FieldTerrain {
    field_id: string;
    dem_source: string;
    crs_epsg: number;
    resolution_m: number;
    local_context_km: number;
    elevation_m: number | null;
    elevation_median_m: number | null;
    elevation_min_m: number | null;
    elevation_max_m: number | null;
    elevation_stddev_m: number | null;
    relief_m: number | null;
    slope_deg: number | null;
    slope_pct: number | null;
    aspect_deg: number | null;
    northness: number | null;
    eastness: number | null;
    tri_m: number | null;
    tpi_150m: number | null;
    tpi_300m: number | null;
    profile_curvature: number | null;
    plan_curvature: number | null;
    mean_curvature: number | null;
    twi_mean: number | null;
    landform_class: string | null;
    drainage_proxy_label: string | null;
    warnings: string[];
    computed_at: string | null;
}

export const weatherApi = {
    get: (fieldId: string, startDate: string, endDate: string, includeForecast = true) =>
        apiFetch<WeatherResponse>(
            `/fields/${fieldId}/weather?start_date=${startDate}&end_date=${endDate}&include_forecast=${includeForecast}`,
        ),
    summary: (fieldId: string, days = 30) =>
        apiFetch<WeatherSummary>(`/fields/${fieldId}/weather/summary?days=${days}`),
    windows: (fieldId: string, referenceDate?: string) =>
        apiFetch<WeatherWindowsResponse>(
            `/fields/${fieldId}/weather/windows${referenceDate ? `?reference_date=${encodeURIComponent(referenceDate)}` : ""}`,
        ),
    backfill: (fieldId: string, days = 90) =>
        apiFetch<{ field_id: string; status: string; message: string }>(
            `/fields/${fieldId}/weather/backfill`,
            { method: "POST", body: JSON.stringify({ days }) },
        ),
};

export const terrainApi = {
    get: (fieldId: string, refresh = false) =>
        apiFetch<FieldTerrain>(`/fields/${fieldId}/terrain${refresh ? "?refresh=true" : ""}`),
    refresh: (fieldId: string) =>
        apiFetch<FieldTerrain>(`/fields/${fieldId}/terrain/refresh`, { method: "POST" }),
};

// ── Share Types ──────────────────────────────────────────────────

export interface ShareLink {
    id: string;
    field_id: string;
    token: string;
    scope: string;
    expires_at: string | null;
    created_at: string;
}

export interface ShareReport {
    field: {
        id: string;
        name: string;
        area_ha: number | null;
        crop_type: string | null;
        geom: GeoJSON.Geometry | null;
    };
    latest_layer: RasterLayer | null;
    layers_by_type: Record<string, RasterLayer>;
    available_index_types: string[];
    stats: FieldStat[];
    stats_by_type: Record<string, FieldStat[]>;
    alerts: Alert[];
    scouting: ScoutingObservation[];
    weather_summary: Record<string, any> | null;
    weather_data: WeatherDaily[];
    soil_summary: Record<string, any> | null;
}

// ── Uploads ──────────────────────────────────────────────────────

const MINIO_URL = process.env.NEXT_PUBLIC_MINIO_URL || "http://localhost:9000/openfarm";

export const uploadsApi = {
    presign: (filename: string, contentType = "image/jpeg") =>
        apiFetch<PresignedUpload>("/uploads/presign", {
            method: "POST",
            body: JSON.stringify({ filename, content_type: contentType }),
        }),
    /** Upload file to MinIO via presigned URL, returns the object key. */
    async upload(file: File): Promise<string> {
        const ext = file.name.split(".").pop() || "jpg";
        const ct = file.type || "image/jpeg";
        const { upload_url, object_key } = await this.presign(file.name, ct);
        // PUT directly to MinIO (presigned URL)
        // Do NOT send Content-Type header - it's not part of the signed
        // headers so MinIO would reject the request with 403.
        const res = await fetch(upload_url, {
            method: "PUT",
            body: file,
        });
        if (!res.ok) throw new Error("Upload failed");
        return object_key;
    },
};

/** Construct a public URL for a photo stored in MinIO. */
export function getPhotoUrl(objectKey: string): string {
    return `${MINIO_URL}/${objectKey}`;
}

// ── Soil Types ───────────────────────────────────────────────────

export interface SoilLayer {
    depth_top_cm: number;
    depth_bottom_cm: number;
    sand_pct: number | null;
    silt_pct: number | null;
    clay_pct: number | null;
    ph: number | null;
    soc_g_kg: number | null;
    bd_kg_dm3: number | null;
    cec_cmol_kg: number | null;
    nitrogen_g_kg: number | null;
    cfvo_pct: number | null;
    fc_vol_pct: number | null;
    wp_vol_pct: number | null;
    awc_mm: number | null;
    ksat_cm_day: number | null;
    texture_class: string | null;
    sand_q05: number | null;
    sand_q95: number | null;
    clay_q05: number | null;
    clay_q95: number | null;
    ph_q05: number | null;
    ph_q95: number | null;
    soc_q05: number | null;
    soc_q95: number | null;
    ksat_q05: number | null;
    ksat_q95: number | null;
}

export interface SoilProfile {
    id: string;
    field_id: string;
    source: string;
    source_resolution_m: number | null;
    fetched_at: string;
    layers: SoilLayer[];
}

export interface SoilFieldSummary {
    id: string;
    field_id: string;
    dominant_texture: string | null;
    avg_ph: number | null;
    total_soc_stock_t_ha: number | null;
    rootzone_awc_mm: number | null;
    drainage_class: string | null;
    acidification_risk: number | null;
    compaction_risk: number | null;
    leaching_risk: number | null;
    rooting_constraint: number | null;
    waterlogging_risk: number | null;
    topsoil_soc_stock_t_ha: number | null;
    data_quality_score: number | null;
    computed_at: string;
}

export interface SoilRefreshResponse {
    field_id: string;
    job_id: string;
    status: string;
    message: string;
}

// Intelligence response types

export interface SamplingZoneFeature {
    type: "Feature";
    geometry: GeoJSON.Geometry;
    properties: Record<string, any>;
}

export interface SamplingZonesResponse {
    type: "FeatureCollection";
    features: SamplingZoneFeature[];
}

export interface CropSuitabilityItem {
    crop: string;
    name: string;
    score: number;
    rating: string;
    limiting_factors: string[];
    recommended_season?: string;
}

export interface CropSuitabilityResponse {
    crops: CropSuitabilityItem[];
    field_crop_type: string | null;
    field_crop_suitability: CropSuitabilityItem | null;
    weather_available: boolean;
    is_preliminary?: boolean;
    season?: string;
    irrigated?: boolean;
    message: string | null;
    disclaimer?: string;
}

export interface NutrientContextResponse {
    zone_class: string;
    confidence: number;
    rule_score?: number;
    input_data_quality?: number | null;
    classification_basis?: string;
    factors: string[];
    interpretation: string;
    disclaimer: string;
}

export interface CarbonEstimateResponse {
    current_soc_stock_t_ha: number | null;
    topsoil_soc_stock_t_ha: number | null;
    estimated_soc_saturation_t_ha: number | null;
    saturation_pct: number | null;
    sequestration_potential_low_t_ha: number | null;
    sequestration_potential_high_t_ha: number | null;
    climate_zone: string | null;
    status?: string;
    unavailable_reason?: string | null;
    disclaimer: string;
}

export interface SoilWeatherStressResponse {
    status: string;
    severity: number;
    moisture_status: string;
    awc_rootzone_mm: number | null;
    water_balance_30d_mm: number | null;
    factors: string[];
}

export interface ShcNutrientMedianStats {
    n: number;
    median: number;
    p25: number;
    p75: number;
    min: number;
    max: number;
    unit: string;
    ml_tier: string;
}

export interface ShcVillageAggregateSummary {
    year: string;
    state_name: string;
    district_name: string;
    block_name: string;
    village_name: string;
    village_code: string;
    spatial_granularity: string;
    has_gps: boolean;
    total_macro_samples: number | null;
    n_low: number | null;
    n_medium: number | null;
    n_high: number | null;
    p_low: number | null;
    p_medium: number | null;
    p_high: number | null;
    k_low: number | null;
    k_medium: number | null;
    k_high: number | null;
    oc_low: number | null;
    oc_medium: number | null;
    oc_high: number | null;
    ph_acidic: number | null;
    ph_neutral: number | null;
    ph_alkaline: number | null;
    source: string;
    licence: string;
}

export interface ShcFieldContextResponse {
    field_id: string;
    field_centroid: { latitude: number; longitude: number };
    search_radius_km: number;
    slusi_sample_count: number;
    slusi_ml_eligible_count: number;
    nearest_sample_km: number | null;
    cycles: Record<string, number>;
    districts_in_radius: Array<{
        state_code: string;
        state_name: string | null;
        district_code: string;
        district_name: string | null;
        count: number;
    }>;
    nutrient_medians: Record<string, ShcNutrientMedianStats>;
    village_aggregates: ShcVillageAggregateSummary[];
    p_and_k_advisory: string;
    sources: string[];
    limitations: string[];
    separation_notice: string;
}

export const soilApi = {
    get: (fieldId: string) =>
        apiFetch<SoilProfile>(`/fields/${fieldId}/soil`),
    getSummary: (fieldId: string) =>
        apiFetch<SoilFieldSummary>(`/fields/${fieldId}/soil/summary`),
    refresh: (fieldId: string) =>
        apiFetch<SoilRefreshResponse>(`/fields/${fieldId}/soil/refresh`, {
            method: "POST",
        }),
    getSamplingZones: (fieldId: string) =>
        apiFetch<SamplingZonesResponse>(`/fields/${fieldId}/soil/sampling-zones`),
    getCropSuitability: (fieldId: string, season: string = "all", irrigated: boolean = true) =>
        apiFetch<CropSuitabilityResponse>(
            `/fields/${fieldId}/soil/crop-suitability?season=${encodeURIComponent(season)}&irrigated=${irrigated}`,
        ),
    getNutrientContext: (fieldId: string) =>
        apiFetch<NutrientContextResponse>(`/fields/${fieldId}/soil/nutrient-context`),
    getCarbon: (fieldId: string) =>
        apiFetch<CarbonEstimateResponse>(`/fields/${fieldId}/soil/carbon`),
    getWeatherStress: (fieldId: string) =>
        apiFetch<SoilWeatherStressResponse>(`/fields/${fieldId}/soil/weather-stress`),
    getShcContext: (fieldId: string, radiusKm: number = 25) =>
        apiFetch<ShcFieldContextResponse>(`/fields/${fieldId}/soil/shc-context?radius_km=${radiusKm}`),
};

// ── Sentinel-1 SAR ───────────────────────────────────────────────

export interface SarSceneDiscoveryItem {
    scene_id: string;
    date: string;
    datetime: string | null;
    platform: string | null;
    instrument_mode: string;
    orbit_state: "ascending" | "descending" | string;
    relative_orbit: number | null;
    absolute_orbit: number | null;
    resolution_m: number;
    polarizations: string[];
}

export interface SarObservation {
    id: string;
    field_id: string;
    scene_id: string;
    acquisition_date: string;
    acquisition_datetime: string | null;
    platform: string | null;
    instrument_mode: string;
    orbit_state: string;
    relative_orbit: number | null;
    absolute_orbit: number | null;
    incidence_angle_deg: number | null;
    spatial_resolution_m: number;
    polarizations: string;
    vv_linear_mean: number | null;
    vh_linear_mean: number | null;
    vv_db_mean: number | null;
    vv_db_median: number | null;
    vv_db_stddev: number | null;
    vh_db_mean: number | null;
    vh_db_median: number | null;
    vh_db_stddev: number | null;
    vv_vh_ratio_linear: number | null;
    vh_vv_ratio_linear: number | null;
    vv_vh_diff_db: number | null;
    rvi_mean: number | null;
    rvi_median: number | null;
    rvi_p10: number | null;
    rvi_p90: number | null;
    rvi_stddev: number | null;
    delta_vv_db: number | null;
    delta_vh_db: number | null;
    delta_rvi: number | null;
    valid_pixel_pct: number | null;
    radar_vegetation_proxy: string | null;
    radar_moisture_proxy: string | null;
    vv_tile_url: string | null;
    vh_tile_url: string | null;
    rvi_tile_url: string | null;
    provider: string;
    preprocessing_summary: string;
    speckle_filter: string;
}

export interface SarTimeSeriesResponse {
    field_id: string;
    count: number;
    orbits_present: Array<{ orbit_state: string; relative_orbit: number | null; count: number }>;
    provider_info: {
        name: string;
        licence: string;
        backscatter_convention: string;
        native_domain: string;
        applied_upstream: string[];
        applied_downstream: string[];
    };
    scientific_disclaimer: string;
    items: SarObservation[];
}

export const sarApi = {
    scenes: (fieldId: string, dateFrom?: string, dateTo?: string, orbitState?: string) => {
        const params = new URLSearchParams();
        if (dateFrom) params.set("date_from", dateFrom);
        if (dateTo) params.set("date_to", dateTo);
        if (orbitState) params.set("orbit_state", orbitState);
        const qs = params.toString();
        return apiFetch<SarSceneDiscoveryItem[]>(`/fields/${fieldId}/sar/scenes${qs ? `?${qs}` : ""}`);
    },
    triggerJob: (fieldId: string, opts: { date_from?: string; date_to?: string; orbit_state?: string } = {}) =>
        apiFetch<{ field_id: string; job_id: string; status: string; message: string }>(
            `/fields/${fieldId}/jobs/sar`,
            { method: "POST", body: JSON.stringify(opts) },
        ),
    timeseries: (fieldId: string, opts: { orbit_state?: string; limit?: number } = {}) => {
        const params = new URLSearchParams();
        if (opts.orbit_state) params.set("orbit_state", opts.orbit_state);
        if (opts.limit) params.set("limit", String(opts.limit));
        const qs = params.toString();
        return apiFetch<SarTimeSeriesResponse>(`/fields/${fieldId}/sar/timeseries${qs ? `?${qs}` : ""}`);
    },
    multimodalPilot: (fieldId: string, referenceDate?: string) =>
        apiFetch<Record<string, any>>(
            `/fields/${fieldId}/sar/multimodal-pilot${referenceDate ? `?reference_date=${encodeURIComponent(referenceDate)}` : ""}`,
        ),
};

// ── Landsat 8/9 C2 L2 & Thermal LST ──────────────────────────────

export interface LandsatSceneDiscoveryItem {
    scene_id: string;
    date: string;
    datetime: string | null;
    platform: string;
    wrs_path: number | null;
    wrs_row: number | null;
    collection_tier: string | null;
    cloud_cover_pct: number;
    sun_elevation_deg: number | null;
}

export interface LandsatObservation {
    id: string;
    field_id: string;
    scene_id: string;
    acquisition_date: string;
    acquisition_datetime: string | null;
    platform: string;
    wrs_path: number | null;
    wrs_row: number | null;
    collection_tier: string | null;
    cloud_cover_scene_pct: number | null;
    sun_elevation_deg: number | null;
    optical_resolution_m: number;
    thermal_native_resolution_m: number;
    thermal_distributed_resolution_m: number;
    independent_thermal_pixels_est: number | null;
    small_field_thermal_warning: boolean;
    valid_pixel_pct: number | null;
    clear_pixel_count: number | null;
    total_pixel_count: number | null;
    cloud_masked_pixel_count: number | null;
    radsat_masked_pixel_count: number | null;
    st_qa_kelvin_mean: number | null;
    emissivity_mean: number | null;
    blue_mean: number | null;
    green_mean: number | null;
    red_mean: number | null;
    nir_mean: number | null;
    swir1_mean: number | null;
    swir2_mean: number | null;
    ndvi_mean: number | null;
    ndvi_median: number | null;
    ndvi_stddev: number | null;
    evi_mean: number | null;
    evi_median: number | null;
    savi_mean: number | null;
    savi_median: number | null;
    ndwi_mean: number | null;
    ndwi_median: number | null;
    ndmi_mean: number | null;
    ndmi_median: number | null;
    bsi_mean: number | null;
    bsi_median: number | null;
    bsi_stddev: number | null;
    lst_c_mean: number | null;
    lst_c_median: number | null;
    lst_c_min: number | null;
    lst_c_max: number | null;
    lst_c_stddev: number | null;
    lst_k_mean: number | null;
    delta_ndvi: number | null;
    delta_ndmi: number | null;
    delta_lst_c: number | null;
    thermal_stress_proxy: string | null;
    rgb_tile_url: string | null;
    ndvi_tile_url: string | null;
    ndmi_tile_url: string | null;
    lst_tile_url: string | null;
    provider: string;
    preprocessing_summary: string;
}

export interface LandsatTimeSeriesResponse {
    field_id: string;
    field_area_ha: number | null;
    count: number;
    platforms_present: Array<{ platform: string; count: number }>;
    small_field_thermal_warning: boolean;
    scientific_disclaimer: string;
    items: LandsatObservation[];
}

export const landsatApi = {
    scenes: (fieldId: string, dateFrom?: string, dateTo?: string, maxCloudCover?: number) => {
        const params = new URLSearchParams();
        if (dateFrom) params.set("date_from", dateFrom);
        if (dateTo) params.set("date_to", dateTo);
        if (maxCloudCover != null) params.set("max_cloud_cover", String(maxCloudCover));
        const qs = params.toString();
        return apiFetch<LandsatSceneDiscoveryItem[]>(`/fields/${fieldId}/landsat/scenes${qs ? `?${qs}` : ""}`);
    },
    triggerJob: (fieldId: string, opts: { date_from?: string; date_to?: string; max_cloud_cover?: number } = {}) =>
        apiFetch<{ field_id: string; job_id: string; status: string; message: string }>(
            `/fields/${fieldId}/jobs/landsat`,
            { method: "POST", body: JSON.stringify(opts) },
        ),
    timeseries: (fieldId: string, opts: { platform?: string; limit?: number } = {}) => {
        const params = new URLSearchParams();
        if (opts.platform) params.set("platform", opts.platform);
        if (opts.limit) params.set("limit", String(opts.limit));
        const qs = params.toString();
        return apiFetch<LandsatTimeSeriesResponse>(`/fields/${fieldId}/landsat/timeseries${qs ? `?${qs}` : ""}`);
    },
};

// ── AI Soil Experimental Predictions (Phase 8 Step 7) ────────────

export type AiSoilReliabilityTier =
    | "EXPERIMENTAL_ELIGIBLE"
    | "EXPERIMENTAL_CAUTION"
    | "EXPERIMENTAL_LOW_RELIABILITY"
    | "WITHHELD_UNRELIABLE"
    | "RESEARCH_ONLY_SUPPRESSED";

export type AiSoilJobStatus =
    | "pending"
    | "running"
    | "succeeded"
    | "completed_withheld"
    | "failed"
    | "cancelled"
    | "timed_out";

export interface AiSoilModelCatalogItem {
    model_id: string;
    tier: string;
    targets: string[];
    raw_features: number;
    sequences: string[];
    research_only: boolean;
    production_approved: false;
    calibration_status: "CALIBRATION_UNAVAILABLE_BLOCKED";
}

export interface AiSoilModelCatalogResponse {
    queue_name: string;
    worker_online: boolean;
    gate_10_status: "BLOCKED";
    gate_15_status: "BLOCKED";
    models: AiSoilModelCatalogItem[];
    disclaimer: string;
}

export interface AiSoilPredictionOut {
    id: string;
    job_id: string;
    field_id: string;
    model_id: string;
    model_artifact_version: string;
    model_checksum_sha256_prefix16: string;
    runtime_id: string;
    target_variable: "ph_clean" | "oc_pct_clean" | string;
    output_unit: string;
    predicted_value: number | null;
    raw_value_available: boolean;
    display_eligible: boolean;
    reliability_tier: AiSoilReliabilityTier | string;
    reliability_flags_json: string[] | null;
    suppression_reasons_json: string[] | null;
    feature_availability_json: {
        required_feature_count?: number;
        missing_feature_count?: number;
        missing_pct?: number;
        modality_coverage?: Record<string, number>;
        missing_modalities?: string[];
        flags?: string[];
    } | null;
    ood_warnings_json: {
        is_ood_flagged?: boolean;
        flags?: string[];
        max_abs_z?: number;
        mahalanobis_dist?: number;
        mahalanobis_p99_threshold?: number;
        mahalanobis_exceeds_p99?: boolean;
        pca_recon_error?: number;
        pca_recon_p99_threshold?: number;
        pca_recon_exceeds_p99?: boolean;
        threshold_status?: string;
        calibrated_confidence_pct?: null;
    } | null;
    spatial_compatibility_json: {
        tier?: string;
        field_alias?: string;
        sampling_mode?: string;
        area_ha_utm?: number;
        interior_hole_count?: number;
        effective_clearance_m?: number;
        native_tirs_100m_px_equiv?: number;
        flags?: string[];
        notes?: string[];
    } | null;
    temporal_usability_json: {
        sequence_model?: boolean;
        sensors?: Record<string, {
            raw_obs_count?: number;
            post_cap_obs_count?: number;
            cap?: number;
            truncated_to_most_recent_cap?: boolean;
            newest_obs_age_days?: number | null;
            ls_valid_thermal_obs_count?: number | null;
        }>;
        flags?: string[];
    } | null;
    reference_date: string | null;
    data_provenance_json: Record<string, any> | null;
    scientific_context_json: Record<string, any> | null;
    calibration_status: "CALIBRATION_UNAVAILABLE_BLOCKED";
    calibrated_prediction_interval_json: null;
    calibrated_confidence_pct: null;
    experimental_disclaimer: string;
    experimental_only: true;
    production_serving_authorized: false;
    execution_latency_ms: number | null;
    created_at: string;
}

export interface AiSoilPredictionJobOut {
    id: string;
    field_id: string;
    idempotency_key: string;
    model_id: string;
    input_mode: string;
    sampling_mode: string;
    reference_date: string | null;
    status: AiSoilJobStatus | string;
    cancel_requested: boolean;
    attempt_count: number;
    max_attempts: number;
    timeout_s: number;
    worker_id: string | null;
    error_code: string | null;
    error_message: string | null;
    provenance_json: Record<string, any> | null;
    created_at: string;
    started_at: string | null;
    completed_at: string | null;
    updated_at: string;
    worker_online_at_enqueue: boolean | null;
    predictions: AiSoilPredictionOut[];
}

export interface AiSoilPredictionListResponse {
    field_id: string;
    gate_10_status: "BLOCKED";
    gate_15_status: "BLOCKED";
    disclaimer: string;
    jobs: AiSoilPredictionJobOut[];
    predictions: AiSoilPredictionOut[];
}

export interface AiSoilPredictionCreatePayload {
    model_id: string;
    idempotency_key: string;
    input_mode?: "dev_fixture" | "cached_feature_snapshot";
    fixture_index?: number;
    sampling_mode?: "max_interior" | "centroid";
    reference_date?: string | null;
    timeout_s?: number;
}

export interface WosisNearbyProfileItem {
    wosis_profile_id: number;
    dataset_code: string;
    distance_km: number;
    sampling_year: number | null;
    positional_uncertainty_label: string;
    is_location_uncertain: boolean;
    top_depth_cm?: number | null;
    bottom_depth_cm?: number | null;
    ph_h2o?: number | null;
    soc_g_kg?: number | null;
}

export interface WosisNearbyResponse {
    field_id: string;
    radius_km: number;
    spatial_eligible_only: boolean;
    count: number;
    separation_notice: string;
    nearby_profiles: WosisNearbyProfileItem[];
}

export const aiSoilApi = {
    models: (signal?: AbortSignal) =>
        apiFetch<AiSoilModelCatalogResponse>("/ai-soil/models", { signal }),
    submit: (fieldId: string, body: AiSoilPredictionCreatePayload) =>
        apiFetch<AiSoilPredictionJobOut>(`/fields/${fieldId}/ai-soil-predictions`, {
            method: "POST",
            body: JSON.stringify(body),
        }),
    list: (fieldId: string, limit: number = 25, signal?: AbortSignal) =>
        apiFetch<AiSoilPredictionListResponse>(
            `/fields/${fieldId}/ai-soil-predictions?limit=${limit}`,
            { signal },
        ),
    getPrediction: (fieldId: string, predictionId: string, signal?: AbortSignal) =>
        apiFetch<AiSoilPredictionOut>(
            `/fields/${fieldId}/ai-soil-predictions/${predictionId}`,
            { signal },
        ),
    getJob: (fieldId: string, jobId: string, signal?: AbortSignal) =>
        apiFetch<AiSoilPredictionJobOut>(
            `/fields/${fieldId}/ai-soil-prediction-jobs/${jobId}`,
            { signal },
        ),
    cancelJob: (fieldId: string, jobId: string) =>
        apiFetch<AiSoilPredictionJobOut>(
            `/fields/${fieldId}/ai-soil-prediction-jobs/${jobId}/cancel`,
            { method: "POST" },
        ),
    getWosisNearby: (fieldId: string, radiusKm: number = 300, limit: number = 5, signal?: AbortSignal) =>
        apiFetch<WosisNearbyResponse>(
            `/fields/${fieldId}/soil/wosis-nearby?radius_km=${radiusKm}&limit=${limit}`,
            { signal },
        ),
};

// ── Share Links ──────────────────────────────────────────────────

export const shareApi = {
    list: (fieldId: string) =>
        apiFetch<ShareLink[]>(`/fields/${fieldId}/share`),
    create: (fieldId: string, expiresInDays: number | null) =>
        apiFetch<ShareLink>(`/fields/${fieldId}/share`, {
            method: "POST",
            body: JSON.stringify({ expires_in_days: expiresInDays }),
        }),
    revoke: (fieldId: string, token: string) =>
        apiFetch(`/fields/${fieldId}/share/${token}`, { method: "DELETE" }),
    /** Public endpoint - no auth required. Uses plain fetch. */
    async getReport(token: string): Promise<ShareReport> {
        const res = await fetch(`${API_BASE}/share/${token}`);
        if (res.status === 410) throw new Error("expired");
        if (res.status === 404) throw new Error("not_found");
        if (!res.ok) throw new Error(`Report fetch failed: ${res.status}`);
        return res.json();
    },
};

export default apiFetch;
