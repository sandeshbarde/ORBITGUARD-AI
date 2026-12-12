# 3D / 4D Earth Mission Control

The React/Vite Earth Explorer now opens to an interactive CesiumJS globe and keeps the Three.js 4D RTN viewer available as a separate mode.

## Data sources and integrity

- **Earth surface:** NASA GIBS `BlueMarble_NextGeneration`, with attribution to NASA Earth Observatory / NASA GIBS.
- **Night lights:** NASA/NOAA VIIRS `VIIRS_CityLights_2012`, a historical imagery layer. Both layers are static imagery, not live Earth observations.
- **Satellite catalogue:** CelesTrak active GP TLE feed. The backend caches the feed in-process for 15 minutes and persists the last successful full feed under `data/cache/` for use after restarts. If CelesTrak temporarily refuses a refresh, the backend serves that full cached feed and labels it `CACHED`; only a cold start with no full-feed cache falls back to the ISS TLE. The interface retries failed catalogue loads every five minutes.
- **Orbital state:** SGP4 propagation from the TLE epoch to the selected UTC simulation time. API vectors are in TEME, position in km, and velocity in km/s. The browser converts propagated states to geodetic coordinates using GMST and the WGS84 ellipsoid for display on Cesium's WGS84 globe.
- **Conjunction records:** Historical ORBITGUARD research/training data. The available dataset has relative `time_to_tca` values but no absolute UTC TCA or NORAD object IDs. Its `risk` target is exposed as a dataset risk score, not as a physical collision probability or an ESA-reported log-risk. These events are not placed on the Earth globe.

The `LIVE` label means the catalogue was retrieved from CelesTrak for that request. `CACHED` means the backend reused its in-memory or persisted local TLE snapshot. Satellite locations and trajectories are always marked `PROPAGATED`; they are not measurements. Static NASA layers and research records are marked `HISTORICAL`. Missing or failed upstream data is shown as unavailable rather than replaced with synthetic states.

The globe limits rendering to 160 satellites by default and 80 in low-performance mode. The backend caps responses at 300 objects. Cesium's request-render mode and low-resolution Three.js selected-satellite preview reduce idle GPU and CPU use.

## Performance diagnostics

The System Settings page polls `GET /api/v1/performance` for local server process, database, and model metrics. Browser-observed API timings aggregate requests across the app's API proxies, since those proxies can target different backend instances. Both request sample buffers are capped at 256 entries; the backend excludes the diagnostics endpoint from its own latency sample. API GET responses use short-lived client caching and concurrent request sharing; requests with an `AbortSignal` are not shared. Large dataset CSVs are cached by file path, modification time, and size and reloaded when the file changes. When an upstream CelesTrak refresh fails, the backend retains the full in-memory catalogue, marks it `CACHED`, reports the refresh failure, and delays the next retry by the configured catalogue TTL instead of timing out on every request.

Process CPU and memory are local backend process metrics. Model timings remain unavailable until a registered model has actually loaded or run inference. The 3D FPS display is browser-local and distinguishes active rendering from idle or inactive scenes; it does not report an idle scene as zero FPS. The paused 4D viewer uses demand rendering and switches to continuous rendering only during playback.

## Windows PowerShell setup and run

Use three PowerShell terminals from the project root. Mission and catalogue APIs, including the live WebSocket, remain on port 8000 to preserve the running full in-memory catalogue. General application, model-management, and performance APIs are proxied to port 8002.

**Terminal 1 — mission backend**

```powershell
cd "C:\Users\<your-user>\OneDrive\Desktop\ORBITGUARD AI"
.\.venv\Scripts\python.exe -m pip install -r backend\requirements.txt
cd backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

**Terminal 2 — model/performance backend**

```powershell
cd "C:\Users\<your-user>\OneDrive\Desktop\ORBITGUARD AI\backend"
..\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8002
```

**Terminal 3 — frontend**

```powershell
cd "C:\Users\<your-user>\OneDrive\Desktop\ORBITGUARD AI\frontend"
npm.cmd install
npm.cmd run dev
```

Open the Vite URL printed in the terminal (normally `http://localhost:5173`) and select **Earth Explorer**. The Vite proxy sends mission endpoints to `127.0.0.1:8000` and general, model-management, and performance endpoints to `127.0.0.1:8002`.

No new credentials or frontend environment variables are required. The existing Space-Track username/password remain optional and are not exposed to the browser.

## Mission API

All REST routes are under `/api/v1/mission`:

| Route | Purpose |
| --- | --- |
| `GET /earth` | WGS84 globe metadata, NASA GIBS tile templates, and imagery attribution |
| `GET /satellites` | Filtered CelesTrak TLE catalogue and SGP4 state; supports `category`, `search`, `limit` (1–300), and `at_utc` |
| `GET /satellites/{norad_id}` | One satellite's TLE metadata and TEME state at optional `at_utc` |
| `GET /orbits?norad_id=...` | SGP4 TEME samples; supports `start_utc`, `duration_minutes` (1–360), and `sample_count` (2–180) |
| `GET /conjunctions` | Paged historical relative conjunction records with data-quality limitations |
| `GET /timeline` | Current UTC, supported playback speeds, propagation method, and catalogue availability |
| `GET /data-sources` | Source names, freshness labels, and provenance notes |
| `WS /api/v1/mission/live` | UTC and source-freshness updates; does not claim that propagated positions are live measurements |

Naive date-time query values are interpreted as UTC; timezone-aware values are normalized to UTC. The TLE source epoch and TEME frame are included in satellite responses. A propagation failure returns an explicit API error or a per-satellite propagation error.

`GET /api/v1/performance` exposes bounded local request, database, process, and model timing diagnostics. It is intended for local operations, not public monitoring.

## Validation

From the project root:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\test_mission_control.py tests\test_external_integrations.py -q
cd frontend
npx.cmd vitest run src/pages/mission/propagation.test.ts src/viewer4d/buildFrame.test.ts
npm.cmd run build
```

The frontend test covers TLE-to-geodetic conversion, UTC input validation, and plausible coordinate/velocity bounds. Backend tests cover TLE parsing and epoch extraction, SGP4 TEME units, catalogue caching, historical conjunction labeling, NASA imagery metadata, and the existing external integrations.

## Limitations

- TLE propagation accuracy degrades as the element epoch ages; the epoch and age are displayed.
- CelesTrak refreshes the active group on a two-hour cadence. When it declines an unchanged download, the application uses the last successful full catalogue cache; without any prior full cache, it clearly identifies the ISS-only cold-start fallback.
- The Earth imagery is static Blue Marble/2012 VIIRS data. There is no live cloud layer or optional terrain dataset in this implementation.
- No collision probability is calculated from TLEs. The historical research data does not supply enough absolute conjunction identity/time data to position those events on the globe.
- The 4D RTN viewer remains a relative-motion research visualization and is not an absolute Earth-orbit propagator.
- If WebGL is unavailable or NASA GIBS cannot be reached, the page reports the problem rather than claiming the globe imagery is loaded.
