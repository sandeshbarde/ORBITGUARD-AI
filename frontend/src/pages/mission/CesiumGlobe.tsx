import React, { useEffect, useRef, useState } from 'react';
import {
  BoundingSphere,
  Cartesian3,
  Color,
  ConstantProperty,
  ConstantPositionProperty,
  Credit,
  HeadingPitchRange,
  JulianDate,
  LabelGraphics,
  LabelStyle,
  NearFarScalar,
  UrlTemplateImageryProvider,
  Viewer,
  WebMercatorTilingScheme,
  type Entity,
} from 'cesium';
import { degreesLat, degreesLong, eciToGeodetic, gstime } from 'satellite.js';
import type { EarthLayer, MissionOrbitResponse } from '../../types/mission';
import { recordRenderFrame } from '../../services/renderMetrics';

export interface GlobeSatellite {
  norad_id: number;
  name: string;
  longitude_deg: number;
  latitude_deg: number;
  altitude_km: number;
}

const MAX_GIBS_TILE_RETRIES = 2;

interface CesiumGlobeProps {
  layers: EarthLayer[];
  satellites: GlobeSatellite[];
  selectedNoradId: number | null;
  focusNoradId: number | null;
  orbit: MissionOrbitResponse | null;
  simulationTime: Date;
  lowPerformance: boolean;
  onSelectSatellite: (noradId: number) => void;
}

const CesiumGlobe: React.FC<CesiumGlobeProps> = ({
  layers,
  satellites,
  selectedNoradId,
  focusNoradId,
  orbit,
  simulationTime,
  lowPerformance,
  onSelectSatellite,
}) => {
  const containerRef = useRef<HTMLDivElement>(null);
  const viewerRef = useRef<Viewer | null>(null);
  const entityByIdRef = useRef(new Map<number, Entity>());
  const orbitEntitiesRef = useRef<Entity[]>([]);
  const satellitesRef = useRef(satellites);
  const selectRef = useRef(onSelectSatellite);
  const [viewerError, setViewerError] = useState<string | null>(null);
  const [imageryError, setImageryError] = useState<string | null>(null);

  satellitesRef.current = satellites;
  selectRef.current = onSelectSatellite;

  useEffect(() => {
    if (!containerRef.current) return;
    setImageryError(null);
    let viewer: Viewer;
    try {
      viewer = new Viewer(containerRef.current, {
        animation: false,
        baseLayer: false,
        baseLayerPicker: false,
        fullscreenButton: false,
        geocoder: false,
        homeButton: false,
        infoBox: false,
        navigationHelpButton: false,
        sceneModePicker: false,
        selectionIndicator: false,
        timeline: false,
        requestRenderMode: true,
        maximumRenderTimeChange: Number.POSITIVE_INFINITY,
        scene3DOnly: true,
      });
    } catch (error) {
      setViewerError(
        error instanceof Error ? error.message : 'Cesium could not initialize WebGL.'
      );
      return;
    }

    viewerRef.current = viewer;
    viewer.resolutionScale = lowPerformance ? 0.8 : 1;
    viewer.scene.backgroundColor = Color.fromCssColorString('#02050d');
    viewer.scene.globe.baseColor = Color.fromCssColorString('#020810');
    viewer.scene.globe.enableLighting = true;
    viewer.scene.globe.showGroundAtmosphere = true;
    if (viewer.scene.skyAtmosphere) viewer.scene.skyAtmosphere.show = true;
    viewer.scene.screenSpaceCameraController.maximumZoomDistance = 70_000_000;

    for (const layer of layers) {
      try {
        const provider = new UrlTemplateImageryProvider({
          url: layer.url_template,
          tilingScheme: new WebMercatorTilingScheme(),
          maximumLevel: 8,
          credit: new Credit(layer.attribution),
        });
        provider.errorEvent.addEventListener((error) => {
          if (error.timesRetried < MAX_GIBS_TILE_RETRIES) {
            error.retry = true;
            return;
          }
          setImageryError(`NASA GIBS imagery could not be loaded after retries: ${layer.name}.`);
        });
        const imageryLayer = viewer.imageryLayers.addImageryProvider(provider);
        if (layer.name.toLowerCase().includes('black marble')) {
          imageryLayer.alpha = 0.25;
        }
      } catch (error) {
        setImageryError(
          error instanceof Error ? error.message : `Could not configure ${layer.name}.`
        );
      }
    }

    viewer.camera.setView({
      destination: Cartesian3.fromDegrees(74, 20, 10_000_000),
      orientation: {
        heading: 0,
        pitch: -1.3,
        roll: 0,
      },
    });
    const removeSelectionListener = viewer.selectedEntityChanged.addEventListener((entity) => {
      const selectedId = entity?.properties?.norad_id?.getValue(JulianDate.now());
      if (typeof selectedId === 'number') selectRef.current(selectedId);
    });
    const removeRenderListener = viewer.scene.preRender.addEventListener(() => {
      recordRenderFrame('Cesium');
    });

    return () => {
      removeRenderListener();
      removeSelectionListener();
      viewer.camera.cancelFlight();
      viewer.useDefaultRenderLoop = false;
      entityByIdRef.current.clear();
      orbitEntitiesRef.current = [];
      viewerRef.current = null;
      if (!viewer.isDestroyed()) viewer.destroy();
    };
  }, [layers, lowPerformance]);

  useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewer || viewer.isDestroyed()) return;

    const visibleIds = new Set(satellites.map((satellite) => satellite.norad_id));
    for (const [noradId, entity] of entityByIdRef.current) {
      if (!visibleIds.has(noradId)) {
        viewer.entities.remove(entity);
        entityByIdRef.current.delete(noradId);
      }
    }

    for (const satellite of satellites) {
      const position = Cartesian3.fromDegrees(
        satellite.longitude_deg,
        satellite.latitude_deg,
        satellite.altitude_km * 1000
      );
      const existing = entityByIdRef.current.get(satellite.norad_id);
      if (existing) {
        existing.position = new ConstantPositionProperty(position);
        continue;
      }
      const entity = viewer.entities.add({
        id: `satellite-${satellite.norad_id}`,
        name: satellite.name,
        position,
        properties: { norad_id: satellite.norad_id },
        point: {
          color: Color.fromCssColorString('#42d9ff'),
          outlineColor: Color.fromCssColorString('#06111b'),
          outlineWidth: 1,
          pixelSize: 5,
          scaleByDistance: new NearFarScalar(1_000_000, 1.4, 25_000_000, 0.65),
        },
      });
      entityByIdRef.current.set(satellite.norad_id, entity);
    }
    viewer.scene.requestRender();
  }, [satellites]);

  useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewer || viewer.isDestroyed()) return;
    for (const [noradId, entity] of entityByIdRef.current) {
      if (!entity.point) continue;
      const selected = noradId === selectedNoradId;
      entity.point.color = new ConstantProperty(
        selected ? Color.fromCssColorString('#ffe08a') : Color.fromCssColorString('#42d9ff')
      );
      entity.point.pixelSize = new ConstantProperty(selected ? 9 : 5);
      entity.label = selected
        ? new LabelGraphics({
            text: entity.name ?? String(noradId),
            font: '12px sans-serif',
            fillColor: Color.WHITE,
            outlineColor: Color.BLACK,
            outlineWidth: 3,
            style: LabelStyle.FILL_AND_OUTLINE,
            scaleByDistance: new NearFarScalar(1_000_000, 1, 15_000_000, 0.35),
          })
        : undefined;
    }
    viewer.scene.requestRender();
  }, [selectedNoradId]);

  useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewer || viewer.isDestroyed()) return;
    for (const entity of orbitEntitiesRef.current) viewer.entities.remove(entity);
    orbitEntitiesRef.current = [];
    if (!orbit) return;

    let segment: Cartesian3[] = [];
    let previousLongitude: number | undefined;
    const addSegment = () => {
      if (segment.length > 1) {
        orbitEntitiesRef.current.push(
          viewer.entities.add({
            polyline: {
              positions: segment,
              width: 2,
              material: Color.fromCssColorString('#71ddff').withAlpha(0.82),
            },
          })
        );
      }
      segment = [];
    };

    for (const sample of orbit.trajectory) {
      const date = new Date(sample.time_utc);
      const geodetic = eciToGeodetic(
        {
          x: sample.position_km[0],
          y: sample.position_km[1],
          z: sample.position_km[2],
        },
        gstime(date)
      );
      const longitude = degreesLong(geodetic.longitude);
      if (
        previousLongitude !== undefined &&
        Math.abs(longitude - previousLongitude) > 180
      ) {
        addSegment();
      }
      segment.push(
        Cartesian3.fromDegrees(
          longitude,
          degreesLat(geodetic.latitude),
          geodetic.height * 1000
        )
      );
      previousLongitude = longitude;
    }
    addSegment();
    viewer.scene.requestRender();
  }, [orbit]);

  useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewer || viewer.isDestroyed()) return;
    viewer.clock.currentTime = JulianDate.fromDate(simulationTime);
    viewer.scene.requestRender();
  }, [simulationTime]);

  useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewer || viewer.isDestroyed() || focusNoradId === null) return;
    const selected = satellitesRef.current.find(
      (satellite) => satellite.norad_id === focusNoradId
    );
    if (!selected) return;
    const position = Cartesian3.fromDegrees(
      selected.longitude_deg,
      selected.latitude_deg,
      selected.altitude_km * 1000
    );
    viewer.camera.flyToBoundingSphere(
      new BoundingSphere(position, 100_000),
      {
        offset: new HeadingPitchRange(0, -Math.PI / 4, 1_500_000),
        duration: 0.8,
      }
    );
  }, [focusNoradId]);

  return (
    <div className="relative h-full min-h-[420px] w-full overflow-hidden rounded-xl bg-[#02050d]">
      <div ref={containerRef} className="h-full w-full" aria-label="Interactive 3D Earth globe" />
      {viewerError && (
        <div className="absolute inset-0 flex items-center justify-center bg-[#02050d] p-6 text-center text-sm text-rose-300">
          <div>
            <p className="font-semibold">3D globe unavailable</p>
            <p className="mt-2 text-slate-400">{viewerError}</p>
            <p className="mt-2 text-xs text-slate-500">
              Enable WebGL or use a browser with hardware acceleration.
            </p>
          </div>
        </div>
      )}
      {!viewerError && imageryError && (
        <div className="absolute bottom-8 left-3 max-w-sm rounded-md border border-amber-500/30 bg-slate-950/85 px-3 py-2 text-xs text-amber-200">
          {imageryError} The globe remains navigable; check the NASA GIBS connection.
        </div>
      )}
    </div>
  );
};

export default CesiumGlobe;
