/**
 * Accessibility Service
 * Handles destination search and route planning using live APIs (Nominatim,
 * Overpass, backend route endpoint), plus temporary mock marker data.
 */

const API_BASE_URL = import.meta.env?.VITE_ML_API_URL || 'http://127.0.0.1:8001/api';
const OVERPASS_URL = import.meta.env?.VITE_OVERPASS_URL || 'https://overpass-api.de/api/interpreter';
const NOMINATIM_URL = import.meta.env?.VITE_NOMINATIM_URL || 'https://nominatim.openstreetmap.org/search';
const OVERPASS_MIRRORS = [
  OVERPASS_URL,
  'https://lz4.overpass-api.de/api/interpreter',
  'https://overpass.kumi.systems/api/interpreter',
];
const OVERPASS_TILE_MAX_SPAN = 0.004;
const OVERPASS_TILE_MAX_COUNT = 16;
const OVERPASS_RETRY_TILE_MAX_SPAN = 0.002;
const OVERPASS_RETRY_TILE_MAX_COUNT = 36;
const OVERPASS_REQUEST_TIMEOUT_MS = 30000;
const OVERPASS_RETRYABLE_STATUSES = new Set([406, 408, 409, 425, 429, 500, 502, 503, 504]);
const OVERPASS_MIRROR_DELAY_BASE_MS = 500;
const OVERPASS_MIRROR_DELAY_JITTER_MS = 900;
const USE_OVERPASS_PROXY = import.meta.env?.VITE_USE_OVERPASS_PROXY !== 'false';
const OVERPASS_PROXY_URL = `${API_BASE_URL}/overpass`;
const WALKABLE_HIGHWAYS = new Set([
  'footway',
  'path',
  'pedestrian',
  'steps',
  'living_street',
  'residential',
  'service',
  'track',
  'unclassified',
  'tertiary',
  'secondary',
  'primary',
]);

function corridorBounds(start, end) {
  const [startLat, startLng] = start;
  const [endLat, endLng] = end;
  const latPadding = Math.min(0.01, Math.max(0.003, Math.abs(startLat - endLat) * 0.6 + 0.002));
  const lngPadding = Math.min(0.01, Math.max(0.003, Math.abs(startLng - endLng) * 0.6 + 0.002));

  return {
    south: Math.min(startLat, endLat) - latPadding,
    west: Math.min(startLng, endLng) - lngPadding,
    north: Math.max(startLat, endLat) + latPadding,
    east: Math.max(startLng, endLng) + lngPadding,
  };
}

function haversineMeters(start, end) {
  const toRadians = (degrees) => (degrees * Math.PI) / 180;
  const [lat1, lng1] = start;
  const [lat2, lng2] = end;
  const earthRadiusMeters = 6371000;
  const dLat = toRadians(lat2 - lat1);
  const dLng = toRadians(lng2 - lng1);
  const a =
    Math.sin(dLat / 2) * Math.sin(dLat / 2) +
    Math.cos(toRadians(lat1)) * Math.cos(toRadians(lat2)) *
      Math.sin(dLng / 2) * Math.sin(dLng / 2);
  const c = 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
  return earthRadiusMeters * c;
}

function nearestNodeId(nodes, point) {
  let bestId = null;
  let bestDistance = Number.POSITIVE_INFINITY;

  for (const node of nodes) {
    const distance = haversineMeters(point, [node.lat, node.lng]);
    if (distance < bestDistance) {
      bestDistance = distance;
      bestId = node.id;
    }
  }

  return bestId;
}

function edgePenalty(tags, preferences = {}) {
  let multiplier = 1;
  if (tags.highway === 'steps') {
    if (preferences.stepFreeOnly || preferences.avoidStairs) {
      return { accessible: false, multiplier: Number.POSITIVE_INFINITY };
    }
    multiplier *= 4;
  }
  if (preferences.preferRamps && tags.ramp === 'yes') {
    multiplier *= 0.9;
  }
  if (tags.footway === 'crossing') {
    multiplier *= 1.05;
  }
  return { accessible: true, multiplier };
}

function buildOverpassQuery(start, end) {
  const { south, west, north, east } = corridorBounds(start, end);
  return buildOverpassQueryForBounds({ south, west, north, east }, 'strict');
}

function buildOverpassWaysClause(bounds, queryMode = 'strict') {
  const strictWays = `
      way
        ["highway"~"footway|path|pedestrian|steps|living_street|residential|service|track|unclassified"]
        ["area"!~"yes"]
        ["foot"!~"no|private"]
        ["access"!~"no|private"]
        (${bounds.south},${bounds.west},${bounds.north},${bounds.east});`;

  if (queryMode !== 'relaxed') {
    return strictWays;
  }

  const sidewalkWays = `
      way
        ["highway"~"tertiary|secondary|primary"]
        ["sidewalk"~"yes|left|right|both"]
        ["area"!~"yes"]
        ["foot"!~"no|private"]
        ["access"!~"no|private"]
        (${bounds.south},${bounds.west},${bounds.north},${bounds.east});`;

  return `${strictWays}\n${sidewalkWays}`;
}

function buildOverpassQueryForBounds(bounds, queryMode = 'strict') {
  const waysClause = buildOverpassWaysClause(bounds, queryMode);
  return `
    [out:json][timeout:20];
    (
${waysClause}
    );
    (._;>;);
    out body qt;
  `;
}

function buildOverpassQueries(start, end, options = {}) {
  const maxSpan = options.maxSpan || OVERPASS_TILE_MAX_SPAN;
  const maxCount = options.maxCount || OVERPASS_TILE_MAX_COUNT;
  const queryMode = options.queryMode || 'strict';
  const bounds = corridorBounds(start, end);
  const latSpan = Math.max(0.0001, bounds.north - bounds.south);
  const lngSpan = Math.max(0.0001, bounds.east - bounds.west);

  const latSteps = Math.max(1, Math.ceil(latSpan / maxSpan));
  const lngSteps = Math.max(1, Math.ceil(lngSpan / maxSpan));
  const tileCount = latSteps * lngSteps;

  // Guard rail for very long routes to avoid flooding mirrors with tile requests.
  if (tileCount <= 1 || tileCount > maxCount) {
    return [buildOverpassQueryForBounds(bounds, queryMode)];
  }

  const latStepSize = latSpan / latSteps;
  const lngStepSize = lngSpan / lngSteps;
  const queries = [];

  for (let latIndex = 0; latIndex < latSteps; latIndex += 1) {
    const south = bounds.south + latIndex * latStepSize;
    const north = latIndex === latSteps - 1 ? bounds.north : south + latStepSize;

    for (let lngIndex = 0; lngIndex < lngSteps; lngIndex += 1) {
      const west = bounds.west + lngIndex * lngStepSize;
      const east = lngIndex === lngSteps - 1 ? bounds.east : west + lngStepSize;
      queries.push(buildOverpassQueryForBounds({ south, west, north, east }, queryMode));
    }
  }

  return queries;
}

function mergeOverpassPayloads(payloads) {
  const seen = new Set();
  const elements = [];

  for (const payload of payloads) {
    for (const element of payload?.elements || []) {
      const key = `${element.type}:${element.id}`;
      if (seen.has(key)) {
        continue;
      }
      seen.add(key);
      elements.push(element);
    }
  }

  return { elements };
}

async function fetchOverpassGraph(url, query) {
  if (USE_OVERPASS_PROXY) {
    const proxyResponse = await fetch(OVERPASS_PROXY_URL, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json',
      },
      body: JSON.stringify({
        query,
        preferred_url: url,
      }),
    });

    if (!proxyResponse.ok) {
      const detail = await proxyResponse.text();
      const error = new Error(`Overpass proxy failed with status ${proxyResponse.status}${detail ? `: ${detail}` : ''}`);
      error.status = proxyResponse.status;
      error.retryable = OVERPASS_RETRYABLE_STATUSES.has(proxyResponse.status);
      throw error;
    }

    return await proxyResponse.json();
  }

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), OVERPASS_REQUEST_TIMEOUT_MS);

  try {
    const response = await fetch(url, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/x-www-form-urlencoded;charset=UTF-8',
        Accept: 'application/json',
      },
      body: new URLSearchParams({ data: query }),
      signal: controller.signal,
    });

    if (!response.ok) {
      const error = new Error(`Overpass request failed with status ${response.status}`);
      error.status = response.status;
      error.retryable = OVERPASS_RETRYABLE_STATUSES.has(response.status);
      throw error;
    }

    return await response.json();
  } catch (error) {
    if (error.name === 'AbortError') {
      const timeoutError = new Error(`Overpass request timed out after ${OVERPASS_REQUEST_TIMEOUT_MS}ms`);
      timeoutError.retryable = true;
      throw timeoutError;
    }
    throw error;
  } finally {
    clearTimeout(timeoutId);
  }
}

function shouldRetryWithFinerTiles(errors) {
  return errors.some((error) => error?.retryable);
}

function isSparseGraphError(error) {
  const message = error?.message || '';
  return message.includes('OSM returned no usable walking edges') || message.includes('Could not snap start or destination');
}

function shouldTryRelaxedQueries(errors) {
  return errors.some((error) => isSparseGraphError(error));
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function jitteredMirrorDelayMs(attemptIndex = 0) {
  const jitter = Math.floor(Math.random() * OVERPASS_MIRROR_DELAY_JITTER_MS);
  return OVERPASS_MIRROR_DELAY_BASE_MS + attemptIndex * 250 + jitter;
}

function buildSegmentScoreWeights(preferences = {}) {
  const explicitWeights = preferences.segmentScoreWeights || preferences.segment_score_weights;
  if (explicitWeights) {
    return explicitWeights;
  }

  const caresAboutRamps = Boolean(preferences.stepFreeOnly || preferences.preferRamps || preferences.avoidStairs);

  return {
    sidewalk_confidence: caresAboutRamps ? 0.3 : 0.5,
    sidewalk_coverage: caresAboutRamps ? 0.2 : 0.3,
    curb_ramp_confidence: caresAboutRamps ? 0.5 : 0.2,
    critical_penalty: preferences.criticalPenaltyWeight ?? preferences.critical_penalty_weight ?? 1.0,
  };
}

function overpassToGraph(payload, start, end, preferences = {}, segmentImages = {}) {
  const nodesById = new Map();
  const ways = [];

  for (const element of payload.elements || []) {
    if (element.type === 'node') {
      nodesById.set(element.id, {
        id: `osm_node_${element.id}`,
        lat: element.lat,
        lng: element.lon,
      });
    } else if (element.type === 'way' && WALKABLE_HIGHWAYS.has(element.tags?.highway)) {
      ways.push(element);
    }
  }

  const graphNodes = [];
  const seenNodeIds = new Set();
  const edges = [];

  for (const way of ways) {
    const nodeRefs = (way.nodes || []).map((nodeId) => nodesById.get(nodeId)).filter(Boolean);
    if (nodeRefs.length < 2) {
      continue;
    }

    for (const node of nodeRefs) {
      if (!seenNodeIds.has(node.id)) {
        seenNodeIds.add(node.id);
        graphNodes.push(node);
      }
    }

    for (let index = 0; index < nodeRefs.length - 1; index += 1) {
      const current = nodeRefs[index];
      const next = nodeRefs[index + 1];
      const distance = haversineMeters([current.lat, current.lng], [next.lat, next.lng]);
      const segmentId = `way_${way.id}_${index}`;
      const penalty = edgePenalty(way.tags || {}, preferences);

      edges.push({
        u: current.id,
        v: next.id,
        weight: Math.round(distance * penalty.multiplier),
        segment_id: segmentId,
        image_sources: segmentImages[segmentId] || [],
        accessible: penalty.accessible,
        tags: way.tags || {},
      });
    }
  }

  if (graphNodes.length === 0 || edges.length === 0) {
    throw new Error('OSM returned no usable walking edges for this area');
  }

  const startNodeId = nearestNodeId(graphNodes, start);
  const endNodeId = nearestNodeId(graphNodes, end);
  if (!startNodeId || !endNodeId) {
    throw new Error('Could not snap start or destination to the walking graph');
  }

  const startNode = { id: 'start', lat: start[0], lng: start[1] };
  const endNode = { id: 'end', lat: end[0], lng: end[1] };
  const startNearest = graphNodes.find((node) => node.id === startNodeId);
  const endNearest = graphNodes.find((node) => node.id === endNodeId);

  return {
    nodes: [startNode, ...graphNodes, endNode],
    edges: [
      ...edges,
      {
        u: 'start',
        v: startNodeId,
        weight: Math.round(haversineMeters(start, [startNearest.lat, startNearest.lng])),
        segment_id: 'connector_start',
        image_sources: segmentImages.connector_start || [],
      },
      {
        u: endNodeId,
        v: 'end',
        weight: Math.round(haversineMeters([endNearest.lat, endNearest.lng], end)),
        segment_id: 'connector_end',
        image_sources: segmentImages.connector_end || [],
      },
    ],
  };
}

async function buildRoutingGraph(start, end, preferences = {}) {
  const segmentImages = preferences.segmentImages || {};
  const planConfigs = [
    { maxSpan: OVERPASS_TILE_MAX_SPAN, maxCount: OVERPASS_TILE_MAX_COUNT, retryPass: false },
    { maxSpan: OVERPASS_RETRY_TILE_MAX_SPAN, maxCount: OVERPASS_RETRY_TILE_MAX_COUNT, retryPass: true },
  ];
  const queryStages = [
    { queryMode: 'strict', relaxed: false },
    { queryMode: 'relaxed', relaxed: true },
  ];

  const failures = [];

  for (const stage of queryStages) {
    const stageErrors = [];
    const mirrorsToTry = USE_OVERPASS_PROXY ? [OVERPASS_URL] : OVERPASS_MIRRORS;

    for (const plan of planConfigs) {
      const queries = buildOverpassQueries(start, end, {
        maxSpan: plan.maxSpan,
        maxCount: plan.maxCount,
        queryMode: stage.queryMode,
      });

      const localWarnings = [];
      if (queries.length > 1) {
        localWarnings.push(`Routing corridor split into ${queries.length} smaller OpenStreetMap queries for reliability.`);
      }
      if (plan.retryPass) {
        localWarnings.push('Retrying route lookup with finer OpenStreetMap query tiling after transient mirror failures.');
      }
      if (stage.relaxed) {
        localWarnings.push('Strict pedestrian query returned sparse graph data; retrying with a relaxed sidewalk-aware OpenStreetMap query.');
      }

      const passErrors = [];

      for (let mirrorIndex = 0; mirrorIndex < mirrorsToTry.length; mirrorIndex += 1) {
        const url = mirrorsToTry[mirrorIndex];
        try {
          const payloads = [];
          for (const query of queries) {
            payloads.push(await fetchOverpassGraph(url, query));
          }
          const payload = payloads.length === 1 ? payloads[0] : mergeOverpassPayloads(payloads);
          const graph = overpassToGraph(payload, start, end, preferences, segmentImages);
          return { graph, localWarnings };
        } catch (error) {
          passErrors.push(error);
          stageErrors.push(error);
          failures.push(`${url}: ${error.message}`);
          if (mirrorIndex < mirrorsToTry.length - 1) {
            await sleep(jitteredMirrorDelayMs(mirrorIndex));
          }
        }
      }

      if (!shouldRetryWithFinerTiles(passErrors) || plan.retryPass) {
        break;
      }
    }

    if (!stage.relaxed && shouldTryRelaxedQueries(stageErrors)) {
      continue;
    }

    break;
  }

  throw new Error(`OSM routing data unavailable: ${failures.join(' | ')}`);
}

async function fetchOSRMRoute(start, end, reason = 'unavailable') {
  const url = `https://router.project-osrm.org/route/v1/foot/${start[1]},${start[0]};${end[1]},${end[0]}?geometries=geojson&steps=false&overview=full`;
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`OSRM request failed with status ${response.status}`);
  }
  const data = await response.json();
  if (!data.routes || data.routes.length === 0) {
    throw new Error('OSRM returned no routes for this pair of coordinates');
  }
  const route = data.routes[0];
  // OSRM returns [lng, lat]; Leaflet expects [lat, lng]
  const coordinates = route.geometry.coordinates.map(([lng, lat]) => [lat, lng]);
  const reasonText = String(reason || '').toLowerCase();
  const noSuitableRoute = reasonText.includes('no route found') || reasonText.includes('constraints');
  const warningMessage = noSuitableRoute
    ? `No suitable accessible route was found with the current preferences. Showing the closest available walking route (${reason}).`
    : `Route calculated via OpenStreetMap routing. Accessibility analysis is unavailable (${reason}).`;

  return {
    coordinates,
    distance: Number((route.distance / 1000).toFixed(2)),
    duration: Math.max(1, Math.round(route.duration / 60)),
    accessibilityScore: null,
    warnings: [warningMessage],
    excludedSegments: [],
    analyzedSegments: [],
    waypoints: [],
  };
}

/**
 * Fetch nearby accessibility markers based on location
 * @param {Array} location - [latitude, longitude]
 * @param {Object} filters - Active filter states
 * @returns {Promise<Array>} Array of accessibility markers
 */
export async function fetchNearbyAccessibilityMarkers(location, filters = {}) {
  // Simulate API delay
  await new Promise(resolve => setTimeout(resolve, 500));

  const [lat, lng] = location;

  const allMarkers = [
    {
      id: 'marker-1',
      position: [lat + 0.002, lng + 0.002],
      type: 'wheelchair',
      title: 'Accessible Entrance',
      description: 'Wheelchair accessible entrance with automatic doors',
      rating: 4.5,
      reviewCount: 12,
      lastChecked: '2 days ago',
      osmId: 'node/123456789',
    },
    {
      id: 'marker-2',
      position: [lat - 0.003, lng + 0.001],
      type: 'elevators',
      title: 'Public Elevator',
      description: 'Working elevator to subway platform',
      rating: 4.0,
      reviewCount: 8,
      lastChecked: '1 week ago',
      osmId: 'node/234567890',
    },
    {
      id: 'marker-3',
      position: [lat + 0.001, lng - 0.002],
      type: 'restrooms',
      title: 'Accessible Restroom',
      description: 'Clean accessible restroom with grab bars',
      rating: 5.0,
      reviewCount: 24,
      lastChecked: 'Today',
      osmId: 'node/345678901',
    },
    {
      id: 'marker-4',
      position: [lat - 0.001, lng - 0.003],
      type: 'benches',
      title: 'Rest Area',
      description: 'Shaded bench area with back support',
      rating: 4.2,
      reviewCount: 6,
      lastChecked: '3 days ago',
      osmId: 'node/456789012',
    },
    {
      id: 'marker-5',
      position: [lat + 0.003, lng - 0.001],
      type: 'parking',
      title: 'Accessible Parking',
      description: 'Designated accessible parking spaces available',
      rating: 4.8,
      reviewCount: 15,
      lastChecked: 'Yesterday',
      osmId: 'node/567890123',
    },
    {
      id: 'marker-6',
      position: [lat - 0.002, lng + 0.003],
      type: 'ramps',
      title: 'Curb Ramp',
      description: 'Well-maintained curb ramp with good slope',
      rating: 4.7,
      reviewCount: 10,
      lastChecked: '5 days ago',
      osmId: 'node/678901234',
    },
  ];

  // Filter markers based on active filters
  // If no filters are active, show all markers
  const hasActiveFilters = Object.values(filters).some(value => value === true);
  
  if (!hasActiveFilters) {
    return allMarkers;
  }

  return allMarkers.filter(marker => filters[marker.type] === true);
}

/**
 * Fetch accessible route between two points
 * @param {Array} start - [latitude, longitude]
 * @param {Array} end - [latitude, longitude]
 * @param {Object} preferences - User accessibility preferences
 * @returns {Promise<Object>} Route data with waypoints
 */
export async function fetchAccessibleRoute(start, end, preferences = {}) {
  try {
    const { graph, localWarnings } = preferences.graph
      ? { graph: preferences.graph, localWarnings: [] }
      : await buildRoutingGraph(start, end, preferences);

    const response = await fetch(`${API_BASE_URL}/route`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        graph,
        source: 'start',
        target: 'end',
        excluded_segments: preferences.excludedSegments || [],
        analyze_segments: true,
        preferences: {
          stepFreeOnly: preferences.stepFreeOnly || false,
          avoidStairs: preferences.avoidStairs || false,
          preferRamps: preferences.preferRamps || false,
          criticalPenaltyWeight: preferences.criticalPenaltyWeight,
          segment_score_weights: buildSegmentScoreWeights(preferences),
        },
      }),
    });

    const payload = await response.json();
    if (!response.ok) {
      const detail = payload.detail;
      const message = typeof detail === 'string' ? detail : detail?.message || 'Route planning failed';
      throw new Error(message);
    }

    const distanceKm = Number(((payload.estimated_meters || payload.total_weight || 0) / 1000).toFixed(2));
    const durationMinutes = Math.max(1, Math.round(((payload.estimated_meters || payload.total_weight || 0) / 1000) / 4.5 * 60));
    const analyzedSegments = payload.analyzed_segments || [];

    let totalWeightedScore = 0;
    let totalWeight = 0;
    for (const segment of analyzedSegments) {
      const weight = segment.segment_weight || 1.0;
      const score = segment.accessibility_score || 0.0; // in [0,1] from backend
      totalWeightedScore += weight * score;
      totalWeight += weight;
    }
    const accessibilityScore = totalWeight > 0
      ? Number((5.0 * (totalWeightedScore / totalWeight)).toFixed(1))
      : 5.0;

    return {
      coordinates: payload.coordinates || [start, end],
      distance: distanceKm,
      duration: durationMinutes,
      accessibilityScore,
      warnings: [...localWarnings, ...(payload.warnings || [])],
      excludedSegments: payload.excluded_segments || [],
      analyzedSegments,
      waypoints: payload.nodes || [],
    };
  } catch (mlError) {
    // ML backend unavailable — fall back to OSRM for basic routing
    const reason = mlError.name === 'AbortError' ? 'request timed out' : mlError.message;
    console.warn('ML route service unavailable, falling back to OSRM:', reason);
    return await fetchOSRMRoute(start, end, reason);
  }
}

export async function searchDestinations(query) {
  const trimmedQuery = query.trim();
  if (trimmedQuery.length < 3) {
    return [];
  }

  const url = new URL(NOMINATIM_URL);
  url.searchParams.set('q', trimmedQuery);
  url.searchParams.set('format', 'jsonv2');
  url.searchParams.set('limit', '5');
  url.searchParams.set('addressdetails', '1');

  const response = await fetch(url.toString(), {
    headers: {
      Accept: 'application/json',
    },
  });

  if (!response.ok) {
    throw new Error(`Destination search failed with status ${response.status}`);
  }

  const payload = await response.json();
  return payload.map((result) => ({
    id: `search-${result.place_id}`,
    label: result.display_name.split(',')[0]?.trim() || result.display_name,
    description: result.display_name,
    coordinates: [Number(result.lat), Number(result.lon)],
  }));
}
